package embed

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"time"
)

const (
	DefaultOllamaURL   = "http://localhost:11434"
	DefaultOllamaModel = "qwen3-embedding:0.6b"
	DefaultBatchSize   = 8
	DefaultTimeout     = 120 * time.Second
	DefaultMaxRetries  = 2
	DefaultKeepAlive   = "30m"
)

// OllamaOptions configures the local Ollama HTTP embedding client.
type OllamaOptions struct {
	BaseURL    string
	Model      string
	BatchSize  int
	Timeout    time.Duration
	MaxRetries int
	HTTPClient *http.Client
}

// OllamaClient talks to a local Ollama daemon via batched POST /api/embed calls.
type OllamaClient struct {
	baseURL    string
	model      string
	batchSize  int
	maxRetries int
	client     *http.Client
	dim        atomic.Int32
}

type ollamaEmbedRequest struct {
	Model     string   `json:"model"`
	Input     []string `json:"input"`
	KeepAlive string   `json:"keep_alive,omitempty"`
}

type ollamaEmbedResponse struct {
	Embeddings [][]float32 `json:"embeddings"`
	Error      string      `json:"error,omitempty"`
}

// NewOllamaClient initializes an OllamaClient, honoring HEURESIS_OLLAMA_URL and
// HEURESIS_EMBED_MODEL environment variables when options leave them unset.
func NewOllamaClient(opts OllamaOptions) *OllamaClient {
	baseURL := strings.TrimSpace(opts.BaseURL)
	if baseURL == "" {
		baseURL = strings.TrimSpace(os.Getenv("HEURESIS_OLLAMA_URL"))
	}
	if baseURL == "" {
		baseURL = DefaultOllamaURL
	}
	baseURL = strings.TrimRight(baseURL, "/")

	model := strings.TrimSpace(opts.Model)
	if model == "" {
		model = strings.TrimSpace(os.Getenv("HEURESIS_EMBED_MODEL"))
	}
	if model == "" {
		model = DefaultOllamaModel
	}

	batchSize := opts.BatchSize
	if batchSize <= 0 {
		batchSize = DefaultBatchSize
	}

	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = DefaultTimeout
	}

	maxRetries := opts.MaxRetries
	if maxRetries < 0 {
		maxRetries = 0
	} else if opts.MaxRetries == 0 {
		maxRetries = DefaultMaxRetries
	}

	httpClient := opts.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: timeout}
	}

	return &OllamaClient{
		baseURL:    baseURL,
		model:      model,
		batchSize:  batchSize,
		maxRetries: maxRetries,
		client:     httpClient,
	}
}

func (c *OllamaClient) ModelName() string { return c.model }
func (c *OllamaClient) Dimension() int    { return int(c.dim.Load()) }

// Available pings Ollama's /api/version endpoint with a short timeout.
func (c *OllamaClient) Available(ctx context.Context) bool {
	probeCtx, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
	defer cancel()

	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, c.baseURL+"/api/version", nil)
	if err != nil {
		return false
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	return resp.StatusCode == http.StatusOK
}

// EmbedOne encodes a single search query into a normalized float32 vector.
func (c *OllamaClient) EmbedOne(ctx context.Context, text string) ([]float32, error) {
	vecs, err := c.Embed(ctx, []string{formatQueryForModel(c.model, text)})
	if err != nil {
		return nil, err
	}
	if len(vecs) == 0 {
		return nil, fmt.Errorf("%w: empty embedding response", ErrOllamaUnavailable)
	}
	return vecs[0], nil
}

// formatQueryForModel prepends the asymmetric retrieval instruction expected by Qwen3 embedding models.
func formatQueryForModel(model, query string) string {
	trimmed := strings.TrimSpace(query)
	if trimmed == "" {
		return query
	}
	if strings.Contains(strings.ToLower(model), "qwen3-embedding") && !strings.HasPrefix(trimmed, "Instruct:") {
		return "Instruct: Given a code search query, retrieve relevant code implementations\nQuery: " + trimmed
	}
	return query
}

// Embed splits texts into fixed-size batches, calls POST /api/embed, and L2-normalizes each vector.
func (c *OllamaClient) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}

	out := make([][]float32, 0, len(texts))
	for start := 0; start < len(texts); start += c.batchSize {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		end := start + c.batchSize
		if end > len(texts) {
			end = len(texts)
		}

		batchVecs, err := c.embedBatchWithRetry(ctx, texts[start:end])
		if err != nil {
			return nil, err
		}
		out = append(out, batchVecs...)
	}
	return out, nil
}

func (c *OllamaClient) embedBatchWithRetry(ctx context.Context, batch []string) ([][]float32, error) {
	payload, err := json.Marshal(ollamaEmbedRequest{
		Model:     c.model,
		Input:     batch,
		KeepAlive: DefaultKeepAlive,
	})
	if err != nil {
		return nil, fmt.Errorf("marshal embed request: %w", err)
	}

	var lastErr error
	for attempt := 0; attempt <= c.maxRetries; attempt++ {
		if attempt > 0 {
			backoff := time.Duration(attempt*100) * time.Millisecond
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(backoff):
			}
		}

		vecs, retryable, reqErr := c.doEmbedRequest(ctx, payload, len(batch))
		if reqErr == nil {
			return vecs, nil
		}
		lastErr = reqErr
		if !retryable || errors.Is(reqErr, context.Canceled) || errors.Is(reqErr, context.DeadlineExceeded) {
			break
		}
	}
	return nil, lastErr
}

func (c *OllamaClient) doEmbedRequest(ctx context.Context, payload []byte, expected int) ([][]float32, bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/api/embed", bytes.NewReader(payload))
	if err != nil {
		return nil, false, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, false, ctx.Err()
		}
		retryable := !errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, context.Canceled)
		return nil, retryable, fmt.Errorf("%w: %w", ErrOllamaUnavailable, err)
	}
	defer resp.Body.Close()

	body, readErr := io.ReadAll(resp.Body)
	if readErr != nil {
		return nil, true, fmt.Errorf("%w: read response: %v", ErrOllamaUnavailable, readErr)
	}

	if resp.StatusCode != http.StatusOK {
		msg := strings.TrimSpace(string(body))
		// 5xx errors are transient and worth retrying; 404 (e.g. model not pulled) fails fast.
		retryable := resp.StatusCode >= 500
		return nil, retryable, fmt.Errorf("%w: status %d: %s", ErrOllamaUnavailable, resp.StatusCode, msg)
	}

	var parsed ollamaEmbedResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, false, fmt.Errorf("decode ollama response: %w", err)
	}
	if len(parsed.Embeddings) != expected {
		return nil, false, fmt.Errorf("ollama returned %d embeddings for batch of %d", len(parsed.Embeddings), expected)
	}

	for _, vec := range parsed.Embeddings {
		if len(vec) == 0 {
			return nil, false, fmt.Errorf("%w: received zero-length vector", ErrOllamaUnavailable)
		}
		NormalizeL2(vec)
		c.dim.CompareAndSwap(0, int32(len(vec)))
	}

	return parsed.Embeddings, false, nil
}
