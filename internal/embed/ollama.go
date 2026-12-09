package embed

import (
	"context"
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
	DefaultOllamaModel = "nomic-embed-text"
	DefaultBatchSize   = 32
	DefaultTimeout     = 30 * time.Second
	DefaultMaxRetries  = 2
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
	Model string   `json:"model"`
	Input []string `json:"input"`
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

// now implementing the embedder interface.
// EmbedOne encodes a single text string into a normalized float32 vector.
func (c *OllamaClient) EmbedOne(ctx context.Context, text string) ([]float32, error) {
	vecs, err := c.Embed(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	if len(vecs) == 0 {
		return nil, fmt.Errorf("%w: empty embedding response", ErrOllamaUnavailable)
	}
	return vecs[0], nil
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
