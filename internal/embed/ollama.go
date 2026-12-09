package embed

import (
	"context"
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
