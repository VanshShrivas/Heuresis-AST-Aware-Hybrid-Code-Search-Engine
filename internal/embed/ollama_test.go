package embed_test

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/heuresis/heuresis/internal/embed"
)

func TestOllamaClientBatchingAndNormalization(t *testing.T) {
	var calls atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/version" {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"version":"0.6.0"}`))
			return
		}
		if r.URL.Path != "/api/embed" {
			http.NotFound(w, r)
			return
		}
		calls.Add(1)

		var req struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode request: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}

		vecs := make([][]float32, len(req.Input))
		for i := range req.Input {
			vecs[i] = []float32{3.0, 4.0, 0.0, float32(i)}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": vecs})
	}))
	defer srv.Close()

	client := embed.NewOllamaClient(embed.OllamaOptions{
		BaseURL:   srv.URL,
		Model:     "nomic-embed-text",
		BatchSize: 4,
	})

	ctx := context.Background()
	if !client.Available(ctx) {
		t.Fatal("expected Available() == true against running server")
	}

	// 10 texts with BatchSize=4 should issue ceil(10/4) = 3 HTTP requests.
	inputs := make([]string, 10)
	for i := range inputs {
		inputs[i] = "func example() {}"
	}
	vecs, err := client.Embed(ctx, inputs)
	if err != nil {
		t.Fatalf("Embed failed: %v", err)
	}
	if len(vecs) != 10 {
		t.Fatalf("got %d vectors, want 10", len(vecs))
	}
	if gotCalls := calls.Load(); gotCalls != 3 {
		t.Fatalf("expected 3 batched requests, got %d", gotCalls)
	}
	if client.Dimension() != 4 {
		t.Fatalf("Dimension() = %d, want 4", client.Dimension())
	}

	// Verify every vector is L2-normalized to unit length 1.0.
	for i, v := range vecs {
		var normSq float64
		for _, x := range v {
			normSq += float64(x) * float64(x)
		}
		if math.Abs(normSq-1.0) > 1e-5 {
			t.Fatalf("vector %d not unit length: ||v||^2 = %f", i, normSq)
		}
	}
}

func TestOllamaClientTransientRetryAndOfflineFallback(t *testing.T) {
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := attempts.Add(1)
		if n < 3 {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte("model loading"))
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"embeddings": [][]float32{{1.0, 0.0}},
		})
	}))
	defer srv.Close()

	client := embed.NewOllamaClient(embed.OllamaOptions{
		BaseURL:    srv.URL,
		MaxRetries: 2,
	})

	vec, err := client.EmbedOne(context.Background(), "retry me")
	if err != nil {
		t.Fatalf("expected retry #2 to succeed, got err: %v", err)
	}
	if len(vec) != 2 || attempts.Load() != 3 {
		t.Fatalf("unexpected vec=%v attempts=%d", vec, attempts.Load())
	}

	// Shut down server to simulate Ollama being closed/uninstalled.
	srv.Close()

	offlineClient := embed.NewOllamaClient(embed.OllamaOptions{
		BaseURL:    srv.URL,
		MaxRetries: 1,
		Timeout:    200 * time.Millisecond,
	})
	if offlineClient.Available(context.Background()) {
		t.Fatal("expected Available() == false when Ollama is stopped")
	}
	_, err = offlineClient.EmbedOne(context.Background(), "offline query")
	if !errors.Is(err, embed.ErrOllamaUnavailable) {
		t.Fatalf("expected ErrOllamaUnavailable when offline, got: %v", err)
	}
}

func TestMockEmbedderDeterminismAndSimilarity(t *testing.T) {
	m := embed.NewMockEmbedder(64)
	ctx := context.Background()

	v1, err := m.EmbedOne(ctx, "func reclaimOrphanedLocks() {}")
	if err != nil {
		t.Fatal(err)
	}
	v2, _ := m.EmbedOne(ctx, "orphaned locks cleanup")
	v3, _ := m.EmbedOne(ctx, "render react button component")

	simRelated := dot(v1, v2)
	simUnrelated := dot(v1, v3)
	if simRelated <= simUnrelated {
		t.Fatalf("expected related text similarity (%f) > unrelated (%f)", simRelated, simUnrelated)
	}

	m.SetAvailable(false)
	if _, err := m.EmbedOne(ctx, "test"); !errors.Is(err, embed.ErrOllamaUnavailable) {
		t.Fatalf("expected ErrOllamaUnavailable when mock disabled, got %v", err)
	}
}

func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
