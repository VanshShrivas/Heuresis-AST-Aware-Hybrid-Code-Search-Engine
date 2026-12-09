package embed

import (
	"context"
	"errors"
	"math"
)

// ErrOllamaUnavailable signals that the local embedding runtime could not be reached
// or does not have the requested model ready, allowing callers to fall back to lexical search.
var ErrOllamaUnavailable = errors.New("ollama embedding service unavailable")

// Embedder interface converts raw or context-enriched text snippets into L2-normalized float32 vectors.
type Embedder interface {
	// Embed encodes a slice of texts into unit-length vectors in the same order.
	Embed(ctx context.Context, texts []string) ([][]float32, error)

	// EmbedOne is a convenience wrapper for encoding a single search query.
	EmbedOne(ctx context.Context, text string) ([]float32, error)

	// Dimension returns the vector width once known (0 if no vector has been produced yet).
	Dimension() int

	// ModelName returns the identifier of the backing embedding model.
	ModelName() string

	// Available performs a quick health probe to check if the backend is ready.
	Available(ctx context.Context) bool
}

// NormalizeL2 scales vec in place to unit Euclidean length (||vec||_2 = 1).
// For unit vectors, cosine similarity reduces to a plain dot product.
func NormalizeL2(vec []float32) {
	var sumSq float64
	for _, v := range vec {
		sumSq += float64(v) * float64(v)
	}
	if sumSq == 0 {
		return
	}
	invNorm := float32(1.0 / math.Sqrt(sumSq))
	for i := range vec {
		vec[i] *= invNorm
	}
}
