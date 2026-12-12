package embed

import (
	"context"
	"hash/fnv"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
)

// MockEmbedder is a deterministic, zero-network test double implementing Embedder.
// It projects tokenized terms into a fixed-width vector via feature hashing so texts
// sharing vocabulary produce higher cosine similarity during automated tests.
type MockEmbedder struct {
	dim       int
	available bool
}

// NewMockEmbedder creates an offline deterministic embedder with the given dimension (default 64).
func NewMockEmbedder(dim int) *MockEmbedder {
	if dim <= 0 {
		dim = 64
	}
	return &MockEmbedder{dim: dim, available: true}
}

// SetAvailable toggles simulated online/offline status for fallback tests.
func (m *MockEmbedder) SetAvailable(ok bool) { m.available = ok }

func (m *MockEmbedder) Dimension() int    { return m.dim }
func (m *MockEmbedder) ModelName() string { return "mock-hash-embedder" }
func (m *MockEmbedder) Available(_ context.Context) bool {
	return m.available
}

func (m *MockEmbedder) EmbedOne(ctx context.Context, text string) ([]float32, error) {
	vecs, err := m.Embed(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	return vecs[0], nil
}

func (m *MockEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !m.available {
		return nil, ErrOllamaUnavailable
	}
	if len(texts) == 0 {
		return nil, nil
	}

	out := make([][]float32, len(texts))
	for i, text := range texts {
		vec := make([]float32, m.dim)
		tokens := bm25.Tokenize(text)
		if len(tokens) == 0 {
			vec[0] = 1.0
		} else {
			for _, tok := range tokens {
				h := fnv.New32a()
				_, _ = h.Write([]byte(tok))
				sum := h.Sum32()
				slot := int(sum % uint32(m.dim))
				sign := float32(1.0)
				if (sum>>31)&1 == 1 {
					sign = -1.0
				}
				vec[slot] += sign
			}
			NormalizeL2(vec)
		}
		out[i] = vec
	}
	return out, nil
}
