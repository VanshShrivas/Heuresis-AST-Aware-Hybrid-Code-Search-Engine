package bm25_test

import (
	"fmt"
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

func BenchmarkTokenize(b *testing.B) {
	sample := "func (s *HTTP2Server) reclaimOrphanedSessionLocks_v2(ctx context.Context, maxRetryCount int) error { return s.purgeExpiredJWT(ctx) }"
	b.SetBytes(int64(len(sample)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = bm25.Tokenize(sample)
	}
}

func BenchmarkBM25Search(b *testing.B) {
	for _, numDocs := range []int{1000, 5000} {
		b.Run(fmt.Sprintf("docs=%d", numDocs), func(b *testing.B) {
			idx := bm25.NewIndex()
			for i := 0; i < numDocs; i++ {
				idx.Add(model.Chunk{
					ID:         model.ChunkID(i + 1),
					FilePath:   fmt.Sprintf("internal/pkg%d/worker_%d.go", i%20, i),
					SymbolName: fmt.Sprintf("ProcessBatchJob%d", i),
					Code:       fmt.Sprintf("func ProcessBatchJob%d() { validateAuthToken(); flushIndexSnapshot(); retryBackoff(%d) }", i, i),
				})
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_ = idx.Search("validateAuthToken flushIndexSnapshot", 10)
			}
		})
	}
}
