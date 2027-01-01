package search_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
)

func buildBenchEngine(b *testing.B, resultCacheSize int) (*search.Engine, string) {
	b.Helper()
	repo := b.TempDir()
	for i := 0; i < 40; i++ {
		p := filepath.Join(repo, fmt.Sprintf("svc_%02d.go", i))
		src := fmt.Sprintf("package svc\n// VerifyToken%d checks session signatures.\nfunc VerifyToken%d(tok string) bool { return len(tok) > %d }\n", i, i, i)
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			b.Fatal(err)
		}
	}
	eng := search.NewEngine(embed.NewMockEmbedder(128), search.EngineConfig{
		WorkspacePath:   repo,
		ResultCacheSize: resultCacheSize,
	})
	if _, err := eng.IndexWorkspace(context.Background(), true); err != nil {
		b.Fatal(err)
	}
	return eng, repo
}

func BenchmarkHybridSearchUncached(b *testing.B) {
	eng, _ := buildBenchEngine(b, -1)
	ctx := context.Background()
	// Warm query vector cache so we benchmark BM25 + HNSW + RRF fusion cleanly.
	_, _, _ = eng.Search(ctx, "verify session token signature", 5, model.ModeHybrid, model.SearchFilter{})

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _, err := eng.Search(ctx, "verify session token signature", 5, model.ModeHybrid, model.SearchFilter{})
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkHybridSearchLRUCached(b *testing.B) {
	eng, _ := buildBenchEngine(b, 256)
	ctx := context.Background()
	_, _, _ = eng.Search(ctx, "verify session token signature", 5, model.ModeHybrid, model.SearchFilter{})

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _, err := eng.Search(ctx, "verify session token signature", 5, model.ModeHybrid, model.SearchFilter{})
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkPatchFileIncremental(b *testing.B) {
	eng, repo := buildBenchEngine(b, 256)
	target := filepath.Join(repo, "svc_00.go")
	ctx := context.Background()

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		src := fmt.Sprintf("package svc\nfunc VerifyToken0(tok string) bool { return len(tok) > %d }\n", i+1)
		if err := os.WriteFile(target, []byte(src), 0o644); err != nil {
			b.Fatal(err)
		}
		b.StartTimer()
		if _, err := eng.PatchFile(ctx, target, "svc_00.go"); err != nil {
			b.Fatal(err)
		}
	}
}
