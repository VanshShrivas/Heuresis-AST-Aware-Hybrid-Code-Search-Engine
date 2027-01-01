package store_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
)

func BenchmarkSnapshotSaveAndLoad(b *testing.B) {
	repo := b.TempDir()
	for i := 0; i < 50; i++ {
		path := filepath.Join(repo, fmt.Sprintf("mod_%02d.go", i))
		content := fmt.Sprintf("package demo\nfunc Worker%d(n int) int { return n + %d }\ntype Config%d struct { Limit int }\n", i, i, i)
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			b.Fatal(err)
		}
	}

	eng := search.NewEngine(embed.NewMockEmbedder(128), search.EngineConfig{WorkspacePath: repo})
	if _, err := eng.IndexWorkspace(context.Background(), true); err != nil {
		b.Fatal(err)
	}
	snap := eng.ExportSnapshot()
	idxPath := store.IndexPath(repo)
	size, err := store.Save(idxPath, snap)
	if err != nil {
		b.Fatal(err)
	}

	b.Run("save", func(b *testing.B) {
		b.SetBytes(size)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, err := store.Save(idxPath, snap); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("load", func(b *testing.B) {
		b.SetBytes(size)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, _, err := store.Load(idxPath); err != nil {
				b.Fatal(err)
			}
		}
	})
}
