package hnsw_test

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/hnsw"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

func BenchmarkDotProduct1024(b *testing.B) {
	rng := rand.New(rand.NewSource(7))
	a := randomUnitVec(rng, 1024)
	v := randomUnitVec(rng, 1024)

	b.ReportAllocs()
	b.ResetTimer()
	var sink float32
	for i := 0; i < b.N; i++ {
		sink += hnsw.DotProduct(a, v)
	}
	_ = sink
}

func BenchmarkHNSWSearchVsBruteForce(b *testing.B) {
	const (
		numVecs = 2000
		dim     = 128
	)
	rng := rand.New(rand.NewSource(42))
	vecs := generateClusteredVectors(rng, numVecs, dim, 20)
	query := randomUnitVec(rng, dim)

	g := hnsw.NewGraph(hnsw.Config{
		M:              hnsw.DefaultM,
		EfConstruction: hnsw.DefaultEfConstruction,
		EfSearch:       hnsw.DefaultEfSearch,
		Seed:           42,
	})
	for i, v := range vecs {
		if err := g.Insert(model.ChunkID(i+1), v); err != nil {
			b.Fatal(err)
		}
	}

	for _, ef := range []int{32, 64} {
		b.Run(fmt.Sprintf("hnsw_ef=%d", ef), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_ = g.Search(query, 10, ef)
			}
		})
	}

	b.Run("brute_force", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			_ = bruteForceTopK(vecs, nil, query, 10)
		}
	})
}
