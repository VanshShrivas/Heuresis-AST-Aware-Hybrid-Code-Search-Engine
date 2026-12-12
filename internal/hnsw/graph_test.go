package hnsw_test

import (
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/hnsw"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

func TestHNSWRecallVsBruteForce(t *testing.T) {
	const (
		numVecs     = 2000
		dim         = 64
		numClusters = 20
		numQueries  = 100
		topK        = 10
	)

	rng := rand.New(rand.NewSource(1337))
	vecs := generateClusteredVectors(rng, numVecs, dim, numClusters)

	buildStart := time.Now()
	g := hnsw.NewGraph(hnsw.Config{
		M:              16,
		EfConstruction: 200,
		EfSearch:       64,
		Seed:           99,
	})

	for i, v := range vecs {
		if err := g.Insert(model.ChunkID(i+1), v); err != nil {
			t.Fatalf("Insert(%d) failed: %v", i+1, err)
		}
	}
	buildElapsed := time.Since(buildStart)

	// Inspect the actual multi-layer pyramid distribution.
	snap := g.ExportSnapshot()
	layerCounts := make([]int, snap.MaxLevel+1)
	for _, nd := range snap.Nodes {
		for l := 0; l <= nd.Level; l++ {
			layerCounts[l]++
		}
	}
	t.Logf("Graph built in %v | EntryPoint=%d | MaxLevel=%d", buildElapsed, snap.EntryPoint, snap.MaxLevel)
	for l := snap.MaxLevel; l >= 0; l-- {
		t.Logf("  Layer %d: %4d nodes", l, layerCounts[l])
	}

	var totalHits int
	var hnswTotalDur, bfTotalDur time.Duration

	for q := 0; q < numQueries; q++ {
		query := randomUnitVec(rng, dim)

		t0 := time.Now()
		exactTop := bruteForceTopK(vecs, nil, query, topK)
		bfTotalDur += time.Since(t0)

		t1 := time.Now()
		approxTop := g.Search(query, topK, 64)
		hnswTotalDur += time.Since(t1)

		if q == 0 {
			var bfStr, hnswStr []string
			for i := 0; i < 5; i++ {
				id := exactTop[i]
				sim := hnsw.DotProduct(query, vecs[id-1])
				bfStr = append(bfStr, fmt.Sprintf("#%d(%.4f)", id, sim))
				hnswStr = append(hnswStr, fmt.Sprintf("#%d(%.4f)", approxTop[i].DocID, approxTop[i].Similarity))
			}
			t.Logf("Sample Query #1 Top-5 comparison:")
			t.Logf("  Brute-Force Exact: %s", strings.Join(bfStr, ", "))
			t.Logf("  HNSW Approximate : %s", strings.Join(hnswStr, ", "))
		}

		exactSet := make(map[model.ChunkID]struct{}, topK)
		for _, id := range exactTop {
			exactSet[id] = struct{}{}
		}
		for _, hit := range approxTop {
			if _, ok := exactSet[hit.DocID]; ok {
				totalHits++
			}
		}
	}

	recall := float64(totalHits) / float64(numQueries*topK)
	t.Logf("Avg Query Latency -> HNSW: %v | Brute-Force: %v",
		hnswTotalDur/numQueries, bfTotalDur/numQueries)
	t.Logf("HNSW Recall@%d across %d queries (%d/%d exact matches) = %.2f%%",
		topK, numQueries, totalHits, numQueries*topK, recall*100)
	if recall < 0.95 {
		t.Fatalf("Recall@10 = %.2f%%, expected >= 95%%", recall*100)
	}
}

func TestHNSWTombstonesCompactionAndConcurrency(t *testing.T) {
	const (
		numVecs = 800
		dim     = 48
		topK    = 10
	)
	rng := rand.New(rand.NewSource(2026))
	vecs := generateClusteredVectors(rng, numVecs, dim, 10)

	g := hnsw.NewGraph(hnsw.Config{})
	for i, v := range vecs {
		if err := g.Insert(model.ChunkID(i+1), v); err != nil {
			t.Fatal(err)
		}
	}

	// Delete every 4th node (25% tombstones).
	deleted := make(map[model.ChunkID]bool)
	for i := 0; i < numVecs; i += 4 {
		id := model.ChunkID(i + 1)
		g.Delete(id)
		g.Delete(id) // verify idempotency
		deleted[id] = true
	}

	if g.TombstoneCount() != numVecs/4 || g.ActiveCount() != numVecs-numVecs/4 {
		t.Fatalf("unexpected counts: active=%d tombstones=%d", g.ActiveCount(), g.TombstoneCount())
	}

	// Hammer Search concurrently across 16 goroutines under -race while verifying zero deleted leaks.
	queries := make([][]float32, 32)
	for i := range queries {
		queries[i] = randomUnitVec(rng, dim)
	}

	var wg sync.WaitGroup
	for w := 0; w < 16; w++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i, q := range queries {
				hits := g.Search(q, topK, 64)
				if len(hits) != topK {
					t.Errorf("worker %d query %d got %d hits, want %d", worker, i, len(hits), topK)
					return
				}
				for _, h := range hits {
					if deleted[h.DocID] {
						t.Errorf("tombstoned DocID %d leaked into Search results", h.DocID)
						return
					}
				}
			}
		}(w)
	}
	wg.Wait()

	// Compact and verify >95% recall on remaining active vectors.
	purged := g.Compact()
	if purged != numVecs/4 || g.TombstoneCount() != 0 {
		t.Fatalf("after Compact: purged=%d tombstones=%d", purged, g.TombstoneCount())
	}

	var totalHits int
	for _, q := range queries {
		exact := bruteForceTopK(vecs, deleted, q, topK)
		approx := g.Search(q, topK, 64)
		exactSet := make(map[model.ChunkID]struct{}, topK)
		for _, id := range exact {
			exactSet[id] = struct{}{}
		}
		for _, h := range approx {
			if _, ok := exactSet[h.DocID]; ok {
				totalHits++
			}
		}
	}
	recall := float64(totalHits) / float64(len(queries)*topK)
	t.Logf("Post-Compact Recall@10 = %.2f%%", recall*100)
	if recall < 0.95 {
		t.Fatalf("post-compact Recall@10 = %.2f%%, want >= 95%%", recall*100)
	}
}

func TestHNSWSnapshotAndDuplicateID(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	g := hnsw.NewGraph(hnsw.Config{})

	v1 := randomUnitVec(rng, 16)
	v2 := randomUnitVec(rng, 16)
	if err := g.Insert(10, v1); err != nil {
		t.Fatal(err)
	}
	// Re-inserting ID 10 should tombstone the old vector and expose v2.
	if err := g.Insert(10, v2); err != nil {
		t.Fatal(err)
	}

	gotVec, ok := g.VectorForID(10)
	if !ok || hnsw.DotProduct(gotVec, v2) < 0.9999 {
		t.Fatalf("expected VectorForID(10) to match updated v2")
	}

	snap := g.ExportSnapshot()
	restored := hnsw.LoadSnapshot(snap)

	hitsBefore := g.Search(v2, 5, 32)
	hitsAfter := restored.Search(v2, 5, 32)
	if len(hitsBefore) != 1 || len(hitsAfter) != 1 || hitsAfter[0].DocID != 10 {
		t.Fatalf("snapshot mismatch: before=%+v after=%+v", hitsBefore, hitsAfter)
	}
}

func TestHNSWDeleteEntryPointDimensionMismatchAndFullWipe(t *testing.T) {
	rng := rand.New(rand.NewSource(55))
	g := hnsw.NewGraph(hnsw.Config{M: 8, EfConstruction: 64, EfSearch: 32, Seed: 7})

	// 1. Insert 100 vectors of dim 16; verify dim mismatch on Insert and Search fails safely.
	vecs := make([][]float32, 100)
	for i := range vecs {
		vecs[i] = randomUnitVec(rng, 16)
		if err := g.Insert(model.ChunkID(i+1), vecs[i]); err != nil {
			t.Fatal(err)
		}
	}
	if err := g.Insert(999, []float32{1, 0, 0}); err == nil {
		t.Fatal("expected dimension mismatch error on Insert")
	}
	if hits := g.Search([]float32{1, 0, 0}, 5, 16); hits != nil {
		t.Fatalf("expected nil hits on wrong query dimension, got %+v", hits)
	}
	if hits := g.Search(make([]float32, 16), 5, 16); hits != nil {
		t.Fatalf("expected nil hits on zero query vector, got %+v", hits)
	}

	// 2. Specifically tombstone the graph's global EntryPoint node and verify routing still works!
	snap := g.ExportSnapshot()
	epID := snap.Nodes[snap.EntryPoint].ID
	g.Delete(epID)

	hits := g.Search(vecs[0], 10, 32)
	if len(hits) != 10 {
		t.Fatalf("expected 10 active hits even with EntryPoint deleted, got %d", len(hits))
	}
	for _, h := range hits {
		if h.DocID == epID {
			t.Fatalf("tombstoned EntryPoint %d leaked into Search results", epID)
		}
	}

	// 3. Delete ALL remaining nodes -> Compact to empty -> insert fresh vector -> verify recovery.
	for i := 0; i < 100; i++ {
		g.Delete(model.ChunkID(i + 1))
	}
	if g.ActiveCount() != 0 || g.Search(vecs[0], 5, 16) != nil {
		t.Fatalf("expected 0 active nodes and nil search after deleting all nodes")
	}
	if purged := g.Compact(); purged != 100 || g.TotalCount() != 0 {
		t.Fatalf("after full-wipe Compact: purged=%d total=%d", purged, g.TotalCount())
	}

	fresh := randomUnitVec(rng, 16)
	if err := g.Insert(500, fresh); err != nil {
		t.Fatalf("Insert after full-wipe Compact failed: %v", err)
	}
	after := g.Search(fresh, 5, 16)
	if len(after) != 1 || after[0].DocID != 500 {
		t.Fatalf("expected fresh node 500 after full wipe, got %+v", after)
	}
}

func generateClusteredVectors(rng *rand.Rand, n, dim, clusters int) [][]float32 {
	centers := make([][]float32, clusters)
	for c := 0; c < clusters; c++ {
		centers[c] = randomUnitVec(rng, dim)
	}
	out := make([][]float32, n)
	for i := 0; i < n; i++ {
		base := centers[i%clusters]
		v := make([]float32, dim)
		for d := 0; d < dim; d++ {
			v[d] = base[d] + float32(rng.NormFloat64()*0.35)
		}
		embed.NormalizeL2(v)
		out[i] = v
	}
	return out
}

func randomUnitVec(rng *rand.Rand, dim int) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	embed.NormalizeL2(v)
	return v
}

func bruteForceTopK(vecs [][]float32, deleted map[model.ChunkID]bool, query []float32, k int) []model.ChunkID {
	type pair struct {
		id  model.ChunkID
		sim float32
	}
	scored := make([]pair, 0, len(vecs))
	for i, v := range vecs {
		id := model.ChunkID(i + 1)
		if deleted != nil && deleted[id] {
			continue
		}
		scored = append(scored, pair{id: id, sim: hnsw.DotProduct(query, v)})
	}
	sort.Slice(scored, func(i, j int) bool { return scored[i].sim > scored[j].sim })
	if len(scored) > k {
		scored = scored[:k]
	}
	out := make([]model.ChunkID, len(scored))
	for i, s := range scored {
		out[i] = s.id
	}
	return out
}
