package bm25_test

import (
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

func TestBM25ExactAndSubwordSearch(t *testing.T) {
	idx := bm25.NewIndex()

	idx.Add(model.Chunk{
		ID:         1,
		FilePath:   "internal/auth/locks.go",
		SymbolName: "reclaimOrphanedLocks",
		SymbolKind: model.KindFunction,
		Code:       "func reclaimOrphanedLocks() { cleanupStaleEntries() }",
	})
	idx.Add(model.Chunk{
		ID:         2,
		FilePath:   "internal/http/router.go",
		SymbolName: "ServeHTTP",
		SymbolKind: model.KindMethod,
		Code:       "func (r *Router) ServeHTTP(w ResponseWriter, req *Request) {}",
	})
	idx.Add(model.Chunk{
		ID:         3,
		FilePath:   "internal/db/pool.go",
		SymbolName: "AcquireConn",
		SymbolKind: model.KindFunction,
		Code:       "func AcquireConn() { /* acquires database lock */ }",
	})

	// 1. Subword query "orphaned locks" should rank Chunk 1 at #1.
	res := idx.Search("orphaned locks", 5)
	if len(res) == 0 || res[0].DocID != 1 {
		t.Fatalf("expected DocID 1 first for 'orphaned locks', got %+v", res)
	}

	// 2. Exact camelCase identifier query should also rank Chunk 1 at #1.
	resExact := idx.Search("reclaimOrphanedLocks", 5)
	if len(resExact) == 0 || resExact[0].DocID != 1 {
		t.Fatalf("expected DocID 1 first for exact symbol query, got %+v", resExact)
	}
}

func TestBM25FieldBoostSymbolOverBody(t *testing.T) {
	idx := bm25.NewIndex()

	// Doc 10 mentions "hnsw" once in a body comment.
	idx.Add(model.Chunk{
		ID:         10,
		FilePath:   "internal/misc/notes.go",
		SymbolName: "HelperFunc",
		Code:       "func HelperFunc() { /* todo: check hnsw score */ }",
	})
	// Doc 20 is actually named HNSWSearch inside internal/hnsw/graph.go.
	idx.Add(model.Chunk{
		ID:         20,
		FilePath:   "internal/hnsw/graph.go",
		SymbolName: "HNSWSearch",
		Code:       "func HNSWSearch() { traverseLayers() }",
	})

	res := idx.Search("hnsw", 5)
	if len(res) < 2 {
		t.Fatalf("expected 2 results for 'hnsw', got %+v", res)
	}
	if res[0].DocID != 20 {
		t.Fatalf("expected field-boosted DocID 20 above DocID 10, got %+v", res)
	}
}

func TestBM25TombstoneDeleteAndCompact(t *testing.T) {
	idx := bm25.NewIndex()

	idx.Add(model.Chunk{ID: 1, FilePath: "a.go", SymbolName: "AlphaToken", Code: "func AlphaToken() {}"})
	idx.Add(model.Chunk{ID: 2, FilePath: "b.go", SymbolName: "BetaToken", Code: "func BetaToken() {}"})

	if idx.ActiveDocs() != 2 {
		t.Fatalf("ActiveDocs = %d, want 2", idx.ActiveDocs())
	}

	// Delete Doc 1 (and call Delete twice to verify idempotency!).
	idx.Delete(1)
	idx.Delete(1)

	if idx.ActiveDocs() != 1 || idx.TombstoneCount() != 1 {
		t.Fatalf("after Delete(1): active=%d tombstones=%d, want 1 and 1", idx.ActiveDocs(), idx.TombstoneCount())
	}

	// Searching for Doc 1's unique term "alpha" must return 0 results.
	if res := idx.Search("alpha", 5); len(res) != 0 {
		t.Fatalf("expected 0 results for deleted Doc 1 unique term, got %+v", res)
	}
	// Searching for shared subword "AlphaToken" must only return Doc 2 (via "token"), never deleted Doc 1.
	for _, r := range idx.Search("AlphaToken", 5) {
		if r.DocID == 1 {
			t.Fatalf("deleted Doc 1 leaked into search results: %+v", r)
		}
	}

	// Searching for "BetaToken" must still find Doc 2.
	if res := idx.Search("BetaToken", 5); len(res) != 1 || res[0].DocID != 2 {
		t.Fatalf("expected Doc 2 after deleting Doc 1, got %+v", res)
	}

	// Compact should purge 1 tombstone and keep Doc 2 searchable.
	purged := idx.Compact()
	if purged != 1 || idx.TombstoneCount() != 0 || idx.TotalDocs() != 1 {
		t.Fatalf("after Compact: purged=%d tombstones=%d total=%d", purged, idx.TombstoneCount(), idx.TotalDocs())
	}
	if res := idx.Search("BetaToken", 5); len(res) != 1 || res[0].DocID != 2 {
		t.Fatalf("expected Doc 2 still searchable after Compact, got %+v", res)
	}
}

func TestBM25EdgeCases(t *testing.T) {
	idx := bm25.NewIndex()
	if res := idx.Search("anything", 5); len(res) != 0 {
		t.Fatalf("empty index should return nil/empty, got %+v", res)
	}

	idx.Add(model.Chunk{ID: 1, FilePath: "x.go", SymbolName: "FooBar", Code: "func FooBar() {}"})
	if res := idx.Search("   ___   ", 5); len(res) != 0 {
		t.Fatalf("punctuation-only query should return empty, got %+v", res)
	}
	if res := idx.Search("FooBar", 0); len(res) != 0 {
		t.Fatalf("topK=0 should return empty, got %+v", res)
	}
}

func TestBM25DuplicateIDOverwriteLeavesNoGhostPostings(t *testing.T) {
	idx := bm25.NewIndex()
	idx.Add(model.Chunk{ID: 7, FilePath: "old.go", SymbolName: "LegacyParser", Code: "func LegacyParser() {}"})
	idx.Add(model.Chunk{ID: 7, FilePath: "new.go", SymbolName: "ModernRouter", Code: "func ModernRouter() {}"})

	if idx.ActiveDocs() != 1 || idx.TombstoneCount() != 0 {
		t.Fatalf("expected active=1 tombstones=0 after ID overwrite, got %d / %d", idx.ActiveDocs(), idx.TombstoneCount())
	}
	if res := idx.Search("LegacyParser", 5); len(res) != 0 {
		t.Fatalf("ghost posting from overwritten ID leaked into search: %+v", res)
	}
	if res := idx.Search("ModernRouter", 5); len(res) != 1 || res[0].DocID != 7 {
		t.Fatalf("expected DocID 7 for ModernRouter, got %+v", res)
	}
}

func TestBM25LengthNormalizationAndDeleteAllRecovery(t *testing.T) {
	idx := bm25.NewIndex()

	// Short focused chunk vs. long noisy chunk both mentioning "deadlock" once.
	idx.Add(model.Chunk{ID: 1, FilePath: "a.go", SymbolName: "Check", Code: "func Check() { deadlock() }"})
	noisy := "func Bloat() { deadlock() "
	for i := 0; i < 60; i++ {
		noisy += "paddingToken extraNoise "
	}
	noisy += "}"
	idx.Add(model.Chunk{ID: 2, FilePath: "b.go", SymbolName: "Bloat", Code: noisy})

	res := idx.Search("deadlock", 5)
	if len(res) != 2 || res[0].DocID != 1 {
		t.Fatalf("expected shorter focused DocID 1 above bloated DocID 2, got %+v", res)
	}

	// Delete every single document, compact to zero, then re-insert and verify no NaN/div-by-zero.
	idx.Delete(1)
	idx.Delete(2)
	if idx.ActiveDocs() != 0 || idx.Search("deadlock", 5) != nil {
		t.Fatalf("expected empty search after deleting all docs")
	}
	if purged := idx.Compact(); purged != 2 || idx.TotalDocs() != 0 {
		t.Fatalf("expected 2 purged and 0 total docs, got purged=%d total=%d", purged, idx.TotalDocs())
	}
	idx.Add(model.Chunk{ID: 3, FilePath: "c.go", SymbolName: "FreshStart", Code: "func FreshStart() { deadlock() }"})
	resAfter := idx.Search("deadlock", 5)
	if len(resAfter) != 1 || resAfter[0].DocID != 3 || resAfter[0].Score <= 0 {
		t.Fatalf("expected healthy recovery after full wipe, got %+v", resAfter)
	}
}

func TestBM25QueryStopwordsAndFallback(t *testing.T) {
	idx := bm25.NewIndex()
	idx.Add(model.Chunk{
		ID:         1,
		FilePath:   "store/codec.go",
		SymbolName: "Decode",
		Signature:  "func Decode(r io.Reader) error",
		Code:       "func Decode(r io.Reader) error { return verifyChecksum(r) }",
	})
	idx.Add(model.Chunk{
		ID:         2,
		FilePath:   "misc/notes.go",
		SymbolName: "CommentOnly",
		Code:       "func CommentOnly() { /* runs without error during startup while reading */ }",
	})

	res := idx.Search("verify checksum without error during reading", 5)
	if len(res) == 0 || res[0].DocID != 1 {
		t.Fatalf("expected DocID 1 above stopword-heavy DocID 2, got %+v", res)
	}

	// All-stopword query must still fall back to raw terms instead of returning empty.
	allStop := idx.Search("without during", 5)
	if len(allStop) == 0 || allStop[0].DocID != 2 {
		t.Fatalf("expected fallback match on DocID 2 for all-stopword query, got %+v", allStop)
	}
}
