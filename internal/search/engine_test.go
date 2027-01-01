package search_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
)

type countingEmbedder struct {
	*embed.MockEmbedder
	embeddedTexts atomic.Int64
}

func (c *countingEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	vecs, err := c.MockEmbedder.Embed(ctx, texts)
	if err == nil {
		c.embeddedTexts.Add(int64(len(texts)))
	}
	return vecs, err
}

func (c *countingEmbedder) EmbedOne(ctx context.Context, text string) ([]float32, error) {
	return c.MockEmbedder.EmbedOne(ctx, text)
}

func TestHybridLexicalSemanticAndFilters(t *testing.T) {
	tmp := t.TempDir()
	writeRepoFile(t, tmp, "internal/auth/locks.go", `package auth

// ReclaimOrphanedLocks purges stale session locks from crashed workers.
func ReclaimOrphanedLocks() int {
	return purgeStaleLocks()
}

func VerifySignature(token string) bool {
	return token != ""
}
`)
	writeRepoFile(t, tmp, "scripts/cleanup.py", `class SessionCleaner:
    def evict_expired_sessions(self):
        return "cleaned"
`)
	writeRepoFile(t, tmp, "web/button.ts", `export function renderPrimaryButton(label: string): string {
  return "<button>" + label + "</button>";
}
`)

	eng := search.NewEngine(embed.NewMockEmbedder(64), search.EngineConfig{
		WorkspacePath: tmp,
	})

	ctx := context.Background()
	rep, err := eng.IndexWorkspace(ctx, false)
	if err != nil {
		t.Fatalf("IndexWorkspace failed: %v", err)
	}
	if rep.FilesIndexed != 3 || rep.ChunksTotal < 5 || rep.EmbeddingOffline {
		t.Fatalf("unexpected report: %+v", rep)
	}

	// 1. Hybrid search should rank ReclaimOrphanedLocks #1 with both BM25 & Vector scores.
	res, mode, err := eng.Search(ctx, "orphaned locks cleanup", 5, model.ModeHybrid, model.SearchFilter{})
	if err != nil {
		t.Fatalf("hybrid search failed: %v", err)
	}
	if mode != model.ModeHybrid || len(res) == 0 {
		t.Fatalf("mode=%s len=%d", mode, len(res))
	}
	if res[0].Chunk.SymbolName != "ReclaimOrphanedLocks" {
		t.Fatalf("expected ReclaimOrphanedLocks at #1, got %s", res[0].Chunk.SymbolName)
	}
	if res[0].BM25Score <= 0 || res[0].VectorScore <= 0 || res[0].RRFScore <= 0 {
		t.Fatalf("expected positive BM25, Vector, and RRF scores, got %+v", res[0])
	}

	// 2. Language filter restricts strictly to Python.
	pyRes, _, err := eng.Search(ctx, "session", 5, model.ModeHybrid, model.SearchFilter{Language: "python"})
	if err != nil || len(pyRes) == 0 {
		t.Fatalf("python filtered search failed: len=%d err=%v", len(pyRes), err)
	}
	for _, r := range pyRes {
		if r.Chunk.Language != "python" {
			t.Fatalf("non-python chunk leaked past filter: %+v", r.Chunk)
		}
	}

	// 3. PathPrefix + FileGlob + SymbolKind filters.
	goRes, _, err := eng.Search(ctx, "locks", 5, model.ModeLexical, model.SearchFilter{
		PathPrefix: "internal/auth",
		FileGlob:   "*.go",
		SymbolKind: model.KindFunction,
	})
	if err != nil || len(goRes) == 0 || goRes[0].Chunk.SymbolName != "ReclaimOrphanedLocks" {
		t.Fatalf("combined filter mismatch: res=%+v err=%v", goRes, err)
	}
	for _, r := range goRes {
		if r.Chunk.Language != "go" || r.Chunk.SymbolKind != model.KindFunction {
			t.Fatalf("chunk violated combined filter: %+v", r.Chunk)
		}
	}

	// 4. Semantic-only mode works independently.
	semRes, semMode, err := eng.Search(ctx, "render button", 3, model.ModeSemantic, model.SearchFilter{})
	if err != nil || semMode != model.ModeSemantic || len(semRes) == 0 {
		t.Fatalf("semantic search failed: mode=%s len=%d err=%v", semMode, len(semRes), err)
	}
	if semRes[0].Chunk.SymbolName != "renderPrimaryButton" {
		t.Fatalf("expected renderPrimaryButton at #1 in semantic mode, got %s", semRes[0].Chunk.SymbolName)
	}
}

func TestSHA256DiffReusesEmbeddingsAndPatchFile(t *testing.T) {
	tmp := t.TempDir()
	authPath := writeRepoFile(t, tmp, "auth.go", `package auth

func KeepMeUnchanged() int { return 1 }

func OldTokenValidator() bool { return true }
`)

	ce := &countingEmbedder{MockEmbedder: embed.NewMockEmbedder(64)}
	eng := search.NewEngine(ce, search.EngineConfig{WorkspacePath: tmp})
	ctx := context.Background()

	// Cold index embeds both functions.
	rep1, err := eng.IndexWorkspace(ctx, false)
	if err != nil {
		t.Fatal(err)
	}
	if rep1.ChunksEmbedded != 2 || rep1.ChunksReused != 0 {
		t.Fatalf("cold index report: %+v", rep1)
	}

	// Re-index with zero changes -> 100% SHA-256 vector reuse, 0 new Embed calls.
	rep2, err := eng.IndexWorkspace(ctx, false)
	if err != nil {
		t.Fatal(err)
	}
	if rep2.ChunksReused != 2 || rep2.ChunksEmbedded != 0 {
		t.Fatalf("expected 100%% reuse on unchanged re-index, got %+v", rep2)
	}

	// Edit ONLY the second function and call PatchFile.
	writeRepoFile(t, tmp, "auth.go", `package auth

func KeepMeUnchanged() int { return 1 }

func BrandNewSessionAuditor() bool { return false }
`)
	beforeCalls := ce.embeddedTexts.Load()
	patchRep, err := eng.PatchFile(ctx, authPath, "auth.go")
	if err != nil {
		t.Fatalf("PatchFile failed: %v", err)
	}
	if patchRep.ChunksUnchanged != 1 || patchRep.ChunksAdded != 1 || patchRep.ChunksDeleted != 1 {
		t.Fatalf("unexpected PatchReport: %+v", patchRep)
	}
	if ce.embeddedTexts.Load()-beforeCalls != 1 {
		t.Fatalf("expected exactly 1 newly embedded chunk, got %d", ce.embeddedTexts.Load()-beforeCalls)
	}

	// Old symbol must be gone; new symbol must be immediately searchable.
	oldRes, _, _ := eng.Search(ctx, "OldTokenValidator", 5, model.ModeLexical, model.SearchFilter{})
	for _, r := range oldRes {
		if r.Chunk.SymbolName == "OldTokenValidator" {
			t.Fatal("stale OldTokenValidator leaked after PatchFile")
		}
	}
	newRes, _, _ := eng.Search(ctx, "BrandNewSessionAuditor", 5, model.ModeHybrid, model.SearchFilter{})
	if len(newRes) == 0 || newRes[0].Chunk.SymbolName != "BrandNewSessionAuditor" {
		t.Fatalf("expected BrandNewSessionAuditor after PatchFile, got %+v", newRes)
	}
}

func TestOfflineFallbackToLexical(t *testing.T) {
	tmp := t.TempDir()
	writeRepoFile(t, tmp, "main.go", "package main\nfunc ComputeChecksums() int { return 7 }\n")

	mock := embed.NewMockEmbedder(64)
	mock.SetAvailable(false) // simulate Ollama stopped / uninstalled

	eng := search.NewEngine(mock, search.EngineConfig{WorkspacePath: tmp})
	ctx := context.Background()

	rep, err := eng.IndexWorkspace(ctx, false)
	if err != nil {
		t.Fatalf("offline IndexWorkspace should not crash, got: %v", err)
	}
	if !rep.EmbeddingOffline {
		t.Fatal("expected EmbeddingOffline == true")
	}

	res, effectiveMode, err := eng.Search(ctx, "ComputeChecksums", 5, model.ModeHybrid, model.SearchFilter{})
	if err != nil {
		t.Fatalf("offline hybrid Search should fall back cleanly, got: %v", err)
	}
	if effectiveMode != model.ModeLexical {
		t.Fatalf("expected fallback mode=lexical, got %s", effectiveMode)
	}
	if len(res) != 1 || res[0].Chunk.SymbolName != "ComputeChecksums" {
		t.Fatalf("unexpected fallback results: %+v", res)
	}
}

func TestLRUCacheHitAndInvalidation(t *testing.T) {
	tmp := t.TempDir()
	filePath := writeRepoFile(t, tmp, "math.go", "package m\nfunc FastDotProduct() {}\n")

	eng := search.NewEngine(embed.NewMockEmbedder(64), search.EngineConfig{WorkspacePath: tmp})
	ctx := context.Background()
	if _, err := eng.IndexWorkspace(ctx, false); err != nil {
		t.Fatal(err)
	}

	// First search -> miss; second identical search -> hit.
	_, _, _ = eng.Search(ctx, "FastDotProduct", 5, model.ModeHybrid, model.SearchFilter{})
	_, _, _ = eng.Search(ctx, "FastDotProduct", 5, model.ModeHybrid, model.SearchFilter{})

	st := eng.Stats()
	if st.CacheMisses != 1 || st.CacheHits != 1 {
		t.Fatalf("expected 1 miss and 1 hit, got misses=%d hits=%d", st.CacheMisses, st.CacheHits)
	}

	// PatchFile must invalidate the result cache so stale results aren't returned.
	writeRepoFile(t, tmp, "math.go", "package m\nfunc ReplacedVectorOp() {}\n")
	if _, err := eng.PatchFile(ctx, filePath, "math.go"); err != nil {
		t.Fatal(err)
	}
	res, _, _ := eng.Search(ctx, "FastDotProduct", 5, model.ModeLexical, model.SearchFilter{})
	if len(res) != 0 {
		t.Fatalf("expected cache invalidation after PatchFile, got stale %+v", res)
	}
}

func TestGetSymbolContext(t *testing.T) {
	tmp := t.TempDir()
	writeRepoFile(t, tmp, "cache.py", `class TokenStore:
    def evict(self):
        return True

    def lookup(self, key):
        return None
`)

	eng := search.NewEngine(embed.NewMockEmbedder(64), search.EngineConfig{WorkspacePath: tmp})
	if _, err := eng.IndexWorkspace(context.Background(), false); err != nil {
		t.Fatal(err)
	}

	sc, ok := eng.GetSymbolContext("evict", "cache.py")
	if !ok {
		t.Fatal("expected to find symbol evict")
	}
	if sc.Chunk.SymbolKind != model.KindMethod || sc.ParentChunk == nil || sc.ParentChunk.SymbolName != "TokenStore" {
		t.Fatalf("expected ParentChunk=TokenStore, got %+v", sc)
	}
}

func TestConcurrentSearchAndPatchRace(t *testing.T) {
	tmp := t.TempDir()
	p := writeRepoFile(t, tmp, "worker.go", "package w\nfunc ProcessJob() int { return 1 }\n")

	eng := search.NewEngine(embed.NewMockEmbedder(32), search.EngineConfig{WorkspacePath: tmp})
	ctx := context.Background()
	if _, err := eng.IndexWorkspace(ctx, false); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	// 12 concurrent readers hammering Search & Stats under RLock.
	for r := 0; r < 12; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 40; i++ {
				_, _, _ = eng.Search(ctx, "ProcessJob", 5, model.ModeHybrid, model.SearchFilter{})
				_ = eng.Stats()
			}
		}()
	}
	// 1 concurrent writer patching the file repeatedly.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 10; i++ {
			writeRepoFile(t, tmp, "worker.go", "package w\nfunc ProcessJob() int { return "+string(rune('0'+i))+" }\n")
			_, _ = eng.PatchFile(ctx, p, "worker.go")
		}
	}()
	wg.Wait()
}

func TestAutoCompactionDeleteFileAndSemanticOfflineError(t *testing.T) {
	tmp := t.TempDir()
	for i := 1; i <= 5; i++ {
		writeRepoFile(t, tmp, fmt.Sprintf("f%d.go", i), fmt.Sprintf("package p\nfunc TargetFunc%d() int { return %d }\n", i, i))
	}

	eng := search.NewEngine(embed.NewMockEmbedder(32), search.EngineConfig{
		WorkspacePath:    tmp,
		CompactThreshold: 0.20,
	})
	ctx := context.Background()
	if _, err := eng.IndexWorkspace(ctx, false); err != nil {
		t.Fatal(err)
	}

	// Deleting 2 out of 5 files = 40% tombstones (> 20% threshold) must auto-compact tombstones back to 0.
	if n := eng.DeleteFile("f1.go"); n != 1 {
		t.Fatalf("DeleteFile(f1.go) = %d, want 1", n)
	}
	if n := eng.DeleteFile("f2.go"); n != 1 {
		t.Fatalf("DeleteFile(f2.go) = %d, want 1", n)
	}
	st := eng.Stats()
	if st.ActiveChunks != 3 || st.Tombstones != 0 {
		t.Fatalf("expected auto-compaction leaving 3 active and 0 tombstones, got %+v", st)
	}

	// Explicit semantic mode on an offline/empty engine must return ErrOllamaUnavailable.
	offline := embed.NewMockEmbedder(32)
	offline.SetAvailable(false)
	emptyEng := search.NewEngine(offline, search.EngineConfig{WorkspacePath: tmp})
	if _, err := emptyEng.IndexWorkspace(ctx, false); err != nil {
		t.Fatal(err)
	}
	if _, _, err := emptyEng.Search(ctx, "TargetFunc3", 5, model.ModeSemantic, model.SearchFilter{}); !errors.Is(err, embed.ErrOllamaUnavailable) {
		t.Fatalf("expected ErrOllamaUnavailable for explicit semantic search without vectors, got %v", err)
	}

	// Whitespace-only edit via PatchFile must result in 0 added and 0 deleted chunks.
	f3Path := writeRepoFile(t, tmp, "f3.go", "package p\r\nfunc TargetFunc3() int { return 3 }\r\n  ")
	patchRep, err := eng.PatchFile(ctx, f3Path, "f3.go")
	if err != nil {
		t.Fatal(err)
	}
	if patchRep.ChunksAdded != 0 || patchRep.ChunksDeleted != 0 || patchRep.ChunksUnchanged != 1 {
		t.Fatalf("expected no-op on whitespace-only edit, got %+v", patchRep)
	}
}

func TestNoOpReindexPreservesCacheAndModelMismatchDegrades(t *testing.T) {
	tmp := t.TempDir()
	writeRepoFile(t, tmp, "a.go", "package a\nfunc AlphaWorker() {}\n")

	ctx := context.Background()
	eng := search.NewEngine(embed.NewMockEmbedder(32), search.EngineConfig{WorkspacePath: tmp})
	if _, err := eng.IndexWorkspace(ctx, false); err != nil {
		t.Fatal(err)
	}

	// Populate result cache, then run unchanged IndexWorkspace(false) -> cache must stay warm.
	_, _, _ = eng.Search(ctx, "AlphaWorker", 5, model.ModeHybrid, model.SearchFilter{})
	rep, err := eng.IndexWorkspace(ctx, false)
	if err != nil || rep.ChunksReused != 1 || rep.ChunksEmbedded != 0 {
		t.Fatalf("expected fast-path no-op reindex, got rep=%+v err=%v", rep, err)
	}
	_, _, _ = eng.Search(ctx, "AlphaWorker", 5, model.ModeHybrid, model.SearchFilter{})
	if st := eng.Stats(); st.CacheHits != 1 {
		t.Fatalf("expected cache hit=1 after no-op reindex, got %d", st.CacheHits)
	}

	// Reload snapshot with a different-dimension embedder (64D vs indexed 32D) -> hybrid degrades cleanly.
	snap := eng.ExportSnapshot()
	mismatched := search.LoadSnapshot(snap, embed.NewMockEmbedder(64), search.EngineConfig{WorkspacePath: tmp})
	res, mode, err := mismatched.Search(ctx, "AlphaWorker", 5, model.ModeHybrid, model.SearchFilter{})
	if err != nil || mode != model.ModeLexical || len(res) != 1 {
		t.Fatalf("expected lexical fallback on dim mismatch, got mode=%s len=%d err=%v", mode, len(res), err)
	}
	if _, _, err := mismatched.Search(ctx, "AlphaWorker", 5, model.ModeSemantic, model.SearchFilter{}); err == nil {
		t.Fatal("expected error for explicit semantic search on dim mismatch")
	}
}

func TestListFileSymbolsResolutionSortingAndUpdates(t *testing.T) {
	tmp := t.TempDir()
	writeRepoFile(t, tmp, "pkg/a/util.go", `package a

type Worker struct{}

func (w *Worker) Run() {}

func HelperA() {}
`)
	writeRepoFile(t, tmp, "pkg/b/util.go", `package b

func HelperB() {}
`)
	svcPath := writeRepoFile(t, tmp, "internal/service/handler.py", `class RequestHandler:
    def parse(self):
        return 1

    def respond(self):
        return 2

def top_entry():
    return RequestHandler()
`)

	eng := search.NewEngine(embed.NewMockEmbedder(32), search.EngineConfig{WorkspacePath: tmp})
	ctx := context.Background()
	if _, err := eng.IndexWorkspace(ctx, false); err != nil {
		t.Fatal(err)
	}

	// Exact, ./ prefixed, and Windows-style backslash paths all resolve cleanly.
	for _, queryPath := range []string{"internal/service/handler.py", "./internal/service/handler.py", `internal\service\handler.py`, "handler.py"} {
		resolved, syms, err := eng.ListFileSymbols(queryPath)
		if err != nil {
			t.Fatalf("ListFileSymbols(%q) error: %v", queryPath, err)
		}
		if resolved != "internal/service/handler.py" {
			t.Fatalf("resolved = %q, want internal/service/handler.py", resolved)
		}
		wantOrder := []string{"RequestHandler", "parse", "respond", "top_entry"}
		if len(syms) != len(wantOrder) {
			t.Fatalf("got %d symbols, want %d: %+v", len(syms), len(wantOrder), syms)
		}
		for i, want := range wantOrder {
			if syms[i].SymbolName != want {
				t.Fatalf("syms[%d] = %q, want %q", i, syms[i].SymbolName, want)
			}
		}
		if syms[1].ParentSymbol != "RequestHandler" || syms[1].SymbolKind != model.KindMethod {
			t.Fatalf("unexpected method metadata: %+v", syms[1])
		}
	}

	// Ambiguous basename returns an error listing both candidates deterministically.
	if _, _, err := eng.ListFileSymbols("util.go"); err == nil {
		t.Fatal("expected ambiguity error for util.go")
	}
	if _, _, err := eng.ListFileSymbols(""); err == nil {
		t.Fatal("expected error for empty file path")
	}
	if _, _, err := eng.ListFileSymbols("missing.go"); err == nil {
		t.Fatal("expected error for missing file")
	}

	// PatchFile updates outline and removes deleted symbols; DeleteFile removes the file cleanly.
	writeRepoFile(t, tmp, "internal/service/handler.py", "def only_remaining():\n    return 9\n")
	if _, err := eng.PatchFile(ctx, svcPath, "internal/service/handler.py"); err != nil {
		t.Fatal(err)
	}
	_, syms, err := eng.ListFileSymbols("handler.py")
	if err != nil || len(syms) != 1 || syms[0].SymbolName != "only_remaining" {
		t.Fatalf("unexpected symbols after patch: syms=%+v err=%v", syms, err)
	}

	eng.DeleteFile("internal/service/handler.py")
	if _, _, err := eng.ListFileSymbols("handler.py"); err == nil {
		t.Fatal("expected not-found error after DeleteFile")
	}
}

func TestSearchDownweightsTestFilesUnlessExplicitlyQueried(t *testing.T) {
	tmp := t.TempDir()
	writeRepoFile(t, tmp, "auth/token.go", `package auth

// VerifyToken validates signed bearer tokens.
func VerifyToken(token string) bool {
	return len(token) > 0
}
`)
	writeRepoFile(t, tmp, "auth/token_test.go", `package auth

// TestVerifyTokenValidatesSignedBearerTokens verifies signed bearer tokens in tests.
func TestVerifyTokenValidatesSignedBearerTokens() {
	_ = VerifyToken("signed bearer token")
}
`)

	eng := search.NewEngine(embed.NewMockEmbedder(64), search.EngineConfig{WorkspacePath: tmp})
	ctx := context.Background()
	if _, err := eng.IndexWorkspace(ctx, false); err != nil {
		t.Fatal(err)
	}

	// Normal conceptual query should rank production implementation above *_test.go.
	res, _, err := eng.Search(ctx, "validate signed bearer tokens", 5, model.ModeHybrid, model.SearchFilter{})
	if err != nil || len(res) < 2 {
		t.Fatalf("expected >=2 results, got len=%d err=%v", len(res), err)
	}
	if res[0].Chunk.FilePath != "auth/token.go" {
		t.Fatalf("expected production file auth/token.go at #1, got %s (%s)", res[0].Chunk.FilePath, res[0].Chunk.SymbolName)
	}

	// Explicit test query disables the penalty so test function ranks #1.
	testRes, _, err := eng.Search(ctx, "TestVerifyTokenValidatesSignedBearerTokens", 5, model.ModeHybrid, model.SearchFilter{})
	if err != nil || len(testRes) == 0 {
		t.Fatalf("expected test results, got len=%d err=%v", len(testRes), err)
	}
	if testRes[0].Chunk.FilePath != "auth/token_test.go" {
		t.Fatalf("expected auth/token_test.go at #1 when querying test symbol, got %s", testRes[0].Chunk.FilePath)
	}
}

func writeRepoFile(t *testing.T, root, rel, content string) string {
	t.Helper()
	full := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return full
}
