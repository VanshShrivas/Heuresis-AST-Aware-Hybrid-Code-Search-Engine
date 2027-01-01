package mcp_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	heuresismcp "github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/mcp"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
)

func setupTestSession(t *testing.T, repo string, emb embed.Embedder, opts heuresismcp.Options) (*sdkmcp.ClientSession, func()) {
	t.Helper()
	if emb == nil {
		emb = embed.NewMockEmbedder(32)
	}
	eng := search.NewEngine(emb, search.EngineConfig{WorkspacePath: repo})
	opts.WorkspaceRoot = repo
	srv, err := heuresismcp.New(eng, opts)
	if err != nil {
		t.Fatalf("mcp.New: %v", err)
	}

	serverTransport, clientTransport := sdkmcp.NewInMemoryTransports()
	ctx, cancel := context.WithCancel(context.Background())

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		_ = srv.Run(ctx, serverTransport)
	}()

	client := sdkmcp.NewClient(&sdkmcp.Implementation{Name: "heuresis-test", Version: "1.0.0"}, nil)
	session, err := client.Connect(ctx, clientTransport, nil)
	if err != nil {
		cancel()
		wg.Wait()
		t.Fatalf("client.Connect: %v", err)
	}

	cleanup := func() {
		_ = session.Close()
		cancel()
		wg.Wait()
	}
	return session, cleanup
}

func decodeStructured[T any](t *testing.T, res *sdkmcp.CallToolResult) T {
	t.Helper()
	raw, err := json.Marshal(res.StructuredContent)
	if err != nil {
		t.Fatalf("marshal structured content: %v", err)
	}
	var out T
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("unmarshal structured content %s: %v", string(raw), err)
	}
	return out
}

func writeFixture(t *testing.T, root, rel, content string) string {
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

func TestMCPToolsEndToEndAndEdgeCases(t *testing.T) {
	repo := t.TempDir()
	var bigLines strings.Builder
	bigLines.WriteString("package auth\n\n// VerifyBearerToken checks signed tokens.\nfunc VerifyBearerToken(tok string) bool {\n")
	for i := 0; i < 30; i++ {
		fmt.Fprintf(&bigLines, "\t_ = %d\n", i)
	}
	bigLines.WriteString("\treturn tok != \"\"\n}\n")
	writeFixture(t, repo, "pkg/auth/token.go", bigLines.String())

	writeFixture(t, repo, "services/cache.py", `class TokenCache:
    def evict(self):
        return True

    def lookup(self, key):
        return None
`)
	writeFixture(t, repo, "pkg/a/util.go", "package a\nfunc DuplicateName() {}\n")
	writeFixture(t, repo, "pkg/b/util.go", "package b\nfunc DuplicateName() {}\n")

	session, cleanup := setupTestSession(t, repo, nil, heuresismcp.Options{DisableWatch: true})
	defer cleanup()

	ctx := context.Background()

	// 1. ListTools advertises all 5 tools with proper read-only hints.
	listed, err := session.ListTools(ctx, nil)
	if err != nil {
		t.Fatalf("ListTools: %v", err)
	}
	toolMap := make(map[string]*sdkmcp.Tool, len(listed.Tools))
	for _, tl := range listed.Tools {
		toolMap[tl.Name] = tl
	}
	for _, name := range []string{"search_code", "get_symbol_context", "list_file_symbols", "index_status", "reindex"} {
		tl, ok := toolMap[name]
		if !ok {
			t.Fatalf("missing tool %q in tools/list", name)
		}
		if name != "reindex" && (tl.Annotations == nil || !tl.Annotations.ReadOnlyHint) {
			t.Fatalf("tool %q should declare ReadOnlyHint=true", name)
		}
	}

	// 2. search_code with language alias, kind filter, and snippet truncation.
	searchRes, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name: "search_code",
		Arguments: map[string]any{
			"query":       "VerifyBearerToken signed tokens",
			"language":    "golang",
			"symbol_kind": "function",
			"max_lines":   5,
		},
	})
	if err != nil || searchRes.IsError {
		t.Fatalf("search_code failed: err=%v isError=%v content=%+v", err, searchRes.IsError, searchRes.Content)
	}
	searchOut := decodeStructured[heuresismcp.SearchCodeOutput](t, searchRes)
	if searchOut.EffectiveMode != model.ModeHybrid || searchOut.Total == 0 {
		t.Fatalf("unexpected search output: %+v", searchOut)
	}
	if searchOut.Results[0].SymbolName != "VerifyBearerToken" || !searchOut.Results[0].Truncated {
		t.Fatalf("expected truncated VerifyBearerToken match, got %+v", searchOut.Results[0])
	}

	// 3. Invalid filter inputs return tool-level IsError without tearing down session.
	for _, badArgs := range []map[string]any{
		{"query": "   "},
		{"query": "token", "mode": "fuzzy"},
		{"query": "token", "language": "rust"},
		{"query": "token", "symbol_kind": "fn"},
	} {
		res, callErr := session.CallTool(ctx, &sdkmcp.CallToolParams{
			Name:      "search_code",
			Arguments: badArgs,
		})
		if callErr != nil {
			t.Fatalf("expected tool-level error instead of protocol error for %v: %v", badArgs, callErr)
		}
		if !res.IsError {
			t.Fatalf("expected IsError=true for invalid args %v", badArgs)
		}
	}

	// 4. get_symbol_context resolves parent class and sibling methods.
	symRes, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name: "get_symbol_context",
		Arguments: map[string]any{
			"symbol_name": "evict",
			"file_path":   "cache.py",
		},
	})
	if err != nil || symRes.IsError {
		t.Fatalf("get_symbol_context failed: err=%v res=%+v", err, symRes)
	}
	symOut := decodeStructured[heuresismcp.GetSymbolContextOutput](t, symRes)
	if symOut.ParentChunk == nil || symOut.ParentChunk.SymbolName != "TokenCache" {
		t.Fatalf("expected parent TokenCache, got %+v", symOut)
	}

	missingSym, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name:      "get_symbol_context",
		Arguments: map[string]any{"symbol_name": "DoesNotExist"},
	})
	if err != nil || !missingSym.IsError {
		t.Fatalf("expected tool error for unknown symbol, err=%v isError=%v", err, missingSym.IsError)
	}

	// 5. list_file_symbols outlines file top-to-bottom and rejects ambiguous basename.
	outlineRes, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name:      "list_file_symbols",
		Arguments: map[string]any{"file_path": "cache.py"},
	})
	if err != nil || outlineRes.IsError {
		t.Fatalf("list_file_symbols failed: err=%v res=%+v", err, outlineRes)
	}
	outlineOut := decodeStructured[heuresismcp.ListFileSymbolsOutput](t, outlineRes)
	if outlineOut.FilePath != "services/cache.py" || outlineOut.Total != 3 {
		t.Fatalf("unexpected outline: %+v", outlineOut)
	}

	ambigRes, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name:      "list_file_symbols",
		Arguments: map[string]any{"file_path": "util.go"},
	})
	if err != nil || !ambigRes.IsError {
		t.Fatalf("expected tool error for ambiguous util.go, err=%v isError=%v", err, ambigRes.IsError)
	}

	// 6. index_status reports accurate counts.
	statusRes, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name:      "index_status",
		Arguments: map[string]any{},
	})
	if err != nil || statusRes.IsError {
		t.Fatalf("index_status failed: err=%v res=%+v", err, statusRes)
	}
	statusOut := decodeStructured[heuresismcp.IndexStatusOutput](t, statusRes)
	if statusOut.TotalFiles != 4 || statusOut.ActiveMode != model.ModeHybrid {
		t.Fatalf("unexpected index_status: %+v", statusOut)
	}
}

func TestMCPReindexSecurityAndOfflineFallback(t *testing.T) {
	repo := t.TempDir()
	outsideFile := filepath.Join(filepath.Dir(repo), "outside_secret.go")
	target := writeFixture(t, repo, "app.go", "package app\nfunc OldWorker() {}\n")

	mock := embed.NewMockEmbedder(16)
	mock.SetAvailable(false)

	session, cleanup := setupTestSession(t, repo, mock, heuresismcp.Options{DisableWatch: true})
	defer cleanup()

	ctx := context.Background()

	// Offline hybrid search degrades to lexical with a fallback note.
	res, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name:      "search_code",
		Arguments: map[string]any{"query": "OldWorker", "mode": "hybrid"},
	})
	if err != nil || res.IsError {
		t.Fatalf("offline search_code failed: err=%v res=%+v", err, res)
	}
	out := decodeStructured[heuresismcp.SearchCodeOutput](t, res)
	if out.EffectiveMode != model.ModeLexical || out.FallbackNote == "" || out.Total != 1 {
		t.Fatalf("expected lexical fallback with note, got %+v", out)
	}

	// Path traversal and outside absolute path must be blocked.
	for _, escape := range []string{"../outside_secret.go", "../../etc/passwd", outsideFile, "."} {
		escRes, escErr := session.CallTool(ctx, &sdkmcp.CallToolParams{
			Name:      "reindex",
			Arguments: map[string]any{"file_path": escape},
		})
		if escErr != nil || !escRes.IsError {
			t.Fatalf("expected path traversal rejection for %q, err=%v isError=%v", escape, escErr, escRes.IsError)
		}
	}

	// Edit file and patch via single-file reindex.
	writeFixture(t, repo, "app.go", "package app\nfunc PatchedWorker() {}\n")
	patchRes, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name:      "reindex",
		Arguments: map[string]any{"file_path": "app.go"},
	})
	if err != nil || patchRes.IsError {
		t.Fatalf("single-file reindex failed: err=%v res=%+v", err, patchRes)
	}
	patchOut := decodeStructured[heuresismcp.ReindexOutput](t, patchRes)
	if patchOut.Scope != "file" || patchOut.ChunksAdded != 1 || patchOut.ChunksDeleted != 1 {
		t.Fatalf("unexpected patch output: %+v", patchOut)
	}

	// Delete file on disk and reindex removes stale chunks cleanly.
	if err := os.Remove(target); err != nil {
		t.Fatal(err)
	}
	delRes, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name:      "reindex",
		Arguments: map[string]any{"file_path": "app.go"},
	})
	if err != nil || delRes.IsError {
		t.Fatalf("missing-file reindex failed: err=%v res=%+v", err, delRes)
	}
	delOut := decodeStructured[heuresismcp.ReindexOutput](t, delRes)
	if delOut.ChunksDeleted != 1 || !delOut.Changed {
		t.Fatalf("expected 1 deleted chunk, got %+v", delOut)
	}
}

func TestMCPIndexStatusNonBlockingAndConcurrentToolCalls(t *testing.T) {
	repo := t.TempDir()
	writeFixture(t, repo, "core.go", "package core\nfunc ProcessQueue() int { return 42 }\n")

	slow := &slowEmbedder{
		MockEmbedder: embed.NewMockEmbedder(16),
		delay:        250 * time.Millisecond,
	}
	session, cleanup := setupTestSession(t, repo, slow, heuresismcp.Options{DisableWatch: true})
	defer cleanup()

	ctx := context.Background()

	// index_status must respond immediately without waiting for slow cold indexing.
	start := time.Now()
	statusRes, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name:      "index_status",
		Arguments: map[string]any{},
	})
	if err != nil || statusRes.IsError {
		t.Fatalf("index_status during cold sync failed: err=%v res=%+v", err, statusRes)
	}
	if time.Since(start) > 150*time.Millisecond {
		t.Fatalf("index_status blocked during cold indexing: %v", time.Since(start))
	}

	// Concurrent search_code calls wait cleanly on readiness barrier and all succeed under -race.
	var wg sync.WaitGroup
	errs := make(chan error, 12)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			res, callErr := session.CallTool(ctx, &sdkmcp.CallToolParams{
				Name:      "search_code",
				Arguments: map[string]any{"query": "ProcessQueue"},
			})
			if callErr != nil {
				errs <- callErr
				return
			}
			if res.IsError {
				errs <- fmt.Errorf("unexpected tool error: %+v", res.Content)
				return
			}
			out := decodeStructured[heuresismcp.SearchCodeOutput](t, res)
			if out.Total == 0 || out.Results[0].SymbolName != "ProcessQueue" {
				errs <- fmt.Errorf("missing ProcessQueue in concurrent search: %+v", out)
			}
		}()
	}
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, callErr := session.CallTool(ctx, &sdkmcp.CallToolParams{
				Name:      "reindex",
				Arguments: map[string]any{},
			}); callErr != nil {
				errs <- callErr
			}
		}()
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Fatal(e)
	}
}
