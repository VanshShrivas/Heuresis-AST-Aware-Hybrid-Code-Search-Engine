package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/eval"
	heuresismcp "github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/mcp"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
)

func startFakeOllama(t *testing.T) *httptest.Server {
	t.Helper()
	mock := embed.NewMockEmbedder(16)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/tags":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"models":[{"name":"qwen3-embedding:0.6b"}]}`))
		case "/api/embed":
			var req struct {
				Input []string `json:"input"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			vecs, err := mock.Embed(r.Context(), req.Input)
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": vecs})
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func execCLI(t *testing.T, ctx context.Context, stdin string, args ...string) (string, error) {
	t.Helper()
	cmd := newRootCmd()
	var out bytes.Buffer
	cmd.SetOut(&out)
	cmd.SetErr(&out)
	if stdin != "" {
		cmd.SetIn(strings.NewReader(stdin))
	}
	cmd.SetArgs(args)
	err := cmd.ExecuteContext(ctx)
	return out.String(), err
}

func TestCLIIndexSearchAndStatsEndToEnd(t *testing.T) {
	srv := startFakeOllama(t)

	repo := t.TempDir()
	subDir := filepath.Join(repo, "pkg", "auth")
	if err := os.MkdirAll(subDir, 0o755); err != nil {
		t.Fatal(err)
	}
	src := `package auth

// VerifyToken validates a JWT bearer signature.
func VerifyToken(token string) bool {
	return len(token) > 10
}

type TokenClaims struct {
	Subject string
}
`
	if err := os.WriteFile(filepath.Join(subDir, "jwt.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	out, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "index", repo)
	if err != nil {
		t.Fatalf("index failed: %v\noutput: %s", err, out)
	}
	if !strings.Contains(out, "hybrid") {
		t.Fatalf("expected hybrid mode in index output, got:\n%s", out)
	}

	// Upward discovery from nested subdirectory + --kind filter + --json output.
	searchOut, err := execCLI(t, context.Background(), "",
		"--no-color", "--ollama-url", srv.URL,
		"search", "VerifyToken bearer", "--path", subDir, "--kind", "function", "--json",
	)
	if err != nil {
		t.Fatalf("search failed: %v\noutput: %s", err, searchOut)
	}
	var payload struct {
		Mode    model.SearchMode     `json:"mode"`
		Results []model.SearchResult `json:"results"`
	}
	if err := json.Unmarshal([]byte(searchOut), &payload); err != nil {
		t.Fatalf("unmarshal search json: %v\nraw: %s", err, searchOut)
	}
	if payload.Mode != model.ModeHybrid {
		t.Fatalf("mode = %q, want %q", payload.Mode, model.ModeHybrid)
	}
	if len(payload.Results) == 0 || payload.Results[0].Chunk.SymbolName != "VerifyToken" {
		t.Fatalf("unexpected search results: %+v", payload.Results)
	}

	statsOut, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "stats", subDir, "--json")
	if err != nil {
		t.Fatalf("stats failed: %v", err)
	}
	var st model.IndexStats
	if err := json.Unmarshal([]byte(statsOut), &st); err != nil {
		t.Fatalf("unmarshal stats json: %v", err)
	}
	if st.TotalFiles != 1 || st.ActiveChunks < 2 {
		t.Fatalf("unexpected stats: %+v", st)
	}
}

func TestCLISearchRejectsInvalidKindAndMissingSubpath(t *testing.T) {
	srv := startFakeOllama(t)
	repo := t.TempDir()
	if err := os.WriteFile(filepath.Join(repo, "main.go"), []byte("package main\nfunc Hello() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "index", repo); err != nil {
		t.Fatalf("index: %v", err)
	}

	// Invalid --kind should fail explicitly instead of silently returning 0 results.
	if _, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "search", "Hello", "--path", repo, "--kind", "func"); err == nil {
		t.Fatal("expected error for invalid --kind 'func', got nil")
	}

	// Unsupported --lang should fail explicitly; shorthand alias (golang) should normalize to go.
	if _, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "search", "Hello", "--path", repo, "--lang", "rust"); err == nil {
		t.Fatal("expected error for unsupported --lang 'rust', got nil")
	}
	aliasOut, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "search", "Hello", "--path", repo, "--lang", "golang")
	if err != nil || !strings.Contains(aliasOut, "Hello") {
		t.Fatalf("expected --lang golang alias to match Hello, err=%v out=%s", err, aliasOut)
	}

	// Non-existent child path inside an indexed parent repo must fail instead of walking up to parent.
	missingChild := filepath.Join(repo, "does_not_exist")
	if _, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "search", "Hello", "--path", missingChild); err == nil {
		t.Fatal("expected error for non-existent --path inside indexed repo, got nil")
	}
}

func TestCLIWatchPersistsStartupOfflineDeletions(t *testing.T) {
	t.Run("hybrid_cached_delete", func(t *testing.T) {
		srv := startFakeOllama(t)
		repo := t.TempDir()
		fileA := filepath.Join(repo, "a.go")
		fileB := filepath.Join(repo, "b.go")
		if err := os.WriteFile(fileA, []byte("package demo\nfunc Alpha() {}\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(fileB, []byte("package demo\nfunc Beta() {}\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		if _, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "index", repo); err != nil {
			t.Fatalf("initial index: %v", err)
		}
		if err := os.Remove(fileB); err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
		defer cancel()
		_, _ = execCLI(t, ctx, "", "--no-color", "--ollama-url", srv.URL, "watch", repo)

		statsOut, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "stats", repo, "--json")
		if err != nil {
			t.Fatalf("stats after watch: %v", err)
		}
		var st model.IndexStats
		if err := json.Unmarshal([]byte(statsOut), &st); err != nil {
			t.Fatal(err)
		}
		if st.TotalFiles != 1 {
			t.Fatalf("TotalFiles on disk after watch catch-up = %d, want 1", st.TotalFiles)
		}
	})

	t.Run("ollama_unreachable_edit_and_delete", func(t *testing.T) {
		deadSrv := httptest.NewServer(http.NotFoundHandler())
		deadURL := deadSrv.URL
		deadSrv.Close()

		repo := t.TempDir()
		fileA := filepath.Join(repo, "a.go")
		fileB := filepath.Join(repo, "b.go")
		if err := os.WriteFile(fileA, []byte("package demo\nfunc Alpha() {}\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(fileB, []byte("package demo\nfunc Beta() {}\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		if _, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", deadURL, "index", repo); err != nil {
			t.Fatalf("initial offline index: %v", err)
		}

		if err := os.Remove(fileB); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(fileA, []byte("package demo\nfunc Alpha() {}\nfunc GammaOfflineAdded() {}\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		// Allow enough budget for Windows loopback connection refusal (~1-2s) before stopping watcher.
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_, _ = execCLI(t, ctx, "", "--no-color", "--ollama-url", deadURL, "watch", repo)

		statsOut, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", deadURL, "stats", repo, "--json")
		if err != nil {
			t.Fatalf("stats after offline watch: %v", err)
		}
		var st model.IndexStats
		if err := json.Unmarshal([]byte(statsOut), &st); err != nil {
			t.Fatal(err)
		}
		if st.TotalFiles != 1 {
			t.Fatalf("TotalFiles on disk = %d, want 1", st.TotalFiles)
		}

		searchOut, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", deadURL, "search", "GammaOfflineAdded", "--path", repo, "--mode", "lexical")
		if err != nil {
			t.Fatalf("search after offline watch: %v", err)
		}
		if !strings.Contains(searchOut, "GammaOfflineAdded") {
			t.Fatalf("expected GammaOfflineAdded in persisted index, got:\n%s", searchOut)
		}
	})
}

func TestDimLabelPadsBeforeANSICodes(t *testing.T) {
	prev := colorEnabled
	colorEnabled = true
	t.Cleanup(func() { colorEnabled = prev })

	got := dimLabel("Files", 12)
	want := "\033[2mFiles       \033[0m"
	if got != want {
		t.Fatalf("dimLabel() = %q, want %q", got, want)
	}
}

func TestCLIBannerAndSetupDecline(t *testing.T) {
	out, err := execCLI(t, context.Background(), "", "--no-color")
	if err != nil {
		t.Fatalf("root help failed: %v", err)
	}
	if !strings.Contains(out, "............") || strings.Contains(out, "\033[") {
		t.Fatalf("unexpected root banner output:\n%s", out)
	}

	var setupOut bytes.Buffer
	initColor(true)
	if !promptYesNo(bufio.NewReader(strings.NewReader("y\n")), &setupOut, "install? ") {
		t.Fatal("expected 'y' to return true")
	}
	if promptYesNo(bufio.NewReader(strings.NewReader("n\n")), &setupOut, "install? ") {
		t.Fatal("expected 'n' to return false")
	}
}

func TestCLISearchAndWatchAdoptStoredModel(t *testing.T) {
	mock := embed.NewMockEmbedder(12)
	var seenModels []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/embed" {
			http.NotFound(w, r)
			return
		}
		var req struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		seenModels = append(seenModels, req.Model)
		vecs, _ := mock.Embed(r.Context(), req.Input)
		_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": vecs})
	}))
	t.Cleanup(srv.Close)

	repo := t.TempDir()
	if err := os.WriteFile(filepath.Join(repo, "app.go"), []byte("package app\nfunc HandleLogin() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "--model", "nomic-embed-text", "index", repo); err != nil {
		t.Fatalf("index with custom model: %v", err)
	}

	// Search without --model must automatically reuse nomic-embed-text from index.bin.
	searchOut, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "search", "HandleLogin", "--path", repo, "--json")
	if err != nil {
		t.Fatalf("search without --model: %v", err)
	}
	var payload struct {
		Mode model.SearchMode `json:"mode"`
	}
	if err := json.Unmarshal([]byte(searchOut), &payload); err != nil {
		t.Fatal(err)
	}
	if payload.Mode != model.ModeHybrid {
		t.Fatalf("mode = %q, want hybrid", payload.Mode)
	}
	for _, m := range seenModels {
		if m != "nomic-embed-text" {
			t.Fatalf("expected all embed requests to use nomic-embed-text, saw %q", m)
		}
	}

	// Watch without --model must not wipe cached vectors by switching to default model.
	beforeCalls := len(seenModels)
	ctx, cancel := context.WithTimeout(context.Background(), 350*time.Millisecond)
	defer cancel()
	_, _ = execCLI(t, ctx, "", "--no-color", "--ollama-url", srv.URL, "watch", repo)
	if len(seenModels) != beforeCalls {
		t.Fatalf("watch re-embedded chunks when model matched stored index (calls %d -> %d)", beforeCalls, len(seenModels))
	}
}

func TestCLIIndexSkipsNoOpRewriteAndWarnsOnCorruptIndex(t *testing.T) {
	srv := startFakeOllama(t)
	repo := t.TempDir()
	if err := os.WriteFile(filepath.Join(repo, "lib.go"), []byte("package lib\nfunc Calc() int { return 42 }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "index", repo); err != nil {
		t.Fatalf("first index: %v", err)
	}

	idxPath := store.IndexPath(repo)
	oldTime := time.Now().Add(-10 * time.Second).Truncate(time.Second)
	if err := os.Chtimes(idxPath, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}

	if _, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "index", repo); err != nil {
		t.Fatalf("no-op second index: %v", err)
	}
	info, err := os.Stat(idxPath)
	if err != nil {
		t.Fatal(err)
	}
	if !info.ModTime().Equal(oldTime) {
		t.Fatalf("no-op index rewrote index.bin: modtime changed from %v to %v", oldTime, info.ModTime())
	}

	// Corrupt index.bin and verify index warns before rebuilding cleanly.
	if err := os.WriteFile(idxPath, []byte("corrupt-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := execCLI(t, context.Background(), "", "--no-color", "--ollama-url", srv.URL, "index", repo)
	if err != nil {
		t.Fatalf("rebuild after corruption: %v", err)
	}
	if !strings.Contains(out, "could not be loaded") {
		t.Fatalf("expected corruption warning in output, got:\n%s", out)
	}
}

func TestCLIServeMCPEndToEndStdoutPurityAndLiveWatch(t *testing.T) {
	srv := startFakeOllama(t)
	repo := t.TempDir()
	subDir := filepath.Join(repo, "pkg")
	if err := os.MkdirAll(subDir, 0o755); err != nil {
		t.Fatal(err)
	}
	targetFile := filepath.Join(subDir, "engine.go")
	if err := os.WriteFile(targetFile, []byte("package pkg\nfunc StartScheduler() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Pre-index with corrupt bytes first to verify stderr warning does not corrupt MCP stdout.
	idxPath := store.IndexPath(repo)
	if err := os.MkdirAll(filepath.Dir(idxPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(idxPath, []byte("corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}

	c2sR, c2sW := io.Pipe()
	s2cR, s2cW := io.Pipe()
	var stderrBuf bytes.Buffer

	cmd := newRootCmd()
	cmd.SetIn(c2sR)
	cmd.SetOut(s2cW)
	cmd.SetErr(&stderrBuf)
	cmd.SetArgs([]string{
		"--no-color", "--ollama-url", srv.URL,
		"serve-mcp", subDir,
		"--debounce", "50ms",
		"--verbose",
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var wg sync.WaitGroup
	var cmdErr error
	wg.Add(1)
	go func() {
		defer wg.Done()
		defer s2cW.Close()
		cmdErr = cmd.ExecuteContext(ctx)
	}()

	client := sdkmcp.NewClient(&sdkmcp.Implementation{Name: "cli-mcp-test", Version: "1.0.0"}, nil)
	session, err := client.Connect(ctx, &sdkmcp.IOTransport{Reader: s2cR, Writer: c2sW}, nil)
	if err != nil {
		cancel()
		_ = c2sW.Close()
		wg.Wait()
		t.Fatalf("MCP Connect over CLI pipes failed: %v\nstderr: %s", err, stderrBuf.String())
	}

	// Verify search_code works after background rebuild from corrupt index.
	res, err := session.CallTool(ctx, &sdkmcp.CallToolParams{
		Name:      "search_code",
		Arguments: map[string]any{"query": "StartScheduler"},
	})
	if err != nil || res.IsError {
		t.Fatalf("search_code failed: err=%v res=%+v", err, res)
	}
	raw, _ := json.Marshal(res.StructuredContent)
	var searchOut heuresismcp.SearchCodeOutput
	if err := json.Unmarshal(raw, &searchOut); err != nil {
		t.Fatalf("unmarshal search output: %v", err)
	}
	if searchOut.Total == 0 || searchOut.Results[0].SymbolName != "StartScheduler" {
		t.Fatalf("unexpected initial search_code output: %+v", searchOut)
	}

	// Edit file while serve-mcp is active and verify live watcher patches it.
	time.Sleep(100 * time.Millisecond)
	if err := os.WriteFile(targetFile, []byte("package pkg\nfunc LiveReloadedScheduler() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	deadline := time.Now().Add(3 * time.Second)
	foundLive := false
	for time.Now().Before(deadline) {
		liveRes, callErr := session.CallTool(ctx, &sdkmcp.CallToolParams{
			Name:      "search_code",
			Arguments: map[string]any{"query": "LiveReloadedScheduler", "mode": "lexical"},
		})
		if callErr == nil && !liveRes.IsError {
			b, _ := json.Marshal(liveRes.StructuredContent)
			var out heuresismcp.SearchCodeOutput
			if json.Unmarshal(b, &out) == nil && out.Total > 0 && out.Results[0].SymbolName == "LiveReloadedScheduler" {
				foundLive = true
				break
			}
		}
		time.Sleep(60 * time.Millisecond)
	}
	if !foundLive {
		t.Fatalf("live watcher under serve-mcp did not pick up edit\nstderr:\n%s", stderrBuf.String())
	}

	_ = session.Close()
	_ = c2sW.Close()
	cancel()
	wg.Wait()

	if cmdErr != nil {
		t.Fatalf("serve-mcp returned error on clean shutdown: %v", cmdErr)
	}
	if !strings.Contains(stderrBuf.String(), "warning: existing index could not be loaded") {
		t.Fatalf("expected corrupt index warning on stderr, got:\n%s", stderrBuf.String())
	}
}

func TestCLIBenchMockJSONAndMarkdownReport(t *testing.T) {
	reportFile := filepath.Join(t.TempDir(), "BENCHMARKS.md")

	out, err := execCLI(t, context.Background(), "",
		"--no-color",
		"bench",
		"--mock",
		"--vectors", "300",
		"--dim", "32",
		"--queries", "15",
		"--report", reportFile,
		"--json",
	)
	if err != nil {
		t.Fatalf("bench failed: %v\noutput: %s", err, out)
	}

	var suite eval.SuiteReport
	if err := json.Unmarshal([]byte(out), &suite); err != nil {
		t.Fatalf("unmarshal bench json: %v\nraw: %s", err, out)
	}
	if len(suite.RetrievalRuns) != 1 || suite.HNSWProfile == nil {
		t.Fatalf("unexpected bench suite: %+v", suite)
	}
	if suite.HNSWProfile.NumVectors != 300 || len(suite.HNSWProfile.Points) == 0 {
		t.Fatalf("unexpected HNSW profile: %+v", suite.HNSWProfile)
	}

	mdBytes, err := os.ReadFile(reportFile)
	if err != nil {
		t.Fatalf("read report file: %v", err)
	}
	if !strings.Contains(string(mdBytes), "## Retrieval Evaluation: `polyglot-5lang`") {
		t.Fatalf("missing retrieval section in markdown report:\n%s", string(mdBytes))
	}

	// Invalid numeric flags and --self on non-Heuresis directory must error cleanly.
	if _, err := execCLI(t, context.Background(), "", "--no-color", "bench", "--mock", "--vectors", "0"); err == nil {
		t.Fatal("expected error for --vectors 0")
	}
	if _, err := execCLI(t, context.Background(), "", "--no-color", "bench", "--mock", "--skip-hnsw", "--self", t.TempDir()); err == nil {
		t.Fatal("expected error for --self on non-Heuresis directory")
	}
}
