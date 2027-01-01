package mcp_test

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	heuresismcp "github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/mcp"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
)

type slowEmbedder struct {
	*embed.MockEmbedder
	delay time.Duration
}

func (s *slowEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	select {
	case <-time.After(s.delay):
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	return s.MockEmbedder.Embed(ctx, texts)
}

func TestServerValidation(t *testing.T) {
	if _, err := heuresismcp.New(nil, heuresismcp.Options{WorkspaceRoot: t.TempDir()}); err == nil {
		t.Fatal("expected error for nil engine")
	}
	eng := search.NewEngine(embed.NewMockEmbedder(16), search.EngineConfig{})
	if _, err := heuresismcp.New(eng, heuresismcp.Options{}); err == nil {
		t.Fatal("expected error for empty workspace root")
	}
}

func TestServerHandshakeNonBlockingWhileColdIndexing(t *testing.T) {
	repo := t.TempDir()
	if err := os.WriteFile(filepath.Join(repo, "auth.go"), []byte("package auth\nfunc VerifyToken() bool { return true }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	eng := search.NewEngine(&slowEmbedder{
		MockEmbedder: embed.NewMockEmbedder(16),
		delay:        250 * time.Millisecond,
	}, search.EngineConfig{WorkspacePath: repo})

	srv, err := heuresismcp.New(eng, heuresismcp.Options{
		WorkspaceRoot: repo,
		DisableWatch:  true,
	})
	if err != nil {
		t.Fatal(err)
	}

	serverTransport, clientTransport := sdkmcp.NewInMemoryTransports()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var wg sync.WaitGroup
	var runErr error
	wg.Add(1)
	go func() {
		defer wg.Done()
		runErr = srv.Run(ctx, serverTransport)
	}()

	client := sdkmcp.NewClient(&sdkmcp.Implementation{Name: "test-client", Version: "1.0.0"}, nil)
	start := time.Now()
	session, err := client.Connect(ctx, clientTransport, nil)
	if err != nil {
		t.Fatalf("client.Connect failed: %v", err)
	}
	connectElapsed := time.Since(start)
	if connectElapsed > 150*time.Millisecond {
		t.Fatalf("MCP handshake blocked on cold indexing: took %v", connectElapsed)
	}

	// WaitReady must unblock once the delayed initial indexing completes and saves index.bin.
	waitCtx, waitCancel := context.WithTimeout(ctx, 3*time.Second)
	defer waitCancel()
	if err := srv.WaitReady(waitCtx); err != nil {
		t.Fatalf("WaitReady failed: %v", err)
	}
	if !store.Exists(repo) {
		t.Fatal("expected startup sync to persist .heuresis/index.bin")
	}
	if st := eng.Stats(); st.ActiveChunks == 0 {
		t.Fatalf("expected indexed chunks after WaitReady, got %+v", st)
	}

	_ = session.Close()
	cancel()
	wg.Wait()
	if runErr != nil {
		t.Fatalf("srv.Run returned unexpected error on clean shutdown: %v", runErr)
	}
}

func TestServerLiveWatcherPatchesEngineWhileServing(t *testing.T) {
	repo := t.TempDir()
	target := filepath.Join(repo, "worker.go")
	if err := os.WriteFile(target, []byte("package worker\nfunc InitialJob() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	eng := search.NewEngine(embed.NewMockEmbedder(16), search.EngineConfig{WorkspacePath: repo})
	srv, err := heuresismcp.New(eng, heuresismcp.Options{
		WorkspaceRoot:  repo,
		DebounceWindow: 50 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}

	serverTransport, clientTransport := sdkmcp.NewInMemoryTransports()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		_ = srv.Run(ctx, serverTransport)
	}()

	client := sdkmcp.NewClient(&sdkmcp.Implementation{Name: "test-client", Version: "1.0.0"}, nil)
	session, err := client.Connect(ctx, clientTransport, nil)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}

	if err := srv.WaitReady(ctx); err != nil {
		t.Fatalf("WaitReady: %v", err)
	}
	// Give fsnotify registration a moment after startup sync.
	time.Sleep(100 * time.Millisecond)

	if err := os.WriteFile(target, []byte("package worker\nfunc LivePatchedJob() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	deadline := time.Now().Add(3 * time.Second)
	found := false
	for time.Now().Before(deadline) {
		res, _, err := eng.Search(ctx, "LivePatchedJob", 5, model.ModeLexical, model.SearchFilter{})
		if err == nil && len(res) > 0 && res[0].Chunk.SymbolName == "LivePatchedJob" {
			found = true
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if !found {
		t.Fatal("background watcher did not patch LivePatchedJob into running MCP server")
	}

	_ = session.Close()
	cancel()
	wg.Wait()
}
