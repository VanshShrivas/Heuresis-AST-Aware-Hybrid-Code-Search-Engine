package watcher_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/watcher"
)

func TestWatcherLiveCreateBurstEditSubdirDeleteAndFlush(t *testing.T) {
	tmp := t.TempDir()
	mustWrite(t, filepath.Join(tmp, ".gitignore"), "ignored.go\n")
	mustWrite(t, filepath.Join(tmp, "base.go"), "package base\nfunc BaseInit() {}\n")

	mock := embed.NewMockEmbedder(32)
	eng := search.NewEngine(mock, search.EngineConfig{WorkspacePath: tmp})
	if _, err := eng.IndexWorkspace(context.Background(), false); err != nil {
		t.Fatal(err)
	}

	var patchCount atomic.Int32
	var flushCount atomic.Int32

	w, err := watcher.New(eng, watcher.Options{
		WorkspaceRoot:  tmp,
		DebounceWindow: 100 * time.Millisecond,
		FlushDelay:     250 * time.Millisecond,
		OnEvent: func(ev watcher.Event) {
			if ev.Action == "patched" {
				patchCount.Add(1)
			}
			if ev.Action == "flushed" {
				flushCount.Add(1)
			}
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	runErrCh := make(chan error, 1)
	go func() {
		runErrCh <- w.Run(ctx)
	}()

	waitFor(t, 2*time.Second, "watcher ready", w.Ready)

	// 1. Rapid 5-save burst on a brand-new file -> debouncer must collapse into <=2 patches with final symbol.
	liveFile := filepath.Join(tmp, "live.go")
	for i := 1; i <= 5; i++ {
		mustWrite(t, liveFile, fmt.Sprintf("package live\nfunc BurstVersion%d() int { return %d }\n", i, i))
		time.Sleep(15 * time.Millisecond)
	}

	waitFor(t, 3*time.Second, "BurstVersion5 indexed", func() bool {
		res, _, _ := eng.Search(context.Background(), "BurstVersion5", 5, model.ModeHybrid, model.SearchFilter{})
		return len(res) > 0 && res[0].Chunk.SymbolName == "BurstVersion5"
	})
	if gotPatches := patchCount.Load(); gotPatches > 2 {
		t.Fatalf("debouncer failed to collapse 5-save burst: patchCount = %d", gotPatches)
	}

	// 2. Ignored file must never enter the index.
	mustWrite(t, filepath.Join(tmp, "ignored.go"), "package ign\nfunc SecretIgnoredFunc() {}\n")

	// 3. Dynamically created subdirectory + new Python file must be watched automatically.
	subDir := filepath.Join(tmp, "subpkg")
	if err := os.MkdirAll(subDir, 0o755); err != nil {
		t.Fatal(err)
	}
	time.Sleep(50 * time.Millisecond)
	mustWrite(t, filepath.Join(subDir, "helper.py"), "def dynamic_subdir_helper():\n    return 99\n")

	waitFor(t, 3*time.Second, "dynamic_subdir_helper indexed", func() bool {
		res, _, _ := eng.Search(context.Background(), "dynamic_subdir_helper", 5, model.ModeHybrid, model.SearchFilter{})
		return len(res) > 0 && res[0].Chunk.SymbolName == "dynamic_subdir_helper"
	})

	if sc, found := eng.GetSymbolContext("SecretIgnoredFunc", ""); found {
		t.Fatalf("gitignored file leaked into watcher index: %+v", sc)
	}

	// 4. Truncating base.go to 0 bytes must clear its stale symbols.
	mustWrite(t, filepath.Join(tmp, "base.go"), "")
	waitFor(t, 3*time.Second, "BaseInit cleared on 0-byte truncate", func() bool {
		res, _, _ := eng.Search(context.Background(), "BaseInit", 5, model.ModeLexical, model.SearchFilter{})
		return len(res) == 0
	})

	// 5. Deleting live.go must remove BurstVersion5 from search.
	if err := os.Remove(liveFile); err != nil {
		t.Fatal(err)
	}
	waitFor(t, 3*time.Second, "BurstVersion5 deleted", func() bool {
		res, _, _ := eng.Search(context.Background(), "BurstVersion5", 5, model.ModeLexical, model.SearchFilter{})
		return len(res) == 0
	})

	// 6. Graceful shutdown via context cancellation must exit cleanly and flush .heuresis/index.bin.
	cancel()
	select {
	case runErr := <-runErrCh:
		if runErr != nil {
			t.Fatalf("Watcher.Run returned error on shutdown: %v", runErr)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Watcher.Run did not shut down within 3s")
	}

	if !store.Exists(tmp) {
		t.Fatal("expected .heuresis/index.bin to be flushed to disk")
	}
	reloaded, _, err := store.LoadEngine(tmp, mock, search.EngineConfig{WorkspacePath: tmp})
	if err != nil {
		t.Fatalf("LoadEngine after watcher shutdown failed: %v", err)
	}
	res, _, _ := reloaded.Search(context.Background(), "dynamic_subdir_helper", 5, model.ModeHybrid, model.SearchFilter{})
	if len(res) == 0 || res[0].Chunk.SymbolName != "dynamic_subdir_helper" {
		t.Fatalf("expected persisted watcher update after reload, got %+v", res)
	}
	t.Logf("Watcher verified: patchEvents=%d flushEvents=%d", patchCount.Load(), flushCount.Load())
}

func mustWrite(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func waitFor(t *testing.T, timeout time.Duration, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", desc)
}

func TestWatcherDirectoryRemoveCleansChunks(t *testing.T) {
	tmp := t.TempDir()
	subDir := filepath.Join(tmp, "oldpkg")
	if err := os.MkdirAll(subDir, 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(subDir, "item.go"), "package oldpkg\nfunc ZombieDirSymbol() {}\n")

	eng := search.NewEngine(embed.NewMockEmbedder(32), search.EngineConfig{WorkspacePath: tmp})
	if _, err := eng.IndexWorkspace(context.Background(), false); err != nil {
		t.Fatal(err)
	}

	w, err := watcher.New(eng, watcher.Options{
		WorkspaceRoot:    tmp,
		DebounceWindow:   80 * time.Millisecond,
		DisableDiskFlush: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- w.Run(ctx) }()
	waitFor(t, 2*time.Second, "watcher ready", w.Ready)

	// Rename the whole folder out of its old path (Windows/OS emits Rename for the dir, not per-file).
	if err := os.Rename(subDir, filepath.Join(tmp, "renamedpkg")); err != nil {
		t.Fatal(err)
	}

	waitFor(t, 2*time.Second, "oldpkg/item.go removed from index", func() bool {
		_, found := eng.GetSymbolContext("ZombieDirSymbol", "oldpkg/item.go")
		return !found
	})
	cancel()
	<-done
}

func TestWatcherReloadsEditedGitignore(t *testing.T) {
	tmp := t.TempDir()
	mustWrite(t, filepath.Join(tmp, "init.go"), "package p\nfunc InitOne() {}\n")

	eng := search.NewEngine(embed.NewMockEmbedder(32), search.EngineConfig{WorkspacePath: tmp})
	if _, err := eng.IndexWorkspace(context.Background(), false); err != nil {
		t.Fatal(err)
	}

	w, err := watcher.New(eng, watcher.Options{
		WorkspaceRoot:    tmp,
		DebounceWindow:   80 * time.Millisecond,
		DisableDiskFlush: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- w.Run(ctx) }()
	waitFor(t, 2*time.Second, "watcher ready", w.Ready)

	// Add a new .gitignore rule mid-session, then create a matching file and a normal file.
	mustWrite(t, filepath.Join(tmp, ".gitignore"), "skip_me.go\n")
	time.Sleep(80 * time.Millisecond)
	mustWrite(t, filepath.Join(tmp, "skip_me.go"), "package p\nfunc ShouldBeSkipped() {}\n")
	mustWrite(t, filepath.Join(tmp, "keep_me.go"), "package p\nfunc ShouldBeIndexed() {}\n")

	waitFor(t, 2*time.Second, "ShouldBeIndexed present", func() bool {
		_, found := eng.GetSymbolContext("ShouldBeIndexed", "keep_me.go")
		return found
	})
	if _, found := eng.GetSymbolContext("ShouldBeSkipped", "skip_me.go"); found {
		t.Fatal("newly gitignored file was indexed after .gitignore update")
	}

	cancel()
	<-done
}

func TestWatcherNewValidation(t *testing.T) {
	if _, err := watcher.New(nil, watcher.Options{WorkspaceRoot: t.TempDir()}); err == nil {
		t.Fatal("expected error when engine is nil")
	}
	eng := search.NewEngine(embed.NewMockEmbedder(16), search.EngineConfig{})
	if _, err := watcher.New(eng, watcher.Options{}); err == nil {
		t.Fatal("expected error when workspace root is empty")
	}
}
