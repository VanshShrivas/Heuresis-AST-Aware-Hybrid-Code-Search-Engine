package store_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/heuresis/heuresis/internal/embed"
	"github.com/heuresis/heuresis/internal/model"
	"github.com/heuresis/heuresis/internal/search"
	"github.com/heuresis/heuresis/internal/store"
)

func TestSaveAndLoadEngineRoundTrip(t *testing.T) {
	tmp := t.TempDir()
	writeFile(t, filepath.Join(tmp, "auth.go"), `package auth

// ReclaimOrphanedLocks cleans stale worker locks.
func ReclaimOrphanedLocks() int { return 42 }

func ValidateSession(tok string) bool { return len(tok) > 0 }
`)
	writeFile(t, filepath.Join(tmp, "graph.py"), `class VectorGraph:
    def beam_search(self, query):
        return []
`)

	mock := embed.NewMockEmbedder(64)
	eng := search.NewEngine(mock, search.EngineConfig{WorkspacePath: tmp})

	ctx := context.Background()
	if _, err := eng.IndexWorkspace(ctx, false); err != nil {
		t.Fatalf("IndexWorkspace failed: %v", err)
	}

	beforeRes, _, err := eng.Search(ctx, "orphaned locks", 5, model.ModeHybrid, model.SearchFilter{})
	if err != nil || len(beforeRes) == 0 {
		t.Fatalf("pre-save search failed: len=%d err=%v", len(beforeRes), err)
	}

	size, err := store.SaveEngine(tmp, eng)
	if err != nil {
		t.Fatalf("SaveEngine failed: %v", err)
	}
	if size <= 0 || !store.Exists(tmp) {
		t.Fatalf("expected persisted index file, size=%d exists=%v", size, store.Exists(tmp))
	}

	// Ensure no leftover .tmp file remains after atomic rename.
	if _, err := os.Stat(store.IndexPath(tmp) + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("expected .tmp file cleaned up after rename")
	}

	loadStart := time.Now()
	restored, loadedSize, err := store.LoadEngine(tmp, mock, search.EngineConfig{WorkspacePath: tmp})
	loadElapsed := time.Since(loadStart)
	if err != nil {
		t.Fatalf("LoadEngine failed: %v", err)
	}
	t.Logf("Loaded %d-byte binary snapshot in %v", loadedSize, loadElapsed)

	afterRes, mode, err := restored.Search(ctx, "orphaned locks", 5, model.ModeHybrid, model.SearchFilter{})
	if err != nil || mode != model.ModeHybrid || len(afterRes) != len(beforeRes) {
		t.Fatalf("post-load search mismatch: mode=%s len=%d want=%d err=%v", mode, len(afterRes), len(beforeRes), err)
	}
	if afterRes[0].Chunk.SymbolName != beforeRes[0].Chunk.SymbolName {
		t.Fatalf("top symbol mismatch: got %s want %s", afterRes[0].Chunk.SymbolName, beforeRes[0].Chunk.SymbolName)
	}

	// Verify SHA-256 vectors survived reload (re-indexing unchanged workspace should embed 0 chunks).
	rep, err := restored.IndexWorkspace(ctx, false)
	if err != nil {
		t.Fatalf("post-load incremental re-index failed: %v", err)
	}
	if rep.ChunksEmbedded != 0 || rep.ChunksReused != rep.ChunksTotal {
		t.Fatalf("expected 100%% SHA-256 reuse after reload, got %+v", rep)
	}
}

func TestLoadRejectsInvalidMagicAndTruncatedFile(t *testing.T) {
	tmp := t.TempDir()
	badPath := filepath.Join(tmp, "bad.bin")
	if err := os.WriteFile(badPath, []byte("NOPE12345678"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := store.Load(badPath); !errors.Is(err, store.ErrInvalidMagic) {
		t.Fatalf("expected ErrInvalidMagic, got %v", err)
	}

	truncPath := filepath.Join(tmp, "trunc.bin")
	if err := os.WriteFile(truncPath, []byte("HEUR\x01\x00\x00\x00"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := store.Load(truncPath); err == nil {
		t.Fatal("expected error loading truncated index file")
	}

	// Forged 4 GiB string length right after header must return ErrCorruptIndex, never panic with OOM.
	oomPath := filepath.Join(tmp, "oom.bin")
	if err := os.WriteFile(oomPath, []byte("HEUR\x01\x00\x00\x00\xff\xff\xff\xff"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := store.Load(oomPath); !errors.Is(err, store.ErrCorruptIndex) {
		t.Fatalf("expected ErrCorruptIndex on oversized string length, got %v", err)
	}

	// Flipping a single bit in a valid index file must fail the CRC32 trailer check.
	repoDir := t.TempDir()
	writeFile(t, filepath.Join(repoDir, "a.go"), "package a\nfunc Foo() {}\n")
	eng := search.NewEngine(embed.NewMockEmbedder(16), search.EngineConfig{WorkspacePath: repoDir})
	if _, err := eng.IndexWorkspace(context.Background(), false); err != nil {
		t.Fatal(err)
	}
	if _, err := store.SaveEngine(repoDir, eng); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(store.IndexPath(repoDir))
	if err != nil {
		t.Fatal(err)
	}
	raw[len(raw)/2] ^= 0x01 // flip 1 bit in the middle of the payload
	if err := os.WriteFile(store.IndexPath(repoDir), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := store.Load(store.IndexPath(repoDir)); !errors.Is(err, store.ErrCorruptIndex) {
		t.Fatalf("expected ErrCorruptIndex on bit-flipped file, got %v", err)
	}
}

func writeFile(t *testing.T, p, content string) {
	t.Helper()
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}
