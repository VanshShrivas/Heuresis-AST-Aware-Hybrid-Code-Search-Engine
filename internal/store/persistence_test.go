package store_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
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

	// Ensure no leftover *.tmp files remain after atomic rename.
	matches, _ := filepath.Glob(store.IndexPath(tmp) + ".*.tmp")
	if len(matches) != 0 {
		t.Fatalf("expected temp files cleaned up after rename, found %v", matches)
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

func TestConcurrentSavePatchAndLoadRace(t *testing.T) {
	tmp := t.TempDir()
	srcPath := filepath.Join(tmp, "worker.go")
	writeFile(t, srcPath, "package w\nfunc HandleJob() int { return 1 }\n")

	mock := embed.NewMockEmbedder(32)
	eng := search.NewEngine(mock, search.EngineConfig{WorkspacePath: tmp})
	ctx := context.Background()
	if _, err := eng.IndexWorkspace(ctx, false); err != nil {
		t.Fatal(err)
	}
	if _, err := store.SaveEngine(tmp, eng); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	// 3 concurrent SaveEngine writers + 1 PatchFile mutator + 2 Load readers on Windows NTFS.
	for s := 0; s < 3; s++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 6; i++ {
				if _, err := store.SaveEngine(tmp, eng); err != nil {
					t.Errorf("concurrent SaveEngine failed: %v", err)
					return
				}
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 6; i++ {
			writeFile(t, srcPath, "package w\nfunc HandleJob() int { return "+string(rune('1'+i))+" }\n")
			_, _ = eng.PatchFile(ctx, srcPath, "worker.go")
		}
	}()
	for r := 0; r < 2; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 6; i++ {
				_, _, _ = store.Load(store.IndexPath(tmp))
			}
		}()
	}
	wg.Wait()

	// Final persisted index must decode cleanly with valid CRC32.
	if _, _, err := store.LoadEngine(tmp, mock, search.EngineConfig{WorkspacePath: tmp}); err != nil {
		t.Fatalf("final LoadEngine after concurrent saves failed: %v", err)
	}
}

func TestUnsupportedVersionEmptyAndTombstonedRoundTrip(t *testing.T) {
	tmp := t.TempDir()

	// 1. Unsupported format version (99) must return ErrUnsupportedVersion.
	badVer := filepath.Join(tmp, "v99.bin")
	if err := os.WriteFile(badVer, []byte("HEUR\x63\x00\x00\x00"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := store.Load(badVer); !errors.Is(err, store.ErrUnsupportedVersion) {
		t.Fatalf("expected ErrUnsupportedVersion, got %v", err)
	}

	// 2. Empty engine (0 chunks, 0 vectors) must save and reload cleanly.
	emptyRepo := t.TempDir()
	mock := embed.NewMockEmbedder(32)
	emptyEng := search.NewEngine(mock, search.EngineConfig{WorkspacePath: emptyRepo})
	if _, err := store.SaveEngine(emptyRepo, emptyEng); err != nil {
		t.Fatalf("SaveEngine on empty engine failed: %v", err)
	}
	loadedEmpty, _, err := store.LoadEngine(emptyRepo, mock, search.EngineConfig{WorkspacePath: emptyRepo})
	if err != nil {
		t.Fatalf("LoadEngine on empty engine failed: %v", err)
	}
	if st := loadedEmpty.Stats(); st.ActiveChunks != 0 || st.VectorCount != 0 {
		t.Fatalf("unexpected empty engine stats: %+v", st)
	}

	// 3. Engine with uncompacted tombstones (< 20%) must preserve deleted state across Save + Load.
	tombRepo := t.TempDir()
	for i := 1; i <= 10; i++ {
		writeFile(t, filepath.Join(tombRepo, fmt.Sprintf("mod%d.go", i)),
			fmt.Sprintf("package m\nfunc UniqueSymbol%d() int { return %d }\n", i, i))
	}
	ctx := context.Background()
	tombEng := search.NewEngine(mock, search.EngineConfig{WorkspacePath: tombRepo, CompactThreshold: 0.50})
	if _, err := tombEng.IndexWorkspace(ctx, false); err != nil {
		t.Fatal(err)
	}
	tombEng.DeleteFile("mod1.go")
	if _, err := store.SaveEngine(tombRepo, tombEng); err != nil {
		t.Fatal(err)
	}
	reloaded, _, err := store.LoadEngine(tombRepo, mock, search.EngineConfig{WorkspacePath: tombRepo})
	if err != nil {
		t.Fatal(err)
	}
	if st := reloaded.Stats(); st.ActiveChunks != 9 || st.Tombstones != 1 {
		t.Fatalf("expected 9 active and 1 persisted tombstone, got %+v", st)
	}
	if res, _, _ := reloaded.Search(ctx, "UniqueSymbol1", 5, model.ModeHybrid, model.SearchFilter{}); len(res) > 0 && res[0].Chunk.SymbolName == "UniqueSymbol1" {
		t.Fatalf("tombstoned UniqueSymbol1 resurrected after binary reload: %+v", res[0])
	}
}

func writeFile(t *testing.T, p, content string) {
	t.Helper()
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}
