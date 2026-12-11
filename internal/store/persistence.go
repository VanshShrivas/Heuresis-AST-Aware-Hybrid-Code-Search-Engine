package store

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"

	"github.com/heuresis/heuresis/internal/embed"
	"github.com/heuresis/heuresis/internal/search"
)

const (
	IndexDirName  = ".heuresis"
	IndexFileName = "index.bin"
	ioBufferBytes = 64 * 1024
)

// IndexPath returns the per-repository binary index path (<workspace>/.heuresis/index.bin).
func IndexPath(workspaceRoot string) string {
	return filepath.Join(workspaceRoot, IndexDirName, IndexFileName)
}

// Exists reports whether a persisted index file exists for workspaceRoot.
func Exists(workspaceRoot string) bool {
	info, err := os.Stat(IndexPath(workspaceRoot))
	return err == nil && !info.IsDir()
}

// Save atomically persists snap to path via temp file + fsync + os.Rename,
// returning the final file size in bytes.
// everything is binded into error detection to catch any possible errors!!
func Save(path string, snap search.Snapshot) (int64, error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return 0, fmt.Errorf("create index dir: %w", err)
	}

	tmpPath := path + ".tmp"
	f, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return 0, fmt.Errorf("open temp index: %w", err)
	}

	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	bw := bufio.NewWriterSize(f, ioBufferBytes)
	if err := encodeSnapshot(bw, snap); err != nil {
		_ = f.Close()
		return 0, fmt.Errorf("encode snapshot: %w", err)
	}
	if err := bw.Flush(); err != nil {
		_ = f.Close()
		return 0, fmt.Errorf("flush snapshot: %w", err)
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return 0, fmt.Errorf("fsync snapshot: %w", err)
	}

	info, statErr := f.Stat()
	var sizeBytes int64
	if statErr == nil {
		sizeBytes = info.Size()
	}

	// Closing before rename is mandatory on Windows so Rename never hits sharing violations.
	if err := f.Close(); err != nil {
		return 0, fmt.Errorf("close temp index: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return 0, fmt.Errorf("atomic rename index: %w", err)
	}

	cleanup = false
	return sizeBytes, nil
}

// Load reads and decodes a persisted binary snapshot from path, returning the snapshot and file size.
func Load(path string) (search.Snapshot, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return search.Snapshot{}, 0, err
	}
	defer f.Close()

	var sizeBytes int64
	if info, statErr := f.Stat(); statErr == nil {
		sizeBytes = info.Size()
	}

	br := bufio.NewReaderSize(f, ioBufferBytes)
	snap, err := decodeSnapshot(br)
	if err != nil {
		return search.Snapshot{}, 0, fmt.Errorf("decode %s: %w", path, err)
	}
	return snap, sizeBytes, nil
}

// SaveEngine is a convenience helper that exports eng's snapshot, saves it atomically,
// and updates eng's tracked IndexSizeBytes.
func SaveEngine(workspaceRoot string, eng *search.Engine) (int64, error) {
	size, err := Save(IndexPath(workspaceRoot), eng.ExportSnapshot())
	if err != nil {
		return 0, err
	}
	eng.SetIndexSizeBytes(size)
	return size, nil
}

// LoadEngine loads <workspace>/.heuresis/index.bin directly into a ready-to-query search.Engine.
func LoadEngine(workspaceRoot string, embedder embed.Embedder, cfg search.EngineConfig) (*search.Engine, int64, error) {
	if cfg.WorkspacePath == "" {
		cfg.WorkspacePath = workspaceRoot
	}
	snap, size, err := Load(IndexPath(workspaceRoot))
	if err != nil {
		return nil, 0, err
	}
	eng := search.LoadSnapshot(snap, embedder, cfg)
	eng.SetIndexSizeBytes(size)
	return eng, size, nil
}
