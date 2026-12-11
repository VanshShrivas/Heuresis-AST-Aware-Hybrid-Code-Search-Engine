package watcher

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sync/atomic"
	"time"

	"github.com/fsnotify/fsnotify"

	"github.com/heuresis/heuresis/internal/ast"
	"github.com/heuresis/heuresis/internal/search"
)

const (
	DefaultDebounceWindow = 300 * time.Millisecond
	DefaultFlushDelay     = 2 * time.Second
)

// Event describes a debounced watcher action for optional CLI logging or tests.
type Event struct {
	RelPath         string
	Action          string // "patched", "deleted", "flushed", "error"
	ChunksAdded     int
	ChunksDeleted   int
	ChunksUnchanged int
	Compacted       bool
	IndexSizeBytes  int64
	Elapsed         time.Duration
	Err             error
}

// Options configures the live incremental file watcher.
type Options struct {
	WorkspaceRoot    string
	DebounceWindow   time.Duration
	FlushDelay       time.Duration
	MaxFileSizeBytes int64
	DisableDiskFlush bool
	OnEvent          func(Event)
}

func (o Options) normalized() Options {
	if o.DebounceWindow <= 0 {
		o.DebounceWindow = DefaultDebounceWindow
	}
	if o.FlushDelay <= 0 {
		o.FlushDelay = DefaultFlushDelay
	}
	if o.MaxFileSizeBytes <= 0 {
		o.MaxFileSizeBytes = ast.DefaultMaxFileSizeBytes
	}
	return o
}

// Watcher listens to OS file-change notifications via fsnotify, collapses rapid save bursts
// with a per-file debounce timer, incrementally patches Engine, and flushes .heuresis/index.bin.
type Watcher struct {
	opts      Options
	cleanRoot string
	engine    *search.Engine
	matcher   *ast.IgnoreMatcher
	ready     atomic.Bool
}

// New constructs a Watcher bound to engine and opts.WorkspaceRoot.
func New(engine *search.Engine, opts Options) (*Watcher, error) {
	opts = opts.normalized()
	if opts.WorkspaceRoot == "" {
		return nil, fmt.Errorf("watcher workspace root is empty")
	}
	cleanRoot, err := filepath.Abs(opts.WorkspaceRoot)
	if err != nil {
		return nil, fmt.Errorf("resolve workspace root: %w", err)
	}
	return &Watcher{
		opts:      opts,
		cleanRoot: cleanRoot,
		engine:    engine,
		matcher:   ast.LoadIgnoreMatcher(cleanRoot),
	}, nil
}

// Ready reports whether initial directory registration has completed.
func (w *Watcher) Ready() bool { return w.ready.Load() }

// watchTree recursively registers non-ignored directories with fsnotify and optionally
// schedules supported files already inside a newly created directory.
func (w *Watcher) watchTree(fsw *fsnotify.Watcher, rootDir string, scheduleFiles bool, schedule func(string)) error {
	return filepath.WalkDir(rootDir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		relSlash, ok := w.relPath(p)
		if !ok {
			return nil
		}
		if d.IsDir() {
			if relSlash != "." && relSlash != "" && w.matcher.IsIgnored(relSlash, true) {
				return filepath.SkipDir
			}
			w.matcher.LoadDir(p)
			_ = fsw.Add(p)
			return nil
		}
		if scheduleFiles && schedule != nil && !w.matcher.IsIgnored(relSlash, false) && ast.IsSupportedFile(p) {
			schedule(filepath.Clean(p))
		}
		return nil
	})
}

// processFile reconciles a single debounced file path against Engine, handling deletions,
// zero-byte truncations, size/binary guards, and incremental AST+embedding patches.
// Returns true when the index state changed and should be flushed to disk.
func (w *Watcher) processFile(ctx context.Context, absPath string) bool {
	relSlash, ok := w.relPath(absPath)
	if !ok {
		return false
	}

	info, err := os.Stat(absPath)
	if err != nil {
		if os.IsNotExist(err) {
			start := time.Now()
			deleted := w.engine.DeleteFile(relSlash)
			if deleted > 0 {
				w.emit(Event{
					RelPath:       relSlash,
					Action:        "deleted",
					ChunksDeleted: deleted,
					Elapsed:       time.Since(start),
				})
				return true
			}
		}
		return false
	}

	if info.IsDir() || !info.Mode().IsRegular() {
		return false
	}
	if info.Size() == 0 {
		if deleted := w.engine.DeleteFile(relSlash); deleted > 0 {
			w.emit(Event{RelPath: relSlash, Action: "deleted", ChunksDeleted: deleted})
			return true
		}
		return false
	}
	if info.Size() > w.opts.MaxFileSizeBytes {
		return false
	}
	if isBin, binErr := ast.IsBinaryFile(absPath); binErr != nil || isBin {
		return false
	}

	rep, patchErr := w.engine.PatchFile(ctx, absPath, relSlash)
	if patchErr != nil {
		if ctx.Err() == nil {
			w.emit(Event{RelPath: relSlash, Action: "error", Err: patchErr})
		}
		return false
	}
	if rep.ChunksAdded == 0 && rep.ChunksDeleted == 0 {
		return false
	}

	w.emit(Event{
		RelPath:         relSlash,
		Action:          "patched",
		ChunksAdded:     rep.ChunksAdded,
		ChunksDeleted:   rep.ChunksDeleted,
		ChunksUnchanged: rep.ChunksUnchanged,
		Compacted:       rep.Compacted,
		Elapsed:         rep.Elapsed,
	})
	return true
}

func (w *Watcher) relPath(absPath string) (string, bool) {
	rel, err := filepath.Rel(w.cleanRoot, absPath)
	if err != nil {
		return "", false
	}
	return filepath.ToSlash(rel), true
}

func (w *Watcher) emit(ev Event) {
	if w.opts.OnEvent != nil {
		w.opts.OnEvent(ev)
	}
}
