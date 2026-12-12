package watcher

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"

	"github.com/fsnotify/fsnotify"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/ast"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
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
	if engine == nil {
		return nil, fmt.Errorf("watcher engine is nil")
	}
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

// Run watches the workspace until ctx is canceled, collapsing rapid editor save bursts
// per file and flushing dirty index state to .heuresis/index.bin on idle or shutdown.
func (w *Watcher) Run(ctx context.Context) error {
	fsw, err := fsnotify.NewWatcher()
	if err != nil {
		return fmt.Errorf("create fsnotify watcher: %w", err)
	}
	defer fsw.Close()

	if err := w.watchTree(fsw, w.cleanRoot, false, nil); err != nil {
		return fmt.Errorf("register watch directories: %w", err)
	}
	w.ready.Store(true)

	type debounceEntry struct {
		timer *time.Timer
		gen   uint64
	}
	type readyMsg struct {
		absPath string
		gen     uint64
	}

	pending := make(map[string]debounceEntry)
	readyCh := make(chan readyMsg, 256)
	stopCh := make(chan struct{})
	defer close(stopCh)

	var genSeq uint64
	scheduleFile := func(absPath string) {
		if prev, ok := pending[absPath]; ok {
			prev.timer.Stop()
		}
		genSeq++
		g := genSeq
		t := time.AfterFunc(w.opts.DebounceWindow, func() {
			select {
			case readyCh <- readyMsg{absPath: absPath, gen: g}:
			case <-stopCh:
			}
		})
		pending[absPath] = debounceEntry{timer: t, gen: g}
	}

	dirty := false
	flushTimer := time.NewTimer(w.opts.FlushDelay)
	if !flushTimer.Stop() {
		select {
		case <-flushTimer.C:
		default:
		}
	}
	defer flushTimer.Stop()

	armFlush := func() {
		dirty = true
		if w.opts.DisableDiskFlush {
			return
		}
		if !flushTimer.Stop() {
			select {
			case <-flushTimer.C:
			default:
			}
		}
		flushTimer.Reset(w.opts.FlushDelay)
	}

	flushNow := func() {
		if !dirty || w.opts.DisableDiskFlush {
			return
		}
		start := time.Now()
		size, saveErr := store.SaveEngine(w.cleanRoot, w.engine)
		if saveErr != nil {
			w.emit(Event{Action: "error", Err: fmt.Errorf("flush index: %w", saveErr)})
			return
		}
		dirty = false
		w.emit(Event{
			Action:         "flushed",
			IndexSizeBytes: size,
			Elapsed:        time.Since(start),
		})
	}

	for {
		select {
		case <-ctx.Done():
			for _, entry := range pending {
				entry.timer.Stop()
			}
			flushNow()
			return nil

		case ev, ok := <-fsw.Events:
			if !ok {
				flushNow()
				return nil
			}
			if ev.Op == fsnotify.Chmod {
				continue
			}

			absPath := filepath.Clean(ev.Name)
			relSlash, ok := w.relPath(absPath)
			if !ok || relSlash == "." || relSlash == "" {
				continue
			}

			if ev.Op.Has(fsnotify.Create) {
				if info, statErr := os.Stat(absPath); statErr == nil && info.IsDir() {
					if !w.matcher.IsIgnored(relSlash, true) {
						_ = w.watchTree(fsw, absPath, true, scheduleFile)
					}
					continue
				}
			}

			if filepath.Base(absPath) == ".gitignore" {
				w.reloadIgnores()
				continue
			}

			if w.matcher.IsIgnored(relSlash, false) {
				continue
			}
			if !ast.IsSupportedFile(absPath) {
				if ev.Op.Has(fsnotify.Remove) || ev.Op.Has(fsnotify.Rename) {
					if deleted := w.engine.DeletePrefix(relSlash); deleted > 0 {
						w.emit(Event{RelPath: relSlash, Action: "deleted", ChunksDeleted: deleted})
						armFlush()
					}
				}
				continue
			}

			scheduleFile(absPath)

		case msg := <-readyCh:
			entry, ok := pending[msg.absPath]
			if !ok || entry.gen != msg.gen {
				continue
			}
			delete(pending, msg.absPath)

			if w.processFile(ctx, msg.absPath) {
				armFlush()
			}

		case <-flushTimer.C:
			flushNow()

		case watchErr, ok := <-fsw.Errors:
			if !ok {
				flushNow()
				return nil
			}
			w.emit(Event{Action: "error", Err: watchErr})
		}
	}
}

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
			if p != w.cleanRoot {
				w.matcher.LoadDir(p)
			}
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

func (w *Watcher) reloadIgnores() {
	m := ast.LoadIgnoreMatcher(w.cleanRoot)
	_ = filepath.WalkDir(w.cleanRoot, func(p string, d fs.DirEntry, err error) error {
		if err != nil || !d.IsDir() || p == w.cleanRoot {
			return nil
		}
		relSlash, ok := w.relPath(p)
		if !ok {
			return nil
		}
		if m.IsIgnored(relSlash, true) {
			return filepath.SkipDir
		}
		m.LoadDir(p)
		return nil
	})
	w.matcher = m
}

func (w *Watcher) relPath(absPath string) (string, bool) {
	rel, err := filepath.Rel(w.cleanRoot, absPath)
	if err != nil {
		return "", false
	}
	slash := filepath.ToSlash(rel)
	if slash == ".." || strings.HasPrefix(slash, "../") {
		return "", false
	}
	return slash, true
}

func (w *Watcher) emit(ev Event) {
	if w.opts.OnEvent != nil {
		w.opts.OnEvent(ev)
	}
}
