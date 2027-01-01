package mcp

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"time"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/watcher"
)

const DefaultVersion = "1.0.0"

// Options configures the Heuresis MCP server and its background sync loop.
type Options struct {
	WorkspaceRoot    string
	Version          string
	DisableWatch     bool
	DisableDiskFlush bool
	DebounceWindow   time.Duration
	InitiallyIndexed bool
	SkipStartupSync  bool
	Logf             func(format string, args ...any)
}

// Server wraps the official MCP server with a live search engine and background watcher.
type Server struct {
	engine    *search.Engine
	cleanRoot string
	opts      Options
	mcpSrv    *sdkmcp.Server

	readyCh   chan struct{}
	readyOnce sync.Once

	stateMu       sync.Mutex
	readyErr      error
	indexing      bool
	watcherActive bool

	syncMu sync.Mutex
}

// New constructs a configured Heuresis MCP server.
func New(engine *search.Engine, opts Options) (*Server, error) {
	if engine == nil {
		return nil, errors.New("mcp server engine is nil")
	}
	if opts.WorkspaceRoot == "" {
		return nil, errors.New("mcp server workspace root is empty")
	}
	cleanRoot, err := filepath.Abs(opts.WorkspaceRoot)
	if err != nil {
		return nil, fmt.Errorf("resolve workspace root: %w", err)
	}
	if opts.Version == "" {
		opts.Version = DefaultVersion
	}

	s := &Server{
		engine:    engine,
		cleanRoot: cleanRoot,
		opts:      opts,
		readyCh:   make(chan struct{}),
	}
	if opts.InitiallyIndexed || opts.SkipStartupSync {
		s.markReady(nil)
	}

	s.mcpSrv = sdkmcp.NewServer(
		&sdkmcp.Implementation{
			Name:    "heuresis",
			Version: opts.Version,
		},
		&sdkmcp.ServerOptions{
			Instructions: "Heuresis provides local AST-aware hybrid code search (BM25 + HNSW + RRF) and structural symbol lookup for this repository.",
		},
	)
	s.registerTools()
	return s, nil
}

// RunStdio serves the MCP protocol over standard input and output.
func (s *Server) RunStdio(ctx context.Context) error {
	return s.Run(ctx, &sdkmcp.StdioTransport{})
}

// Run starts background indexing and watching, then serves MCP over transport until shutdown.
func (s *Server) Run(ctx context.Context, transport sdkmcp.Transport) error {
	bgCtx, bgCancel := context.WithCancel(ctx)
	bgDone := make(chan struct{})

	go func() {
		defer close(bgDone)
		defer s.markReady(nil)
		s.runBackground(bgCtx)
	}()

	runErr := s.mcpSrv.Run(ctx, transport)
	bgCancel()
	<-bgDone

	if runErr != nil && ctx.Err() != nil && errors.Is(runErr, ctx.Err()) {
		return nil
	}
	return runErr
}

// WaitReady blocks until the initial index is queryable or ctx is canceled.
func (s *Server) WaitReady(ctx context.Context) error {
	select {
	case <-s.readyCh:
		s.stateMu.Lock()
		err := s.readyErr
		s.stateMu.Unlock()
		return err
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *Server) markReady(err error) {
	s.readyOnce.Do(func() {
		if err != nil {
			s.stateMu.Lock()
			s.readyErr = err
			s.stateMu.Unlock()
		}
		close(s.readyCh)
	})
}

func (s *Server) runBackground(ctx context.Context) {
	if !s.opts.SkipStartupSync {
		rep, err := s.syncWorkspace(ctx, false)
		if err != nil {
			if ctx.Err() == nil {
				s.logf("startup sync error: %v", err)
			}
			s.markReady(err)
		} else {
			s.logf("startup sync complete: %d files, %d chunks (reused=%d embedded=%d)",
				rep.FilesIndexed, rep.ChunksTotal, rep.ChunksReused, rep.ChunksEmbedded)
			s.markReady(nil)
		}
	}

	if s.opts.DisableWatch || ctx.Err() != nil {
		return
	}

	w, err := watcher.New(s.engine, watcher.Options{
		WorkspaceRoot:    s.cleanRoot,
		DebounceWindow:   s.opts.DebounceWindow,
		DisableDiskFlush: s.opts.DisableDiskFlush,
		OnEvent: func(ev watcher.Event) {
			switch ev.Action {
			case "patched":
				s.logf("patched %s (+%d -%d, %d unchanged)", ev.RelPath, ev.ChunksAdded, ev.ChunksDeleted, ev.ChunksUnchanged)
			case "deleted":
				s.logf("deleted %s (-%d chunks)", ev.RelPath, ev.ChunksDeleted)
			case "flushed":
				s.logf("flushed index (%d bytes)", ev.IndexSizeBytes)
			case "error":
				s.logf("watcher error: %v", ev.Err)
			}
		},
	})
	if err != nil {
		s.logf("watcher init failed: %v", err)
		return
	}

	s.setWatcherActive(true)
	defer s.setWatcherActive(false)

	if err := w.Run(ctx); err != nil && ctx.Err() == nil {
		s.logf("watcher stopped with error: %v", err)
	}
}

func (s *Server) syncWorkspace(ctx context.Context, force bool) (search.IndexReport, error) {
	s.syncMu.Lock()
	defer s.syncMu.Unlock()

	s.setIndexing(true)
	defer s.setIndexing(false)

	rep, err := s.engine.IndexWorkspace(ctx, force)
	if err != nil {
		return search.IndexReport{}, err
	}
	if !s.opts.DisableDiskFlush && (rep.Changed || !store.Exists(s.cleanRoot)) {
		if _, saveErr := store.SaveEngine(s.cleanRoot, s.engine); saveErr != nil {
			return rep, fmt.Errorf("save index: %w", saveErr)
		}
	}
	return rep, nil
}

func (s *Server) runtimeState() (indexing bool, watcherActive bool) {
	s.stateMu.Lock()
	defer s.stateMu.Unlock()
	return s.indexing, s.watcherActive
}

func (s *Server) setIndexing(v bool) {
	s.stateMu.Lock()
	s.indexing = v
	s.stateMu.Unlock()
}

func (s *Server) setWatcherActive(v bool) {
	s.stateMu.Lock()
	s.watcherActive = v
	s.stateMu.Unlock()
}

func (s *Server) logf(format string, args ...any) {
	if s.opts.Logf != nil {
		s.opts.Logf(format, args...)
	}
}
