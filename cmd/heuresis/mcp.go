package main

import (
	"fmt"
	"io"
	"os"
	"sync"
	"time"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/spf13/cobra"

	heuresismcp "github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/mcp"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/watcher"
)

type nopWriteCloser struct{ io.Writer }

func (nopWriteCloser) Close() error { return nil }

func newServeMCPCmd(opts *globalOpts) *cobra.Command {
	var (
		noWatch  bool
		debounce time.Duration
		verbose  bool
	)

	cmd := &cobra.Command{
		Use:   "serve-mcp [path]",
		Short: "Run a native stdio MCP server for AI coding agents",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			workspace, err := resolveWorkspace(args)
			if err != nil {
				return err
			}
			// Walk upward if invoked inside a subdirectory of an already-indexed repository.
			if discovered, findErr := findIndexedWorkspace(workspace); findErr == nil {
				workspace = discovered
			}

			errOut := cmd.ErrOrStderr()
			var logMu sync.Mutex
			logf := func(format string, a ...any) {
				if verbose {
					logMu.Lock()
					fmt.Fprintf(errOut, "[heuresis-mcp] "+format+"\n", a...)
					logMu.Unlock()
				}
			}

			cfg := search.EngineConfig{WorkspacePath: workspace}
			var (
				eng              *search.Engine
				initiallyIndexed bool
			)
			if store.Exists(workspace) {
				loaded, size, loadErr := opts.loadIndexedEngine(workspace, cfg)
				if loadErr == nil {
					eng = loaded
					initiallyIndexed = true
					logf("loaded index.bin (%d bytes) for %s", size, workspace)
				} else {
					fmt.Fprintf(errOut, "[heuresis-mcp] warning: existing index could not be loaded (%v); rebuilding in background\n", loadErr)
				}
			}
			if eng == nil {
				eng = search.NewEngine(opts.newEmbedder(), cfg)
			}

			srv, err := heuresismcp.New(eng, heuresismcp.Options{
				WorkspaceRoot:    workspace,
				DisableWatch:     noWatch,
				DebounceWindow:   debounce,
				InitiallyIndexed: initiallyIndexed,
				Logf:             logf,
			})
			if err != nil {
				return err
			}

			var transport sdkmcp.Transport
			if cmd.InOrStdin() == os.Stdin && cmd.OutOrStdout() == os.Stdout {
				transport = &sdkmcp.StdioTransport{}
			} else {
				inR := cmd.InOrStdin()
				rc, ok := inR.(io.ReadCloser)
				if !ok {
					rc = io.NopCloser(inR)
				}
				outW := cmd.OutOrStdout()
				wc, ok := outW.(io.WriteCloser)
				if !ok {
					wc = nopWriteCloser{Writer: outW}
				}
				transport = &sdkmcp.IOTransport{Reader: rc, Writer: wc}
			}

			logf("serving MCP over stdio for %s (watch=%t)", workspace, !noWatch)
			return srv.Run(cmd.Context(), transport)
		},
	}

	cmd.Flags().BoolVar(&noWatch, "no-watch", false, "Disable background file watcher")
	cmd.Flags().DurationVar(&debounce, "debounce", watcher.DefaultDebounceWindow, "Per-file save debounce window")
	cmd.Flags().BoolVar(&verbose, "verbose", false, "Write diagnostic logs to stderr")
	return cmd
}
