package main

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/watcher"
)

func newIndexCmd(opts *globalOpts) *cobra.Command {
	var force bool

	cmd := &cobra.Command{
		Use:   "index [path]",
		Short: "Index a repository into .heuresis/index.bin",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			workspace, err := resolveWorkspace(args)
			if err != nil {
				return err
			}

			out := cmd.OutOrStdout()
			prog := newProgressRenderer(out)
			cfg := search.EngineConfig{
				WorkspacePath: workspace,
				OnProgress:    prog.Update,
			}
			var (
				eng          *search.Engine
				existingSize int64
			)
			if !force && store.Exists(workspace) {
				loaded, size, loadErr := opts.loadIndexedEngine(workspace, cfg)
				if loadErr == nil {
					eng = loaded
					existingSize = size
				} else {
					fmt.Fprintf(out, "%s Existing index could not be loaded (%v) — rebuilding from scratch.\n", styleYellow("!"), loadErr)
				}
			}
			if eng == nil {
				eng = search.NewEngine(opts.newEmbedder(), cfg)
			}

			rep, err := eng.IndexWorkspace(cmd.Context(), force)
			prog.Finish()
			if err != nil {
				return err
			}

			sizeBytes := existingSize
			if rep.Changed || existingSize == 0 || !store.Exists(workspace) {
				sizeBytes, err = store.SaveEngine(workspace, eng)
				if err != nil {
					return err
				}
			}

			if rep.EmbeddingOffline {
				fmt.Fprintf(out, "\n%s Ollama not reachable — indexed in %s (BM25) mode.\n", styleYellow("!"), styleYellow("lexical"))
				fmt.Fprintf(out, "  Run %s to enable hybrid semantic search.\n", styleBold("heuresis setup"))
			}

			st := eng.Stats()
			modeLabel := styleGreen(string(st.ActiveMode))
			if st.ActiveMode == model.ModeLexical {
				modeLabel = styleYellow(string(st.ActiveMode))
			}

			fmt.Fprintf(out, "\n%s Indexed %s in %s\n", styleGreen("✓"), styleCyan(workspace), rep.Elapsed.Round(time.Millisecond))
			fmt.Fprintf(out, "  %s %d\n", dimLabel("Files", 12), rep.FilesIndexed)
			fmt.Fprintf(out, "  %s %d total (%d reused, %d embedded)\n", dimLabel("Chunks", 12), rep.ChunksTotal, rep.ChunksReused, rep.ChunksEmbedded)
			if st.ActiveMode == model.ModeHybrid && st.EmbeddingDim > 0 {
				fmt.Fprintf(out, "  %s %s (%s, %dd)\n", dimLabel("Mode", 12), modeLabel, st.EmbeddingModel, st.EmbeddingDim)
			} else {
				fmt.Fprintf(out, "  %s %s\n", dimLabel("Mode", 12), modeLabel)
			}
			fmt.Fprintf(out, "  %s .heuresis/index.bin (%s)\n", dimLabel("Index file", 12), formatBytes(sizeBytes))

			if !hasHeuresisIgnored(workspace) {
				fmt.Fprintf(out, "\n%s Tip: add %s to your %s file.\n", styleYellow("!"), styleBold(".heuresis/"), styleCyan(".gitignore"))
			}
			fmt.Fprintln(out)
			return nil
		},
	}

	cmd.Flags().BoolVarP(&force, "force", "f", false, "Force full re-index without reusing cached vectors")
	return cmd
}

func newSearchCmd(opts *globalOpts) *cobra.Command {
	var (
		workspacePath string
		modeRaw       string
		topK          int
		lang          string
		prefix        string
		fileGlob      string
		kind          string
		maxLines      int
		asJSON        bool
	)

	cmd := &cobra.Command{
		Use:   "search <query>",
		Short: "Hybrid (BM25 + HNSW) semantic and lexical code search",
		Args:  cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			query := strings.Join(args, " ")
			mode, err := model.ParseSearchMode(modeRaw)
			if err != nil {
				return err
			}
			parsedKind, err := parseSymbolKind(kind)
			if err != nil {
				return err
			}
			parsedLang, err := parseLanguageFilter(lang)
			if err != nil {
				return err
			}

			workspace, err := findIndexedWorkspace(workspacePath)
			if err != nil {
				return err
			}

			eng, _, err := opts.loadIndexedEngine(workspace, search.EngineConfig{WorkspacePath: workspace})
			if err != nil {
				return fmt.Errorf("load index: %w", err)
			}

			filter := model.SearchFilter{
				Language:   parsedLang,
				PathPrefix: prefix,
				FileGlob:   fileGlob,
				SymbolKind: parsedKind,
			}

			start := time.Now()
			results, effectiveMode, err := eng.Search(cmd.Context(), query, topK, mode, filter)
			elapsed := time.Since(start)
			if err != nil {
				return err
			}

			out := cmd.OutOrStdout()
			if asJSON {
				enc := json.NewEncoder(out)
				enc.SetIndent("", "  ")
				return enc.Encode(map[string]any{
					"query":      query,
					"mode":       effectiveMode,
					"elapsed_ms": float64(elapsed.Microseconds()) / 1000.0,
					"results":    results,
				})
			}

			if mode == model.ModeHybrid && effectiveMode == model.ModeLexical {
				fmt.Fprintf(out, "%s Fallback to %s (BM25) mode — Ollama offline or no vectors indexed.\n", styleYellow("!"), styleYellow("lexical"))
			}
			printSearchResults(out, results, effectiveMode, elapsed, maxLines)
			return nil
		},
	}

	cmd.Flags().StringVarP(&workspacePath, "path", "p", ".", "Workspace directory (auto-discovers parent .heuresis/)")
	cmd.Flags().StringVarP(&modeRaw, "mode", "m", "hybrid", "Search mode: hybrid, lexical, or semantic")
	cmd.Flags().IntVarP(&topK, "top", "k", 5, "Maximum number of results to return")
	cmd.Flags().StringVar(&lang, "lang", "", "Filter by language (go, python, typescript, javascript, cpp)")
	cmd.Flags().StringVar(&prefix, "prefix", "", "Filter by relative path prefix (e.g. internal/hnsw)")
	cmd.Flags().StringVar(&fileGlob, "glob", "", "Filter by file glob (e.g. *_test.go)")
	cmd.Flags().StringVar(&kind, "kind", "", "Filter by symbol kind (function, method, class, struct, interface, type, block)")
	cmd.Flags().IntVar(&maxLines, "lines", 12, "Max code snippet lines shown per match")
	cmd.Flags().BoolVar(&asJSON, "json", false, "Output results as JSON")
	return cmd
}

func newWatchCmd(opts *globalOpts) *cobra.Command {
	var debounce time.Duration

	cmd := &cobra.Command{
		Use:   "watch [path]",
		Short: "Watch a repository for live incremental index updates",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			workspace, err := resolveWorkspace(args)
			if err != nil {
				return err
			}

			out := cmd.OutOrStdout()
			cfg := search.EngineConfig{WorkspacePath: workspace}

			var eng *search.Engine
			if store.Exists(workspace) {
				loadStart := time.Now()
				loaded, size, loadErr := opts.loadIndexedEngine(workspace, cfg)
				if loadErr == nil {
					eng = loaded
					st := eng.Stats()
					fmt.Fprintf(out, "%s Loaded .heuresis/index.bin (%d chunks, %s) in %s\n",
						styleGreen("✓"), st.ActiveChunks, formatBytes(size), time.Since(loadStart).Round(100*time.Microsecond))
				} else {
					fmt.Fprintf(out, "%s Existing index could not be loaded (%v) — rebuilding from scratch.\n", styleYellow("!"), loadErr)
				}
			}
			if eng == nil {
				eng = search.NewEngine(opts.newEmbedder(), cfg)
			}

			// Reconcile any edits made while closed (e.g. crash before rename or git pull).
			fmt.Fprintf(out, "  %s ", styleDim("Startup catch-up sync..."))
			rep, err := eng.IndexWorkspace(cmd.Context(), false)
			if err != nil {
				return err
			}
			if rep.Changed || !store.Exists(workspace) {
				if _, saveErr := store.SaveEngine(workspace, eng); saveErr != nil {
					return fmt.Errorf("save index: %w", saveErr)
				}
				fmt.Fprintf(out, "%s (%d chunks, %d embedded in %s)\n",
					styleGreen("updated"), rep.ChunksTotal, rep.ChunksEmbedded, rep.Elapsed.Round(time.Millisecond))
			} else {
				fmt.Fprintf(out, "%s (%d chunks)\n", styleGreen("up to date"), rep.ChunksTotal)
			}

			w, err := watcher.New(eng, watcher.Options{
				WorkspaceRoot:  workspace,
				DebounceWindow: debounce,
				OnEvent: func(ev watcher.Event) {
					ts := styleDim(time.Now().Format("[15:04:05]"))
					switch ev.Action {
					case "patched":
						fmt.Fprintf(out, "%s %s  %s  (+%d -%d, %d unchanged)  %s\n",
							ts, styleGreen("patched"), styleCyan(ev.RelPath),
							ev.ChunksAdded, ev.ChunksDeleted, ev.ChunksUnchanged,
							styleDim(ev.Elapsed.Round(time.Millisecond).String()))
					case "deleted":
						fmt.Fprintf(out, "%s %s  %s  (-%d chunks)\n",
							ts, styleRed("deleted"), styleCyan(ev.RelPath), ev.ChunksDeleted)
					case "flushed":
						fmt.Fprintf(out, "%s %s  .heuresis/index.bin (%s)  %s\n",
							ts, styleYellow("flushed"), formatBytes(ev.IndexSizeBytes),
							styleDim(ev.Elapsed.Round(time.Millisecond).String()))
					case "error":
						fmt.Fprintf(out, "%s %s    %v\n", ts, styleRed("error"), ev.Err)
					}
				},
			})
			if err != nil {
				return err
			}

			fmt.Fprintf(out, "%s Watching %s (debounce %s) — press %s to stop.\n\n",
				styleCyan("●"), styleBold(workspace), debounce, styleBold("Ctrl+C"))

			if err := w.Run(cmd.Context()); err != nil {
				return err
			}
			fmt.Fprintf(out, "\n%s Stopped watcher cleanly.\n", styleGreen("✓"))
			return nil
		},
	}

	cmd.Flags().DurationVar(&debounce, "debounce", watcher.DefaultDebounceWindow, "Per-file save debounce window")
	return cmd
}

func newStatsCmd(opts *globalOpts) *cobra.Command {
	var asJSON bool

	cmd := &cobra.Command{
		Use:   "stats [path]",
		Short: "Show index health, chunk counts, mode, and disk size",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			startDir := "."
			if len(args) > 0 {
				startDir = args[0]
			}
			workspace, err := findIndexedWorkspace(startDir)
			if err != nil {
				return err
			}

			eng, _, err := opts.loadIndexedEngine(workspace, search.EngineConfig{WorkspacePath: workspace})
			if err != nil {
				return fmt.Errorf("load index: %w", err)
			}

			st := eng.Stats()
			out := cmd.OutOrStdout()
			if asJSON {
				enc := json.NewEncoder(out)
				enc.SetIndent("", "  ")
				return enc.Encode(st)
			}
			printStatsTable(out, st)
			return nil
		},
	}

	cmd.Flags().BoolVar(&asJSON, "json", false, "Output stats as JSON")
	return cmd
}

func parseSymbolKind(raw string) (model.SymbolKind, error) {
	cleaned := strings.ToLower(strings.TrimSpace(raw))
	if cleaned == "" {
		return "", nil
	}
	switch model.SymbolKind(cleaned) {
	case model.KindFunction, model.KindMethod, model.KindClass, model.KindStruct, model.KindInterface, model.KindType, model.KindBlock:
		return model.SymbolKind(cleaned), nil
	default:
		return "", fmt.Errorf("invalid symbol kind %q: expected function, method, class, struct, interface, type, or block", raw)
	}
}

func parseLanguageFilter(raw string) (string, error) {
	cleaned := strings.ToLower(strings.TrimSpace(raw))
	switch cleaned {
	case "":
		return "", nil
	case "go", "golang":
		return "go", nil
	case "python", "py":
		return "python", nil
	case "typescript", "ts", "tsx":
		return "typescript", nil
	case "javascript", "js", "jsx":
		return "javascript", nil
	case "cpp", "c++", "cxx":
		return "cpp", nil
	default:
		return "", fmt.Errorf("unsupported language %q: expected go, python, typescript, javascript, or cpp", raw)
	}
}
