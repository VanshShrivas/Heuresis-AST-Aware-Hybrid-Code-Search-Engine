package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
)

type globalOpts struct {
	model     string
	ollamaURL string
	noColor   bool
}

func newRootCmd() *cobra.Command {
	var opts globalOpts

	root := &cobra.Command{
		Use:           "heuresis",
		Short:         "Local AST-aware hybrid code search engine & MCP server",
		SilenceUsage:  true,
		SilenceErrors: true,
		PersistentPreRun: func(cmd *cobra.Command, args []string) {
			initColor(opts.noColor)
		},
		RunE: func(cmd *cobra.Command, args []string) error {
			fmt.Fprint(cmd.OutOrStdout(), renderBanner())
			fmt.Fprintln(cmd.OutOrStdout())
			return cmd.Help()
		},
	}

	root.PersistentFlags().StringVar(&opts.model, "model", "", "Ollama embedding model (default: qwen3-embedding:0.6b)")
	root.PersistentFlags().StringVar(&opts.ollamaURL, "ollama-url", "", "Ollama API URL (default: http://localhost:11434)")
	root.PersistentFlags().BoolVar(&opts.noColor, "no-color", false, "Disable ANSI colors")

	root.AddCommand(
		newSetupCmd(&opts),
		newIndexCmd(&opts),
		newSearchCmd(&opts),
		newWatchCmd(&opts),
		newStatsCmd(&opts),
		newServeMCPCmd(&opts),
		newBenchCmd(&opts),
	)

	return root
}

func (o *globalOpts) newEmbedder() *embed.OllamaClient {
	return embed.NewOllamaClient(embed.OllamaOptions{
		BaseURL: o.ollamaURL,
		Model:   o.model,
	})
}

func (o *globalOpts) loadIndexedEngine(workspace string, cfg search.EngineConfig) (*search.Engine, int64, error) {
	if cfg.WorkspacePath == "" {
		cfg.WorkspacePath = workspace
	}
	snap, size, err := store.Load(store.IndexPath(workspace))
	if err != nil {
		return nil, 0, err
	}
	modelName := strings.TrimSpace(o.model)
	if modelName == "" && strings.TrimSpace(os.Getenv("HEURESIS_EMBED_MODEL")) == "" && snap.EmbeddingModel != "" {
		modelName = snap.EmbeddingModel
	}
	embedder := embed.NewOllamaClient(embed.OllamaOptions{
		BaseURL: o.ollamaURL,
		Model:   modelName,
	})
	eng := search.LoadSnapshot(snap, embedder, cfg)
	eng.SetIndexSizeBytes(size)
	return eng, size, nil
}

// resolveWorkspace resolves an optional path argument (defaulting to ".") to an absolute path.
func resolveWorkspace(args []string) (string, error) {
	target := "."
	if len(args) > 0 && strings.TrimSpace(args[0]) != "" {
		target = args[0]
	}
	abs, err := filepath.Abs(target)
	if err != nil {
		return "", fmt.Errorf("resolve path %q: %w", target, err)
	}
	info, err := os.Stat(abs)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return "", fmt.Errorf("%q is not a directory", abs)
	}
	return abs, nil
}

func findIndexedWorkspace(startDir string) (string, error) {
	if strings.TrimSpace(startDir) == "" {
		startDir = "."
	}
	dir, err := filepath.Abs(startDir)
	if err != nil {
		return "", fmt.Errorf("resolve path %q: %w", startDir, err)
	}
	info, err := os.Stat(dir)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return "", fmt.Errorf("%q is not a directory", dir)
	}
	for {
		if store.Exists(dir) {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("no .heuresis/index.bin found for %q (run `heuresis index` in your repository root first)", filepath.Clean(startDir))
		}
		dir = parent
	}
}

// hasHeuresisIgnored checks whether .gitignore already mentions .heuresis.
func hasHeuresisIgnored(workspaceRoot string) bool {
	data, err := os.ReadFile(filepath.Join(workspaceRoot, ".gitignore"))
	if err != nil {
		return false
	}
	for _, line := range strings.Split(string(data), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == ".heuresis" || trimmed == ".heuresis/" || trimmed == "/.heuresis/" {
			return true
		}
	}
	return false
}
