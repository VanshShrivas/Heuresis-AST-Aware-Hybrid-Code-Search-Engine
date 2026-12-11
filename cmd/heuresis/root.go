package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"github.com/heuresis/heuresis/internal/embed"
	"github.com/heuresis/heuresis/internal/store"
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
	)

	return root
}

func (o *globalOpts) newEmbedder() *embed.OllamaClient {
	return embed.NewOllamaClient(embed.OllamaOptions{
		BaseURL: o.ollamaURL,
		Model:   o.model,
	})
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

// findIndexedWorkspace walks upward from startDir looking for .heuresis/index.bin (like git finds .git/).
func findIndexedWorkspace(startDir string) (string, bool) {
	dir, err := filepath.Abs(startDir)
	if err != nil {
		return startDir, false
	}
	for {
		if store.Exists(dir) {
			return dir, true
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return startDir, false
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
