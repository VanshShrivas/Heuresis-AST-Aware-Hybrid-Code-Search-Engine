package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/spf13/cobra"
)

func newSetupCmd(opts *globalOpts) *cobra.Command {
	return &cobra.Command{
		Use:   "setup",
		Short: "Interactive one-time setup for local Ollama semantic embeddings",
		RunE: func(cmd *cobra.Command, args []string) error {
			return runSetup(cmd.Context(), cmd.InOrStdin(), cmd.OutOrStdout(), opts)
		},
	}
}

func runSetup(ctx context.Context, in io.Reader, out io.Writer, opts *globalOpts) error {
	embedder := opts.newEmbedder()
	modelName := embedder.ModelName()
	reader := bufio.NewReader(in)

	fmt.Fprintf(out, "\n%s\n%s\n", styleBold("Heuresis Setup — Local Semantic Search"), styleDim("──────────────────────────────────────"))

	// Step 1: Check Ollama binary / service.
	fmt.Fprintf(out, "%s Checking Ollama runtime... ", styleCyan("[1/2]"))
	ollamaPath, lookErr := findOllamaBinary()
	if lookErr == nil {
		fmt.Fprintln(out, styleGreen("✓ installed"))
	} else {
		fmt.Fprintln(out, styleYellow("not found"))
		if !promptYesNo(reader, out, "      Enable hybrid semantic search by installing Ollama? [Y/n]: ") {
			fmt.Fprintf(out, "\n%s Skipped Ollama. Heuresis works right away in %s (BM25) mode.\n", styleYellow("!"), styleYellow("lexical"))
			fmt.Fprintf(out, "  Run %s anytime to enable semantic search later.\n\n", styleBold("heuresis setup"))
			return nil
		}
		if err := installOllama(ctx, out); err != nil {
			fmt.Fprintf(out, "      %s Auto-install failed: %v\n", styleRed("✗"), err)
			fmt.Fprintf(out, "      Install manually from https://ollama.com/download then re-run %s.\n\n", styleBold("heuresis setup"))
			return nil
		}
		fmt.Fprintf(out, "      %s Ollama installed\n", styleGreen("✓"))
		ollamaPath, lookErr = findOllamaBinary()
		if lookErr != nil {
			fmt.Fprintf(out, "\n%s Open a new terminal so PATH refreshes, then re-run %s to pull %s.\n\n", styleYellow("!"), styleBold("heuresis setup"), styleBold(modelName))
			return nil
		}
	}

	// Step 2: Check / pull embedding model.
	fmt.Fprintf(out, "\n%s Checking model %s... ", styleCyan("[2/2]"), styleBold(modelName))
	if hasOllamaModel(ctx, ollamaPath, modelName) {
		fmt.Fprintln(out, styleGreen("✓ ready"))
	} else {
		fmt.Fprintln(out, styleYellow("not pulled"))
		msg := fmt.Sprintf("      Download %s (one-time local download)? [Y/n]: ", modelName)
		if !promptYesNo(reader, out, msg) {
			fmt.Fprintf(out, "\n%s Skipped model download. Run %s when ready.\n\n", styleYellow("!"), styleBold("ollama pull "+modelName))
			return nil
		}
		pullCmd := exec.CommandContext(ctx, ollamaPath, "pull", modelName)
		pullCmd.Stdout = out
		pullCmd.Stderr = out
		if err := pullCmd.Run(); err != nil {
			return fmt.Errorf("ollama pull %s failed: %w", modelName, err)
		}
		fmt.Fprintf(out, "      %s Model ready\n", styleGreen("✓"))
	}

	if !embedder.Available(ctx) {
		fmt.Fprintf(out, "\n%s Ollama daemon is not responding yet — start the Ollama app or run %s.\n", styleYellow("!"), styleBold("ollama serve"))
	}
	fmt.Fprintf(out, "\n%s Setup complete! Hybrid mode (%s) is ready across all repositories.\n", styleGreen("✓"), styleGreen("BM25 + HNSW"))
	fmt.Fprintf(out, "  Next: cd into any repo and run %s\n\n", styleBold("heuresis index"))
	return nil
}

func promptYesNo(r *bufio.Reader, out io.Writer, prompt string) bool {
	fmt.Fprint(out, prompt)
	line, err := r.ReadString('\n')
	if err != nil && len(line) == 0 {
		return false
	}
	ans := strings.ToLower(strings.TrimSpace(line))
	return ans == "" || ans == "y" || ans == "yes"
}

func installOllama(ctx context.Context, out io.Writer) error {
	var c *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		fmt.Fprintln(out, "      Running: winget install -e --id Ollama.Ollama")
		c = exec.CommandContext(ctx, "winget", "install", "-e", "--id", "Ollama.Ollama", "--accept-package-agreements", "--accept-source-agreements")
	case "darwin":
		fmt.Fprintln(out, "      Running: brew install ollama")
		c = exec.CommandContext(ctx, "brew", "install", "ollama")
	default:
		fmt.Fprintln(out, "      Running: curl -fsSL https://ollama.com/install.sh | sh")
		c = exec.CommandContext(ctx, "sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh")
	}
	c.Stdout = out
	c.Stderr = out
	return c.Run()
}

func hasOllamaModel(ctx context.Context, ollamaPath, modelName string) bool {
	out, err := exec.CommandContext(ctx, ollamaPath, "list").Output()
	if err != nil {
		return false
	}
	for _, line := range strings.Split(string(out), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		name := fields[0]
		if name == modelName || strings.TrimSuffix(name, ":latest") == modelName {
			return true
		}
	}
	return false
}

func findOllamaBinary() (string, error) {
	if p, err := exec.LookPath("ollama"); err == nil {
		return p, nil
	}
	if runtime.GOOS == "windows" {
		if localAppData := os.Getenv("LOCALAPPDATA"); localAppData != "" {
			candidate := filepath.Join(localAppData, "Programs", "Ollama", "ollama.exe")
			if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
				return candidate, nil
			}
		}
	}
	return "", exec.ErrNotFound
}
