package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/spf13/cobra"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/eval"
)

func newBenchCmd(opts *globalOpts) *cobra.Command {
	var (
		useMock    bool
		includeSel bool
		skipHNSW   bool
		numVecs    int
		dim        int
		numQueries int
		reportPath string
		asJSON     bool
	)

	cmd := &cobra.Command{
		Use:   "bench [path]",
		Short: "Run retrieval quality ablations and HNSW latency/memory benchmarks",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if !skipHNSW {
				if numVecs <= 0 {
					return fmt.Errorf("--vectors must be > 0, got %d", numVecs)
				}
				if dim <= 0 {
					return fmt.Errorf("--dim must be > 0, got %d", dim)
				}
				if numQueries <= 0 {
					return fmt.Errorf("--queries must be > 0, got %d", numQueries)
				}
			}

			var emb embed.Embedder
			if useMock {
				emb = embed.NewMockEmbedder(128)
			} else {
				emb = opts.newEmbedder()
			}

			suite := eval.NewSuiteReport()

			// 1. Embedded polyglot corpus evaluation (AST vs naive 40-line baseline).
			corpus := eval.DefaultPolyglotCorpus()
			tmpDir, err := os.MkdirTemp("", "heuresis-eval-*")
			if err != nil {
				return fmt.Errorf("create eval temp dir: %w", err)
			}
			defer os.RemoveAll(tmpDir)

			if err := corpus.Materialize(tmpDir); err != nil {
				return fmt.Errorf("materialize eval corpus: %w", err)
			}
			polyRep, err := eval.RunRetrievalEval(cmd.Context(), corpus.Name, tmpDir, corpus.Queries, emb)
			if err != nil {
				return err
			}
			suite.RetrievalRuns = append(suite.RetrievalRuns, polyRep)

			// 2. Optional self-repo evaluation targeting the Heuresis codebase.
			if includeSel {
				repoPath, err := resolveWorkspace(args)
				if err != nil {
					return err
				}
				if _, statErr := os.Stat(filepath.Join(repoPath, "internal", "hnsw", "graph.go")); statErr != nil {
					return fmt.Errorf("--self requires the Heuresis repository root (missing internal/hnsw/graph.go under %s)", repoPath)
				}
				selfRep, err := eval.RunRetrievalEval(cmd.Context(), "heuresis-self", repoPath, eval.SelfRepoQueries(), emb)
				if err != nil {
					return err
				}
				suite.RetrievalRuns = append(suite.RetrievalRuns, selfRep)
			}

			// 3. Synthetic HNSW scaling, recall, and live heap profile.
			if !skipHNSW {
				prof := eval.ProfileHNSW(eval.HNSWProfileConfig{
					NumVectors: numVecs,
					Dim:        dim,
					NumQueries: numQueries,
				})
				suite.HNSWProfile = &prof
			}

			if reportPath != "" {
				md := eval.FormatSuiteMarkdown(suite)
				if err := os.WriteFile(reportPath, []byte(md), 0o644); err != nil {
					return fmt.Errorf("write markdown report: %w", err)
				}
			}

			out := cmd.OutOrStdout()
			if asJSON {
				enc := json.NewEncoder(out)
				enc.SetIndent("", "  ")
				return enc.Encode(suite)
			}

			printBenchReport(out, suite, reportPath)
			return nil
		},
	}

	cmd.Flags().BoolVar(&useMock, "mock", false, "Use deterministic offline mock embedder instead of Ollama")
	cmd.Flags().BoolVar(&includeSel, "self", false, "Also evaluate the labeled self-repo query suite against [path]")
	cmd.Flags().BoolVar(&skipHNSW, "skip-hnsw", false, "Skip synthetic HNSW scaling and memory profile")
	cmd.Flags().IntVar(&numVecs, "vectors", 3000, "Vector count for synthetic HNSW scaling profile")
	cmd.Flags().IntVar(&dim, "dim", 256, "Vector dimension for synthetic HNSW scaling profile")
	cmd.Flags().IntVar(&numQueries, "queries", 80, "Query count for synthetic HNSW scaling profile")
	cmd.Flags().StringVar(&reportPath, "report", "", "Write a Markdown benchmark report to this path")
	cmd.Flags().BoolVar(&asJSON, "json", false, "Output benchmark report as JSON")
	return cmd
}

func printBenchReport(w io.Writer, r eval.SuiteReport, reportPath string) {
	fmt.Fprintf(w, "\n%s (%s %s/%s, %d CPUs)\n", styleBold("Heuresis Benchmark Suite"), r.GoVersion, r.GOOS, r.GOARCH, r.NumCPU)

	for _, run := range r.RetrievalRuns {
		fmt.Fprintf(w, "\n%s %s (%s, %d AST chunks vs %d naive chunks)\n",
			styleCyan("Retrieval:"), styleBold(run.CorpusName), run.EmbeddingModel, run.ASTChunks, run.NaiveChunks)
		fmt.Fprintf(w, "  %-16s %7s %7s %7s %7s %7s %9s\n", "Strategy", "R@1", "R@5", "R@10", "MRR@10", "nDCG@10", "P50(ms)")
		for _, s := range run.Strategies {
			if s.Skipped {
				fmt.Fprintf(w, "  %-16s %s\n", s.Strategy, styleYellow("skipped ("+s.SkipReason+")"))
				continue
			}
			fmt.Fprintf(w, "  %-16s %7.3f %7.3f %7.3f %7.3f %7.3f %9.3f\n",
				s.Strategy, s.RecallAt1, s.RecallAt5, s.RecallAt10, s.MRRAt10, s.NDCGAt10, s.Latency.P50Ms)
		}
	}

	if r.HNSWProfile != nil {
		p := r.HNSWProfile
		fmt.Fprintf(w, "\n%s %d vectors x %dd (%d queries)\n", styleCyan("HNSW Profile:"), p.NumVectors, p.Dim, p.NumQueries)
		fmt.Fprintf(w, "  Build: %.1fms (%.0f vecs/s) | Heap: %s (%.0f B/vec) | Brute-Force P50: %.3fms\n",
			p.BuildMs, p.BuildVecsPerSec, formatBytes(int64(p.HeapBytes)), p.BytesPerVector, p.BruteForce.P50Ms)
		fmt.Fprintf(w, "  %8s %7s %7s %9s %9s %9s\n", "efSearch", "R@5", "R@10", "P50(ms)", "P95(ms)", "Speedup")
		for _, pt := range p.Points {
			fmt.Fprintf(w, "  %8d %7.3f %7.3f %9.3f %9.3f %8.2fx\n",
				pt.EfSearch, pt.RecallAt5, pt.RecallAt10, pt.Latency.P50Ms, pt.Latency.P95Ms, pt.SpeedupVsBruteForce)
		}
	}

	if reportPath != "" {
		fmt.Fprintf(w, "\n%s Wrote Markdown report to %s\n", styleGreen("✓"), styleCyan(reportPath))
	}
	fmt.Fprintln(w)
}
