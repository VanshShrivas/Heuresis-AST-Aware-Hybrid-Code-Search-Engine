package eval

import (
	"fmt"
	"runtime"
	"strings"
	"time"
)

// SuiteReport combines retrieval ablations and HNSW scaling profiles for export.
type SuiteReport struct {
	GeneratedAt   string                `json:"generated_at"`
	GoVersion     string                `json:"go_version"`
	GOOS          string                `json:"goos"`
	GOARCH        string                `json:"goarch"`
	NumCPU        int                   `json:"num_cpu"`
	RetrievalRuns []RetrievalEvalReport `json:"retrieval_runs"`
	HNSWProfile   *HNSWProfileReport    `json:"hnsw_profile,omitempty"`
}

// NewSuiteReport initializes a SuiteReport populated with current runtime metadata.
func NewSuiteReport() SuiteReport {
	return SuiteReport{
		GeneratedAt: time.Now().UTC().Format(time.RFC3339),
		GoVersion:   runtime.Version(),
		GOOS:        runtime.GOOS,
		GOARCH:      runtime.GOARCH,
		NumCPU:      runtime.NumCPU(),
	}
}

// FormatSuiteMarkdown renders a publishable Markdown benchmark report.
func FormatSuiteMarkdown(r SuiteReport) string {
	var b strings.Builder
	b.WriteString("# Heuresis Evaluation & Benchmark Report\n\n")
	fmt.Fprintf(&b, "- **Generated:** %s\n", r.GeneratedAt)
	fmt.Fprintf(&b, "- **Environment:** %s (%s/%s, %d CPUs)\n\n", r.GoVersion, r.GOOS, r.GOARCH, r.NumCPU)

	for _, run := range r.RetrievalRuns {
		fmt.Fprintf(&b, "## Retrieval Evaluation: `%s`\n\n", run.CorpusName)
		fmt.Fprintf(&b, "- **Embedding Model:** `%s` (offline: `%t`)\n", run.EmbeddingModel, run.EmbeddingOffline)
		fmt.Fprintf(&b, "- **Chunks Indexed:** %d AST chunks vs %d naive 40-line chunks\n\n", run.ASTChunks, run.NaiveChunks)

		b.WriteString("| Strategy | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | P50 (ms) | P95 (ms) |\n")
		b.WriteString("|---|---:|---:|---:|---:|---:|---:|---:|\n")
		for _, s := range run.Strategies {
			if s.Skipped {
				fmt.Fprintf(&b, "| `%s` | skipped | skipped | skipped | skipped | skipped | - | - |\n", s.Strategy)
				continue
			}
			fmt.Fprintf(&b, "| `%s` | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |\n",
				s.Strategy, s.RecallAt1, s.RecallAt5, s.RecallAt10, s.MRRAt10, s.NDCGAt10, s.Latency.P50Ms, s.Latency.P95Ms)
		}
		b.WriteString("\n")
	}

	if r.HNSWProfile != nil {
		p := r.HNSWProfile
		b.WriteString("## HNSW Scaling, Recall & Memory Profile\n\n")
		fmt.Fprintf(&b, "- **Dataset:** %d vectors x %dd (%d queries)\n", p.NumVectors, p.Dim, p.NumQueries)
		fmt.Fprintf(&b, "- **Build Throughput:** %.1f ms (%.0f vecs/sec)\n", p.BuildMs, p.BuildVecsPerSec)
		fmt.Fprintf(&b, "- **Estimated Live Heap:** %.2f MB (%.0f bytes/vector)\n", float64(p.HeapBytes)/(1<<20), p.BytesPerVector)
		fmt.Fprintf(&b, "- **Exact Brute-Force Baseline:** Mean %.3f ms, P50 %.3f ms, P95 %.3f ms\n\n",
			p.BruteForce.MeanMs, p.BruteForce.P50Ms, p.BruteForce.P95Ms)

		b.WriteString("| efSearch | Recall@5 | Recall@10 | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Speedup vs Brute-Force |\n")
		b.WriteString("|---:|---:|---:|---:|---:|---:|---:|---:|\n")
		for _, pt := range p.Points {
			fmt.Fprintf(&b, "| %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.2fx |\n",
				pt.EfSearch, pt.RecallAt5, pt.RecallAt10, pt.Latency.MeanMs, pt.Latency.P50Ms, pt.Latency.P95Ms, pt.Latency.P99Ms, pt.SpeedupVsBruteForce)
		}
		b.WriteString("\n")
	}

	return b.String()
}
