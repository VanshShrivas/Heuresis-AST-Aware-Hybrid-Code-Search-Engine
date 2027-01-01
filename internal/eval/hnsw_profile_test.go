package eval_test

import (
	"strings"
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/eval"
)

func TestProfileHNSWAndMarkdownReport(t *testing.T) {
	prof := eval.ProfileHNSW(eval.HNSWProfileConfig{
		NumVectors:     1000,
		Dim:            64,
		Clusters:       15,
		NumQueries:     40,
		EfSearchValues: []int{16, 64},
		Seed:           42,
	})

	if prof.NumVectors != 1000 || prof.Dim != 64 || len(prof.Points) != 2 {
		t.Fatalf("unexpected profile metadata: %+v", prof)
	}
	if prof.BuildVecsPerSec <= 0 || prof.BruteForce.Samples != 40 {
		t.Fatalf("expected positive build throughput and brute-force timings: %+v", prof)
	}

	p64 := prof.Points[1]
	if p64.EfSearch != 64 || p64.RecallAt10 < 0.90 {
		t.Fatalf("expected efSearch=64 Recall@10 >= 0.90, got %+v", p64)
	}
	if p64.Latency.P50Ms > p64.Latency.P95Ms || p64.Latency.P95Ms > p64.Latency.P99Ms {
		t.Fatalf("invalid latency percentile ordering: %+v", p64.Latency)
	}

	suite := eval.NewSuiteReport()
	suite.HNSWProfile = &prof
	md := eval.FormatSuiteMarkdown(suite)
	for _, want := range []string{"# Heuresis Evaluation & Benchmark Report", "## HNSW Scaling, Recall & Memory Profile", "| efSearch |"} {
		if !strings.Contains(md, want) {
			t.Fatalf("missing expected section %q in markdown report:\n%s", want, md)
		}
	}
}
