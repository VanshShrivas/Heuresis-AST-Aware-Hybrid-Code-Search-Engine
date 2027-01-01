package eval_test

import (
	"math"
	"testing"
	"time"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/eval"
)

func almostEqual(a, b, eps float64) bool {
	return math.Abs(a-b) <= eps
}

func TestIRMetricsExactAndEdgeCases(t *testing.T) {
	// Empty and non-positive k boundaries.
	if got := eval.RecallAtK(nil, 2, 5); got != 0 {
		t.Fatalf("RecallAtK(nil) = %v, want 0", got)
	}
	if got := eval.RecallAtK([]int{2, 1}, 0, 5); got != 0 {
		t.Fatalf("RecallAtK(totalRelevant=0) = %v, want 0", got)
	}
	if got := eval.MRRAtK([]int{0, 0, 2}, 2); got != 0 {
		t.Fatalf("MRRAtK outside k = %v, want 0", got)
	}
	if got := eval.NDCGAtK([]int{0, 0}, []int{0, 0}, 5); got != 0 {
		t.Fatalf("NDCGAtK zero ideal = %v, want 0", got)
	}

	// Recall@K clamps to 1.0 and respects k cutoff.
	rels := []int{0, 2, 0, 1, 0}
	if got := eval.RecallAtK(rels, 2, 1); !almostEqual(got, 0.0, 1e-9) {
		t.Fatalf("Recall@1 = %v, want 0", got)
	}
	if got := eval.RecallAtK(rels, 2, 3); !almostEqual(got, 0.5, 1e-9) {
		t.Fatalf("Recall@3 = %v, want 0.5", got)
	}
	if got := eval.RecallAtK(rels, 2, 5); !almostEqual(got, 1.0, 1e-9) {
		t.Fatalf("Recall@5 = %v, want 1.0", got)
	}

	// MRR@10 when first hit is at rank 2 -> 0.5.
	if got := eval.MRRAtK(rels, 10); !almostEqual(got, 0.5, 1e-9) {
		t.Fatalf("MRR@10 = %v, want 0.5", got)
	}

	// Perfect ordering achieves nDCG == 1.0.
	if got := eval.NDCGAtK([]int{2, 1, 0}, []int{1, 2}, 10); !almostEqual(got, 1.0, 1e-9) {
		t.Fatalf("perfect nDCG = %v, want 1.0", got)
	}

	// Suboptimal ordering [1, 2] vs ideal [2, 1]:
	// DCG = (2^1-1)/log2(2) + (2^2-1)/log2(3) = 1 + 3/log2(3)
	// IDCG = 3/1 + 1/log2(3)
	wantNDCG := (1.0 + 3.0/math.Log2(3)) / (3.0 + 1.0/math.Log2(3))
	if got := eval.NDCGAtK([]int{1, 2}, []int{2, 1}, 2); !almostEqual(got, wantNDCG, 1e-9) {
		t.Fatalf("nDCG([1,2]) = %v, want %v", got, wantNDCG)
	}
}

func TestSummarizeLatenciesPercentiles(t *testing.T) {
	if got := eval.SummarizeLatencies(nil); got.Samples != 0 || got.MeanMs != 0 {
		t.Fatalf("empty summary = %+v", got)
	}

	// Unsorted 1ms..100ms samples: verify input is not mutated and percentiles are exact.
	samples := make([]time.Duration, 100)
	for i := 0; i < 100; i++ {
		samples[i] = time.Duration(100-i) * time.Millisecond
	}
	firstBefore := samples[0]

	s := eval.SummarizeLatencies(samples)
	if samples[0] != firstBefore {
		t.Fatal("SummarizeLatencies mutated caller slice")
	}
	if s.Samples != 100 || !almostEqual(s.MeanMs, 50.5, 1e-6) {
		t.Fatalf("unexpected mean/samples: %+v", s)
	}
	if !almostEqual(s.P50Ms, 50.0, 1e-6) || !almostEqual(s.P95Ms, 95.0, 1e-6) || !almostEqual(s.P99Ms, 99.0, 1e-6) {
		t.Fatalf("unexpected percentiles: %+v", s)
	}
}
