package eval

import (
	"math"
	"sort"
	"time"
)

// LatencySummary captures latency percentiles in milliseconds.
type LatencySummary struct {
	Samples int     `json:"samples"`
	MeanMs  float64 `json:"mean_ms"`
	P50Ms   float64 `json:"p50_ms"`
	P95Ms   float64 `json:"p95_ms"`
	P99Ms   float64 `json:"p99_ms"`
}

// RecallAtK computes the fraction of relevant targets found in the top k results.
// A relevance grade > 0 is treated as relevant.
func RecallAtK(relevances []int, totalRelevant, k int) float64 {
	if totalRelevant <= 0 || k <= 0 || len(relevances) == 0 {
		return 0
	}
	limit := min(k, len(relevances))
	hits := 0
	for i := 0; i < limit; i++ {
		if relevances[i] > 0 {
			hits++
		}
	}
	if hits > totalRelevant {
		hits = totalRelevant
	}
	return float64(hits) / float64(totalRelevant)
}

// MRRAtK computes reciprocal rank (1/rank) of the first relevant result within top k.
func MRRAtK(relevances []int, k int) float64 {
	if k <= 0 || len(relevances) == 0 {
		return 0
	}
	limit := min(k, len(relevances))
	for i := 0; i < limit; i++ {
		if relevances[i] > 0 {
			return 1.0 / float64(i+1)
		}
	}
	return 0
}

// NDCGAtK computes Normalized Discounted Cumulative Gain at rank k using exponential gains.
func NDCGAtK(relevances, idealGrades []int, k int) float64 {
	if k <= 0 || len(relevances) == 0 || len(idealGrades) == 0 {
		return 0
	}
	ideal := make([]int, len(idealGrades))
	copy(ideal, idealGrades)
	sort.Slice(ideal, func(i, j int) bool { return ideal[i] > ideal[j] })

	idcg := dcgAtK(ideal, k)
	if idcg == 0 {
		return 0
	}
	return dcgAtK(relevances, k) / idcg
}

func dcgAtK(grades []int, k int) float64 {
	limit := min(k, len(grades))
	var sum float64
	for i := 0; i < limit; i++ {
		if grades[i] <= 0 {
			continue
		}
		gain := math.Exp2(float64(grades[i])) - 1.0
		sum += gain / math.Log2(float64(i+2))
	}
	return sum
}

// SummarizeLatencies computes mean, P50, P95, and P99 latencies in milliseconds.
func SummarizeLatencies(samples []time.Duration) LatencySummary {
	n := len(samples)
	if n == 0 {
		return LatencySummary{}
	}

	sorted := make([]time.Duration, n)
	copy(sorted, samples)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })

	var totalNs float64
	for _, d := range sorted {
		totalNs += float64(d.Nanoseconds())
	}

	toMs := func(d time.Duration) float64 {
		return float64(d.Nanoseconds()) / 1e6
	}
	pct := func(p float64) float64 {
		idx := int(math.Ceil(p*float64(n))) - 1
		if idx < 0 {
			idx = 0
		}
		if idx >= n {
			idx = n - 1
		}
		return toMs(sorted[idx])
	}

	return LatencySummary{
		Samples: n,
		MeanMs:  (totalNs / float64(n)) / 1e6,
		P50Ms:   pct(0.50),
		P95Ms:   pct(0.95),
		P99Ms:   pct(0.99),
	}
}
