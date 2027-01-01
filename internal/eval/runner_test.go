package eval_test

import (
	"context"
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/eval"
)

func TestPolyglotRetrievalEvalAndAblation(t *testing.T) {
	corpus := eval.DefaultPolyglotCorpus()
	dir := t.TempDir()
	if err := corpus.Materialize(dir); err != nil {
		t.Fatal(err)
	}

	rep, err := eval.RunRetrievalEval(context.Background(), corpus.Name, dir, corpus.Queries, embed.NewMockEmbedder(128))
	if err != nil {
		t.Fatalf("RunRetrievalEval failed: %v", err)
	}
	if rep.ASTChunks == 0 || rep.NaiveChunks == 0 || rep.EmbeddingOffline {
		t.Fatalf("unexpected report counts: %+v", rep)
	}
	if len(rep.Strategies) != 4 {
		t.Fatalf("expected 4 strategies, got %d", len(rep.Strategies))
	}

	byName := make(map[string]eval.StrategyMetrics, len(rep.Strategies))
	for _, s := range rep.Strategies {
		byName[s.Strategy] = s
		t.Logf("%-16s R@1=%.2f R@5=%.2f R@10=%.2f MRR@10=%.2f nDCG@10=%.2f P50=%.3fms",
			s.Strategy, s.RecallAt1, s.RecallAt5, s.RecallAt10, s.MRRAt10, s.NDCGAt10, s.Latency.P50Ms)
	}

	hybrid := byName["ast_hybrid"]
	naive := byName["naive_line_bm25"]
	if hybrid.RecallAt5 < 0.85 || hybrid.MRRAt10 < 0.80 {
		t.Fatalf("ast_hybrid underperformed on polyglot corpus: %+v", hybrid)
	}
	if hybrid.RecallAt5 <= naive.RecallAt5 {
		t.Fatalf("expected ast_hybrid Recall@5 (%.3f) to beat naive_line_bm25 (%.3f)", hybrid.RecallAt5, naive.RecallAt5)
	}
}

func TestRetrievalEvalOfflineGracefulSkip(t *testing.T) {
	corpus := eval.DefaultPolyglotCorpus()
	dir := t.TempDir()
	if err := corpus.Materialize(dir); err != nil {
		t.Fatal(err)
	}

	offline := embed.NewMockEmbedder(64)
	offline.SetAvailable(false)

	rep, err := eval.RunRetrievalEval(context.Background(), corpus.Name, dir, corpus.Queries[:4], offline)
	if err != nil {
		t.Fatalf("offline eval failed: %v", err)
	}
	if !rep.EmbeddingOffline {
		t.Fatal("expected EmbeddingOffline=true")
	}

	skipped := 0
	for _, s := range rep.Strategies {
		if s.Skipped {
			skipped++
		}
	}
	if skipped != 2 {
		t.Fatalf("expected semantic and hybrid strategies to be skipped when offline, got %d skipped", skipped)
	}
}
