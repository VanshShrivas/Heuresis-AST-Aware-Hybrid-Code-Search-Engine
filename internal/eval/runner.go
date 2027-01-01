package eval

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/ast"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
)

const (
	naiveWindowLines  = 40
	naiveOverlapLines = 8
	evalTopK          = 10
)

// StrategyMetrics aggregates retrieval accuracy and latency for one chunker/mode pair.
type StrategyMetrics struct {
	Strategy   string         `json:"strategy"`
	Queries    int            `json:"queries"`
	RecallAt1  float64        `json:"recall_at_1"`
	RecallAt5  float64        `json:"recall_at_5"`
	RecallAt10 float64        `json:"recall_at_10"`
	MRRAt10    float64        `json:"mrr_at_10"`
	NDCGAt10   float64        `json:"ndcg_at_10"`
	Latency    LatencySummary `json:"latency"`
	Skipped    bool           `json:"skipped,omitempty"`
	SkipReason string         `json:"skip_reason,omitempty"`
}

// RetrievalEvalReport summarizes an ablation run across chunking and retrieval strategies.
type RetrievalEvalReport struct {
	CorpusName       string            `json:"corpus_name"`
	WorkspacePath    string            `json:"workspace_path"`
	EmbeddingModel   string            `json:"embedding_model"`
	EmbeddingOffline bool              `json:"embedding_offline"`
	ASTChunks        int               `json:"ast_chunks"`
	NaiveChunks      int               `json:"naive_chunks"`
	Strategies       []StrategyMetrics `json:"strategies"`
}

// RunRetrievalEval benchmarks naive line-window BM25 against Heuresis AST lexical,
// semantic, and hybrid modes on workspacePath using the provided queries.
func RunRetrievalEval(
	ctx context.Context,
	corpusName string,
	workspacePath string,
	queries []QueryCase,
	embedder embed.Embedder,
) (RetrievalEvalReport, error) {
	if len(queries) == 0 {
		return RetrievalEvalReport{}, fmt.Errorf("eval queries are empty")
	}

	eng := search.NewEngine(embedder, search.EngineConfig{
		WorkspacePath:     workspacePath,
		ResultCacheSize:   -1, // disable result cache so latency reflects real retrieval
		QueryVecCacheSize: 256,
	})
	rep, err := eng.IndexWorkspace(ctx, true)
	if err != nil {
		return RetrievalEvalReport{}, fmt.Errorf("index eval workspace: %w", err)
	}

	naiveIdx, naiveChunks, err := buildNaiveLineIndex(ctx, workspacePath)
	if err != nil {
		return RetrievalEvalReport{}, fmt.Errorf("build naive baseline: %w", err)
	}

	out := RetrievalEvalReport{
		CorpusName:       corpusName,
		WorkspacePath:    workspacePath,
		EmbeddingModel:   embedder.ModelName(),
		EmbeddingOffline: rep.EmbeddingOffline,
		ASTChunks:        rep.ChunksTotal,
		NaiveChunks:      len(naiveChunks),
	}

	// 1. Naive fixed-window 40-line chunking + BM25 baseline.
	out.Strategies = append(out.Strategies, evalStrategy("naive_line_bm25", queries, func(q QueryCase) ([]model.Chunk, time.Duration, error) {
		start := time.Now()
		hits := naiveIdx.Search(q.Query, evalTopK*5)
		matched := make([]model.Chunk, 0, evalTopK)
		for _, h := range hits {
			ch := naiveChunks[h.DocID]
			if !matchesBaselineFilter(ch, q.Filter) {
				continue
			}
			matched = append(matched, ch)
			if len(matched) == evalTopK {
				break
			}
		}
		return matched, time.Since(start), nil
	}))

	// 2. AST Chunker + Lexical (BM25).
	out.Strategies = append(out.Strategies, evalEngineMode(ctx, eng, "ast_lexical", model.ModeLexical, queries))

	// 3 & 4. AST Chunker + Semantic (HNSW) and Hybrid (BM25 + HNSW + RRF).
	if rep.EmbeddingOffline {
		out.Strategies = append(out.Strategies,
			StrategyMetrics{Strategy: "ast_semantic", Queries: len(queries), Skipped: true, SkipReason: "embedder offline"},
			StrategyMetrics{Strategy: "ast_hybrid", Queries: len(queries), Skipped: true, SkipReason: "embedder offline"},
		)
	} else {
		// Pre-warm query embedding cache so semantic vs hybrid comparison measures retrieval, not HTTP jitter.
		for _, q := range queries {
			_, _, _ = eng.Search(ctx, q.Query, 1, model.ModeSemantic, model.SearchFilter{})
		}
		out.Strategies = append(out.Strategies,
			evalEngineMode(ctx, eng, "ast_semantic", model.ModeSemantic, queries),
			evalEngineMode(ctx, eng, "ast_hybrid", model.ModeHybrid, queries),
		)
	}

	return out, nil
}

func evalEngineMode(
	ctx context.Context,
	eng *search.Engine,
	name string,
	mode model.SearchMode,
	queries []QueryCase,
) StrategyMetrics {
	return evalStrategy(name, queries, func(q QueryCase) ([]model.Chunk, time.Duration, error) {
		start := time.Now()
		results, _, err := eng.Search(ctx, q.Query, evalTopK, mode, q.Filter)
		elapsed := time.Since(start)
		if err != nil {
			return nil, elapsed, err
		}
		chunks := make([]model.Chunk, len(results))
		for i, r := range results {
			chunks[i] = r.Chunk
		}
		return chunks, elapsed, nil
	})
}

func evalStrategy(
	name string,
	queries []QueryCase,
	run func(QueryCase) ([]model.Chunk, time.Duration, error),
) StrategyMetrics {
	var (
		r1Sum, r5Sum, r10Sum, mrrSum, ndcgSum float64
		latencies                             = make([]time.Duration, 0, len(queries))
	)

	for _, q := range queries {
		chunks, elapsed, err := run(q)
		if err != nil {
			continue
		}
		latencies = append(latencies, elapsed)

		grades := scoreRankedChunks(chunks, q.Targets)
		ideal := make([]int, len(q.Targets))
		for i, t := range q.Targets {
			g := t.Grade
			if g <= 0 {
				g = 1
			}
			ideal[i] = g
		}

		r1Sum += RecallAtK(grades, len(q.Targets), 1)
		r5Sum += RecallAtK(grades, len(q.Targets), 5)
		r10Sum += RecallAtK(grades, len(q.Targets), 10)
		mrrSum += MRRAtK(grades, 10)
		ndcgSum += NDCGAtK(grades, ideal, 10)
	}

	n := float64(len(queries))
	return StrategyMetrics{
		Strategy:   name,
		Queries:    len(queries),
		RecallAt1:  r1Sum / n,
		RecallAt5:  r5Sum / n,
		RecallAt10: r10Sum / n,
		MRRAt10:    mrrSum / n,
		NDCGAt10:   ndcgSum / n,
		Latency:    SummarizeLatencies(latencies),
	}
}

// scoreRankedChunks maps each ranked chunk to its highest matched ground-truth grade,
// crediting each target at most once so duplicate chunks cannot inflate Recall or nDCG.
func scoreRankedChunks(chunks []model.Chunk, targets []Target) []int {
	matchedTarget := make([]bool, len(targets))
	grades := make([]int, len(chunks))

	for i, ch := range chunks {
		bestIdx := -1
		bestGrade := 0
		for ti, tgt := range targets {
			if matchedTarget[ti] {
				continue
			}
			if chunkMatchesTarget(ch, tgt) {
				g := tgt.Grade
				if g <= 0 {
					g = 1
				}
				if g > bestGrade {
					bestGrade = g
					bestIdx = ti
				}
			}
		}
		if bestIdx >= 0 {
			matchedTarget[bestIdx] = true
			grades[i] = bestGrade
		}
	}
	return grades
}

func chunkMatchesTarget(ch model.Chunk, tgt Target) bool {
	if filepath.ToSlash(ch.FilePath) != filepath.ToSlash(tgt.FilePath) {
		return false
	}
	if ch.SymbolName != "" && strings.EqualFold(ch.SymbolName, tgt.SymbolName) {
		return true
	}
	// Strip split suffix like funcName#part1 for oversized AST chunks.
	if base, _, ok := strings.Cut(ch.SymbolName, "#part"); ok && strings.EqualFold(base, tgt.SymbolName) {
		return true
	}
	// Naive line chunks lack AST symbol metadata; credit them if the chunk body defines/contains the symbol.
	if ch.SymbolKind == model.KindBlock && tgt.SymbolName != "" && strings.Contains(ch.Code, tgt.SymbolName) {
		return true
	}
	return false
}

func buildNaiveLineIndex(ctx context.Context, workspacePath string) (*bm25.Index, map[model.ChunkID]model.Chunk, error) {
	files, err := ast.WalkAll(ctx, workspacePath, ast.WalkOptions{})
	if err != nil {
		return nil, nil, err
	}

	idx := bm25.NewIndex()
	chunks := make(map[model.ChunkID]model.Chunk)
	var nextID model.ChunkID = 1

	for _, f := range files {
		raw, readErr := os.ReadFile(f.AbsPath)
		if readErr != nil || len(raw) == 0 {
			continue
		}
		lines := strings.Split(string(raw), "\n")
		step := naiveWindowLines - naiveOverlapLines
		for start := 0; start < len(lines); start += step {
			end := start + naiveWindowLines
			if end > len(lines) {
				end = len(lines)
			}
			ch := model.Chunk{
				ID:         nextID,
				FilePath:   f.RelPath,
				Language:   f.Language.Name,
				SymbolKind: model.KindBlock,
				StartLine:  start + 1,
				EndLine:    end,
				Code:       strings.Join(lines[start:end], "\n"),
			}
			nextID++
			chunks[ch.ID] = ch
			idx.Add(ch)
			if end == len(lines) {
				break
			}
		}
	}
	return idx, chunks, nil
}

// matchesBaselineFilter applies language/path/glob filters to naive line chunks.
// SymbolKind filtering is skipped on KindBlock only when unset; if set, naive chunks cannot match non-block kinds.
func matchesBaselineFilter(ch model.Chunk, f model.SearchFilter) bool {
	return search.MatchesFilter(ch, f)
}
