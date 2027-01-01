package search

import (
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/hnsw"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

const (
	DefaultRRFK            = 60.0
	DefaultBM25Weight      = 1.0
	DefaultVectorWeight    = 1.0
	DefaultTestFilePenalty = 0.65
)

// RRFConfig controls Reciprocal Rank Fusion smoothing, retriever weights, and test-file down-weighting.
type RRFConfig struct {
	K               float64
	BM25Weight      float64
	VectorWeight    float64
	TestFilePenalty float64
}

func (c RRFConfig) normalized() RRFConfig {
	if c.K <= 0 {
		c.K = DefaultRRFK
	}
	if c.BM25Weight <= 0 {
		c.BM25Weight = DefaultBM25Weight
	}
	if c.VectorWeight <= 0 {
		c.VectorWeight = DefaultVectorWeight
	}
	return c
}

// FuseRRF merges ranked BM25 and HNSW candidate lists using Reciprocal Rank Fusion,
// applies metadata filters, and returns up to topK SearchResults sorted by descending RRF score.
func FuseRRF(
	bm25Hits []bm25.ScoredDoc,
	hnswHits []hnsw.SearchHit,
	lookup func(model.ChunkID) (model.Chunk, bool),
	filter model.SearchFilter,
	topK int,
	cfg RRFConfig,
) []model.SearchResult {
	if topK <= 0 || (len(bm25Hits) == 0 && len(hnswHits) == 0) {
		return nil
	}
	cfg = cfg.normalized()

	type accum struct {
		chunk     model.Chunk
		bm25Score float64
		vecScore  float64
		rrfScore  float64
	}

	merged := make(map[model.ChunkID]*accum, len(bm25Hits)+len(hnswHits))

	// Rank positions are 1-based: RRF(d) += weight / (k + rank).
	for rank, hit := range bm25Hits {
		ch, ok := lookup(hit.DocID)
		if !ok || ch.Deleted || !MatchesFilter(ch, filter) {
			continue
		}
		a, exists := merged[hit.DocID]
		if !exists {
			a = &accum{chunk: ch}
			merged[hit.DocID] = a
		}
		a.bm25Score = hit.Score
		a.rrfScore += cfg.BM25Weight / (cfg.K + float64(rank+1))
	}

	for rank, hit := range hnswHits {
		ch, ok := lookup(hit.DocID)
		if !ok || ch.Deleted || !MatchesFilter(ch, filter) {
			continue
		}
		a, exists := merged[hit.DocID]
		if !exists {
			a = &accum{chunk: ch}
			merged[hit.DocID] = a
		}
		a.vecScore = float64(hit.Similarity)
		a.rrfScore += cfg.VectorWeight / (cfg.K + float64(rank+1))
	}

	if len(merged) == 0 {
		return nil
	}

	results := make([]model.SearchResult, 0, len(merged))
	applyPenalty := cfg.TestFilePenalty > 0 && cfg.TestFilePenalty < 1.0
	for _, a := range merged {
		score := a.rrfScore
		if applyPenalty && isTestFile(a.chunk.FilePath) {
			score *= cfg.TestFilePenalty
		}
		results = append(results, model.SearchResult{
			Chunk:       a.chunk,
			BM25Score:   a.bm25Score,
			VectorScore: a.vecScore,
			RRFScore:    score,
		})
	}

	sort.Slice(results, func(i, j int) bool {
		if results[i].RRFScore == results[j].RRFScore {
			return results[i].Chunk.ID < results[j].Chunk.ID
		}
		return results[i].RRFScore > results[j].RRFScore
	})

	if len(results) > topK {
		results = results[:topK]
	}
	return results
}

// HasFilter reports whether any metadata filter field is set.
func HasFilter(f model.SearchFilter) bool {
	return f.Language != "" || f.PathPrefix != "" || f.FileGlob != "" || f.SymbolKind != ""
}

func isTestFile(relPath string) bool {
	base := strings.ToLower(path.Base(filepath.ToSlash(relPath)))
	switch {
	case strings.HasSuffix(base, "_test.go"):
		return true
	case strings.HasSuffix(base, "_test.py"), strings.HasPrefix(base, "test_") && strings.HasSuffix(base, ".py"):
		return true
	case strings.HasSuffix(base, ".test.ts"), strings.HasSuffix(base, ".spec.ts"),
		strings.HasSuffix(base, ".test.tsx"), strings.HasSuffix(base, ".spec.tsx"),
		strings.HasSuffix(base, ".test.js"), strings.HasSuffix(base, ".spec.js"),
		strings.HasSuffix(base, ".test.jsx"), strings.HasSuffix(base, ".spec.jsx"):
		return true
	case strings.HasSuffix(base, "_test.cpp"), strings.HasSuffix(base, "_test.cc"),
		strings.HasSuffix(base, "_test.cxx"), strings.HasPrefix(base, "test_") && strings.HasSuffix(base, ".cpp"):
		return true
	default:
		return false
	}
}

func queryTargetsTests(query string, f model.SearchFilter) bool {
	globLower := strings.ToLower(f.FileGlob)
	prefixLower := strings.ToLower(f.PathPrefix)
	if strings.Contains(globLower, "test") || strings.Contains(globLower, "spec") ||
		strings.Contains(prefixLower, "test") || strings.Contains(prefixLower, "spec") {
		return true
	}
	for _, tok := range bm25.Tokenize(query) {
		switch tok {
		case "test", "tests", "spec", "specs", "mock", "bench", "benchmark":
			return true
		}
	}
	return false
}

// MatchesFilter returns true when ch satisfies every non-empty constraint in f.
func MatchesFilter(ch model.Chunk, f model.SearchFilter) bool {
	if f.Language != "" && !strings.EqualFold(ch.Language, strings.TrimSpace(f.Language)) {
		return false
	}
	if f.SymbolKind != "" && !strings.EqualFold(string(ch.SymbolKind), strings.TrimSpace(string(f.SymbolKind))) {
		return false
	}
	if f.PathPrefix != "" {
		prefix := strings.TrimPrefix(filepath.ToSlash(strings.TrimSpace(f.PathPrefix)), "./")
		filePath := filepath.ToSlash(ch.FilePath)
		if !strings.HasPrefix(filePath, prefix) {
			return false
		}
	}
	if f.FileGlob != "" {
		glob := filepath.ToSlash(strings.TrimSpace(f.FileGlob))
		filePath := filepath.ToSlash(ch.FilePath)
		if !matchFileGlob(glob, filePath) {
			return false
		}
	}
	return true
}

func matchFileGlob(pattern, target string) bool {
	if !strings.Contains(pattern, "/") {
		ok, _ := path.Match(pattern, path.Base(target))
		return ok
	}
	if strings.Contains(pattern, "**") {
		return matchGlobSegs(strings.Split(pattern, "/"), strings.Split(target, "/"))
	}
	ok, _ := path.Match(pattern, target)
	return ok
}

func matchGlobSegs(pat, tgt []string) bool {
	for len(pat) > 0 {
		if pat[0] == "**" {
			for len(pat) > 1 && pat[1] == "**" {
				pat = pat[1:]
			}
			if len(pat) == 1 {
				return true
			}
			for i := 0; i <= len(tgt); i++ {
				if matchGlobSegs(pat[1:], tgt[i:]) {
					return true
				}
			}
			return false
		}
		if len(tgt) == 0 {
			return false
		}
		ok, _ := path.Match(pat[0], tgt[0])
		if !ok {
			return false
		}
		pat = pat[1:]
		tgt = tgt[1:]
	}
	return len(tgt) == 0
}
