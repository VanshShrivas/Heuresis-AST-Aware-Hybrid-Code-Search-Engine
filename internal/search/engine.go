package search

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/ast"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/cache"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/hnsw"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

const (
	DefaultResultCacheSize   = 256
	DefaultQueryVecCacheSize = 256
	DefaultCompactThreshold  = 0.20
	DefaultQueryTimeout      = 5 * time.Second
)

// EngineConfig configures the hybrid search engine.
type EngineConfig struct {
	WorkspacePath     string
	ResultCacheSize   int
	QueryVecCacheSize int
	CompactThreshold  float64
	QueryTimeout      time.Duration
	RRF               RRFConfig
	HNSW              hnsw.Config
	Walk              ast.WalkOptions
	Chunker           ast.ChunkerOptions
	OnProgress        func(stage string, done, total int)
}

func (c EngineConfig) normalized() EngineConfig {
	if c.ResultCacheSize < 0 {
		c.ResultCacheSize = 0
	} else if c.ResultCacheSize == 0 {
		c.ResultCacheSize = DefaultResultCacheSize
	}
	if c.QueryVecCacheSize < 0 {
		c.QueryVecCacheSize = 0
	} else if c.QueryVecCacheSize == 0 {
		c.QueryVecCacheSize = DefaultQueryVecCacheSize
	}
	if c.CompactThreshold <= 0 || c.CompactThreshold >= 1 {
		c.CompactThreshold = DefaultCompactThreshold
	}
	if c.QueryTimeout <= 0 {
		c.QueryTimeout = DefaultQueryTimeout
	}
	return c
}

// IndexReport summarizes one IndexWorkspace run.
type IndexReport struct {
	FilesIndexed     int
	ChunksTotal      int
	ChunksReused     int
	ChunksEmbedded   int
	Changed          bool
	EmbeddingOffline bool
	Elapsed          time.Duration
}

// PatchReport summarizes one incremental PatchFile update.
type PatchReport struct {
	RelPath          string
	ChunksUnchanged  int
	ChunksAdded      int
	ChunksDeleted    int
	Compacted        bool
	EmbeddingOffline bool
	Elapsed          time.Duration
}

// SymbolContext bundles a matched symbol with its enclosing parent and file siblings.
type SymbolContext struct {
	Chunk          model.Chunk  `json:"chunk"`
	ParentChunk    *model.Chunk `json:"parent_chunk,omitempty"`
	SiblingSymbols []string     `json:"sibling_symbols,omitempty"`
}

// FileSymbol summarizes a single AST declaration in a file outline.
type FileSymbol struct {
	SymbolName   string           `json:"symbol_name"`
	SymbolKind   model.SymbolKind `json:"symbol_kind"`
	Signature    string           `json:"signature,omitempty"`
	ParentSymbol string           `json:"parent_symbol,omitempty"`
	StartLine    int              `json:"start_line"`
	EndLine      int              `json:"end_line"`
}

// Engine coordinates AST chunking, SHA-256 diffing, BM25, HNSW, RRF fusion, and LRU caching
// behind a single sync.RWMutex (shared RLock for concurrent queries, microsecond Lock for writes).
type Engine struct {
	cfg      EngineConfig
	embedder embed.Embedder

	mu             sync.RWMutex
	chunks         map[model.ChunkID]model.Chunk
	fileChunks     map[string][]model.ChunkID
	hashToID       map[[32]byte]model.ChunkID
	nextID         model.ChunkID
	bm25Idx        *bm25.Index
	hnswGraph      *hnsw.Graph
	activeMode     model.SearchMode
	embeddingModel string
	lastSync       time.Time
	indexSizeBytes int64

	resultCache   *cache.LRU[string, []model.SearchResult]
	queryVecCache *cache.LRU[string, []float32]
}

// NewEngine initializes an empty hybrid search engine.
func NewEngine(embedder embed.Embedder, cfg EngineConfig) *Engine {
	cfg = cfg.normalized()
	if embedder == nil {
		embedder = embed.NewOllamaClient(embed.OllamaOptions{})
	}
	return &Engine{
		cfg:            cfg,
		embedder:       embedder,
		chunks:         make(map[model.ChunkID]model.Chunk),
		fileChunks:     make(map[string][]model.ChunkID),
		hashToID:       make(map[[32]byte]model.ChunkID),
		nextID:         1,
		bm25Idx:        bm25.NewIndex(),
		hnswGraph:      hnsw.NewGraph(cfg.HNSW),
		activeMode:     model.ModeLexical,
		embeddingModel: embedder.ModelName(),
		resultCache:    cache.New[string, []model.SearchResult](cfg.ResultCacheSize),
		queryVecCache:  cache.New[string, []float32](cfg.QueryVecCacheSize),
	}
}

// Search executes hybrid (BM25 + HNSW + RRF), lexical-only, or semantic-only search.
// Returns the ranked results, the effective SearchMode actually used (which may degrade
// from hybrid -> lexical when Ollama/vectors are unavailable), and any error.
func (e *Engine) Search(
	ctx context.Context,
	query string,
	topK int,
	mode model.SearchMode,
	filter model.SearchFilter,
) ([]model.SearchResult, model.SearchMode, error) {
	query = strings.TrimSpace(query)
	if query == "" || topK <= 0 {
		return nil, mode, nil
	}
	if mode == "" {
		mode = model.ModeHybrid
	}

	e.mu.RLock()
	hasVectors := e.hnswGraph.ActiveCount() > 0
	hnswDim := e.hnswGraph.Dimension()
	e.mu.RUnlock()

	effectiveMode := mode
	if mode == model.ModeHybrid && !hasVectors {
		effectiveMode = model.ModeLexical
	} else if mode == model.ModeSemantic && !hasVectors {
		return nil, model.ModeSemantic, fmt.Errorf("%w: no vector embeddings indexed (run heuresis index with Ollama running)", embed.ErrOllamaUnavailable)
	}

	cacheKey := buildResultCacheKey(query, topK, effectiveMode, filter)
	if cached, ok := e.resultCache.Get(cacheKey); ok {
		out := make([]model.SearchResult, len(cached))
		copy(out, cached)
		return out, effectiveMode, nil
	}

	// Obtain query embedding outside RLock so HTTP latency never blocks index writers.
	var queryVec []float32
	if effectiveMode == model.ModeHybrid || effectiveMode == model.ModeSemantic {
		if vec, ok := e.queryVecCache.Get(query); ok {
			queryVec = vec
		} else {
			vec, err := e.embedder.EmbedOne(ctx, query)
			if err != nil {
				if errors.Is(err, embed.ErrOllamaUnavailable) && effectiveMode == model.ModeHybrid {
					effectiveMode = model.ModeLexical
				} else {
					return nil, effectiveMode, err
				}
			} else {
				queryVec = vec
				e.queryVecCache.Put(query, vec)
			}
		}
		if len(queryVec) > 0 && hnswDim > 0 && len(queryVec) != hnswDim {
			if effectiveMode == model.ModeHybrid {
				queryVec = nil
				effectiveMode = model.ModeLexical
			} else {
				return nil, effectiveMode, fmt.Errorf("embedding dimension mismatch: index=%d query=%d (run heuresis index --force)", hnswDim, len(queryVec))
			}
		}
	}

	// Oversample candidates so post-retrieval metadata filtering still fills topK.
	candidateK := topK * 5
	if candidateK < 50 {
		candidateK = 50
	}
	if HasFilter(filter) && candidateK < 200 {
		candidateK = 200
	}

	qCtx, cancel := context.WithTimeout(ctx, e.cfg.QueryTimeout)
	defer cancel()

	e.mu.RLock()
	var (
		bm25Hits []bm25.ScoredDoc
		vecHits  []hnsw.SearchHit
	)
	g, _ := errgroup.WithContext(qCtx)

	if effectiveMode == model.ModeHybrid || effectiveMode == model.ModeLexical {
		g.Go(func() error {
			bm25Hits = e.bm25Idx.Search(query, candidateK)
			return nil
		})
	}
	if (effectiveMode == model.ModeHybrid || effectiveMode == model.ModeSemantic) && len(queryVec) > 0 {
		g.Go(func() error {
			vecHits = e.hnswGraph.Search(queryVec, candidateK, 0)
			return nil
		})
	}
	_ = g.Wait()

	lookup := func(id model.ChunkID) (model.Chunk, bool) {
		ch, ok := e.chunks[id]
		return ch, ok
	}
	rrfCfg := e.cfg.RRF
	if queryTargetsTests(query, filter) {
		rrfCfg.TestFilePenalty = 1.0
	} else if rrfCfg.TestFilePenalty <= 0 {
		rrfCfg.TestFilePenalty = DefaultTestFilePenalty
	}
	results := FuseRRF(bm25Hits, vecHits, lookup, filter, topK, rrfCfg)
	e.mu.RUnlock()

	if len(results) > 0 {
		stored := make([]model.SearchResult, len(results))
		copy(stored, results)
		e.resultCache.Put(cacheKey, stored)
	}
	return results, effectiveMode, nil
}

// GetSymbolContext locates a symbol by name (and optional file path) along with its
// enclosing parent class/struct and sibling symbol names in the same file.
func (e *Engine) GetSymbolContext(symbolName, filePath string) (SymbolContext, bool) {
	symbolName = strings.TrimSpace(symbolName)
	filePath = normalizeQueryPath(filePath)
	if symbolName == "" {
		return SymbolContext{}, false
	}

	e.mu.RLock()
	defer e.mu.RUnlock()

	var (
		exactMatch *model.Chunk
		ciMatch    *model.Chunk
	)

	checkChunk := func(ch model.Chunk) {
		if ch.Deleted {
			return
		}
		if filePath != "" && ch.FilePath != filePath && !strings.HasSuffix(ch.FilePath, "/"+filePath) {
			return
		}
		if ch.SymbolName == symbolName && exactMatch == nil {
			c := ch
			exactMatch = &c
		} else if strings.EqualFold(ch.SymbolName, symbolName) && ciMatch == nil {
			c := ch
			ciMatch = &c
		}
	}

	if filePath != "" {
		if ids, ok := e.fileChunks[filePath]; ok {
			for _, id := range ids {
				checkChunk(e.chunks[id])
			}
		}
	}
	if exactMatch == nil && ciMatch == nil {
		for _, ch := range e.chunks {
			checkChunk(ch)
		}
	}

	chosen := exactMatch
	if chosen == nil {
		chosen = ciMatch
	}
	if chosen == nil {
		return SymbolContext{}, false
	}

	sc := SymbolContext{Chunk: *chosen}
	if ids, ok := e.fileChunks[chosen.FilePath]; ok {
		for _, id := range ids {
			other, ok := e.chunks[id]
			if !ok || other.Deleted || other.ID == chosen.ID {
				continue
			}
			sc.SiblingSymbols = append(sc.SiblingSymbols, other.SymbolName)
			if chosen.ParentSymbol != "" && other.SymbolName == chosen.ParentSymbol && sc.ParentChunk == nil {
				p := other
				sc.ParentChunk = &p
			}
		}
		sort.Strings(sc.SiblingSymbols)
	}
	return sc, true
}

// ListFileSymbols returns active AST declarations for an indexed file sorted top-to-bottom.
func (e *Engine) ListFileSymbols(filePath string) (string, []FileSymbol, error) {
	target := normalizeQueryPath(filePath)
	if target == "" {
		return "", nil, errors.New("file path is required")
	}

	e.mu.RLock()
	defer e.mu.RUnlock()

	resolved := ""
	if _, ok := e.fileChunks[target]; ok {
		resolved = target
	} else {
		var matches []string
		suffix := "/" + target
		for rel := range e.fileChunks {
			if strings.HasSuffix(rel, suffix) {
				matches = append(matches, rel)
			}
		}
		sort.Strings(matches)
		switch len(matches) {
		case 0:
			return "", nil, fmt.Errorf("file %q not found in index", filePath)
		case 1:
			resolved = matches[0]
		default:
			return "", nil, fmt.Errorf("file path %q is ambiguous; matches: %s", filePath, strings.Join(matches, ", "))
		}
	}

	ids := e.fileChunks[resolved]
	symbols := make([]FileSymbol, 0, len(ids))
	for _, id := range ids {
		ch, ok := e.chunks[id]
		if !ok || ch.Deleted {
			continue
		}
		symbols = append(symbols, FileSymbol{
			SymbolName:   ch.SymbolName,
			SymbolKind:   ch.SymbolKind,
			Signature:    ch.Signature,
			ParentSymbol: ch.ParentSymbol,
			StartLine:    ch.StartLine,
			EndLine:      ch.EndLine,
		})
	}
	sort.Slice(symbols, func(i, j int) bool {
		if symbols[i].StartLine != symbols[j].StartLine {
			return symbols[i].StartLine < symbols[j].StartLine
		}
		if symbols[i].EndLine != symbols[j].EndLine {
			return symbols[i].EndLine < symbols[j].EndLine
		}
		return symbols[i].SymbolName < symbols[j].SymbolName
	})
	return resolved, symbols, nil
}

func normalizeQueryPath(raw string) string {
	p := strings.ReplaceAll(strings.TrimSpace(raw), "\\", "/")
	for strings.HasPrefix(p, "./") {
		p = strings.TrimPrefix(p, "./")
	}
	return strings.TrimSuffix(p, "/")
}

func buildResultCacheKey(query string, topK int, mode model.SearchMode, f model.SearchFilter) string {
	return fmt.Sprintf("%s|%d|%s|%s|%s|%s|%s",
		query, topK, mode,
		strings.ToLower(f.Language),
		f.PathPrefix,
		f.FileGlob,
		strings.ToLower(string(f.SymbolKind)),
	)
}

// SetIndexSizeBytes records the persisted .heuresis/index.bin byte size for Stats().
func (e *Engine) SetIndexSizeBytes(n int64) {
	e.mu.Lock()
	e.indexSizeBytes = n
	e.mu.Unlock()
}

// Stats returns a thread-safe snapshot of index counts, mode, and cache telemetry.
func (e *Engine) Stats() model.IndexStats {
	e.mu.RLock()
	defer e.mu.RUnlock()

	active := 0
	tombstones := 0
	for _, ch := range e.chunks {
		if ch.Deleted {
			tombstones++
		} else {
			active++
		}
	}

	cs := e.resultCache.Stats()
	return model.IndexStats{
		WorkspacePath:  e.cfg.WorkspacePath,
		TotalFiles:     len(e.fileChunks),
		TotalChunks:    len(e.chunks),
		ActiveChunks:   active,
		Tombstones:     tombstones,
		VectorCount:    e.hnswGraph.ActiveCount(),
		EmbeddingDim:   e.hnswGraph.Dimension(),
		EmbeddingModel: e.embeddingModel,
		ActiveMode:     e.activeMode,
		CacheHits:      cs.Hits,
		CacheMisses:    cs.Misses,
		CacheHitRate:   cs.HitRate,
		IndexSizeBytes: e.indexSizeBytes,
		LastSyncTime:   e.lastSync,
	}
}
