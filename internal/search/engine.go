package search

import (
	"sync"
	"time"

	"github.com/heuresis/heuresis/internal/ast"
	"github.com/heuresis/heuresis/internal/bm25"
	"github.com/heuresis/heuresis/internal/cache"
	"github.com/heuresis/heuresis/internal/embed"
	"github.com/heuresis/heuresis/internal/hnsw"
	"github.com/heuresis/heuresis/internal/model"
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
