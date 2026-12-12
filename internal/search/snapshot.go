package search

import (
	"sort"
	"time"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/hnsw"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

// Snapshot holds the complete serializable state of Engine for binary persistence.
type Snapshot struct {
	WorkspacePath  string
	EmbeddingModel string
	NextID         model.ChunkID
	LastSyncUnix   int64
	Chunks         []model.Chunk
	BM25           bm25.Snapshot
	HNSW           hnsw.Snapshot
}

// ExportSnapshot extracts a consistent point-in-time snapshot under RLock.
func (e *Engine) ExportSnapshot() Snapshot {
	e.mu.RLock()
	defer e.mu.RUnlock()

	chunks := make([]model.Chunk, 0, len(e.chunks))
	for _, ch := range e.chunks {
		chunks = append(chunks, ch)
	}
	sort.Slice(chunks, func(i, j int) bool { return chunks[i].ID < chunks[j].ID })

	return Snapshot{
		WorkspacePath:  e.cfg.WorkspacePath,
		EmbeddingModel: e.embeddingModel,
		NextID:         e.nextID,
		LastSyncUnix:   e.lastSync.UnixNano(),
		Chunks:         chunks,
		BM25:           e.bm25Idx.ExportSnapshot(),
		HNSW:           e.hnswGraph.ExportSnapshot(),
	}
}

// LoadSnapshot restores an Engine directly from persisted binary state.
func LoadSnapshot(s Snapshot, embedder embed.Embedder, cfg EngineConfig) *Engine {
	if cfg.WorkspacePath == "" {
		cfg.WorkspacePath = s.WorkspacePath
	}
	eng := NewEngine(embedder, cfg)
	eng.nextID = s.NextID
	if eng.nextID == 0 {
		eng.nextID = 1
	}
	if s.LastSyncUnix > 0 {
		eng.lastSync = time.Unix(0, s.LastSyncUnix)
	}
	if s.EmbeddingModel != "" {
		eng.embeddingModel = s.EmbeddingModel
	}

	for _, ch := range s.Chunks {
		ch.EnrichedText = model.BuildEnrichedText(ch.FilePath, ch.SymbolName, ch.SymbolKind, ch.Code)
		eng.chunks[ch.ID] = ch
		if !ch.Deleted {
			eng.fileChunks[ch.FilePath] = append(eng.fileChunks[ch.FilePath], ch.ID)
			eng.hashToID[ch.ContentHash] = ch.ID
		}
	}

	eng.bm25Idx = bm25.LoadSnapshot(s.BM25)
	eng.hnswGraph = hnsw.LoadSnapshot(s.HNSW)
	if eng.hnswGraph.ActiveCount() > 0 {
		eng.activeMode = model.ModeHybrid
	} else {
		eng.activeMode = model.ModeLexical
	}
	return eng
}
