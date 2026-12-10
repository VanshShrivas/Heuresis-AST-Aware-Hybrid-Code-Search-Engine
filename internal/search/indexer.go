package search

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/heuresis/heuresis/internal/ast"
	"github.com/heuresis/heuresis/internal/bm25"
	"github.com/heuresis/heuresis/internal/embed"
	"github.com/heuresis/heuresis/internal/hnsw"
	"github.com/heuresis/heuresis/internal/model"
)

// IndexWorkspace walks cfg.WorkspacePath, parses files in parallel with Tree-sitter,
// reuses cached embeddings via SHA-256 diffing (unless force is true), and swaps both indices atomically.
func (e *Engine) IndexWorkspace(ctx context.Context, force bool) (IndexReport, error) {
	start := time.Now()
	if e.cfg.WorkspacePath == "" {
		return IndexReport{}, errors.New("workspace path is empty")
	}

	// Snapshot existing SHA-256 -> vector cache under RLock unless a full force rebuild was requested.
	cachedVecs := make(map[[32]byte][]float32)
	if !force {
		e.mu.RLock()
		for h, id := range e.hashToID {
			if vec, ok := e.hnswGraph.VectorForID(id); ok {
				cachedVecs[h] = vec
			}
		}
		e.mu.RUnlock()
	}

	filesCh, walkErrCh := ast.Walk(ctx, e.cfg.WorkspacePath, e.cfg.Walk)
	chunksCh := ast.ChunkStream(ctx, filesCh, e.cfg.Chunker)

	type pendingChunk struct {
		chunk model.Chunk
		vec   []float32
	}

	var (
		allPending   []pendingChunk
		toEmbedIdx   []int
		toEmbedTexts []string
		fileSet      = make(map[string]struct{})
		reused       int
	)

	for fc := range chunksCh {
		if fc.Err != nil {
			continue
		}
		if len(fc.Chunks) > 0 {
			fileSet[fc.RelPath] = struct{}{}
		}
		for _, ch := range fc.Chunks {
			idx := len(allPending)
			if vec, ok := cachedVecs[ch.ContentHash]; ok {
				allPending = append(allPending, pendingChunk{chunk: ch, vec: vec})
				reused++
			} else {
				allPending = append(allPending, pendingChunk{chunk: ch})
				toEmbedIdx = append(toEmbedIdx, idx)
				toEmbedTexts = append(toEmbedTexts, ch.EnrichedText)
			}
		}
	}
	if err := <-walkErrCh; err != nil {
		return IndexReport{}, fmt.Errorf("walk workspace: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return IndexReport{}, err
	}

	// Embed only new/modified chunks outside the lock; fall back cleanly if Ollama is offline.
	embeddingOffline := false
	embeddedCount := 0
	if len(toEmbedTexts) > 0 {
		vecs, err := e.embedder.Embed(ctx, toEmbedTexts)
		if err != nil {
			if errors.Is(err, embed.ErrOllamaUnavailable) {
				embeddingOffline = true
			} else {
				return IndexReport{}, fmt.Errorf("embed chunks: %w", err)
			}
		} else {
			for i, pIdx := range toEmbedIdx {
				allPending[pIdx].vec = vecs[i]
			}
			embeddedCount = len(vecs)
		}
	}

	// Build fresh BM25 + HNSW structures completely unlocked, then swap pointers in microseconds.
	newChunks := make(map[model.ChunkID]model.Chunk, len(allPending))
	newFileChunks := make(map[string][]model.ChunkID, len(fileSet))
	newHashToID := make(map[[32]byte]model.ChunkID, len(allPending))
	newBM25 := bm25.NewIndex()
	newHNSW := hnsw.NewGraph(e.cfg.HNSW)

	var nextID model.ChunkID = 1
	for _, p := range allPending {
		ch := p.chunk
		ch.ID = nextID
		nextID++

		newChunks[ch.ID] = ch
		newFileChunks[ch.FilePath] = append(newFileChunks[ch.FilePath], ch.ID)
		newHashToID[ch.ContentHash] = ch.ID
		newBM25.Add(ch)

		if len(p.vec) > 0 {
			_ = newHNSW.Insert(ch.ID, p.vec)
		}
	}

	mode := model.ModeLexical
	if newHNSW.ActiveCount() > 0 && !embeddingOffline {
		mode = model.ModeHybrid
	}

	e.mu.Lock()
	e.chunks = newChunks
	e.fileChunks = newFileChunks
	e.hashToID = newHashToID
	e.nextID = nextID
	e.bm25Idx = newBM25
	e.hnswGraph = newHNSW
	e.activeMode = mode
	e.embeddingModel = e.embedder.ModelName()
	e.lastSync = time.Now()
	e.resultCache.Clear()
	e.mu.Unlock()

	return IndexReport{
		FilesIndexed:     len(fileSet),
		ChunksTotal:      len(allPending),
		ChunksReused:     reused,
		ChunksEmbedded:   embeddedCount,
		EmbeddingOffline: embeddingOffline,
		Elapsed:          time.Since(start),
	}, nil
}
