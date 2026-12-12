package search

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/ast"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/hnsw"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

// IndexWorkspace walks cfg.WorkspacePath, parses files in parallel with Tree-sitter,
// reuses cached embeddings via SHA-256 diffing (unless force is true), and swaps both indices atomically.
func (e *Engine) IndexWorkspace(ctx context.Context, force bool) (IndexReport, error) {
	start := time.Now()
	if e.cfg.WorkspacePath == "" {
		return IndexReport{}, errors.New("workspace path is empty")
	}

	// Reuse existing vectors only when not forcing and using the same embedding model.
	cachedVecs := make(map[[32]byte][]float32)
	existingHashes := make(map[[32]byte]int)
	existingActive := 0
	sameModel := false
	if !force {
		e.mu.RLock()
		sameModel = e.embeddingModel == "" || e.embeddingModel == e.embedder.ModelName()
		for _, ch := range e.chunks {
			if !ch.Deleted {
				existingActive++
				existingHashes[ch.ContentHash]++
			}
		}
		if sameModel {
			for h, id := range e.hashToID {
				if vec, ok := e.hnswGraph.VectorForID(id); ok {
					cachedVecs[h] = vec
				}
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
		if e.cfg.OnProgress != nil {
			e.cfg.OnProgress("parse", len(fileSet), len(allPending))
		}
	}
	if err := <-walkErrCh; err != nil {
		return IndexReport{}, fmt.Errorf("walk workspace: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return IndexReport{}, err
	}

	unchangedHashes := existingActive > 0 && len(allPending) == existingActive
	if unchangedHashes {
		for _, p := range allPending {
			if existingHashes[p.chunk.ContentHash] == 0 {
				unchangedHashes = false
				break
			}
			existingHashes[p.chunk.ContentHash]--
		}
	}

	// Fast path: nothing added, removed, or missing vectors -> skip rebuilding BM25/HNSW.
	if !force && sameModel && len(toEmbedTexts) == 0 && unchangedHashes {
		return IndexReport{
			FilesIndexed: len(fileSet),
			ChunksTotal:  len(allPending),
			ChunksReused: reused,
			Elapsed:      time.Since(start),
		}, nil
	}

	// Embed only new/modified chunks in batches outside the lock; fall back cleanly if Ollama is offline.
	embeddingOffline := false
	embeddedCount := 0
	if len(toEmbedTexts) > 0 {
		if e.cfg.OnProgress != nil {
			e.cfg.OnProgress("embed", 0, len(toEmbedTexts))
		}
		const batchSize = embed.DefaultBatchSize
		for bStart := 0; bStart < len(toEmbedTexts); bStart += batchSize {
			bEnd := bStart + batchSize
			if bEnd > len(toEmbedTexts) {
				bEnd = len(toEmbedTexts)
			}
			vecs, err := e.embedder.Embed(ctx, toEmbedTexts[bStart:bEnd])
			if err != nil {
				if errors.Is(err, embed.ErrOllamaUnavailable) {
					embeddingOffline = true
					break
				}
				return IndexReport{}, fmt.Errorf("embed chunks: %w", err)
			}
			for i, vec := range vecs {
				allPending[toEmbedIdx[bStart+i]].vec = vec
			}
			embeddedCount += len(vecs)
			if e.cfg.OnProgress != nil {
				e.cfg.OnProgress("embed", embeddedCount, len(toEmbedTexts))
			}
		}
	}

	if !force && sameModel && unchangedHashes && embeddedCount == 0 {
		return IndexReport{
			FilesIndexed:     len(fileSet),
			ChunksTotal:      len(allPending),
			ChunksReused:     reused,
			EmbeddingOffline: embeddingOffline,
			Elapsed:          time.Since(start),
		}, nil
	}

	if e.cfg.OnProgress != nil {
		e.cfg.OnProgress("build", 0, len(allPending))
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
		Changed:          true,
		EmbeddingOffline: embeddingOffline,
		Elapsed:          time.Since(start),
	}, nil
}

// PatchFile incrementally re-parses and patches a single modified/created file.
// AST parsing and Ollama embedding execute outside the write lock; Lock() is held
// only for microseconds while tombstoning stale chunks and inserting new ones.
func (e *Engine) PatchFile(ctx context.Context, absPath, relPath string) (PatchReport, error) {
	start := time.Now()
	relPath = filepath.ToSlash(relPath)

	parsed, err := ast.ChunkSingleFile(absPath, relPath, e.cfg.Chunker)
	if err != nil {
		return PatchReport{}, err
	}

	e.mu.RLock()
	oldIDs := append([]model.ChunkID(nil), e.fileChunks[relPath]...)
	oldByHash := make(map[[32]byte]model.ChunkID, len(oldIDs))
	for _, id := range oldIDs {
		if ch, ok := e.chunks[id]; ok && !ch.Deleted {
			oldByHash[ch.ContentHash] = id
		}
	}

	newByHash := make(map[[32]byte]struct{}, len(parsed))
	for _, ch := range parsed {
		newByHash[ch.ContentHash] = struct{}{}
	}

	type insertItem struct {
		chunk model.Chunk
		vec   []float32
	}
	var (
		keptIDs      []model.ChunkID
		toInsert     []insertItem
		toEmbedPos   []int
		toEmbedTexts []string
		unchanged    int
	)

	for _, ch := range parsed {
		if existingID, ok := oldByHash[ch.ContentHash]; ok {
			keptIDs = append(keptIDs, existingID)
			unchanged++
			continue
		}
		var cachedVec []float32
		if otherID, ok := e.hashToID[ch.ContentHash]; ok {
			if v, hasVec := e.hnswGraph.VectorForID(otherID); hasVec {
				cachedVec = v
			}
		}
		pos := len(toInsert)
		toInsert = append(toInsert, insertItem{chunk: ch, vec: cachedVec})
		if len(cachedVec) == 0 {
			toEmbedPos = append(toEmbedPos, pos)
			toEmbedTexts = append(toEmbedTexts, ch.EnrichedText)
		}
	}

	var staleIDs []model.ChunkID
	for _, id := range oldIDs {
		if ch, ok := e.chunks[id]; ok && !ch.Deleted {
			if _, stillPresent := newByHash[ch.ContentHash]; !stillPresent {
				staleIDs = append(staleIDs, id)
			}
		}
	}
	e.mu.RUnlock()

	if len(staleIDs) == 0 && len(toInsert) == 0 {
		return PatchReport{
			RelPath:         relPath,
			ChunksUnchanged: unchanged,
			Elapsed:         time.Since(start),
		}, nil
	}

	embeddingOffline := false
	if len(toEmbedTexts) > 0 {
		vecs, embedErr := e.embedder.Embed(ctx, toEmbedTexts)
		if embedErr != nil {
			if errors.Is(embedErr, embed.ErrOllamaUnavailable) {
				embeddingOffline = true
			} else {
				return PatchReport{}, fmt.Errorf("embed patched file %s: %w", relPath, embedErr)
			}
		} else {
			for i, pos := range toEmbedPos {
				toInsert[pos].vec = vecs[i]
			}
		}
	}

	e.mu.Lock()
	for _, id := range staleIDs {
		if ch, ok := e.chunks[id]; ok && !ch.Deleted {
			ch.Deleted = true
			e.chunks[id] = ch
			if curID, match := e.hashToID[ch.ContentHash]; match && curID == id {
				delete(e.hashToID, ch.ContentHash)
			}
			e.bm25Idx.Delete(id)
			e.hnswGraph.Delete(id)
		}
	}

	updatedFileIDs := keptIDs
	for _, item := range toInsert {
		ch := item.chunk
		ch.ID = e.nextID
		e.nextID++

		e.chunks[ch.ID] = ch
		e.hashToID[ch.ContentHash] = ch.ID
		e.bm25Idx.Add(ch)
		if len(item.vec) > 0 {
			_ = e.hnswGraph.Insert(ch.ID, item.vec)
		}
		updatedFileIDs = append(updatedFileIDs, ch.ID)
	}

	if len(updatedFileIDs) == 0 {
		delete(e.fileChunks, relPath)
	} else {
		e.fileChunks[relPath] = updatedFileIDs
	}

	compacted := e.maybeCompactLocked()
	if e.hnswGraph.ActiveCount() > 0 && !embeddingOffline {
		e.activeMode = model.ModeHybrid
	} else if e.hnswGraph.ActiveCount() == 0 {
		e.activeMode = model.ModeLexical
	}
	e.lastSync = time.Now()
	e.resultCache.Clear()
	e.mu.Unlock()

	return PatchReport{
		RelPath:          relPath,
		ChunksUnchanged:  unchanged,
		ChunksAdded:      len(toInsert),
		ChunksDeleted:    len(staleIDs),
		Compacted:        compacted,
		EmbeddingOffline: embeddingOffline,
		Elapsed:          time.Since(start),
	}, nil
}

// DeleteFile tombstones every active chunk belonging to relPath and invalidates the result cache.
func (e *Engine) DeleteFile(relPath string) int {
	relPath = filepath.ToSlash(relPath)

	e.mu.Lock()
	defer e.mu.Unlock()

	ids := e.fileChunks[relPath]
	if len(ids) == 0 {
		return 0
	}

	deleted := 0
	for _, id := range ids {
		if ch, ok := e.chunks[id]; ok && !ch.Deleted {
			ch.Deleted = true
			e.chunks[id] = ch
			if curID, match := e.hashToID[ch.ContentHash]; match && curID == id {
				delete(e.hashToID, ch.ContentHash)
			}
			e.bm25Idx.Delete(id)
			e.hnswGraph.Delete(id)
			deleted++
		}
	}
	delete(e.fileChunks, relPath)
	e.maybeCompactLocked()
	e.lastSync = time.Now()
	e.resultCache.Clear()
	return deleted
}

// DeletePrefix tombstones all active chunks under a removed or renamed directory.
func (e *Engine) DeletePrefix(dirPrefix string) int {
	prefix := strings.TrimSuffix(filepath.ToSlash(dirPrefix), "/")
	if prefix == "" || prefix == "." {
		return 0
	}
	prefix += "/"

	e.mu.Lock()
	defer e.mu.Unlock()

	deleted := 0
	for rel, ids := range e.fileChunks {
		if !strings.HasPrefix(rel, prefix) {
			continue
		}
		for _, id := range ids {
			if ch, ok := e.chunks[id]; ok && !ch.Deleted {
				ch.Deleted = true
				e.chunks[id] = ch
				if curID, match := e.hashToID[ch.ContentHash]; match && curID == id {
					delete(e.hashToID, ch.ContentHash)
				}
				e.bm25Idx.Delete(id)
				e.hnswGraph.Delete(id)
				deleted++
			}
		}
		delete(e.fileChunks, rel)
	}
	if deleted > 0 {
		e.maybeCompactLocked()
		e.lastSync = time.Now()
		e.resultCache.Clear()
	}
	return deleted
}

func (e *Engine) maybeCompactLocked() bool {
	if e.bm25Idx.TombstoneRatio() <= e.cfg.CompactThreshold && e.hnswGraph.TombstoneRatio() <= e.cfg.CompactThreshold {
		return false
	}
	e.bm25Idx.Compact()
	e.hnswGraph.Compact()
	for id, ch := range e.chunks {
		if ch.Deleted {
			delete(e.chunks, id)
		}
	}
	return true
}
