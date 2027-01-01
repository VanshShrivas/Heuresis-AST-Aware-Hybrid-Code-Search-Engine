package mcp

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/ast"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/store"
)

const (
	defaultSearchTopK  = 5
	maxSearchTopK      = 25
	defaultSnippetSize = 60
	maxSnippetSize     = 400
)

type SearchCodeInput struct {
	Query      string `json:"query" jsonschema:"Natural language description or code identifier to search for"`
	TopK       int    `json:"top_k,omitempty" jsonschema:"Maximum number of matches to return (default 5, max 25)"`
	Mode       string `json:"mode,omitempty" jsonschema:"Search mode: hybrid, lexical, or semantic (default hybrid)"`
	Language   string `json:"language,omitempty" jsonschema:"Optional language filter: go, python, typescript, javascript, or cpp"`
	SymbolKind string `json:"symbol_kind,omitempty" jsonschema:"Optional symbol kind: function, method, class, struct, interface, type, or block"`
	PathPrefix string `json:"path_prefix,omitempty" jsonschema:"Optional relative path prefix filter"`
	FileGlob   string `json:"file_glob,omitempty" jsonschema:"Optional file glob pattern such as *_test.go"`
	MaxLines   int    `json:"max_lines,omitempty" jsonschema:"Maximum code lines per snippet (default 60, max 400)"`
}

type SearchCodeHit struct {
	FilePath     string           `json:"file_path"`
	Language     string           `json:"language"`
	SymbolName   string           `json:"symbol_name"`
	SymbolKind   model.SymbolKind `json:"symbol_kind"`
	ParentSymbol string           `json:"parent_symbol,omitempty"`
	Signature    string           `json:"signature,omitempty"`
	StartLine    int              `json:"start_line"`
	EndLine      int              `json:"end_line"`
	RRFScore     float64          `json:"rrf_score"`
	BM25Score    float64          `json:"bm25_score"`
	VectorScore  float64          `json:"vector_score"`
	Code         string           `json:"code"`
	Truncated    bool             `json:"truncated,omitempty"`
}

type SearchCodeOutput struct {
	Query         string           `json:"query"`
	EffectiveMode model.SearchMode `json:"effective_mode"`
	ElapsedMs     float64          `json:"elapsed_ms"`
	Total         int              `json:"total"`
	FallbackNote  string           `json:"fallback_note,omitempty"`
	Results       []SearchCodeHit  `json:"results"`
}

type GetSymbolContextInput struct {
	SymbolName string `json:"symbol_name" jsonschema:"Symbol name to inspect (exact match preferred, falls back to case-insensitive)"`
	FilePath   string `json:"file_path,omitempty" jsonschema:"Optional relative file path or suffix to disambiguate duplicate symbol names"`
}

type GetSymbolContextOutput struct {
	Chunk          model.Chunk  `json:"chunk"`
	ParentChunk    *model.Chunk `json:"parent_chunk,omitempty"`
	SiblingSymbols []string     `json:"sibling_symbols,omitempty"`
}

type ListFileSymbolsInput struct {
	FilePath string `json:"file_path" jsonschema:"Relative file path or unique filename suffix to outline"`
}

type ListFileSymbolsOutput struct {
	FilePath string              `json:"file_path"`
	Total    int                 `json:"total"`
	Symbols  []search.FileSymbol `json:"symbols"`
}

type IndexStatusInput struct{}

type IndexStatusOutput struct {
	WorkspacePath  string           `json:"workspace_path"`
	ActiveMode     model.SearchMode `json:"active_mode"`
	EmbeddingModel string           `json:"embedding_model"`
	EmbeddingDim   int              `json:"embedding_dim"`
	TotalFiles     int              `json:"total_files"`
	TotalChunks    int              `json:"total_chunks"`
	ActiveChunks   int              `json:"active_chunks"`
	Tombstones     int              `json:"tombstones"`
	VectorCount    int              `json:"vector_count"`
	CacheHits      uint64           `json:"cache_hits"`
	CacheMisses    uint64           `json:"cache_misses"`
	CacheHitRate   float64          `json:"cache_hit_rate"`
	IndexSizeBytes int64            `json:"index_size_bytes"`
	LastSyncTime   string           `json:"last_sync_time,omitempty"`
	Indexing       bool             `json:"indexing"`
	WatcherActive  bool             `json:"watcher_active"`
}

type ReindexInput struct {
	FilePath string `json:"file_path,omitempty" jsonschema:"Optional relative file path to patch incrementally instead of re-indexing the workspace"`
	Force    bool   `json:"force,omitempty" jsonschema:"Force full rebuild without reusing cached vectors"`
}

type ReindexOutput struct {
	Scope            string  `json:"scope"`
	FilePath         string  `json:"file_path,omitempty"`
	FilesIndexed     int     `json:"files_indexed,omitempty"`
	ChunksTotal      int     `json:"chunks_total,omitempty"`
	ChunksReused     int     `json:"chunks_reused,omitempty"`
	ChunksEmbedded   int     `json:"chunks_embedded,omitempty"`
	ChunksAdded      int     `json:"chunks_added,omitempty"`
	ChunksDeleted    int     `json:"chunks_deleted,omitempty"`
	Changed          bool    `json:"changed"`
	EmbeddingOffline bool    `json:"embedding_offline,omitempty"`
	ElapsedMs        float64 `json:"elapsed_ms"`
}

func boolPtr(v bool) *bool { return &v }

func (s *Server) registerTools() {
	readOnly := &sdkmcp.ToolAnnotations{
		ReadOnlyHint:   true,
		IdempotentHint: true,
		OpenWorldHint:  boolPtr(false),
	}
	writeSafe := &sdkmcp.ToolAnnotations{
		ReadOnlyHint:    false,
		DestructiveHint: boolPtr(false),
		IdempotentHint:  true,
		OpenWorldHint:   boolPtr(false),
	}

	sdkmcp.AddTool(s.mcpSrv, &sdkmcp.Tool{
		Name:        "search_code",
		Description: "Search repository source code using AST-aware hybrid retrieval (BM25 + HNSW vector search fused with RRF).",
		Annotations: readOnly,
	}, s.handleSearchCode)

	sdkmcp.AddTool(s.mcpSrv, &sdkmcp.Tool{
		Name:        "get_symbol_context",
		Description: "Retrieve a symbol's full AST chunk, enclosing parent class or struct, and sibling symbols in the same file.",
		Annotations: readOnly,
	}, s.handleGetSymbolContext)

	sdkmcp.AddTool(s.mcpSrv, &sdkmcp.Tool{
		Name:        "list_file_symbols",
		Description: "List all indexed AST declarations in a file sorted top-to-bottom with kinds, signatures, and line ranges.",
		Annotations: readOnly,
	}, s.handleListFileSymbols)

	sdkmcp.AddTool(s.mcpSrv, &sdkmcp.Tool{
		Name:        "index_status",
		Description: "Return index health metrics including active search mode, chunk and vector counts, cache hit rate, and watcher state.",
		Annotations: readOnly,
	}, s.handleIndexStatus)

	sdkmcp.AddTool(s.mcpSrv, &sdkmcp.Tool{
		Name:        "reindex",
		Description: "Incrementally patch one file or re-index the workspace and persist the updated snapshot to disk.",
		Annotations: writeSafe,
	}, s.handleReindex)
}

func (s *Server) handleSearchCode(ctx context.Context, _ *sdkmcp.CallToolRequest, in SearchCodeInput) (*sdkmcp.CallToolResult, SearchCodeOutput, error) {
	query := strings.TrimSpace(in.Query)
	if query == "" {
		return nil, SearchCodeOutput{}, errors.New("query must not be empty")
	}

	mode, err := model.ParseSearchMode(in.Mode)
	if err != nil {
		return nil, SearchCodeOutput{}, err
	}
	lang, err := model.ParseLanguage(in.Language)
	if err != nil {
		return nil, SearchCodeOutput{}, err
	}
	kind, err := model.ParseSymbolKind(in.SymbolKind)
	if err != nil {
		return nil, SearchCodeOutput{}, err
	}

	topK := in.TopK
	if topK <= 0 {
		topK = defaultSearchTopK
	} else if topK > maxSearchTopK {
		topK = maxSearchTopK
	}
	maxLines := in.MaxLines
	if maxLines <= 0 {
		maxLines = defaultSnippetSize
	} else if maxLines > maxSnippetSize {
		maxLines = maxSnippetSize
	}

	if err := s.WaitReady(ctx); err != nil {
		return nil, SearchCodeOutput{}, fmt.Errorf("index not ready: %w", err)
	}

	filter := model.SearchFilter{
		Language:   lang,
		PathPrefix: in.PathPrefix,
		FileGlob:   in.FileGlob,
		SymbolKind: kind,
	}

	start := time.Now()
	results, effectiveMode, err := s.engine.Search(ctx, query, topK, mode, filter)
	elapsed := time.Since(start)
	if err != nil {
		return nil, SearchCodeOutput{}, err
	}

	hits := make([]SearchCodeHit, len(results))
	for i, r := range results {
		code, truncated := truncateLines(r.Chunk.Code, maxLines)
		hits[i] = SearchCodeHit{
			FilePath:     r.Chunk.FilePath,
			Language:     r.Chunk.Language,
			SymbolName:   r.Chunk.SymbolName,
			SymbolKind:   r.Chunk.SymbolKind,
			ParentSymbol: r.Chunk.ParentSymbol,
			Signature:    r.Chunk.Signature,
			StartLine:    r.Chunk.StartLine,
			EndLine:      r.Chunk.EndLine,
			RRFScore:     r.RRFScore,
			BM25Score:    r.BM25Score,
			VectorScore:  r.VectorScore,
			Code:         code,
			Truncated:    truncated,
		}
	}

	out := SearchCodeOutput{
		Query:         query,
		EffectiveMode: effectiveMode,
		ElapsedMs:     float64(elapsed.Microseconds()) / 1000.0,
		Total:         len(hits),
		Results:       hits,
	}
	if mode == model.ModeHybrid && effectiveMode == model.ModeLexical {
		out.FallbackNote = "fallback to lexical (BM25) mode because Ollama is offline or no vectors are indexed"
	}

	return textResult(formatSearchSummary(out)), out, nil
}

func (s *Server) handleGetSymbolContext(ctx context.Context, _ *sdkmcp.CallToolRequest, in GetSymbolContextInput) (*sdkmcp.CallToolResult, GetSymbolContextOutput, error) {
	name := strings.TrimSpace(in.SymbolName)
	if name == "" {
		return nil, GetSymbolContextOutput{}, errors.New("symbol_name must not be empty")
	}
	if err := s.WaitReady(ctx); err != nil {
		return nil, GetSymbolContextOutput{}, fmt.Errorf("index not ready: %w", err)
	}

	sc, ok := s.engine.GetSymbolContext(name, in.FilePath)
	if !ok {
		if strings.TrimSpace(in.FilePath) != "" {
			return nil, GetSymbolContextOutput{}, fmt.Errorf("symbol %q not found in %q", name, in.FilePath)
		}
		return nil, GetSymbolContextOutput{}, fmt.Errorf("symbol %q not found in index", name)
	}

	out := GetSymbolContextOutput{
		Chunk:          sc.Chunk,
		ParentChunk:    sc.ParentChunk,
		SiblingSymbols: sc.SiblingSymbols,
	}
	return textResult(formatSymbolContext(out)), out, nil
}

func (s *Server) handleListFileSymbols(ctx context.Context, _ *sdkmcp.CallToolRequest, in ListFileSymbolsInput) (*sdkmcp.CallToolResult, ListFileSymbolsOutput, error) {
	if err := s.WaitReady(ctx); err != nil {
		return nil, ListFileSymbolsOutput{}, fmt.Errorf("index not ready: %w", err)
	}

	resolved, syms, err := s.engine.ListFileSymbols(in.FilePath)
	if err != nil {
		return nil, ListFileSymbolsOutput{}, err
	}

	out := ListFileSymbolsOutput{
		FilePath: resolved,
		Total:    len(syms),
		Symbols:  syms,
	}
	return textResult(formatFileOutline(out)), out, nil
}

func (s *Server) handleIndexStatus(_ context.Context, _ *sdkmcp.CallToolRequest, _ IndexStatusInput) (*sdkmcp.CallToolResult, IndexStatusOutput, error) {
	st := s.engine.Stats()
	indexing, watching := s.runtimeState()

	lastSync := ""
	if !st.LastSyncTime.IsZero() {
		lastSync = st.LastSyncTime.UTC().Format(time.RFC3339)
	}

	out := IndexStatusOutput{
		WorkspacePath:  st.WorkspacePath,
		ActiveMode:     st.ActiveMode,
		EmbeddingModel: st.EmbeddingModel,
		EmbeddingDim:   st.EmbeddingDim,
		TotalFiles:     st.TotalFiles,
		TotalChunks:    st.TotalChunks,
		ActiveChunks:   st.ActiveChunks,
		Tombstones:     st.Tombstones,
		VectorCount:    st.VectorCount,
		CacheHits:      st.CacheHits,
		CacheMisses:    st.CacheMisses,
		CacheHitRate:   st.CacheHitRate,
		IndexSizeBytes: st.IndexSizeBytes,
		LastSyncTime:   lastSync,
		Indexing:       indexing,
		WatcherActive:  watching,
	}
	summary := fmt.Sprintf("mode=%s files=%d active_chunks=%d tombstones=%d vectors=%d indexing=%t watcher=%t",
		out.ActiveMode, out.TotalFiles, out.ActiveChunks, out.Tombstones, out.VectorCount, out.Indexing, out.WatcherActive)
	return textResult(summary), out, nil
}

func (s *Server) handleReindex(ctx context.Context, _ *sdkmcp.CallToolRequest, in ReindexInput) (*sdkmcp.CallToolResult, ReindexOutput, error) {
	target := strings.TrimSpace(in.FilePath)
	if target != "" {
		return s.reindexSingleFile(ctx, target)
	}

	rep, err := s.syncWorkspace(ctx, in.Force)
	if err != nil {
		return nil, ReindexOutput{}, err
	}
	out := ReindexOutput{
		Scope:            "workspace",
		FilesIndexed:     rep.FilesIndexed,
		ChunksTotal:      rep.ChunksTotal,
		ChunksReused:     rep.ChunksReused,
		ChunksEmbedded:   rep.ChunksEmbedded,
		Changed:          rep.Changed,
		EmbeddingOffline: rep.EmbeddingOffline,
		ElapsedMs:        float64(rep.Elapsed.Microseconds()) / 1000.0,
	}
	summary := fmt.Sprintf("reindexed workspace: %d files, %d chunks (reused=%d, embedded=%d, changed=%t)",
		out.FilesIndexed, out.ChunksTotal, out.ChunksReused, out.ChunksEmbedded, out.Changed)
	return textResult(summary), out, nil
}

func (s *Server) reindexSingleFile(ctx context.Context, rawPath string) (*sdkmcp.CallToolResult, ReindexOutput, error) {
	absPath, relSlash, err := s.resolveWorkspaceFile(rawPath)
	if err != nil {
		return nil, ReindexOutput{}, err
	}

	s.syncMu.Lock()
	defer s.syncMu.Unlock()

	start := time.Now()
	info, statErr := os.Stat(absPath)
	if statErr != nil {
		if os.IsNotExist(statErr) {
			deleted := s.engine.DeleteFile(relSlash)
			if deleted > 0 && !s.opts.DisableDiskFlush {
				if _, saveErr := store.SaveEngine(s.cleanRoot, s.engine); saveErr != nil {
					return nil, ReindexOutput{}, fmt.Errorf("save index: %w", saveErr)
				}
			}
			out := ReindexOutput{
				Scope:         "file",
				FilePath:      relSlash,
				ChunksDeleted: deleted,
				Changed:       deleted > 0,
				ElapsedMs:     float64(time.Since(start).Microseconds()) / 1000.0,
			}
			return textResult(fmt.Sprintf("removed missing file %s (-%d chunks)", relSlash, deleted)), out, nil
		}
		return nil, ReindexOutput{}, statErr
	}
	if info.IsDir() {
		return nil, ReindexOutput{}, fmt.Errorf("%q is a directory; omit file_path to reindex the workspace", rawPath)
	}
	if !ast.IsSupportedFile(absPath) {
		return nil, ReindexOutput{}, fmt.Errorf("unsupported file extension for %q", relSlash)
	}

	rep, err := s.engine.PatchFile(ctx, absPath, relSlash)
	if err != nil {
		return nil, ReindexOutput{}, err
	}
	changed := rep.ChunksAdded > 0 || rep.ChunksDeleted > 0
	if changed && !s.opts.DisableDiskFlush {
		if _, saveErr := store.SaveEngine(s.cleanRoot, s.engine); saveErr != nil {
			return nil, ReindexOutput{}, fmt.Errorf("save index: %w", saveErr)
		}
	}

	out := ReindexOutput{
		Scope:            "file",
		FilePath:         relSlash,
		ChunksReused:     rep.ChunksUnchanged,
		ChunksAdded:      rep.ChunksAdded,
		ChunksDeleted:    rep.ChunksDeleted,
		Changed:          changed,
		EmbeddingOffline: rep.EmbeddingOffline,
		ElapsedMs:        float64(rep.Elapsed.Microseconds()) / 1000.0,
	}
	summary := fmt.Sprintf("patched %s (+%d -%d, %d unchanged)", relSlash, out.ChunksAdded, out.ChunksDeleted, out.ChunksReused)
	return textResult(summary), out, nil
}

// resolveWorkspaceFile prevents path traversal outside the indexed repository root.
func (s *Server) resolveWorkspaceFile(rawPath string) (string, string, error) {
	cleaned := strings.ReplaceAll(strings.TrimSpace(rawPath), "\\", "/")
	var absPath string
	if filepath.IsAbs(rawPath) {
		absPath = filepath.Clean(rawPath)
	} else {
		absPath = filepath.Clean(filepath.Join(s.cleanRoot, filepath.FromSlash(cleaned)))
	}

	rel, err := filepath.Rel(s.cleanRoot, absPath)
	if err != nil {
		return "", "", fmt.Errorf("resolve file %q: %w", rawPath, err)
	}
	relSlash := filepath.ToSlash(rel)
	if relSlash == "." || relSlash == ".." || strings.HasPrefix(relSlash, "../") {
		return "", "", fmt.Errorf("file path %q escapes workspace root", rawPath)
	}
	return absPath, relSlash, nil
}

func truncateLines(code string, maxLines int) (string, bool) {
	lines := strings.Split(strings.TrimRight(code, "\r\n"), "\n")
	if len(lines) <= maxLines {
		return code, false
	}
	return strings.Join(lines[:maxLines], "\n") + fmt.Sprintf("\n// ... (%d more lines)", len(lines)-maxLines), true
}

func textResult(text string) *sdkmcp.CallToolResult {
	return &sdkmcp.CallToolResult{
		Content: []sdkmcp.Content{
			&sdkmcp.TextContent{Text: text},
		},
	}
}

func formatSearchSummary(out SearchCodeOutput) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%d results (mode=%s, %.2fms)\n", out.Total, out.EffectiveMode, out.ElapsedMs)
	if out.FallbackNote != "" {
		fmt.Fprintf(&b, "Note: %s\n", out.FallbackNote)
	}
	for i, h := range out.Results {
		fmt.Fprintf(&b, "\n#%d %s:%d-%d %s [%s] (RRF=%.4f BM25=%.2f Vec=%.2f)\n%s\n",
			i+1, h.FilePath, h.StartLine, h.EndLine, h.SymbolName, h.SymbolKind,
			h.RRFScore, h.BM25Score, h.VectorScore, h.Code)
	}
	return strings.TrimSpace(b.String())
}

func formatSymbolContext(out GetSymbolContextOutput) string {
	var b strings.Builder
	ch := out.Chunk
	fmt.Fprintf(&b, "%s:%d-%d %s [%s]\n", ch.FilePath, ch.StartLine, ch.EndLine, ch.SymbolName, ch.SymbolKind)
	if out.ParentChunk != nil {
		fmt.Fprintf(&b, "Parent: %s [%s] (%d-%d)\n", out.ParentChunk.SymbolName, out.ParentChunk.SymbolKind, out.ParentChunk.StartLine, out.ParentChunk.EndLine)
	}
	if len(out.SiblingSymbols) > 0 {
		fmt.Fprintf(&b, "Siblings: %s\n", strings.Join(out.SiblingSymbols, ", "))
	}
	fmt.Fprintf(&b, "\n%s", ch.Code)
	return b.String()
}

func formatFileOutline(out ListFileSymbolsOutput) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s (%d symbols)\n", out.FilePath, out.Total)
	for _, sym := range out.Symbols {
		if sym.ParentSymbol != "" {
			fmt.Fprintf(&b, "  L%d-%d [%s] %s.%s\n", sym.StartLine, sym.EndLine, sym.SymbolKind, sym.ParentSymbol, sym.SymbolName)
		} else {
			fmt.Fprintf(&b, "  L%d-%d [%s] %s\n", sym.StartLine, sym.EndLine, sym.SymbolKind, sym.SymbolName)
		}
	}
	return strings.TrimSpace(b.String())
}
