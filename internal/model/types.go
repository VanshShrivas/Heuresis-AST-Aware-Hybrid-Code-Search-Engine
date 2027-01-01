package model

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"time"
)

// ChunkID uniquely identifies an indexed code chunk across BM25, HNSW, and storage.
type ChunkID uint32

// SymbolKind classifies the syntactic category of an extracted AST chunk.
type SymbolKind string

const (
	KindFunction  SymbolKind = "function"
	KindMethod    SymbolKind = "method"
	KindClass     SymbolKind = "class"
	KindStruct    SymbolKind = "struct"
	KindInterface SymbolKind = "interface"
	KindType      SymbolKind = "type"
	KindBlock     SymbolKind = "block"
)

// SearchMode controls which retrieval engines execute during a query.
type SearchMode string

const (
	ModeHybrid   SearchMode = "hybrid"
	ModeLexical  SearchMode = "lexical"
	ModeSemantic SearchMode = "semantic"
)

// ParseSearchMode parses a user-supplied mode string into a valid SearchMode.
func ParseSearchMode(raw string) (SearchMode, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", string(ModeHybrid):
		return ModeHybrid, nil
	case string(ModeLexical):
		return ModeLexical, nil
	case string(ModeSemantic):
		return ModeSemantic, nil
	default:
		return "", fmt.Errorf("invalid search mode %q: expected hybrid, lexical, or semantic", raw)
	}
}

// ParseSymbolKind validates and normalizes an optional symbol kind filter.
func ParseSymbolKind(raw string) (SymbolKind, error) {
	cleaned := strings.ToLower(strings.TrimSpace(raw))
	if cleaned == "" {
		return "", nil
	}
	switch SymbolKind(cleaned) {
	case KindFunction, KindMethod, KindClass, KindStruct, KindInterface, KindType, KindBlock:
		return SymbolKind(cleaned), nil
	default:
		return "", fmt.Errorf("invalid symbol kind %q: expected function, method, class, struct, interface, type, or block", raw)
	}
}

// ParseLanguage validates and normalizes an optional language filter alias.
func ParseLanguage(raw string) (string, error) {
	cleaned := strings.ToLower(strings.TrimSpace(raw))
	switch cleaned {
	case "":
		return "", nil
	case "go", "golang":
		return "go", nil
	case "python", "py":
		return "python", nil
	case "typescript", "ts", "tsx":
		return "typescript", nil
	case "javascript", "js", "jsx":
		return "javascript", nil
	case "cpp", "c++", "cxx":
		return "cpp", nil
	default:
		return "", fmt.Errorf("unsupported language %q: expected go, python, typescript, javascript, or cpp", raw)
	}
}

// Chunk represents a single AST-extracted code unit ready for indexing and retrieval.
type Chunk struct {
	ID           ChunkID    `json:"id"`
	FilePath     string     `json:"file_path"`
	Language     string     `json:"language"`
	SymbolName   string     `json:"symbol_name"`
	SymbolKind   SymbolKind `json:"symbol_kind"`
	Signature    string     `json:"signature"`
	ParentSymbol string     `json:"parent_symbol,omitempty"`
	StartLine    int        `json:"start_line"`
	EndLine      int        `json:"end_line"`
	Code         string     `json:"code"`
	EnrichedText string     `json:"-"`
	ContentHash  [32]byte   `json:"-"`
	Deleted      bool       `json:"-"`
}

// HashHex returns the lowercase hexadecimal representation of ContentHash.
func (c *Chunk) HashHex() string {
	return hex.EncodeToString(c.ContentHash[:])
}

// ComputeContentHash computes SHA-256(filePath + "\n" + normalizedCode) for content-addressed diffing.
func ComputeContentHash(filePath, code string) [32]byte {
	normalized := strings.ReplaceAll(code, "\r\n", "\n")
	normalized = strings.TrimSpace(normalized)
	h := sha256.New()
	h.Write([]byte(filePath))
	h.Write([]byte{'\n'})
	h.Write([]byte(normalized))
	var sum [32]byte
	copy(sum[:], h.Sum(nil))
	return sum
}

// BuildEnrichedText prepends a lightweight structural context header before embedding.
func BuildEnrichedText(filePath, symbolName string, kind SymbolKind, code string) string {
	return fmt.Sprintf("// file: %s | symbol: %s | kind: %s\n%s", filePath, symbolName, kind, code)
}

// SearchFilter restricts search results by metadata fields.
type SearchFilter struct {
	Language   string     `json:"language,omitempty"`
	PathPrefix string     `json:"path_prefix,omitempty"`
	FileGlob   string     `json:"file_glob,omitempty"`
	SymbolKind SymbolKind `json:"symbol_kind,omitempty"`
}

// SearchResult pairs a matched Chunk with its lexical, semantic, and fused RRF scores.
type SearchResult struct {
	Chunk       Chunk   `json:"chunk"`
	BM25Score   float64 `json:"bm25_score"`
	VectorScore float64 `json:"vector_score"`
	RRFScore    float64 `json:"rrf_score"`
}

// IndexStats summarizes the runtime and on-disk state of a Heuresis repository index.
type IndexStats struct {
	WorkspacePath  string     `json:"workspace_path"`
	TotalFiles     int        `json:"total_files"`
	TotalChunks    int        `json:"total_chunks"`
	ActiveChunks   int        `json:"active_chunks"`
	Tombstones     int        `json:"tombstones"`
	VectorCount    int        `json:"vector_count"`
	EmbeddingDim   int        `json:"embedding_dim"`
	EmbeddingModel string     `json:"embedding_model"`
	ActiveMode     SearchMode `json:"active_mode"`
	CacheHits      uint64     `json:"cache_hits"`
	CacheMisses    uint64     `json:"cache_misses"`
	CacheHitRate   float64    `json:"cache_hit_rate"`
	IndexSizeBytes int64      `json:"index_size_bytes"`
	LastSyncTime   time.Time  `json:"last_sync_time"`
}
