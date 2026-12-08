package ast

import (
	"path/filepath"
	"strings"
	"unsafe"

	tree_sitter "github.com/tree-sitter/go-tree-sitter"
	tree_sitter_cpp "github.com/tree-sitter/tree-sitter-cpp/bindings/go"
	tree_sitter_go "github.com/tree-sitter/tree-sitter-go/bindings/go"
	tree_sitter_javascript "github.com/tree-sitter/tree-sitter-javascript/bindings/go"
	tree_sitter_python "github.com/tree-sitter/tree-sitter-python/bindings/go"
	tree_sitter_typescript "github.com/tree-sitter/tree-sitter-typescript/bindings/go"

	"github.com/heuresis/heuresis/internal/model"
)

// LanguageSpec describes how to parse and extract symbols for a supported language.
type LanguageSpec struct {
	Name        string
	GrammarKey  string // distinguishes ts vs tsx while both report Language="typescript"
	LanguagePtr func() unsafe.Pointer
}

var extToSpec = map[string]LanguageSpec{
	".go": {
		Name:        "go",
		GrammarKey:  "go",
		LanguagePtr: tree_sitter_go.Language,
	},
	".py": {
		Name:        "python",
		GrammarKey:  "python",
		LanguagePtr: tree_sitter_python.Language,
	},
	".js": {
		Name:        "javascript",
		GrammarKey:  "javascript",
		LanguagePtr: tree_sitter_javascript.Language,
	},
	".jsx": {
		Name:        "javascript",
		GrammarKey:  "javascript",
		LanguagePtr: tree_sitter_javascript.Language,
	},
	".mjs": {
		Name:        "javascript",
		GrammarKey:  "javascript",
		LanguagePtr: tree_sitter_javascript.Language,
	},
	".cjs": {
		Name:        "javascript",
		GrammarKey:  "javascript",
		LanguagePtr: tree_sitter_javascript.Language,
	},
	".ts": {
		Name:        "typescript",
		GrammarKey:  "typescript",
		LanguagePtr: tree_sitter_typescript.LanguageTypescript,
	},
	".tsx": {
		Name:        "typescript",
		GrammarKey:  "tsx",
		LanguagePtr: tree_sitter_typescript.LanguageTSX,
	},
	".cpp": {
		Name:        "cpp",
		GrammarKey:  "cpp",
		LanguagePtr: tree_sitter_cpp.Language,
	},
	".cc": {
		Name:        "cpp",
		GrammarKey:  "cpp",
		LanguagePtr: tree_sitter_cpp.Language,
	},
	".cxx": {
		Name:        "cpp",
		GrammarKey:  "cpp",
		LanguagePtr: tree_sitter_cpp.Language,
	},
	".hpp": {
		Name:        "cpp",
		GrammarKey:  "cpp",
		LanguagePtr: tree_sitter_cpp.Language,
	},
	".hh": {
		Name:        "cpp",
		GrammarKey:  "cpp",
		LanguagePtr: tree_sitter_cpp.Language,
	},
	".h": {
		Name:        "cpp",
		GrammarKey:  "cpp",
		LanguagePtr: tree_sitter_cpp.Language,
	},
}

// LanguageForFile returns the LanguageSpec for a file path based on its extension.
func LanguageForFile(path string) (LanguageSpec, bool) {
	ext := strings.ToLower(filepath.Ext(path))
	spec, ok := extToSpec[ext]
	return spec, ok
}

// IsSupportedFile reports whether the file extension belongs to one of the 5 supported languages.
func IsSupportedFile(path string) bool {
	_, ok := LanguageForFile(path)
	return ok
}

// extractedNode represents a candidate declaration discovered during AST traversal.
type extractedNode struct {
	node         *tree_sitter.Node // outer node (includes decorators/export/template wrappers)
	innerNode    *tree_sitter.Node // underlying declaration node (for signature/body lookup)
	symbolName   string
	symbolKind   model.SymbolKind
	parentSymbol string
	recurseBody  bool // true for classes/structs whose inner methods should also be extracted
}
