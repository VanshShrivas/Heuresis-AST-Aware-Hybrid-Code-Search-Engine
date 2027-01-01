package model_test

import (
	"testing"
	"unsafe"

	tree_sitter "github.com/tree-sitter/go-tree-sitter"
	tree_sitter_cpp "github.com/tree-sitter/tree-sitter-cpp/bindings/go"
	tree_sitter_go "github.com/tree-sitter/tree-sitter-go/bindings/go"
	tree_sitter_javascript "github.com/tree-sitter/tree-sitter-javascript/bindings/go"
	tree_sitter_python "github.com/tree-sitter/tree-sitter-python/bindings/go"
	tree_sitter_typescript "github.com/tree-sitter/tree-sitter-typescript/bindings/go"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

func TestTreeSitterAllGrammarsSmoke(t *testing.T) {
	cases := []struct {
		name string
		lang unsafe.Pointer
		code string
	}{
		{"go", tree_sitter_go.Language(), "package main\nfunc hello() int { return 42 }\n"},
		{"python", tree_sitter_python.Language(), "def hello():\n    return 42\n"},
		{"javascript", tree_sitter_javascript.Language(), "function hello() { return 42; }\n"},
		{"typescript", tree_sitter_typescript.LanguageTypescript(), "function hello(): number { return 42; }\n"},
		{"tsx", tree_sitter_typescript.LanguageTSX(), "export function App() { return <div />; }\n"},
		{"cpp", tree_sitter_cpp.Language(), "int hello() { return 42; }\n"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			parser := tree_sitter.NewParser()
			defer parser.Close()

			if err := parser.SetLanguage(tree_sitter.NewLanguage(tc.lang)); err != nil {
				t.Fatalf("SetLanguage(%s) failed: %v", tc.name, err)
			}

			tree := parser.Parse([]byte(tc.code), nil)
			if tree == nil {
				t.Fatalf("Parse(%s) returned nil tree", tc.name)
			}
			defer tree.Close()

			root := tree.RootNode()
			if root == nil || root.ChildCount() == 0 {
				t.Fatalf("Parse(%s) produced empty syntax tree", tc.name)
			}
			if root.HasError() {
				t.Fatalf("Parse(%s) reported syntax error: %s", tc.name, root.ToSexp())
			}
		})
	}
}

func TestContentHashNormalization(t *testing.T) {
	h1 := model.ComputeContentHash("a/b.go", "func foo() {}\r\n")
	h2 := model.ComputeContentHash("a/b.go", "  func foo() {}  \n")
	if h1 != h2 {
		t.Fatalf("expected normalized hashes to match, got %x vs %x", h1, h2)
	}
	h3 := model.ComputeContentHash("other/b.go", "func foo() {}\n")
	if h1 == h3 {
		t.Fatal("expected different file paths to produce distinct content hashes")
	}
}

func TestParseSearchModeValidation(t *testing.T) {
	valid := map[string]model.SearchMode{
		"":           model.ModeHybrid,
		"  HYBRID ":  model.ModeHybrid,
		"lexical":    model.ModeLexical,
		"Semantic":   model.ModeSemantic,
	}
	for raw, want := range valid {
		got, err := model.ParseSearchMode(raw)
		if err != nil || got != want {
			t.Errorf("ParseSearchMode(%q) = (%q, %v), want (%q, nil)", raw, got, err, want)
		}
	}
	if _, err := model.ParseSearchMode("fuzzy"); err == nil {
		t.Fatal("expected error for unknown search mode 'fuzzy'")
	}
}

func TestParseSymbolKindAndLanguageValidation(t *testing.T) {
	validKinds := map[string]model.SymbolKind{
		"":            "",
		"  ":          "",
		"FUNCTION":    model.KindFunction,
		" method ":    model.KindMethod,
		"class":       model.KindClass,
		"struct":      model.KindStruct,
		"interface":   model.KindInterface,
		"type":        model.KindType,
		"block":       model.KindBlock,
	}
	for raw, want := range validKinds {
		got, err := model.ParseSymbolKind(raw)
		if err != nil || got != want {
			t.Errorf("ParseSymbolKind(%q) = (%q, %v), want (%q, nil)", raw, got, err, want)
		}
	}
	for _, bad := range []string{"func", "fn", "variable", "enum"} {
		if _, err := model.ParseSymbolKind(bad); err == nil {
			t.Errorf("expected error for invalid symbol kind %q", bad)
		}
	}

	validLangs := map[string]string{
		"":           "",
		"  ":         "",
		"Go":         "go",
		"golang":     "go",
		"PY":         "python",
		"python":     "python",
		"ts":         "typescript",
		"TSX":        "typescript",
		"typescript": "typescript",
		"js":         "javascript",
		"jsx":        "javascript",
		"javascript": "javascript",
		"cpp":        "cpp",
		"C++":        "cpp",
		"cxx":        "cpp",
	}
	for raw, want := range validLangs {
		got, err := model.ParseLanguage(raw)
		if err != nil || got != want {
			t.Errorf("ParseLanguage(%q) = (%q, %v), want (%q, nil)", raw, got, err, want)
		}
	}
	for _, bad := range []string{"rust", "java", "c#", "ruby"} {
		if _, err := model.ParseLanguage(bad); err == nil {
			t.Errorf("expected error for unsupported language %q", bad)
		}
	}
}
