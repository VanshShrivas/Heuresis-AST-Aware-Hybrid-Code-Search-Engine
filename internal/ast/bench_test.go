package ast_test

import (
	"fmt"
	"strings"
	"testing"

	tree_sitter "github.com/tree-sitter/go-tree-sitter"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/ast"
)

func BenchmarkChunkBytesGo(b *testing.B) {
	var src strings.Builder
	src.WriteString("package bench\n\n")
	for i := 0; i < 40; i++ {
		fmt.Fprintf(&src, "// Handler%d processes inbound requests.\nfunc Handler%d(x int) int {\n\treturn x * %d\n}\n\n", i, i, i+1)
	}
	raw := []byte(src.String())
	spec, _ := ast.LanguageForFile("handlers.go")

	parser := tree_sitter.NewParser()
	defer parser.Close()

	b.SetBytes(int64(len(raw)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		chunks, err := ast.ChunkBytes(parser, spec, "handlers.go", raw, ast.ChunkerOptions{})
		if err != nil || len(chunks) != 40 {
			b.Fatalf("ChunkBytes: len=%d err=%v", len(chunks), err)
		}
	}
}
