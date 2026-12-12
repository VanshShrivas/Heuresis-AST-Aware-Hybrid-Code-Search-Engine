package ast_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tree_sitter "github.com/tree-sitter/go-tree-sitter"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/ast"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

func TestChunkBytesAllFiveLanguages(t *testing.T) {
	tests := []struct {
		name         string
		relPath      string
		code         string
		wantSymbols  map[string]model.SymbolKind
		wantDocMatch string
	}{
		{
			name:    "Go functions methods structs interfaces",
			relPath: "internal/server/auth.go",
			code: `package server

// AuthStore holds active tokens.
type AuthStore struct {
	tokens map[string]string
}

type Authenticator interface {
	Verify(token string) bool
}

// ReclaimOrphanedLocks cleans up stale locks.
func (a *AuthStore) ReclaimOrphanedLocks() int {
	return len(a.tokens)
}

func NewAuthStore() *AuthStore {
	return &AuthStore{}
}
`,
			wantSymbols: map[string]model.SymbolKind{
				"AuthStore":            model.KindStruct,
				"Authenticator":        model.KindInterface,
				"ReclaimOrphanedLocks": model.KindMethod,
				"NewAuthStore":         model.KindFunction,
			},
			wantDocMatch: "cleans up stale locks",
		},
		{
			name:    "Python class and decorated methods",
			relPath: "app/cache.py",
			code: `# Cache manager module
class TokenCache:
    @staticmethod
    def build_key(user_id: str) -> str:
        return f"tok:{user_id}"

    def evict_expired(self):
        pass

def helper_fn(x):
    return x + 1
`,
			wantSymbols: map[string]model.SymbolKind{
				"TokenCache":    model.KindClass,
				"build_key":     model.KindMethod,
				"evict_expired": model.KindMethod,
				"helper_fn":     model.KindFunction,
			},
		},
		{
			name:    "TypeScript class interface arrow function",
			relPath: "src/api.ts",
			code: `export interface QueryResult {
  id: string;
  score: number;
}

export class SearchClient {
  async execute(q: string): Promise<QueryResult[]> {
    return [];
  }
}

// Computes reciprocal rank fusion score.
export const computeRRF = (rank: number): number => {
  return 1 / (60 + rank);
};
`,
			wantSymbols: map[string]model.SymbolKind{
				"QueryResult":  model.KindInterface,
				"SearchClient": model.KindClass,
				"execute":      model.KindMethod,
				"computeRRF":   model.KindFunction,
			},
			wantDocMatch: "reciprocal rank fusion",
		},
		{
			name:    "JavaScript functions and classes",
			relPath: "web/router.js",
			code: `class Router {
  match(path) {
    return path.startsWith("/api");
  }
}

function createRouter() {
  return new Router();
}
`,
			wantSymbols: map[string]model.SymbolKind{
				"Router":       model.KindClass,
				"match":        model.KindMethod,
				"createRouter": model.KindFunction,
			},
		},
		{
			name:    "C++ class struct and qualified method",
			relPath: "core/vector.cpp",
			code: `// L2 distance helper
struct Vec3 {
    float x, y, z;
};

class Index {
public:
    void insert(int id) {}
};

float dotProduct(const float* a, const float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
`,
			wantSymbols: map[string]model.SymbolKind{
				"Vec3":       model.KindStruct,
				"Index":      model.KindClass,
				"insert":     model.KindMethod,
				"dotProduct": model.KindFunction,
			},
			wantDocMatch: "L2 distance helper",
		},
	}

	parser := tree_sitter.NewParser()
	defer parser.Close()

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spec, ok := ast.LanguageForFile(tc.relPath)
			if !ok {
				t.Fatalf("unsupported file %s", tc.relPath)
			}
			chunks, err := ast.ChunkBytes(parser, spec, tc.relPath, []byte(tc.code), ast.ChunkerOptions{})
			if err != nil {
				t.Fatalf("ChunkBytes failed: %v", err)
			}

			got := make(map[string]model.Chunk, len(chunks))
			for _, ch := range chunks {
				got[ch.SymbolName] = ch
				if ch.StartLine <= 0 || ch.EndLine < ch.StartLine {
					t.Errorf("invalid line range for %s: %d..%d", ch.SymbolName, ch.StartLine, ch.EndLine)
				}
				if !strings.HasPrefix(ch.EnrichedText, "// file: "+tc.relPath) {
					t.Errorf("missing enriched header on %s: %q", ch.SymbolName, ch.EnrichedText)
				}
			}

			for sym, wantKind := range tc.wantSymbols {
				ch, exists := got[sym]
				if !exists {
					t.Errorf("expected symbol %q not found; got %v", sym, keys(got))
					continue
				}
				if ch.SymbolKind != wantKind {
					t.Errorf("symbol %q kind = %q, want %q", sym, ch.SymbolKind, wantKind)
				}
			}

			if tc.wantDocMatch != "" {
				foundDoc := false
				for _, ch := range chunks {
					if strings.Contains(ch.Code, tc.wantDocMatch) {
						foundDoc = true
						break
					}
				}
				if !foundDoc {
					t.Errorf("expected doc comment %q to be attached to a chunk", tc.wantDocMatch)
				}
			}
		})
	}
}

func TestLargeFunctionSplitting(t *testing.T) {
	var b strings.Builder
	b.WriteString("package big\n\nfunc GiantProcess(x int) int {\n")
	for i := 0; i < 620; i++ {
		fmt.Fprintf(&b, "\tif x > %d {\n\t\tx += 1\n\t}\n", i)
	}
	b.WriteString("\treturn x\n}\n")

	parser := tree_sitter.NewParser()
	defer parser.Close()
	spec, _ := ast.LanguageForFile("big.go")

	chunks, err := ast.ChunkBytes(parser, spec, "big.go", []byte(b.String()), ast.ChunkerOptions{
		MaxChunkLines: 500,
		OverlapLines:  20,
	})
	if err != nil {
		t.Fatalf("ChunkBytes failed: %v", err)
	}
	if len(chunks) < 3 {
		t.Fatalf("expected large function to be split into >=3 parts, got %d", len(chunks))
	}
	if !strings.Contains(chunks[1].Code, "func GiantProcess(x int) int") {
		t.Errorf("expected parent signature prepended to sub-chunk 2, got: %.120s", chunks[1].Code)
	}
}

func TestWalkerAndChunkStreamConcurrency(t *testing.T) {
	tmp := t.TempDir()

	// Write .gitignore ignoring generated/ and *.gen.go
	writeFile(t, filepath.Join(tmp, ".gitignore"), "generated/\n*.gen.go\n")
	writeFile(t, filepath.Join(tmp, "main.go"), "package main\nfunc MainEntry() {}\n")
	writeFile(t, filepath.Join(tmp, "pkg", "util.py"), "def compute_sum(a, b):\n    return a + b\n")
	writeFile(t, filepath.Join(tmp, "generated", "skip.go"), "package gen\nfunc Ignored() {}\n")
	writeFile(t, filepath.Join(tmp, "proto.gen.go"), "package proto\nfunc IgnoredGen() {}\n")
	writeFile(t, filepath.Join(tmp, "node_modules", "lib.js"), "function ignoredNode() {}\n")
	// Binary file with null byte
	if err := os.WriteFile(filepath.Join(tmp, "bin.go"), []byte("package x\x00\x01\x02"), 0o644); err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	filesCh, errCh := ast.Walk(ctx, tmp, ast.WalkOptions{})
	chunksCh := ast.ChunkStream(ctx, filesCh, ast.ChunkerOptions{Workers: 4})

	foundFiles := map[string]int{}
	for fc := range chunksCh {
		if fc.Err != nil {
			t.Fatalf("unexpected chunk error on %s: %v", fc.RelPath, fc.Err)
		}
		foundFiles[fc.RelPath] = len(fc.Chunks)
	}
	if err := <-errCh; err != nil {
		t.Fatalf("walk error: %v", err)
	}

	if len(foundFiles) != 2 {
		t.Fatalf("expected exactly 2 indexed files (main.go, pkg/util.py), got %v", foundFiles)
	}
	if foundFiles["main.go"] != 1 || foundFiles["pkg/util.py"] != 1 {
		t.Fatalf("unexpected chunk counts: %v", foundFiles)
	}
}

func TestMalformedCodeRecovery(t *testing.T) {
	parser := tree_sitter.NewParser()
	defer parser.Close()

	// Half-typed function in the middle of valid Go functions (simulating Ctrl+S mid-edit).
	src := `package broken

func ValidBefore() int {
	return 1
}

func HalfTyped(x int,

func ValidAfter() int {
	return 2
}
`
	spec, _ := ast.LanguageForFile("broken.go")
	chunks, err := ast.ChunkBytes(parser, spec, "broken.go", []byte(src), ast.ChunkerOptions{})
	if err != nil {
		t.Fatalf("expected error-tolerant parse, got err: %v", err)
	}
	found := map[string]bool{}
	for _, ch := range chunks {
		found[ch.SymbolName] = true
	}
	if !found["ValidBefore"] {
		t.Errorf("expected ValidBefore to be recovered despite syntax error; got %v", found)
	}
}

func TestContextCancellationNoDeadlock(t *testing.T) {
	tmp := t.TempDir()
	for i := 0; i < 60; i++ {
		writeFile(t, filepath.Join(tmp, fmt.Sprintf("f_%02d.go", i)),
			fmt.Sprintf("package p\nfunc Fn%d() int { return %d }\n", i, i))
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Tiny buffer sizes force backpressure so cancellation must unblock full channels.
	filesCh, _ := ast.Walk(ctx, tmp, ast.WalkOptions{BufferSize: 2})
	chunksCh := ast.ChunkStream(ctx, filesCh, ast.ChunkerOptions{Workers: 4})

	// Read 1 item, then cancel immediately.
	if _, ok := <-chunksCh; !ok {
		t.Fatal("expected at least 1 chunked file before cancel")
	}
	cancel()

	done := make(chan struct{})
	go func() {
		for range chunksCh {
		}
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("ChunkStream/Walk deadlocked after context cancellation")
	}
}

func TestWalkerOversizedEmptyAndAdvancedGitignore(t *testing.T) {
	tmp := t.TempDir()

	// Root .gitignore with ** glob and ! negation
	writeFile(t, filepath.Join(tmp, ".gitignore"), "**/gen/*.go\n*.tmp.go\n!keep.tmp.go\n")
	// Nested .gitignore inside sub/
	writeFile(t, filepath.Join(tmp, "sub", ".gitignore"), "secret.py\n")

	writeFile(t, filepath.Join(tmp, "a", "gen", "skip.go"), "package g\nfunc Skip() {}\n")
	writeFile(t, filepath.Join(tmp, "drop.tmp.go"), "package d\nfunc Drop() {}\n")
	writeFile(t, filepath.Join(tmp, "keep.tmp.go"), "package k\nfunc Keep() {}\n")
	writeFile(t, filepath.Join(tmp, "sub", "secret.py"), "def secret(): pass\n")
	writeFile(t, filepath.Join(tmp, "sub", "public.py"), "def pub(): pass\n")
	writeFile(t, filepath.Join(tmp, "empty.go"), "")
	// Oversized file (> 200 bytes custom cap)
	writeFile(t, filepath.Join(tmp, "huge.go"), "package h\n// "+strings.Repeat("x", 300)+"\n")

	files, err := ast.WalkAll(context.Background(), tmp, ast.WalkOptions{MaxFileSizeBytes: 200})
	if err != nil {
		t.Fatalf("WalkAll failed: %v", err)
	}

	got := map[string]bool{}
	for _, f := range files {
		got[f.RelPath] = true
	}
	if len(got) != 2 || !got["keep.tmp.go"] || !got["sub/public.py"] {
		t.Fatalf("expected only keep.tmp.go and sub/public.py, got %v", got)
	}
}

func TestFileLevelFallbackBlock(t *testing.T) {
	parser := tree_sitter.NewParser()
	defer parser.Close()

	spec, _ := ast.LanguageForFile("script.py")
	chunks, err := ast.ChunkBytes(parser, spec, "script.py", []byte("X = 10\nprint(X * 2)\n"), ast.ChunkerOptions{})
	if err != nil {
		t.Fatalf("ChunkBytes failed: %v", err)
	}
	if len(chunks) != 1 || chunks[0].SymbolKind != model.KindBlock {
		t.Fatalf("expected 1 KindBlock fallback chunk, got %+v", chunks)
	}
}

func TestTrickySyntaxAndHighConcurrency(t *testing.T) {
	tmp := t.TempDir()
	writeFile(t, filepath.Join(tmp, "App.tsx"), "export function App() { return <div>Hi</div>; }\n")
	writeFile(t, filepath.Join(tmp, "cache.go"), "package c\ntype Cache[K comparable, V any] struct{}\nfunc (c *Cache[K, V]) Get(k K) {}\n")
	writeFile(t, filepath.Join(tmp, "vec.cpp"), "template<typename T>\nT add(T a, T b) { return a + b; }\nvoid Graph::Insert(int x) {}\n")

	filesCh, errCh := ast.Walk(context.Background(), tmp, ast.WalkOptions{})
	chunksCh := ast.ChunkStream(context.Background(), filesCh, ast.ChunkerOptions{Workers: 8})

	syms := map[string]model.Chunk{}
	for fc := range chunksCh {
		if fc.Err != nil {
			t.Fatalf("chunk error on %s: %v", fc.RelPath, fc.Err)
		}
		for _, ch := range fc.Chunks {
			syms[ch.SymbolName] = ch
		}
	}
	if err := <-errCh; err != nil {
		t.Fatal(err)
	}

	if _, ok := syms["App"]; !ok {
		t.Errorf("missing TSX App component")
	}
	if ch, ok := syms["Get"]; !ok || ch.ParentSymbol != "Cache" {
		t.Errorf("expected Go generic method Get with ParentSymbol=Cache, got %+v", ch)
	}
	if _, ok := syms["add"]; !ok {
		t.Errorf("missing C++ template function add")
	}
	if ch, ok := syms["Insert"]; !ok || ch.ParentSymbol != "Graph" || ch.SymbolKind != model.KindMethod {
		t.Errorf("expected C++ qualified method Graph::Insert, got %+v", ch)
	}
}

func TestUnicodeCommentsAndCRLFLineNumbers(t *testing.T) {
	parser := tree_sitter.NewParser()
	defer parser.Close()

	// Windows CRLF endings + multi-byte UTF-8 comments (em-dash, emoji, CJK) must not skew byte slicing or line numbers.
	src := "package u\r\n\r\n// Handles café — 日本語 🚀\r\nfunc HandleUnicode() string {\r\n\treturn \"ok\"\r\n}\r\n"
	spec, _ := ast.LanguageForFile("unicode.go")
	chunks, err := ast.ChunkBytes(parser, spec, "unicode.go", []byte(src), ast.ChunkerOptions{})
	if err != nil {
		t.Fatalf("ChunkBytes failed: %v", err)
	}
	if len(chunks) != 1 {
		t.Fatalf("expected 1 chunk, got %d", len(chunks))
	}
	ch := chunks[0]
	if ch.StartLine != 3 || ch.EndLine != 6 {
		t.Fatalf("line range = %d..%d, want 3..6", ch.StartLine, ch.EndLine)
	}
	if !strings.Contains(ch.Code, "🚀") || !strings.Contains(ch.Code, "HandleUnicode") {
		t.Fatalf("unexpected chunk code: %q", ch.Code)
	}
}

func TestIgnoreMatcherParentDirectoryRules(t *testing.T) {
	tmp := t.TempDir()
	writeFile(t, filepath.Join(tmp, ".gitignore"), "generated/\n")

	m := ast.LoadIgnoreMatcher(tmp)
	if !m.IsIgnored("generated/foo.go", false) {
		t.Fatal("expected generated/foo.go to be ignored by 'generated/' rule")
	}
	if !m.IsIgnored("node_modules/pkg/index.js", false) {
		t.Fatal("expected node_modules/pkg/index.js to be ignored via defaultSkipDirs parent")
	}
	if m.IsIgnored("src/app.go", false) {
		t.Fatal("expected src/app.go not to be ignored")
	}
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func keys(m map[string]model.Chunk) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}
