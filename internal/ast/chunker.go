package ast

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	tree_sitter "github.com/tree-sitter/go-tree-sitter"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

const (
	// DefaultMaxChunkLines triggers large-function splitting above this line count.
	DefaultMaxChunkLines = 500
	// DefaultOverlapLines is the line overlap between sub-chunks of a split large function.
	DefaultOverlapLines = 20
)

// ChunkerOptions tunes AST chunking and worker-pool concurrency.
type ChunkerOptions struct {
	MaxChunkLines int
	OverlapLines  int
	Workers       int
}

func (o ChunkerOptions) normalized() ChunkerOptions {
	if o.MaxChunkLines <= 0 {
		o.MaxChunkLines = DefaultMaxChunkLines
	}
	if o.OverlapLines <= 0 || o.OverlapLines >= o.MaxChunkLines {
		o.OverlapLines = DefaultOverlapLines
		if o.OverlapLines >= o.MaxChunkLines {
			o.OverlapLines = o.MaxChunkLines / 5
		}
	}
	if o.Workers <= 0 {
		o.Workers = runtime.NumCPU()
		if o.Workers < 1 {
			o.Workers = 1
		}
	}
	return o
}

// FileChunks groups all AST chunks extracted from a single source file.
type FileChunks struct {
	RelPath  string
	Language string
	Chunks   []model.Chunk
	Err      error
}

// ChunkSingleFile reads and AST-chunks a single file on disk using a dedicated parser.
func ChunkSingleFile(absPath, relPath string, opts ChunkerOptions) ([]model.Chunk, error) {
	spec, ok := LanguageForFile(absPath)
	if !ok {
		return nil, nil
	}
	src, err := os.ReadFile(absPath)
	if err != nil {
		return nil, err
	}
	if len(src) == 0 {
		return nil, nil
	}

	parser := tree_sitter.NewParser()
	defer parser.Close()

	return ChunkBytes(parser, spec, filepath.ToSlash(relPath), src, opts)
}

// ChunkBytes parses src using the caller-owned parser (which must NOT be shared across goroutines)

// and extracts AST chunks with doc comments, large-function splitting, and SHA-256 content hashes.
func ChunkBytes(parser *tree_sitter.Parser, spec LanguageSpec, relPath string, src []byte, opts ChunkerOptions) ([]model.Chunk, error) {
	opts = opts.normalized()
	relPath = filepath.ToSlash(relPath)

	if err := parser.SetLanguage(tree_sitter.NewLanguage(spec.LanguagePtr())); err != nil {
		return nil, fmt.Errorf("set language %s: %w", spec.Name, err)
	}

	tree := parser.Parse(src, nil)
	if tree == nil {
		return nil, fmt.Errorf("tree-sitter failed to parse %s", relPath)
	}
	defer tree.Close()

	root := tree.RootNode()
	if root == nil {
		return nil, nil
	}

	var chunks []model.Chunk
	walkAST(spec.Name, relPath, root, src, "", opts, &chunks)

	// File-level fallback: ensure small scripts/config files without named declarations are still searchable.
	if len(chunks) == 0 {
		trimmed := strings.TrimSpace(string(src))
		if trimmed != "" {
			totalLines := int(root.EndPosition().Row) + 1
			baseName := filepath.Base(relPath)
			chunks = append(chunks, makeChunksWithSplit(
				relPath, spec.Name, baseName, model.KindBlock, "", "",
				1, totalLines, string(src), nil, opts,
			)...)
		}
	}

	return chunks, nil
}

// ChunkStream launches a bounded worker pool (each goroutine owning a private tree-sitter.Parser)
// reading files from filesCh and emitting FileChunks onto the returned channel.
func ChunkStream(ctx context.Context, filesCh <-chan WalkedFile, opts ChunkerOptions) <-chan FileChunks {
	opts = opts.normalized()
	outCh := make(chan FileChunks, opts.Workers*4)

	var wg sync.WaitGroup
	for i := 0; i < opts.Workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			// Each worker owns its own isolated Parser since tree-sitter parsers are NOT goroutine-safe.
			parser := tree_sitter.NewParser()
			defer parser.Close()

			for {
				select {
				case <-ctx.Done():
					return
				case wf, ok := <-filesCh:
					if !ok {
						return
					}
					src, err := os.ReadFile(wf.AbsPath)
					if err != nil {
						select {
						case outCh <- FileChunks{RelPath: wf.RelPath, Language: wf.Language.Name, Err: err}:
						case <-ctx.Done():
							return
						}
						continue
					}

					chunks, err := ChunkBytes(parser, wf.Language, wf.RelPath, src, opts)
					res := FileChunks{
						RelPath:  wf.RelPath,
						Language: wf.Language.Name,
						Chunks:   chunks,
						Err:      err,
					}
					select {
					case outCh <- res:
					case <-ctx.Done():
						return
					}
				}
			}
		}()
	}

	go func() {
		wg.Wait()
		close(outCh)
	}()

	return outCh
}

// walkAST traverses the syntax tree collecting top-level and class-nested declarations.
func walkAST(lang, relPath string, node *tree_sitter.Node, src []byte, parentSymbol string, opts ChunkerOptions, out *[]model.Chunk) {
	count := node.NamedChildCount()
	for i := uint(0); i < count; i++ {
		child := node.NamedChild(i)
		if child == nil {
			continue
		}

		// Descend into namespaces / export blocks / program wrappers transparently.
		if isTransparentContainer(child.Kind()) {
			walkAST(lang, relPath, child, src, parentSymbol, opts, out)
			continue
		}

		if ex, ok := classifyNode(lang, child, src, parentSymbol); ok {
			startByte, startLine := findStartWithDocComments(ex.node)
			endByte := ex.node.EndByte()
			endLine := int(ex.node.EndPosition().Row) + 1
			if int(endByte) > len(src) {
				endByte = uint(len(src))
			}
			if startByte > endByte {
				startByte = ex.node.StartByte()
			}

			code := string(src[startByte:endByte])
			sig := extractSignature(ex.innerNode, src)
			bodyNode := ex.innerNode.ChildByFieldName("body")

			*out = append(*out, makeChunksWithSplit(
				relPath, lang, ex.symbolName, ex.symbolKind, sig, ex.parentSymbol,
				startLine, endLine, code, bodyNode, opts,
			)...)

			// If this is a class/struct, also extract its individual methods with ParentSymbol set.
			if ex.recurseBody && bodyNode != nil {
				walkAST(lang, relPath, bodyNode, src, ex.symbolName, opts, out)
			}
		}
	}
}

func isTransparentContainer(kind string) bool {
	switch kind {
	case "namespace_definition", "declaration_list", "linkage_specification",
		"module", "statement_block", "class_body", "field_declaration_list":
		return true
	default:
		return false
	}
}

// findStartWithDocComments walks backwards through contiguous preceding comment siblings
// (allowing at most 1 blank line gap) so docstrings stay attached to their declaration.
func findStartWithDocComments(node *tree_sitter.Node) (startByte uint, startLine int) {
	startByte = node.StartByte()
	startLine = int(node.StartPosition().Row) + 1

	cur := node.PrevSibling()
	for cur != nil {
		if !isCommentNode(cur.Kind()) {
			break
		}
		commentEndLine := int(cur.EndPosition().Row) + 1
		if startLine-commentEndLine > 1 {
			break
		}
		startByte = cur.StartByte()
		startLine = int(cur.StartPosition().Row) + 1
		cur = cur.PrevSibling()
	}
	return startByte, startLine
}

func isCommentNode(kind string) bool {
	switch kind {
	case "comment", "line_comment", "block_comment", "doc_comment":
		return true
	default:
		return strings.Contains(kind, "comment")
	}
}

// extractSignature extracts the declaration header up to its body block.
func extractSignature(node *tree_sitter.Node, src []byte) string {
	if node == nil {
		return ""
	}
	start := node.StartByte()
	end := node.EndByte()
	if body := node.ChildByFieldName("body"); body != nil && body.StartByte() > start {
		end = body.StartByte()
	}
	if int(end) > len(src) {
		end = uint(len(src))
	}
	if start >= end {
		return ""
	}
	sig := strings.TrimSpace(string(src[start:end]))
	// Collapse multi-line signatures into a clean single-line summary.
	lines := strings.Split(sig, "\n")
	for i := range lines {
		lines[i] = strings.TrimSpace(lines[i])
	}
	sig = strings.Join(lines, " ")
	if len(sig) > 240 {
		sig = sig[:240] + "..."
	}
	return sig
}

// makeChunksWithSplit creates one Chunk for normal declarations, or splits unusually long
// declarations (> MaxChunkLines) at inner block boundaries with line overlap and prepended signature.
func makeChunksWithSplit(
	relPath, lang, symbolName string,
	kind model.SymbolKind,
	signature, parentSymbol string,
	startLine, endLine int,
	code string,
	bodyNode *tree_sitter.Node,
	opts ChunkerOptions,
) []model.Chunk {
	lines := strings.Split(code, "\n")
	if len(lines) <= opts.MaxChunkLines {
		return []model.Chunk{
			buildChunk(relPath, lang, symbolName, kind, signature, parentSymbol, startLine, endLine, code),
		}
	}

	// Collect preferred split line offsets (0-based relative to `lines`) from inner AST statements/blocks.
	splitPoints := collectInnerSplitOffsets(bodyNode, startLine, len(lines))

	var result []model.Chunk
	part := 1
	cursor := 0
	for cursor < len(lines) {
		targetEnd := cursor + opts.MaxChunkLines
		if targetEnd >= len(lines) {
			targetEnd = len(lines)
		} else {
			// Snap to the latest inner block boundary within [cursor + MaxChunkLines/2, targetEnd].
			minSplit := cursor + opts.MaxChunkLines/2
			best := -1
			for _, sp := range splitPoints {
				if sp >= minSplit && sp <= targetEnd {
					best = sp
				}
			}
			if best > cursor {
				targetEnd = best
			}
		}

		subCode := strings.Join(lines[cursor:targetEnd], "\n")
		if part > 1 && signature != "" {
			subCode = fmt.Sprintf("// [continued] %s\n%s", signature, subCode)
		}

		subStartLine := startLine + cursor
		subEndLine := startLine + targetEnd - 1
		subName := fmt.Sprintf("%s#part%d", symbolName, part)

		result = append(result, buildChunk(
			relPath, lang, subName, kind, signature, parentSymbol,
			subStartLine, subEndLine, subCode,
		))

		if targetEnd >= len(lines) {
			break
		}
		nextCursor := targetEnd - opts.OverlapLines
		if nextCursor <= cursor {
			nextCursor = targetEnd
		}
		cursor = nextCursor
		part++
	}
	return result
}

func collectInnerSplitOffsets(bodyNode *tree_sitter.Node, chunkStartLine, totalLines int) []int {
	if bodyNode == nil {
		return nil
	}
	var offsets []int
	for i := uint(0); i < bodyNode.NamedChildCount(); i++ {
		child := bodyNode.NamedChild(i)
		if child == nil {
			continue
		}
		relOffset := int(child.StartPosition().Row) + 1 - chunkStartLine
		if relOffset > 0 && relOffset < totalLines {
			offsets = append(offsets, relOffset)
		}
	}
	return offsets
}

func buildChunk(
	relPath, lang, symbolName string,
	kind model.SymbolKind,
	signature, parentSymbol string,
	startLine, endLine int,
	code string,
) model.Chunk {
	return model.Chunk{
		FilePath:     relPath,
		Language:     lang,
		SymbolName:   symbolName,
		SymbolKind:   kind,
		Signature:    signature,
		ParentSymbol: parentSymbol,
		StartLine:    startLine,
		EndLine:      endLine,
		Code:         code,
		EnrichedText: model.BuildEnrichedText(relPath, symbolName, kind, code),
		ContentHash:  model.ComputeContentHash(relPath, code),
	}
}
