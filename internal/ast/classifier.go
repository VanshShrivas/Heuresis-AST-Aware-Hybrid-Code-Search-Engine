package ast

import (
	"strings"

	tree_sitter "github.com/tree-sitter/go-tree-sitter"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

// extractedNode represents a candidate declaration discovered during AST traversal.
type extractedNode struct {
	node         *tree_sitter.Node // outer node (includes decorators/export/template wrappers)
	innerNode    *tree_sitter.Node // underlying declaration node (for signature/body lookup)
	symbolName   string
	symbolKind   model.SymbolKind
	parentSymbol string
	recurseBody  bool // true for classes/structs whose inner methods should also be extracted
}

// classifyNode inspects a Tree-sitter node and returns an extractedNode if it represents
// a top-level or nested code unit worth indexing for the given language.
func classifyNode(lang string, node *tree_sitter.Node, src []byte, parentSymbol string) (*extractedNode, bool) {
	kind := node.Kind()
	switch lang {
	case "go":
		return classifyGoNode(node, kind, src)
	case "python":
		return classifyPythonNode(node, kind, src, parentSymbol)
	case "typescript", "javascript":
		return classifyJSOrTSNode(node, kind, src, parentSymbol)
	case "cpp":
		return classifyCppNode(node, kind, src, parentSymbol)
	default:
		return nil, false
	}
}

func classifyGoNode(node *tree_sitter.Node, kind string, src []byte) (*extractedNode, bool) {
	switch kind {
	case "function_declaration":
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		return &extractedNode{
			node:       node,
			innerNode:  node,
			symbolName: name,
			symbolKind: model.KindFunction,
		}, true

	case "method_declaration":
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		recv := extractGoReceiverType(node, src)
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   model.KindMethod,
			parentSymbol: recv,
		}, true

	case "type_declaration":
		// Look for first type_spec child (handles `type Foo struct { ... }` and `type Bar interface { ... }`).
		for i := uint(0); i < node.NamedChildCount(); i++ {
			spec := node.NamedChild(i)
			if spec != nil && spec.Kind() == "type_spec" {
				name := childTextByField(spec, "name", src)
				if name == "" {
					continue
				}
				symKind := model.KindType
				if typeNode := spec.ChildByFieldName("type"); typeNode != nil {
					switch typeNode.Kind() {
					case "struct_type":
						symKind = model.KindStruct
					case "interface_type":
						symKind = model.KindInterface
					}
				}
				return &extractedNode{
					node:       node,
					innerNode:  spec,
					symbolName: name,
					symbolKind: symKind,
				}, true
			}
		}
	}
	return nil, false
}

func extractGoReceiverType(methodNode *tree_sitter.Node, src []byte) string {
	recv := methodNode.ChildByFieldName("receiver")
	if recv == nil {
		return ""
	}
	text := strings.TrimSpace(recv.Utf8Text(src))
	// Example: "(s *Server)" -> "Server", "(c *Cache[K, V])" -> "Cache"
	text = strings.TrimPrefix(text, "(")
	text = strings.TrimSuffix(text, ")")
	if idx := strings.IndexByte(text, '['); idx > 0 {
		text = text[:idx]
	}
	fields := strings.Fields(text)
	if len(fields) == 0 {
		return ""
	}
	return strings.TrimPrefix(fields[len(fields)-1], "*")
}

func classifyPythonNode(node *tree_sitter.Node, kind string, src []byte, parentSymbol string) (*extractedNode, bool) {
	if kind == "decorated_definition" {
		def := node.ChildByFieldName("definition")
		if def == nil {
			return nil, false
		}
		ex, ok := classifyPythonNode(def, def.Kind(), src, parentSymbol)
		if !ok {
			return nil, false
		}
		ex.node = node // include decorators in chunk range
		return ex, true
	}

	switch kind {
	case "function_definition":
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		symKind := model.KindFunction
		if parentSymbol != "" {
			symKind = model.KindMethod
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   symKind,
			parentSymbol: parentSymbol,
		}, true

	case "class_definition":
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   model.KindClass,
			parentSymbol: parentSymbol,
			recurseBody:  true,
		}, true
	}
	return nil, false
}

func classifyJSOrTSNode(node *tree_sitter.Node, kind string, src []byte, parentSymbol string) (*extractedNode, bool) {
	if kind == "export_statement" {
		decl := node.ChildByFieldName("declaration")
		if decl == nil {
			return nil, false
		}
		ex, ok := classifyJSOrTSNode(decl, decl.Kind(), src, parentSymbol)
		if !ok {
			return nil, false
		}
		ex.node = node // include `export` keyword in chunk range
		return ex, true
	}

	switch kind {
	case "function_declaration", "generator_function_declaration":
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   model.KindFunction,
			parentSymbol: parentSymbol,
		}, true

	case "method_definition":
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   model.KindMethod,
			parentSymbol: parentSymbol,
		}, true

	case "class_declaration", "abstract_class_declaration":
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   model.KindClass,
			parentSymbol: parentSymbol,
			recurseBody:  true,
		}, true

	case "interface_declaration":
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   model.KindInterface,
			parentSymbol: parentSymbol,
		}, true

	case "type_alias_declaration":
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   model.KindType,
			parentSymbol: parentSymbol,
		}, true

	case "lexical_declaration", "variable_declaration":
		// Handle `const foo = (...) => { ... }` or `const foo = function(...) { ... }`.
		for i := uint(0); i < node.NamedChildCount(); i++ {
			decl := node.NamedChild(i)
			if decl == nil || decl.Kind() != "variable_declarator" {
				continue
			}
			val := decl.ChildByFieldName("value")
			if val == nil {
				continue
			}
			if val.Kind() == "arrow_function" || val.Kind() == "function_expression" || val.Kind() == "function" {
				name := childTextByField(decl, "name", src)
				if name == "" {
					continue
				}
				return &extractedNode{
					node:         node,
					innerNode:    val,
					symbolName:   name,
					symbolKind:   model.KindFunction,
					parentSymbol: parentSymbol,
				}, true
			}
		}
	}
	return nil, false
}

func classifyCppNode(node *tree_sitter.Node, kind string, src []byte, parentSymbol string) (*extractedNode, bool) {
	if kind == "template_declaration" {
		for i := uint(0); i < node.NamedChildCount(); i++ {
			child := node.NamedChild(i)
			if child == nil {
				continue
			}
			if ex, ok := classifyCppNode(child, child.Kind(), src, parentSymbol); ok {
				ex.node = node // include `template<...>` header
				return ex, true
			}
		}
		return nil, false
	}

	switch kind {
	case "function_definition":
		name, owner := extractCppFunctionName(node, src)
		if name == "" {
			return nil, false
		}
		symKind := model.KindFunction
		effectiveParent := parentSymbol
		if owner != "" {
			effectiveParent = owner
		}
		if effectiveParent != "" {
			symKind = model.KindMethod
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   symKind,
			parentSymbol: effectiveParent,
		}, true

	case "class_specifier":
		if node.ChildByFieldName("body") == nil {
			return nil, false // forward declaration only
		}
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   model.KindClass,
			parentSymbol: parentSymbol,
			recurseBody:  true,
		}, true

	case "struct_specifier":
		if node.ChildByFieldName("body") == nil {
			return nil, false
		}
		name := childTextByField(node, "name", src)
		if name == "" {
			return nil, false
		}
		return &extractedNode{
			node:         node,
			innerNode:    node,
			symbolName:   name,
			symbolKind:   model.KindStruct,
			parentSymbol: parentSymbol,
			recurseBody:  true,
		}, true
	}
	return nil, false
}

func extractCppFunctionName(fnNode *tree_sitter.Node, src []byte) (name, owner string) {
	decl := fnNode.ChildByFieldName("declarator")
	for decl != nil {
		switch decl.Kind() {
		case "function_declarator":
			decl = decl.ChildByFieldName("declarator")
		case "pointer_declarator", "reference_declarator":
			decl = decl.ChildByFieldName("declarator")
		case "qualified_identifier":
			scope := childTextByField(decl, "scope", src)
			inner := childTextByField(decl, "name", src)
			return inner, scope
		case "identifier", "field_identifier", "destructor_name", "operator_name":
			return strings.TrimSpace(decl.Utf8Text(src)), ""
		default:
			return strings.TrimSpace(decl.Utf8Text(src)), ""
		}
	}
	return "", ""
}

func childTextByField(node *tree_sitter.Node, field string, src []byte) string {
	child := node.ChildByFieldName(field)
	if child == nil {
		return ""
	}
	return strings.TrimSpace(child.Utf8Text(src))
}
