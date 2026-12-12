package bm25_test

import (
	"reflect"
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
)

func TestTokenizeCodeConventions(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  []string
	}{
		{
			name:  "camelCase retains subwords and exact identifier",
			input: "reclaimOrphanedLocks",
			want:  []string{"reclaim", "orphaned", "locks", "reclaimorphanedlocks"},
		},
		{
			name:  "PascalCase with leading acronym",
			input: "HTTPServerConfig",
			want:  []string{"http", "server", "config", "httpserverconfig"},
		},
		{
			name:  "snake_case retains subwords and exact identifier",
			input: "evict_expired_tokens",
			want:  []string{"evict", "expired", "tokens", "evict_expired_tokens"},
		},
		{
			name:  "alphanumeric transitions sha256Hash and short v2",
			input: "sha256Hash v2",
			want:  []string{"sha", "256", "hash", "sha256hash", "v2"},
		},
		{
			name:  "file path and qualified C++ symbol",
			input: "internal/hnsw/graph.go Graph::InsertNode",
			want:  []string{"internal", "hnsw", "graph", "go", "graph", "insert", "node", "insertnode"},
		},
		{
			name:  "leading/trailing underscores and 1-char noise dropped",
			input: "def __init__(self, x, i, db_id):",
			want:  []string{"def", "init", "self", "db", "id", "db_id"},
		},
		{
			name:  "empty and punctuation-only input",
			input: "   ___  () {} :: // ",
			want:  nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := bm25.Tokenize(tc.input)
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("Tokenize(%q)\n got: %v\nwant: %v", tc.input, got, tc.want)
			}
		})
	}
}
