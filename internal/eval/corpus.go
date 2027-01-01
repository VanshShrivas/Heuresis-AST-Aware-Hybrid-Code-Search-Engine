package eval

import (
	"os"
	"path/filepath"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

// Target identifies one expected ground-truth symbol with a graded relevance score (1 or 2).
type Target struct {
	FilePath   string `json:"file_path"`
	SymbolName string `json:"symbol_name"`
	Grade      int    `json:"grade"`
}

// QueryCase defines a single labeled evaluation query.
type QueryCase struct {
	ID       string             `json:"id"`
	Category string             `json:"category"` // exact, conceptual, filtered
	Query    string             `json:"query"`
	Filter   model.SearchFilter `json:"filter,omitempty"`
	Targets  []Target           `json:"targets"`
}

// CorpusFixture holds in-memory source files and labeled queries for reproducible evaluation.
type CorpusFixture struct {
	Name    string
	Files   map[string]string
	Queries []QueryCase
}

// Materialize writes all fixture files under dir and returns dir.
func (c CorpusFixture) Materialize(dir string) error {
	for rel, content := range c.Files {
		full := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			return err
		}
	}
	return nil
}

// DefaultPolyglotCorpus returns a multi-language repository fixture with realistic decoys
// across Go, Python, TypeScript, JavaScript, and C++.
func DefaultPolyglotCorpus() CorpusFixture {
	return CorpusFixture{
		Name: "polyglot-5lang",
		Files: map[string]string{
			"internal/auth/tokens.go": `package auth

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"time"
)

// TokenClaims stores verified session identity metadata.
type TokenClaims struct {
	UserID    string
	ExpiresAt time.Time
}

// VerifyHMACToken validates a signed bearer signature and rejects expired credentials.
func VerifyHMACToken(payload, signature, secret string) (bool, error) {
	if secret == "" {
		return false, errors.New("empty hmac secret")
	}
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write([]byte(payload))
	expected := hex.EncodeToString(mac.Sum(nil))
	return hmac.Equal([]byte(expected), []byte(signature)), nil
}

// RotateSigningKey replaces the active signing secret while preserving grace-window validation.
func RotateSigningKey(current, next string) []string {
	return []string{next, current}
}
`,
			"internal/storage/wal.go": `package storage

import "sync"

// WriteAheadLog appends framed durability records before flushing state snapshots.
type WriteAheadLog struct {
	mu      sync.Mutex
	records [][]byte
}

// AppendRecord writes one mutation frame to the write-ahead buffer.
func (w *WriteAheadLog) AppendRecord(frame []byte) int {
	w.mu.Lock()
	defer w.mu.Unlock()
	copied := append([]byte(nil), frame...)
	w.records = append(w.records, copied)
	return len(w.records)
}

// TruncateAfterCheckpoint discards replayed durability frames once a snapshot is durable.
func (w *WriteAheadLog) TruncateAfterCheckpoint(offset int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if offset >= len(w.records) {
		w.records = nil
		return
	}
	w.records = w.records[offset:]
}
`,
			"internal/scheduler/retry.go": `package scheduler

import "time"

// RetryPolicy controls exponential backoff timing between failed job attempts.
type RetryPolicy struct {
	BaseDelay time.Duration
	MaxDelay  time.Duration
}

// NextBackoffDelay doubles the retry interval per attempt and caps it at MaxDelay.
func (p RetryPolicy) NextBackoffDelay(attempt int) time.Duration {
	if attempt <= 0 {
		return p.BaseDelay
	}
	delay := p.BaseDelay << uint(attempt)
	if delay > p.MaxDelay {
		return p.MaxDelay
	}
	return delay
}
`,
			"services/rate_limiter.py": `import time

class SlidingWindowLimiter:
    """Enforces per-client request quotas across a rolling time window."""

    def __init__(self, limit: int, window_seconds: float):
        self.limit = limit
        self.window_seconds = window_seconds
        self.buckets = {}

    def allow_request(self, client_id: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        timestamps = [ts for ts in self.buckets.get(client_id, []) if ts > cutoff]
        if len(timestamps) >= self.limit:
            self.buckets[client_id] = timestamps
            return False
        timestamps.append(now)
        self.buckets[client_id] = timestamps
        return True

    def reset_client_quota(self, client_id: str) -> None:
        self.buckets.pop(client_id, None)
`,
			"services/session_sweeper.py": `class SessionSweeper:
    """Reclaims expired user sessions and orphaned worker locks."""

    def __init__(self, store):
        self.store = store

    def evict_expired_sessions(self, now_ts: int) -> int:
        expired = [sid for sid, exp in self.store.items() if exp < now_ts]
        for sid in expired:
            del self.store[sid]
        return len(expired)
`,
			"web/src/debounce.ts": `export interface DebouncedCall<T extends (...args: any[]) => void> {
  (...args: Parameters<T>): void;
  cancel(): void;
}

// Coalesce rapid UI input bursts so expensive callbacks fire only after a quiet window.
export function createDebouncedCallback<T extends (...args: any[]) => void>(
  fn: T,
  waitMs: number
): DebouncedCall<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const wrapped = ((...args: Parameters<T>) => {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
    timer = setTimeout(() => fn(...args), waitMs);
  }) as DebouncedCall<T>;
  wrapped.cancel = () => {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
  };
  return wrapped;
}
`,
			"web/src/table_sort.js": `// Stable comparator for sorting search hit rows by descending fused score.
export function sortSearchRowsByScore(rows) {
  return [...rows].sort((a, b) => {
    if (b.score !== a.score) {
      return b.score - a.score;
    }
    return a.id - b.id;
  });
}

export function formatLatencyBadge(ms) {
  if (ms < 1) {
    return "<1ms";
  }
  return ms.toFixed(1) + "ms";
}
`,
			"native/ring_buffer.cpp": `#include <vector>
#include <cstddef>

template <typename T>
class LockFreeRingBuffer {
public:
    explicit LockFreeRingBuffer(std::size_t capacity) : buf_(capacity), head_(0), tail_(0) {}

    bool tryPush(const T& item) {
        std::size_t next = (head_ + 1) % buf_.size();
        if (next == tail_) {
            return false;
        }
        buf_[head_] = item;
        head_ = next;
        return true;
    }

    bool tryPop(T& out) {
        if (tail_ == head_) {
            return false;
        }
        out = buf_[tail_];
        tail_ = (tail_ + 1) % buf_.size();
        return true;
    }

private:
    std::vector<T> buf_;
    std::size_t head_;
    std::size_t tail_;
};
`,
		},
		Queries: []QueryCase{
			{
				ID:       "exact-hmac",
				Category: "exact",
				Query:    "VerifyHMACToken",
				Targets:  []Target{{FilePath: "internal/auth/tokens.go", SymbolName: "VerifyHMACToken", Grade: 2}},
			},
			{
				ID:       "exact-wal-truncate",
				Category: "exact",
				Query:    "TruncateAfterCheckpoint",
				Targets:  []Target{{FilePath: "internal/storage/wal.go", SymbolName: "TruncateAfterCheckpoint", Grade: 2}},
			},
			{
				ID:       "exact-ring-push",
				Category: "exact",
				Query:    "tryPush LockFreeRingBuffer",
				Targets: []Target{
					{FilePath: "native/ring_buffer.cpp", SymbolName: "tryPush", Grade: 2},
					{FilePath: "native/ring_buffer.cpp", SymbolName: "LockFreeRingBuffer", Grade: 1},
				},
			},
			{
				ID:       "exact-debounce-ts",
				Category: "exact",
				Query:    "createDebouncedCallback",
				Targets:  []Target{{FilePath: "web/src/debounce.ts", SymbolName: "createDebouncedCallback", Grade: 2}},
			},
			{
				ID:       "concept-auth-signature",
				Category: "conceptual",
				Query:    "validate signed bearer signature with hmac secret",
				Targets:  []Target{{FilePath: "internal/auth/tokens.go", SymbolName: "VerifyHMACToken", Grade: 2}},
			},
			{
				ID:       "concept-key-rotation",
				Category: "conceptual",
				Query:    "rotate active signing secret grace window",
				Targets:  []Target{{FilePath: "internal/auth/tokens.go", SymbolName: "RotateSigningKey", Grade: 2}},
			},
			{
				ID:       "concept-wal-durability",
				Category: "conceptual",
				Query:    "discard replayed durability frames after snapshot checkpoint",
				Targets: []Target{
					{FilePath: "internal/storage/wal.go", SymbolName: "TruncateAfterCheckpoint", Grade: 2},
					{FilePath: "internal/storage/wal.go", SymbolName: "AppendRecord", Grade: 1},
				},
			},
			{
				ID:       "concept-exponential-backoff",
				Category: "conceptual",
				Query:    "double retry interval per failed attempt capped at max delay",
				Targets: []Target{
					{FilePath: "internal/scheduler/retry.go", SymbolName: "NextBackoffDelay", Grade: 2},
					{FilePath: "internal/scheduler/retry.go", SymbolName: "RetryPolicy", Grade: 1},
				},
			},
			{
				ID:       "concept-rate-limit",
				Category: "conceptual",
				Query:    "enforce per client request quota sliding time window",
				Targets: []Target{
					{FilePath: "services/rate_limiter.py", SymbolName: "allow_request", Grade: 2},
					{FilePath: "services/rate_limiter.py", SymbolName: "SlidingWindowLimiter", Grade: 1},
				},
			},
			{
				ID:       "concept-session-evict",
				Category: "conceptual",
				Query:    "reclaim expired user sessions orphaned locks",
				Targets: []Target{
					{FilePath: "services/session_sweeper.py", SymbolName: "evict_expired_sessions", Grade: 2},
					{FilePath: "services/session_sweeper.py", SymbolName: "SessionSweeper", Grade: 1},
				},
			},
			{
				ID:       "concept-debounce-ui",
				Category: "conceptual",
				Query:    "coalesce rapid input bursts wait timer callback",
				Targets:  []Target{{FilePath: "web/src/debounce.ts", SymbolName: "createDebouncedCallback", Grade: 2}},
			},
			{
				ID:       "concept-sort-rows",
				Category: "conceptual",
				Query:    "sort search hit rows by descending fused score",
				Targets:  []Target{{FilePath: "web/src/table_sort.js", SymbolName: "sortSearchRowsByScore", Grade: 2}},
			},
			{
				ID:       "concept-ring-pop",
				Category: "conceptual",
				Query:    "pop item from circular ring buffer tail index",
				Targets: []Target{
					{FilePath: "native/ring_buffer.cpp", SymbolName: "tryPop", Grade: 2},
					{FilePath: "native/ring_buffer.cpp", SymbolName: "LockFreeRingBuffer", Grade: 1},
				},
			},
			{
				ID:       "filter-python-method",
				Category: "filtered",
				Query:    "reset client quota bucket",
				Filter:   model.SearchFilter{Language: "python", SymbolKind: model.KindMethod},
				Targets:  []Target{{FilePath: "services/rate_limiter.py", SymbolName: "reset_client_quota", Grade: 2}},
			},
			{
				ID:       "filter-go-struct",
				Category: "filtered",
				Query:    "write ahead durability buffer",
				Filter:   model.SearchFilter{Language: "go", SymbolKind: model.KindStruct},
				Targets:  []Target{{FilePath: "internal/storage/wal.go", SymbolName: "WriteAheadLog", Grade: 2}},
			},
			{
				ID:       "filter-ts-interface",
				Category: "filtered",
				Query:    "debounced cancel signature",
				Filter:   model.SearchFilter{Language: "typescript", SymbolKind: model.KindInterface},
				Targets:  []Target{{FilePath: "web/src/debounce.ts", SymbolName: "DebouncedCall", Grade: 2}},
			},
			{
				ID:       "filter-js-prefix",
				Category: "filtered",
				Query:    "format latency milliseconds badge",
				Filter:   model.SearchFilter{PathPrefix: "web/src", FileGlob: "*.js"},
				Targets:  []Target{{FilePath: "web/src/table_sort.js", SymbolName: "formatLatencyBadge", Grade: 2}},
			},
			{
				ID:       "filter-cpp-class",
				Category: "filtered",
				Query:    "ring buffer capacity head tail",
				Filter:   model.SearchFilter{Language: "cpp", SymbolKind: model.KindClass},
				Targets:  []Target{{FilePath: "native/ring_buffer.cpp", SymbolName: "LockFreeRingBuffer", Grade: 2}},
			},
		},
	}
}

// SelfRepoQueries returns labeled queries targeting the Heuresis codebase itself.
func SelfRepoQueries() []QueryCase {
	return []QueryCase{
		{
			ID:       "self-hnsw-prune",
			Category: "exact",
			Query:    "selectNeighborsHeuristic",
			Targets:  []Target{{FilePath: "internal/hnsw/graph.go", SymbolName: "selectNeighborsHeuristic", Grade: 2}},
		},
		{
			ID:       "self-rename-retry",
			Category: "conceptual",
			Query:    "retry atomic rename on Windows NTFS sharing locks",
			Targets: []Target{
				{FilePath: "internal/store/persistence.go", SymbolName: "renameWithRetry", Grade: 2},
				{FilePath: "internal/store/persistence.go", SymbolName: "Save", Grade: 1},
			},
		},
		{
			ID:       "self-rrf-fusion",
			Category: "conceptual",
			Query:    "merge ranked BM25 and HNSW candidate lists reciprocal rank fusion",
			Targets:  []Target{{FilePath: "internal/search/rrf.go", SymbolName: "FuseRRF", Grade: 2}},
		},
		{
			ID:       "self-ast-split",
			Category: "conceptual",
			Query:    "split oversized long functions at inner block boundaries with line overlap",
			Targets: []Target{
				{FilePath: "internal/ast/chunker.go", SymbolName: "makeChunksWithSplit", Grade: 2},
				{FilePath: "internal/ast/chunker.go", SymbolName: "collectInnerSplitOffsets", Grade: 1},
			},
		},
		{
			ID:       "self-tokenizer-camel",
			Category: "conceptual",
			Query:    "split camelCase acronyms and digit boundaries into lowercase tokens",
			Targets: []Target{
				{FilePath: "internal/bm25/tokenizer.go", SymbolName: "appendCamelAndDigitParts", Grade: 2},
				{FilePath: "internal/bm25/tokenizer.go", SymbolName: "Tokenize", Grade: 1},
			},
		},
		{
			ID:       "self-crc32-decode",
			Category: "conceptual",
			Query:    "validate magic header version bounds and trailing crc32 checksum",
			Targets:  []Target{{FilePath: "internal/store/codec.go", SymbolName: "decodeSnapshot", Grade: 2}},
		},
		{
			ID:       "self-watcher-debounce",
			Category: "conceptual",
			Query:    "collapse rapid editor save bursts per file debounce timer flush",
			Targets:  []Target{{FilePath: "internal/watcher/watcher.go", SymbolName: "Run", Grade: 2}},
		},
		{
			ID:       "self-hnsw-dot",
			Category: "conceptual",
			Query:    "unrolled inner product dot product four accumulators",
			Targets:  []Target{{FilePath: "internal/hnsw/distance.go", SymbolName: "DotProduct", Grade: 2}},
		},
		{
			ID:       "self-lru-evict",
			Category: "conceptual",
			Query:    "evict least recently used node when cache capacity is full",
			Targets:  []Target{{FilePath: "internal/cache/lru.go", SymbolName: "Put", Grade: 2}},
		},
		{
			ID:       "self-ollama-retry",
			Category: "conceptual",
			Query:    "embed batch with retry backoff and keep alive",
			Targets: []Target{
				{FilePath: "internal/embed/ollama.go", SymbolName: "embedBatchWithRetry", Grade: 2},
				{FilePath: "internal/embed/ollama.go", SymbolName: "doEmbedRequest", Grade: 1},
			},
		},
		{
			ID:       "self-mcp-traversal",
			Category: "conceptual",
			Query:    "prevent path traversal outside indexed workspace root",
			Targets:  []Target{{FilePath: "internal/mcp/tools.go", SymbolName: "resolveWorkspaceFile", Grade: 2}},
		},
		{
			ID:       "self-filter-outline",
			Category: "filtered",
			Query:    "list active AST declarations sorted top to bottom",
			Filter:   model.SearchFilter{Language: "go", SymbolKind: model.KindMethod, PathPrefix: "internal/search"},
			Targets:  []Target{{FilePath: "internal/search/engine.go", SymbolName: "ListFileSymbols", Grade: 2}},
		},
	}
}
