```text
 ....    ....  ............ ....     .... ...........   ............   .........   ...   .........  
 ....    ....  ............ ....     .... ............. ............ .....  .....  .... ..... ..... 
 ....    ....  ....         ....     .... ....     .... ....         .....         .... ....        
 ............  ...........  ....     .... ............  ...........   ..........   ....  .......... 
 ....    ....  ....         ....     .... ...........   ....                .....  ....        .....
 ....    ....  ....         .....   ..... ....   .....  ....         ....    ....  .... ...     ....
 ....    ....  ............  ..........   ....     .... ............  ..........   .... ........... 
```

# Heuresis

**A local-first, AST-aware hybrid code search engine written from scratch in Go.**

[![CI](https://github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/actions/workflows/ci.yml)
[![Go](https://img.shields.io/badge/Go-1.26+-00ADD8?logo=go&logoColor=white)](https://go.dev)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Heuresis parses your codebase into syntactic AST units (functions, methods, structs, classes, interfaces, types) using **Tree-sitter**, indexes them in **both** a scratch-built code-aware **Okapi BM25** inverted index and a scratch-built multi-layer **HNSW** vector graph, fuses rankings via **Reciprocal Rank Fusion (RRF)**, and persists the entire dual index into a single crash-safe binary file (`.heuresis/index.bin`).

No Docker. No external vector database. No cloud API keys required.

---

## Why Heuresis?

| Problem with naive code search | How Heuresis solves it |
|---|---|
| `grep` / regex misses conceptual queries (*"where do we debounce file saves?"*) | Hybrid **BM25 + HNSW** semantic search fused via **RRF** (`k = 60`) |
| Fixed 500-character chunking cuts functions in half | **Tree-sitter AST chunking** extracts complete functions, methods, classes, structs, and interfaces with docstrings & parent context |
| Re-embedding the whole repo on every edit is slow | **SHA-256 content-addressed diffing** reuses cached vectors and only embeds modified or new chunks |
| Requires Docker, Qdrant, ChromaDB, or Python venvs | Single native Go binary + single atomic binary snapshot (`.heuresis/index.bin` with streaming IEEE CRC32 verification) |
| Breaks completely when Ollama is offline | Graceful **hybrid → lexical (BM25)** fallback with zero crashes |

---

## Architecture

```mermaid
flowchart LR
    W[".gitignore-Aware Walker"] --> AST["Tree-sitter Worker Pool"]
    AST --> DIFF["SHA-256 Content Diff"]
    DIFF --> BM25["Okapi BM25 Index"]
    DIFF --> EMB["Ollama /api/embed"]
    EMB --> HNSW["Multi-Layer HNSW Graph"]
    BM25 --> RRF["Concurrent Fan-Out + RRF"]
    HNSW --> RRF
    RRF --> CACHE["Dual LRU Cache"]
    BM25 <--> BIN[".heuresis/index.bin (CRC32)"]
    HNSW <--> BIN
    FS["Debounced fsnotify Watcher"] --> DIFF
```

### Under the Hood
- **AST Chunker (`internal/ast`):** Bounded `runtime.NumCPU()` worker pool with isolated per-worker Tree-sitter parsers; respects nested `.gitignore` rules (including `!` negations and `**`), skips binaries (512-byte null-byte sniff) and files >1 MiB, captures leading docstrings, and splits oversized >500-line symbols with 20-line overlap.
- **Code-Aware BM25 (`internal/bm25`):** Single-pass rune tokenizer splitting `camelCase`, `PascalCase`, acronyms (`HTTPServer`), `snake_case`, and digit boundaries while retaining full exact identifiers; Okapi BM25 (`k1 = 1.5`, `b = 0.75`) with field boosts (`3x` symbol name, `2x` signature/path, `1x` body).
- **Scratch-Built HNSW (`internal/hnsw`):** Multi-layer navigable small-world graph with 8-way loop-unrolled dot-product distance on L2-normalized vectors, typed binary heaps, pooled search scratch buffers, Malkov & Yashunin Algorithm 4 heuristic neighbor pruning, and 64-bit packed bitset tombstones.
- **Concurrency & Compaction (`internal/search`):** Fine-grained `sync.RWMutex` — AST parsing and Ollama HTTP embedding execute completely outside the lock; write locks are held only for microseconds to swap pointers, tombstone stale chunks, auto-compact when tombstones exceed 20%, and invalidate the dual LRU caches.
- **Crash-Safe Storage (`internal/store`):** Custom little-endian `HEUR` v1 binary codec with decode bounds checking, streaming IEEE CRC32 trailer, `fsync`, and Windows-safe atomic temp-file rename.

### Supported Languages
- **Go** (`.go`)
- **Python** (`.py`)
- **TypeScript** (`.ts`, `.tsx`)
- **JavaScript** (`.js`, `.jsx`, `.mjs`, `.cjs`)
- **C++** (`.cpp`, `.cc`, `.cxx`, `.hpp`, `.hh`, `.h`)

---

## Installation

### Prerequisites
- **Go 1.26+** with **CGO enabled** (`CGO_ENABLED=1`) and a C compiler (`gcc` / MinGW-w64 on Windows, Xcode Command Line Tools on macOS, `build-essential` on Linux — required by Tree-sitter C bindings).
- Make sure Go's binary folder (`$(go env GOPATH)/bin`, or `%USERPROFILE%\go\bin` on Windows) is in your system `PATH`.
- **Ollama** *(optional)* — only needed for hybrid/semantic vector search. Without Ollama, Heuresis works out of the box in fast AST-aware lexical (BM25) mode.

### Install via `go install`
```bash
go install github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/cmd/heuresis@latest
```

### Or build from source
```bash
git clone https://github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine.git
cd Heuresis-AST-Aware-Hybrid-Code-Search-Engine
go install ./cmd/heuresis
```

---

## Quick Start

### 1. Optional one-time semantic search setup
```bash
heuresis setup
```
Checks for Ollama and the default `qwen3-embedding:0.6b` embedding model (prompts `[Y/n]` to install/pull, or press `n` to run in zero-download lexical mode).

### 2. Index a repository
```bash
cd /path/to/your/repo
heuresis index
```
Writes `.heuresis/index.bin` in the repository root (add `.heuresis/` to your repo's `.gitignore`). Subsequent `heuresis index` runs reuse unchanged embeddings via SHA-256 diffing and skip rewriting `.heuresis/index.bin` when nothing changed.

### 3. Search your codebase
```bash
# Natural-language hybrid search (BM25 + HNSW + RRF)
heuresis search "debounce rapid file saves before patching"

# Filter by language, symbol kind, directory prefix, or file glob
heuresis search "verify token" --lang go --kind method --prefix internal/auth
heuresis search "retry queue" --lang py --glob "*worker*" --top 10

# Pure lexical (<1ms, works offline) or pure semantic mode
heuresis search "Compact" --mode lexical
heuresis search "graceful shutdown flush" --mode semantic

# Machine-readable JSON output
heuresis search "HNSW pruning" --json
```

Example terminal output:
```text
2 results · mode: hybrid · 45.6ms

#1  internal/watcher/watcher.go:248-276  scheduleDebounce  [method]
    RRF 0.0328  ·  BM25 8.41  ·  Vector 0.67
     248 │ func (w *Watcher) scheduleDebounce(relPath, absPath string) {
     249 │     w.mu.Lock()
     250 │     defer w.mu.Unlock()
...
```

> **Upward discovery:** Like `git`, `heuresis search` and `heuresis stats` automatically walk upward from any nested subdirectory to locate `.heuresis/index.bin`. They also auto-detect whichever `--model` was used to build that index.

### 4. Keep the index live while coding
```bash
heuresis watch
```
Reconciles any offline edits/deletions on startup, watches the repository recursively with a 300ms per-file debounce window, patches BM25 & HNSW incrementally, and flushes `.heuresis/index.bin` cleanly after idle bursts and on `Ctrl+C`.

### 5. Inspect index health
```bash
heuresis stats
heuresis stats --json
```

### 6. Connect AI coding agents via MCP
```bash
heuresis serve-mcp /path/to/your/repo
```
Add Heuresis to your MCP client config (`Antigravity`, `Claude Code`, `Cursor`):
```json
{
  "mcpServers": {
    "heuresis": {
      "command": "heuresis",
      "args": ["serve-mcp", "/path/to/your/repo"]
    }
  }
}
```
Exposes `search_code`, `get_symbol_context`, `list_file_symbols`, `index_status`, and `reindex` over native `stdio` using the official Go MCP SDK with live background watching. See [docs/MCP_IMPLEMENTATION.md](docs/MCP_IMPLEMENTATION.md) for architecture details.

### 7. Run retrieval evaluations & benchmarks
```bash
# Polyglot + self-repo ablations and HNSW scaling/memory profile
heuresis bench --self --report BENCHMARKS.md

# Deterministic offline CI run (no Ollama required)
heuresis bench --mock --self

# Go micro/macro benchmarks across core packages
go test -bench=. -benchmem -run=^$ ./internal/...
```

---

## Benchmarks

Verified against live Ollama (`qwen3-embedding:0.6b`, 1024-dim) and Go microbenchmarks — see **[BENCHMARKS.md](BENCHMARKS.md)** for full tables, methodology, and optimization history.

| Metric | Result |
|---|---:|
| `heuresis-self` AST Hybrid (`Recall@5` / `MRR@10` / `nDCG@10`) | **1.000** / **1.000** / **0.977** *(vs `0.792` / `0.663` / `0.697` naive 40-line BM25)* |
| `polyglot-5lang` AST Hybrid (`Recall@10` / `MRR@10` / `nDCG@10`) | **1.000** / **1.000** / **0.961** *(vs `0.611` / `0.778` / `0.720` naive 40-line BM25)* |
| Real 1024d HNSW Recall@10 vs brute-force (`efSearch=64`) | **1.0000** |
| HNSW Search (`2k × 128d`, `efSearch=64`) | **70.5 µs/op**, **650 B/op**, **4 allocs/op** |
| In-RAM Hybrid Search (uncached / LRU-cached) | **54.0 µs/op** / **1.09 µs/op** |
| Binary Snapshot Load (streaming CRC32 + full decode) | **136.8 MB/s** (`0.72 ms`) |
| Cold Index / Warm SHA-256 Reindex (455 chunks, live Ollama) | **11.8 s** / **257 ms** |

---

## CLI Reference

| Command | Description | Flags |
|---|---|---|
| `heuresis setup` | Interactive setup for local Ollama + embedding model | *(uses global flags)* |
| `heuresis index [path]` | Index or incrementally update a repository (default `.`) | `-f, --force` |
| `heuresis search <query>` | Hybrid, lexical, or semantic code search | `-m, --mode` *(default `hybrid`)*, `-k, --top` *(default `5`)*, `--lang`, `--kind`, `--prefix`, `--glob`, `-p, --path` *(default `.`)*, `--lines` *(default `12`)*, `--json` |
| `heuresis watch [path]` | Live debounced incremental file watcher (default `.`) | `--debounce` *(default `300ms`)* |
| `heuresis stats [path]` | Display files, chunks, tombstones, vectors, mode, disk size | `--json` |
| `heuresis serve-mcp [path]` | Run native `stdio` MCP server with live background watcher | `--no-watch`, `--debounce`, `--verbose` |
| `heuresis bench [path]` | Run retrieval ablations (Recall@K, MRR@10, nDCG@10) and HNSW profile | `--mock`, `--self`, `--skip-hnsw`, `--vectors`, `--dim`, `--queries`, `--report`, `--json` |

**Global flags:**
- `--model <name>` — Ollama embedding model (default `qwen3-embedding:0.6b`, or `HEURESIS_EMBED_MODEL`)
- `--ollama-url <url>` — Ollama server URL (default `http://localhost:11434`, or `HEURESIS_OLLAMA_URL`)
- `--no-color` — Disable ANSI color output (also respects `NO_COLOR`)

**Valid filter values:**
- `--lang`: `go` (`golang`), `python` (`py`), `typescript` (`ts`, `tsx`), `javascript` (`js`, `jsx`), `cpp` (`c++`, `cxx`)
- `--kind`: `function`, `method`, `class`, `struct`, `interface`, `type`, `block`
- `--mode`: `hybrid`, `lexical`, `semantic`

---

## Project Layout

```text
├── cmd/heuresis/          # Cobra CLI (setup, index, search, watch, stats, serve-mcp, bench) + terminal renderer
├── docs/                  # Architecture & MCP implementation guide
├── internal/
│   ├── model/             # Core Chunk, SearchFilter, SearchResult, IndexStats, filter parsers & SHA-256 hashing
│   ├── ast/               # .gitignore-aware walker + bounded Tree-sitter AST chunker pool
│   ├── bm25/              # Code-aware camelCase/snake_case tokenizer + Okapi BM25 inverted index
│   ├── embed/             # Embedder interface, batched Ollama client + deterministic test mock
│   ├── hnsw/              # Scratch-built multi-layer HNSW graph, 8-way unrolled dot product, typed heaps, bitset
│   ├── cache/             # Generic thread-safe LRU cache with atomic hit/miss counters
│   ├── search/            # sync.RWMutex hybrid engine, RRF fusion, metadata filters, outlines, compaction
│   ├── store/             # Custom little-endian binary codec (HEUR v1), CRC32 & atomic Windows-safe save
│   ├── watcher/           # Recursive fsnotify watcher + 300ms per-file channel debouncer
│   ├── mcp/               # Official Go MCP SDK stdio server, readiness barrier & 5 typed agent tools
│   └── eval/              # IR metrics (Recall@K, MRR@10, nDCG@10), AST vs naive ablations & HNSW profiler
└── .github/workflows/     # Automated CI running go vet & go test -race on Linux and Windows
```

---

## Running Tests

```bash
go vet ./...
go test -race ./...
```

---

## Roadmap

- [x] Tree-sitter AST chunking (Go, Python, TypeScript, JavaScript, C++)
- [x] Scratch-built Okapi BM25 + multi-layer HNSW + Reciprocal Rank Fusion
- [x] Crash-safe binary persistence (`.heuresis/index.bin`) + live debounced `fsnotify` watcher
- [x] Single-binary CLI (`setup`, `index`, `search`, `watch`, `stats`)
- [x] Native `stdio` MCP server (`heuresis serve-mcp`) for AI coding agents (Antigravity, Claude Code, Cursor)
- [x] Evaluation & benchmark suite (Recall@5, MRR@10, nDCG@10, AST vs naive ablations, HNSW latency & memory profiles)

---

## Built With & References

- [Tree-sitter](https://tree-sitter.github.io/) & [go-tree-sitter](https://github.com/tree-sitter/go-tree-sitter) for AST parsing
- [Ollama](https://ollama.com/) for local embedding inference
- [Cobra](https://github.com/spf13/cobra) for CLI command structure
- [fsnotify](https://github.com/fsnotify/fsnotify) for cross-platform filesystem notifications
- Malkov & Yashunin (2018), *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*
- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*
- Cormack, Clarke & Buettcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*

---

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Vansh Shrivas.
