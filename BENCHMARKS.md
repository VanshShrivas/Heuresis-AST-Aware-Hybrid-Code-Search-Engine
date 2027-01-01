# Heuresis Benchmarks & Evaluation

This document records verified retrieval quality ablations, end-to-end CLI timings, HNSW scaling profiles, and Go package microbenchmarks for **Heuresis**.

## Test Environment

- **Hardware:** Intel Core 5 210H (12 logical CPUs), Windows (`amd64`)
- **Go Runtime:** Go 1.27.5 (`CGO_ENABLED=1`)
- **Live Embedder:** Ollama v0.40.26 running `qwen3-embedding:0.6b` (1024-dim, 639 MB local model)

### Reproduce Locally

```bash
# Run polyglot + self-repo retrieval ablations and HNSW scaling profile (live Ollama)
heuresis bench --self

# Deterministic offline CI run (no Ollama required)
heuresis bench --mock --self

# Core package Go microbenchmarks
go test -bench=. -benchmem -run=^$ ./internal/ast ./internal/bm25 ./internal/hnsw ./internal/search ./internal/store
```

---

## Executive Summary

- **AST + Hybrid beats naive 40-line chunking decisively:** On `heuresis-self`, AST hybrid reaches **1.000 MRR@10**, **1.000 Recall@5**, and **0.977 nDCG@10** vs **0.663 MRR@10** and **0.697 nDCG@10** for naive 40-line BM25.
- **Zero test-file hijacks on conceptual queries:** On 10 hard zero-overlap natural-language queries, hybrid top-5 hit rate rose from **6/10 → 9/10** and test-file hijacks at `#1` dropped from **6/10 → 0/10**.
- **Sub-millisecond in-RAM search:** Hybrid search runs in **54.0 µs/op** uncached and **1.09 µs/op** LRU-cached; HNSW `ef=64` search over 2,000 vectors takes **70.5 µs/op** with just **4 heap allocations (650 B/op)** — down **99.4%** from 650 allocs/op at baseline.
- **Fast persistence & incremental reindexing:** Binary snapshot loads verify CRC32 and decode at **136.8 MB/s** (`0.72 ms` for 100 chunks); warm no-op reindex over 455 chunks completes in **257 ms** via SHA-256 content diffing.
- **100% HNSW recall on real 1024d code embeddings:** Against brute-force cosine search on live `qwen3-embedding:0.6b` vectors, HNSW achieves **1.0000 Recall@5 and Recall@10** across `efSearch = 16..128`.

---

## 1. Retrieval Quality Ablations (Live Ollama `qwen3-embedding:0.6b`)

All retrieval evaluations compare a naive fixed 40-line chunker against Tree-sitter AST chunking across lexical (`BM25`), semantic (`HNSW`), and hybrid (`BM25 + HNSW + RRF`) modes.

### `heuresis-self` (12 labeled queries, 450–455 AST chunks vs 399 naive chunks)

| Strategy | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| `naive_line_bm25` (baseline) | 0.417 | 0.792 | 0.833 | 0.663 | 0.697 |
| `ast_lexical` (BM25 only) | 0.750 | 0.958 | 0.958 | 0.958 | 0.928 |
| `ast_semantic` (before tuning) | 0.375 | 0.750 | 0.792 | 0.653 | 0.676 |
| `ast_semantic` (optimized) | 0.583 | 1.000 | 1.000 | 0.836 | 0.870 |
| `ast_hybrid` (before tuning) | 0.667 | 0.792 | 1.000 | 0.859 | 0.852 |
| **`ast_hybrid` (current)** | **0.833** | **1.000** | **1.000** | **1.000** | **0.977** |

### `polyglot-5lang` (18 labeled queries across Go, Python, TS, JS, C++; 23 AST chunks vs 8 naive chunks)

| Strategy | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| `naive_line_bm25` | 0.611 | 0.611 | 0.611 | 0.778 | 0.720 |
| `ast_lexical` | 0.833 | 0.972 | 0.972 | 1.000 | 0.950 |
| `ast_semantic` | 0.833 | 0.972 | 1.000 | 1.000 | 0.942 |
| **`ast_hybrid` (current)** | **0.833** | **0.972** | **1.000** | **1.000** | **0.961** |

### 10 Hard Zero-Overlap Conceptual Queries (this repository)

Queries phrased in plain English with minimal or zero exact identifier overlap against implementation files:

| Mode | Baseline Top-5 Hit Rate | Optimized Top-5 Hit Rate | Baseline `#1` Hit Rate | Optimized `#1` Hit Rate |
|---|---:|---:|---:|---:|
| `lexical` | 5 / 10 | 6 / 10 | 2 / 10 | 3 / 10 |
| `semantic` | 5 / 10 | 9 / 10 | 3 / 10 | 4 / 10 |
| **`hybrid`** | 6 / 10 | **9 / 10** | 3 / 10 | **5 / 10** *(0/10 test-file hijacks, down from 6/10)* |

---

## 2. End-to-End CLI Timings (Live Ollama)

Measured on the Heuresis repository itself (57 Go files, 455 AST chunks, `2.60 MB` `.heuresis/index.bin`):

| Operation | Measured Wall-Clock | Notes |
|---|---:|---|
| Cold full `heuresis index` | **11.8 s** | ~38.5 chunks/sec (dominated by local Ollama embedding inference) |
| Warm no-op `heuresis index` | **257 ms** | SHA-256 content diff reused all 455 chunks, 0 embeddings requested |
| `heuresis search --mode lexical` | **52 – 114 ms** | Includes OS process launch + `.heuresis/index.bin` CRC32 load |
| `heuresis search --mode semantic` | **85 – 176 ms** | Includes process launch + index load + Ollama HTTP query embedding |
| `heuresis search --mode hybrid` | **86 – 189 ms** | Includes process launch + index load + Ollama HTTP query embedding |

> In persistent MCP server mode (`heuresis serve-mcp`), the binary snapshot is loaded once into RAM at startup; subsequent in-memory hybrid queries execute in microseconds (see Section 4).

---

## 3. HNSW Scaling, Recall & Memory Profile

### Real 1024-dim Code Embeddings (`.heuresis/index.bin`, 453 live Qwen3 vectors)

| `efSearch` | Recall@5 vs Brute-Force | Recall@10 vs Brute-Force |
|---:|---:|---:|
| 16 | **1.0000** | **1.0000** |
| 32 | **1.0000** | **1.0000** |
| 64 *(default)* | **1.0000** | **1.0000** |
| 128 | **1.0000** | **1.0000** |

### Large-Scale Stress Profile (5,000 × 1024-dim Synthetic Vectors, 100 Queries)

| Metric | Baseline | After Typed Heaps | After 8-way DotProduct + `sync.Pool` | Cumulative Gain |
|---|---:|---:|---:|---:|
| Graph build time (`EfConstruction=200`) | 46,677 ms (107 vecs/s) | 37,716 ms (133 vecs/s) | **30,929 ms (162 vecs/s)** | **-33.7% (1.51x faster)** |
| Brute-force P50 query latency | 4.02 ms | 4.02 ms | **2.00 ms** | **-50.2% (2.01x faster)** |
| Live heap footprint | 20.68 MB (4,337 B/vec) | 20.68 MB | **20.68 MB (4,337 B/vec)** | ~4 KB vector + ~240 B graph overhead/vec |

*Note on synthetic recall:* Querying 1024-dim clustered data with uniformly random isotropic Gaussian vectors exhibits curse-of-dimensionality distance concentration (all pairwise cosines cluster near `0.00 ± 0.03`), yielding 51.6% Recall@10 at `ef=64` and 76.3% at `ef=128`. Real 1024-dim code embeddings are strongly clustered and achieve 100% recall at default `ef=64` as shown above.

---

## 4. Core Package Go Microbenchmarks

Captured on `HEAD` with `go test -bench=. -benchmem -run=^$ -benchtime=500ms ./internal/ast ./internal/bm25 ./internal/hnsw ./internal/search ./internal/store`:

| Package | Benchmark | Latency | Throughput | Bytes / op | Allocs / op |
|---|---|---:|---:|---:|---:|
| `internal/ast` | `BenchmarkChunkBytesGo` | 684.9 µs/op | 5.06 MB/s | 65,693 B | 1,096 |
| `internal/bm25` | `BenchmarkTokenize` | 4.73 µs/op | 27.93 MB/s | 2,776 B | 71 |
| `internal/bm25` | `BenchmarkBM25Search/docs=1000` | 367.8 µs/op | — | 91,744 B | 49 |
| `internal/bm25` | `BenchmarkBM25Search/docs=5000` | 1.73 ms/op | — | 378,945 B | 75 |
| `internal/hnsw` | `BenchmarkDotProduct1024` | 245.5–406.4 ns/op\* | — | **0 B** | **0** |
| `internal/hnsw` | `BenchmarkHNSWSearchVsBruteForce/hnsw_ef=32` *(2k × 128d)* | 61.3 µs/op | — | **392 B** | **4** |
| `internal/hnsw` | `BenchmarkHNSWSearchVsBruteForce/hnsw_ef=64` *(2k × 128d)* | 70.5 µs/op | — | **650 B** | **4** |
| `internal/hnsw` | `BenchmarkHNSWSearchVsBruteForce/brute_force` *(2k × 128d)* | 226.6 µs/op | — | 16,488 B | 4 |
| `internal/search` | `BenchmarkHybridSearchUncached` *(40 files, warmed vec)* | 54.0 µs/op | — | 27,501 B | 102 |
| `internal/search` | `BenchmarkHybridSearchLRUCached` | **1.09 µs/op** | — | 1,232 B | **4** |
| `internal/search` | `BenchmarkPatchFileIncremental` *(parse + re-index 1 file)* | 13.70 ms/op | — | 93,370 B | 543 |
| `internal/store` | `BenchmarkSnapshotSaveAndLoad/save` *(fsync + atomic rename)* | 2.73 ms/op | 35.89 MB/s | 99,989 B | 933 |
| `internal/store` | `BenchmarkSnapshotSaveAndLoad/load` *(CRC32 + full decode)* | 0.72 ms/op | **136.81 MB/s** | 233,581 B | 2,261 |

*\*`BenchmarkDotProduct1024` measures `245.5 ns/op` on an isolated single-package run (`-36.4%` vs `386.2 ns/op` baseline) and `406.4 ns/op` under sustained multi-package thermal load; allocations remain strictly `0 B/op`.*

### HNSW Search Optimization Progression (`2,000 × 128d`, `ef=64`)

| Iteration | Change | Latency | Memory / op | Allocs / op |
|---|---|---:|---:|---:|
| Baseline | `container/heap` + 4-way dot product + per-call scratch | 110.6 µs/op | 9,720 B/op | 650 |
| Iter 1 (`4592441`) | Typed binary heaps (zero `interface{}` boxing) | 104.0 µs/op | 4,552 B/op (-53.2%) | 8 (-98.8%) |
| Iter 3 (`4ae24ca`) | 8-way BCE `DotProduct` + `sync.Pool` scratch reuse | **70.5–85.4 µs/op** | **650 B/op (-93.3%)** | **4 (-99.4%)** |

---

## 5. Engineering Notes: What Worked & What Was Rejected

Every optimization was A/B tested against live Ollama (`qwen3-embedding:0.6b`) before keeping:

- **Kept — Asymmetric Qwen3 query instruction prefix (`4a3564b`):** Formatting queries with `"Instruct: Given a code search query, retrieve relevant code implementations\nQuery: ..."` while leaving document chunks raw lifted `heuresis-self` `ast_semantic` MRR@10 from `0.653 → 0.836` and Recall@5 from `0.750 → 1.000`.
- **Kept — Context-aware test-file RRF down-weighting (`da3b7bf`):** Applying a `0.65x` penalty to `*_test.*` / `*.spec.*` files (automatically bypassed when the query or path/glob filter mentions tests) eliminated all 6/10 test-file hijacks on conceptual queries while keeping test lookups first-class.
- **Kept — Query-time conversational stopword stripping in BM25 (`9eebe6e`):** Stripping English filler words from natural-language queries (with raw-term fallback when a query is all stopwords) improved `ast_hybrid` nDCG@10 on both `polyglot-5lang` (`0.956 → 0.961`) and `heuresis-self` (`0.969 → 0.977`).
- **Kept — Typed HNSW heaps + 8-way BCE `DotProduct` + `sync.Pool` (`4592441`, `4ae24ca`):** Cut HNSW search allocations by `99.4%` (`650 → 4`) and 5k × 1024d build time by `33.7%`.
- **Rejected — Extra BM25 signature weighting & `VectorWeight=1.25` on long queries:** A/B testing showed duplicating Go parameter types (`context`, `string`, `error`) inflated BM25 document lengths and regressed `heuresis-self` hybrid MRR@10 (`1.000 → 0.958`). Reverted cleanly.
