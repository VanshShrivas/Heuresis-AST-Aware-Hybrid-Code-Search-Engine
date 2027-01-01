# Heuresis MCP Server Implementation Guide

This document records every step taken to build Heuresis's native `stdio` Model Context Protocol (MCP) server (`heuresis serve-mcp`), along with the concrete engineering rationale behind each architectural and code-level decision.

---

## 1. Why an In-Process `stdio` MCP Server?

AI coding agents (Antigravity, Claude Code, Cursor, Windsurf) can shell out to `heuresis search`, but spawning a fresh process per query has three drawbacks:

1. **Repeated cold loads:** Every CLI invocation deserializes `.heuresis/index.bin` from disk and discards the warm LRU query/embedding caches on exit.
2. **Stale results between saves:** Without a long-lived process, agent edits are invisible to search until the agent remembers to run `heuresis index`.
3. **Unstructured output parsing:** Agents must parse terminal text or construct CLI flags manually instead of calling schema-validated tools.

Running `heuresis serve-mcp` keeps a single `search.Engine` hot in RAM, attaches the debounced `fsnotify` watcher in the background, preserves both LRU caches across queries, and exposes typed JSON-schema tools over standard MCP `stdio`.

---

## 2. Step-by-Step Implementation & Design Decisions

### Step 1: Promote Filter Parsers to `internal/model`
**Files:** `internal/model/types.go`, `internal/model/smoke_test.go`, `cmd/heuresis/commands.go`

- **What was done:** Moved `ParseSymbolKind` and `ParseLanguage` out of `cmd/heuresis/commands.go` into `internal/model/types.go` next to `ParseSearchMode`, and updated the CLI `search` command to call them.
- **Why this choice was taken:** Both `heuresis search` and the MCP `search_code` tool accept language aliases (`golang`, `py`, `ts`, `c++`) and symbol kinds (`function`, `method`, `struct`, etc.). Duplicating validation logic across packages risks drift where an alias works in the CLI but fails in MCP. Keeping normalization in `internal/model` establishes a single source of truth with zero extra dependencies.

---

### Step 2: Add AST File Outlines (`Engine.ListFileSymbols`)
**Files:** `internal/search/engine.go`, `internal/search/engine_test.go`

- **What was done:** Added a lightweight `FileSymbol` struct (symbol name, kind, signature, parent symbol, start/end lines — intentionally omitting full code bodies) and `Engine.ListFileSymbols(filePath string)`. Also introduced `normalizeQueryPath` to normalize Windows backslashes (`\`), leading `./`, and trailing slashes consistently for both `GetSymbolContext` and `ListFileSymbols`.
- **Why this choice was taken:**
  - **Token efficiency for agents:** Coding agents often want to see what functions or classes live in a 600-line file before deciding which symbol to inspect. Returning an outline directly from the already-indexed AST chunks avoids reading the entire file.
  - **Cross-platform path normalization:** On Linux, `filepath.ToSlash` does not rewrite backslashes because `\` is not the OS separator. Explicitly replacing `\` with `/` guarantees identical path matching whether an agent sends Windows or POSIX paths.
  - **Deterministic ambiguity detection:** If a caller passes a basename suffix like `util.go` and both `pkg/a/util.go` and `pkg/b/util.go` are indexed, Go map iteration order is randomized. Collecting and sorting all matching keys and returning an explicit ambiguity error listing every candidate prevents non-deterministic silent bugs and lets the agent pass a more specific path on the next call.
  - **Source-order sorting:** Sorting symbols by `(StartLine, EndLine, SymbolName)` presents the outline top-to-bottom exactly as a developer reads the file.

---

### Step 3: Adopt the Official Go MCP SDK & Build the Server Core
**Files:** `go.mod`, `go.sum`, `internal/mcp/server.go`, `internal/mcp/server_test.go`

- **What was done:** Added `github.com/modelcontextprotocol/go-sdk` (`v1.9.1`) and built `internal/mcp.Server` wrapping `*sdkmcp.Server`, `*search.Engine`, a startup readiness barrier, and the background `watcher.Watcher`.
- **Why this choice was taken:**
  - **Official SDK over hand-rolled framing:** `github.com/modelcontextprotocol/go-sdk/mcp` natively maintains MCP protocol compliance (`initialize` negotiation, `ping`, `notifications/cancelled` context cancellation, `StdioTransport`, `IOTransport`, and `NewInMemoryTransports`), and its generic `mcp.AddTool[In, Out]` automatically infers JSON Schema from Go struct tags, validates incoming arguments before invoking handlers, populates `StructuredContent`, and wraps Go errors into tool-level `IsError: true` responses.
  - **Non-blocking startup + readiness barrier (`readyCh`):** Many MCP clients enforce a 5 to 15 second timeout on the initial `initialize` handshake. If `serve-mcp` ran a cold `IndexWorkspace` (which may invoke Ollama across hundreds of chunks) before starting `mcpSrv.Run`, the client would time out and kill the server. Instead:
    1. If `.heuresis/index.bin` exists, it is loaded synchronously in milliseconds and `InitiallyIndexed: true` closes `readyCh` immediately while a catch-up sync runs asynchronously.
    2. If no index exists yet, `mcpSrv.Run` still starts immediately so `initialize`, `tools/list`, and `index_status` answer in <5ms, while query tools (`search_code`, `get_symbol_context`, `list_file_symbols`) call `WaitReady(ctx)` so the first search waits for initial indexing instead of falsely returning zero matches.
  - **Serialized write synchronization (`syncMu`):** `Engine`'s `sync.RWMutex` already protects concurrent searches against writes, but two simultaneous full `IndexWorkspace` calls (for example, startup catch-up running at the same moment an agent calls `reindex`) would do duplicate AST/embedding work and race on `store.SaveEngine`. Holding `syncMu` around sync and single-file reindex operations serializes writers cleanly while leaving concurrent reads completely unlocked.
  - **Clean shutdown ordering:** When the MCP client closes stdin or the process receives `SIGINT`/`SIGTERM`, `Run` cancels `bgCtx` and waits on `<-bgDone` before returning. Because `watcher.Watcher.Run` performs a final atomic `flushNow()` on context cancellation, pending edits are safely persisted to `.heuresis/index.bin` with zero leaked goroutines.

---

### Step 4: Implement the 5 Typed MCP Tools
**Files:** `internal/mcp/tools.go`, `internal/mcp/tools_test.go`

Each tool is registered with `sdkmcp.AddTool[In, Out]` and explicit `ToolAnnotations`:

| Tool | Annotations | Key Design Choices |
|---|---|---|
| `search_code` | `ReadOnlyHint: true`, `IdempotentHint: true`, `OpenWorldHint: false` | Clamps `top_k` to `[1, 25]` (default 5) and `max_lines` to `[1, 400]` (default 60) so huge generated blocks cannot blow up an agent's context window. Emits a `fallback_note` whenever `hybrid` degrades to `lexical` (Ollama offline or unembedded index). |
| `get_symbol_context` | `ReadOnlyHint: true`, `IdempotentHint: true`, `OpenWorldHint: false` | Wraps `Engine.GetSymbolContext` to return the full AST chunk, enclosing parent class/struct chunk, and sorted file siblings. Returns a tool error when missing so the LLM knows to fall back to `search_code`. |
| `list_file_symbols` | `ReadOnlyHint: true`, `IdempotentHint: true`, `OpenWorldHint: false` | Wraps `Engine.ListFileSymbols` to provide a compact file outline without loading file bodies. |
| `index_status` | `ReadOnlyHint: true`, `IdempotentHint: true`, `OpenWorldHint: false` | Intentionally skips `WaitReady(ctx)` so clients can poll progress (`indexing: true`, `watcher_active`) even during initial cold indexing. |
| `reindex` | `ReadOnlyHint: false`, `DestructiveHint: false`, `IdempotentHint: true`, `OpenWorldHint: false` | Supports both workspace-wide re-indexing (`force` optional) and fast single-file incremental patching (`file_path`). Rejects workspace-escaping paths (`../`, outside absolute paths, `.`) via `resolveWorkspaceFile`, and calls `Engine.DeleteFile` cleanly if the target file was removed from disk. |

- **Why dual text + structured output?** Returning a concise human-readable `TextContent` block alongside the typed `Out` struct (which the SDK places in `StructuredContent`) ensures compatibility with both older text-only MCP hosts and newer structured-tool clients without doubling the formatting logic.
- **Why `ToolAnnotations`?** Setting `ReadOnlyHint: true` and `OpenWorldHint: false` on the four query/inspection tools signals to MCP hosts that these calls cannot mutate files or reach external networks, allowing hosts to auto-approve them smoothly.
- **Why tool-level errors instead of protocol errors?** Returning a Go `error` from `ToolHandlerFor` makes the SDK pack the message into `CallToolResult{IsError: true}` rather than failing the JSON-RPC transport. When an agent passes an unsupported language (`"rust"`) or an ambiguous filename (`"util.go"`), it sees the corrective error message and recovers in its next turn.

---

### Step 5: Wire `heuresis serve-mcp` in the CLI
**Files:** `cmd/heuresis/mcp.go`, `cmd/heuresis/root.go`, `cmd/heuresis/cli_test.go`

- **What was done:** Added the `heuresis serve-mcp [path]` Cobra subcommand supporting `--no-watch`, `--debounce`, and `--verbose`, plus global `--model` and `--ollama-url` flags.
- **Why these choices were taken:**
  - **Upward discovery with unindexed fallback:** First validates that `[path]` exists via `resolveWorkspace`, then checks `findIndexedWorkspace`. If invoked from a nested subdirectory of an indexed repo, it attaches to the repository root automatically; if the repo has never been indexed, it serves the target directory and builds `.heuresis/index.bin` in the background.
  - **Stored model adoption:** Reuses `opts.loadIndexedEngine`, so if a repository was indexed with a non-default embedding model (e.g., `nomic-embed-text`), `serve-mcp` automatically queries Ollama with that exact model unless overridden via `--model` or `HEURESIS_EMBED_MODEL`.
  - **Strict `stdout` isolation:** In MCP `stdio` mode, any non-JSON-RPC byte written to `stdout` corrupts the stream. All diagnostics (`--verbose`) and corrupt-index warnings write exclusively to `cmd.ErrOrStderr()` behind a `sync.Mutex`.
  - **Testable transport selection:** Uses `&sdkmcp.StdioTransport{}` when bound to real `os.Stdin`/`os.Stdout`, and automatically switches to `&sdkmcp.IOTransport{}` when custom `io.Reader`/`io.Writer` pipes are injected via Cobra (`cmd.SetIn`/`cmd.SetOut`). This enables full end-to-end CLI tests without spawning subprocesses or polluting process stdio.

---

## 3. Verification & Hard Tests Written

Every piece was verified immediately with `go vet` and `go test -race -count=1`:

1. **Filter parser matrix (`internal/model/smoke_test.go`):** Case/whitespace normalization, all language aliases, and rejection of invalid kinds/languages.
2. **File outline edge cases (`internal/search/engine_test.go`):** Exact, `./`-prefixed, Windows backslash, and unique suffix paths; deterministic ambiguity error; missing/empty paths; live updates after `PatchFile` and removal after `DeleteFile`.
3. **Non-blocking handshake (`internal/mcp/server_test.go`):** Injects a 250ms artificial embedder delay on an unindexed repo and asserts `client.Connect` completes in under 150ms while `WaitReady` finishes background indexing and writes `.heuresis/index.bin`.
4. **Live watcher inside MCP (`internal/mcp/server_test.go` & `cmd/heuresis/cli_test.go`):** Modifies a `.go` file on disk while the MCP server is serving and verifies `search_code` surfaces the newly added symbol automatically.
5. **Security & failure modes (`internal/mcp/tools_test.go`):** Tests path traversal attempts (`../outside_secret.go`, `../../etc/passwd`, absolute external paths, `.`), offline Ollama degradation (`hybrid` -> `lexical` with `FallbackNote`), snippet truncation (`max_lines`), invalid filter tool errors, and missing-file deletion via `reindex`.
6. **Concurrency stress test (`internal/mcp/tools_test.go`):** Runs `index_status` non-blockingly during cold indexing, then hammers 8 concurrent `search_code` goroutines and 2 concurrent `reindex` goroutines simultaneously under Go's race detector.
7. **End-to-end CLI pipe & stdout purity (`cmd/heuresis/cli_test.go`):** Plants a corrupt `.heuresis/index.bin`, drives `heuresis serve-mcp <subdir> --verbose` over `io.Pipe()` with a real `sdkmcp.Client`, verifies the corruption warning lands on `stderr` without breaking JSON-RPC on `stdout`, and confirms both rebuilt search and live watcher updates succeed.

---

## 4. Connecting Heuresis to MCP Clients

Build and install the binary first:

```bash
go install ./cmd/heuresis
```

### Antigravity / Claude Code / Cursor (`mcpServers`)

```json
{
  "mcpServers": {
    "heuresis": {
      "command": "heuresis",
      "args": ["serve-mcp", "/path/to/your/repository"]
    }
  }
}
```

Optional flags:
- `--no-watch` to disable the background `fsnotify` watcher.
- `--debounce 500ms` to tune per-file save debouncing.
- `--verbose` to emit sync and watcher logs to `stderr`.
- `--model <name>` / `--ollama-url <url>` to override the local Ollama embedding configuration.
