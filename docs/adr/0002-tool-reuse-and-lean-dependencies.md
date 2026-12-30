---
status: accepted
---

# Lean standard leaf dependencies and decoupled tool reuse

Rather than enforcing artificial pure-stdlib rewrites or bundling heavy meta-frameworks (e.g., LangChain, OpenHands, or Node.js runtimes), `colab-worker` installs a lean set of standard, durable leaf dependencies via `uv`: `httpx`, `jsonschema`, `uvicorn`, the official `mcp` Python SDK, and system `ripgrep` (`rg`).

`colab-worker` has zero dependency on private personal helper repositories (such as private `fastkit`). Built-in core tools standardize on the six timeless coding-agent primitives converged on by mature harnesses (`read_file`, `grep` via `rg`, `glob` via `rg --files`, policy-gated `bash`, and opt-in `edit_file` / `write_file`), plus a thin compatibility alias where an external workflow prompt expects `batch_search`. Tools are governed by a unified registry supporting two Permission Modes (`read_only`, `coding`), `eager` / `lazy` Tool Loading Modes, and `mcp_bridge.py` powered by the official `mcp` Python SDK for external tool servers.

Because open-weight models routinely emit minor argument formatting drift (case/underscore mismatches, relative paths, digit strings for integer fields, stringified JSON payloads), `core/schema.py` applies mandatory pre-call tolerant normalization before dispatching to either built-in tools or external MCP servers.

## Considered Options

- **Strict zero-dependency stdlib core**: Rejected. Rewriting HTTP pooling, JSON Schema validation, MCP framing, and regex search in stdlib introduces avoidable bugs (as demonstrated when a custom `shlex.split` search parser stripped regex backslashes during benchmarking).
- **Coupling to private helper tools**: Rejected. Keeps the public repository self-contained and long-lived; any personal tool can be attached externally via MCP at runtime.
- **Relying solely on strict MCP validation to eliminate tool errors**: Rejected. MCP eliminates implementation bugs in third-party tools, but strict MCP servers still reject malformed open-weight model arguments unless `core/schema.py` normalizes them first.
- **Soft intermediate `verify` Permission Mode (shell enabled, file writes hidden)**: Rejected. Shell execution can still mutate workspace files directly, creating an illusory boundary; aligned with mature native harnesses, zero-pollution verification uses `coding` combined with isolated `workspace="worktree"`.

## Consequences

- Tool execution guardrails (path jail, caller-declared Permission Mode allowlists, and command timeouts) remain strictly fail-closed to prevent accidental mutations and enforce declared execution scope on trusted operator environments (see ADR-0000), while argument formatting stays tolerant and normalized.
- External ecosystems (filesystems, GitHub, browsers, databases, code outline servers) plug in without custom protocol code or core changes.
