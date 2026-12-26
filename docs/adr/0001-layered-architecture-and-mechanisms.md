---
status: accepted
---

# Layered unidirectional architecture with portable Mechanisms

`colab-worker` uses a four-layer unidirectional architecture: `interfaces/ -> mechanisms/ -> core/ -> profiles/ + server/ + ops/`. `core/worker.py` is the single model-agnostic, task-agnostic multi-turn execution entry point, and all hard-won inference reliability features (hard thinking-budget clamping, prefix-cache-safe context compaction, tolerant schema normalization, loop guards, and Trajectory telemetry) live in `core/` so every Mechanism inherits them automatically.

`mechanisms/` is treated as first-class portable infrastructure rather than a task-specific adapter layer. It launches with two complementary Mechanisms—`dispatch` (free dynamic parallel fan-out for everyday subtasks) and `workflow` (a 1:1 port and enhancement of the code-constrained `run_workflow` engine: `agent`, `parallel`, `pipeline`, `phase`, strict JSON Schema validation, checkpointing, and telemetry)—and remains open to absorbing additional proven orchestration patterns as sibling modules without modifying `core/`.

## Considered Options

- **Antigravity Python SDK (`LocalOpenAIAgentConfig` / `localharness`)**: Rejected for Phase 1. `localharness` is a closed Go binary that drops custom OpenAI request fields (`thinking_token_budget`, `reasoning_effort`, `preserve_thinking`), and the SDK's workflow AST validator bans `print()` and drops `model=` kwargs on `agent()`.
- **DeepSeek Harness (`dsh`) as base runtime**: Rejected as a runtime host. `dsh` is a full-stack Node.js/Cordis developer-preview interactive environment that introduces a heavy runtime tax and breaks tight Python/vLLM control over hard budgets, prefix-cache compaction, and `run_workflow` compatibility. We selectively borrow its append-only Trajectory event log design and standard MCP extensibility instead.
- **Task-specific adapter layer**: Rejected. Framing `workflow` as a one-off glue adapter would under-model it; treating it as a portable Mechanism makes it reusable across hosts (CLI, Codex, Claude Code, Antigravity) with zero business logic leaking into `core/`.

## Consequences

- `core/` must never import from `mechanisms/`, `interfaces/`, or any downstream workflow repository.
- Downstream code-constrained workflows run unmodified on top of `mechanisms/workflow.py` and automatically benefit from every `core/` hardening improvement.
