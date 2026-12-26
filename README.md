# colab-worker

Portable cloud and local multi-agent worker runtime built for self-hosted OpenAI-compatible inference (e.g., vLLM on Google Colab A100/H100/G4 GPUs) and commercial APIs, with adaptive concurrency, code-constrained workflows, and official MCP SDK integration.

## Architecture

Four strictly unidirectional layers (`interfaces/ -> mechanisms/ -> core/ -> profiles/ + server/ + ops/`):

```text
Layer 4 · Interfaces     interfaces/   cli.py | mcp_server.py (async MCP)
                              │
Layer 3 · Mechanisms     mechanisms/   dispatch.py (fan-out) | workflow.py (run_workflow)
                              │
Layer 2 · Execution Core core/         worker.py (single model/task-agnostic entry)
                                       client.py | context.py | schema.py | trajectory.py
                                       tools/ (registry.py | builtins.py | mcp_bridge.py)
                              │
Layer 1 · Infra & Config profiles/     declarative <model>/{presets.json, <gpu>.env}
                         server/       serve_vllm.sh (uv + rg) | cache_sync.sh (Releases)
                         ops/          decoupled Runtime Server lifecycle & nohup jobs
```

Key design properties:

- **Single unified entry**: Every Mechanism calls `core/worker.py` and inherits hard `thinking_token_budget` clamping, 70% Prefix-Cache-safe batch context compaction, pre-call `core/schema.py` normalization, loop guards, and append-only Trajectory telemetry.
- **Two Execution Planes**: `local` executes tools against the caller's workspace over a remote inference URL; `remote` runs detached `nohup` snapshots against `127.0.0.1` on the Runtime Server host.
- **Adaptive concurrency**: Gates request admission via `/v1/models` and Prometheus `/metrics` (`vllm:kv_cache_usage_perc < 0.80` and `vllm:num_requests_waiting == 0`), falling back to semaphore + HTTP 429 AIMD backoff when `/metrics` is absent.
- **Lean dependencies & zero private coupling**: Standard leaf dependencies (`openai`/`httpx`, `jsonschema`, official `mcp` Python SDK, system `ripgrep`), Claude/Codex 6 built-in primitives under explicit Permission Modes (`read_only`, `verify`, `coding`), and `eager`/`lazy` Tool Loading Modes.
- **Lightweight Git tree**: Compile caches live exclusively as GitHub Releases Assets keyed by a multi-dimensional Compile Cache Key—never committed to Git.

## Planned Repository Structure

```text
colab-worker/
├── AGENTS.md
├── GLOSSARY.md
├── pyproject.toml                   # Planned (Phase 1)
├── profiles/                        # Planned (Phase 1): model × hardware configs
│   └── qwen4-35b-a3b/
│       ├── presets.json
│       ├── a100-40g.env
│       ├── h100-80g.env
│       └── g4-96g.env
├── server/                          # Planned (Phase 1): serve_vllm.sh, cache_sync.sh
├── src/colab_worker/
│   ├── core/                        # Planned (Phase 1): client, context, schema, trajectory, worker, tools/
│   ├── mechanisms/                  # Planned (Phase 1): dispatch.py, workflow.py
│   ├── ops/                         # Planned (Phase 2): colab_runtime.py, tunnel.py, remote_jobs.py
│   └── interfaces/                  # cli.py (Phase 1), mcp_server.py (Phase 2)
├── tests/                           # Planned (Phase 1 & 2)
└── docs/
    ├── agents/                      # Repository conventions
    ├── adr/                         # Accepted architectural decisions
    └── research/                    # Primary-source benchmarks & negative results
```

## Roadmap

- **Phase 0 (current)**: Governance template, `GLOSSARY.md`, ADRs, and Qwen4 calibration research baseline.
- **Phase 1**: `profiles/`, `server/`, complete `core/` (including `tools/registry.py`, `builtins.py`, `mcp_bridge.py`), `mechanisms/` (`dispatch.py`, `workflow.py`), `interfaces/cli.py`, and offline test suite (after Target 3 blind validation locks final `qwen4-35b-a3b` Presets).
- **Phase 2**: `ops/` (sequential multi-account failover, single-flight session lock, tunnel & detached `nohup` job manager) and `interfaces/mcp_server.py` (async multi-client MCP server).

## Documentation

- [GLOSSARY.md](GLOSSARY.md) — Canonical domain vocabulary and avoided synonyms
- [docs/adr/0001-layered-architecture-and-mechanisms.md](docs/adr/0001-layered-architecture-and-mechanisms.md) — Four-layer unidirectional architecture and portable Mechanisms
- [docs/adr/0002-tool-reuse-and-lean-dependencies.md](docs/adr/0002-tool-reuse-and-lean-dependencies.md) — Lean dependencies, tool reuse, Permission Modes, and schema normalization
- [docs/adr/0003-decoupled-server-adaptive-concurrency-and-release-cache.md](docs/adr/0003-decoupled-server-adaptive-concurrency-and-release-cache.md) — Decoupled Runtime Server, adaptive concurrency, and Release compile caches
- [docs/research/01-qwen4-multiturn-benchmark.md](docs/research/01-qwen4-multiturn-benchmark.md) — Qwen4-35B-A3B empirical calibration, concurrency sweeps, and failure modes
