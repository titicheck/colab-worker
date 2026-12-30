# colab-worker

Portable cloud and local multi-agent worker runtime built for self-hosted OpenAI-compatible inference (e.g., vLLM on Google Colab A100/H100/G4 GPUs) and commercial APIs, with adaptive concurrency, code-constrained workflows, and official MCP SDK integration.

## Architecture

Four strictly unidirectional layers (`interfaces/ -> mechanisms/ -> core/ -> profiles/ + server/ + ops/`):

```text
Layer 4 · Interfaces     interfaces/   cli.py | mcp_server.py (async MCP)
                              │
Layer 3 · Mechanisms     mechanisms/   dispatch.py | workflow.py | jobs.py (JobRuntime)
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

- **Single unified entry**: Every Mechanism calls `core/worker.py` and inherits hard `thinking_token_budget` clamping, two-stage hybrid Prefix-Cache-safe context compaction (`85%` Stage-1 micro-compaction with `80%` anti-thrash escalation / `92%` Stage-2 LLM semantic handoff), pre-call `core/schema.py` normalization, loop guards, and append-only Trajectory telemetry.
- **Two Execution Planes**: `local` executes tools against the caller's workspace over a remote inference URL; `remote` runs detached `nohup` snapshots against `127.0.0.1` on the Runtime Server host.
- **Adaptive concurrency**: Gates request admission via `/v1/models` and Prometheus `/metrics` using per-GPU watermarks loaded from `.env` (fallback conservative defaults: `vllm:kv_cache_usage_perc < 0.80` and `vllm:num_requests_waiting == 0` at high KV), falling back to semaphore + HTTP 429 AIMD backoff when `/metrics` is absent.
- **Lean dependencies & zero private coupling**: Standard leaf dependencies (`httpx`, `jsonschema`, `uvicorn`, official `mcp` Python SDK, system `ripgrep`), Claude/Codex 6 built-in primitives under explicit Permission Modes (`read_only`, `coding`), and `eager`/`lazy` Tool Loading Modes.
- **Lightweight Git tree**: Compile caches live exclusively as GitHub Releases Assets keyed by a multi-dimensional Compile Cache Key—never committed to Git.

## Repository Structure

```text
colab-worker/
├── AGENTS.md
├── GLOSSARY.md
├── pyproject.toml                   # Lean leaf deps: httpx, jsonschema, uvicorn, mcp
├── profiles/                        # Model × hardware declarative configs
│   └── qwen4-35b-a3b/
│       ├── presets.json             # 4 native tiers (none / low / high / xhigh)
│       ├── a100-40g.env             # [VERIFIED] A100 40GB AWQ-W4A16 profile
│       ├── h100-80g.env             # [UNVERIFIED] H100 80GB FP8 profile
│       └── g4-96g.env               # [VERIFIED] G4 96GB FP8 + NVFP4 KV (GPU_MEM_UTIL=auto, 0.88/0.82/0.75/4)
├── server/                          # serve_vllm.sh, cache_sync.sh (Release compile caches)
├── src/colab_worker/
│   ├── __main__.py                  # python -m colab_worker entry point
│   ├── core/                        # client, context, schema, trajectory, worker, tools/
│   ├── mechanisms/                  # dispatch.py, workflow.py, jobs.py (JobRuntime)
│   ├── ops/                         # tunnel.py, remote_jobs.py, remote_entry.py (Phase 2A); colab_runtime.py (Phase 2B)
│   └── interfaces/                  # cli.py (cw presets/run/workflow/jobs/cache); mcp_server.py (Phase 2B)
├── tests/                           # Zero-CU offline unit + mock OpenAI + workflow + MCP tests
└── docs/
    ├── calibration-playbook.md      # Standardized 4-layer calibration SOP (model & GPU onboarding)
    ├── agents/                      # Repository conventions
    ├── adr/                         # Accepted architectural decisions
    └── research/                    # Primary-source benchmarks & calibration ledger (§§8, 10–11)
```

## Quick Start (CLI)

```bash
cw presets --json
cw cache key --profile-env profiles/qwen4-35b-a3b/a100-40g.env
cw run --base-url http://127.0.0.1:8000/v1 --target-root . --preset qwen4-high --prompt "Summarize this repo"
cw workflow --base-url http://127.0.0.1:8000/v1 --target-root . --preset qwen4-high --script-file flow.py
cw jobs list
```

## Roadmap

- **Phase 0 (done)**: Governance template, `GLOSSARY.md`, ADRs, and Qwen4 calibration research baseline.
- **Phase 1 (done)**: `profiles/`, `server/`, complete `core/` (including `tools/registry.py`, `builtins.py`, `mcp_bridge.py`), `mechanisms/` (`dispatch.py`, `workflow.py`), `interfaces/cli.py`, and offline test suite.
- **Phase 2A (done)**: Unified `local` and `remote` Execution Planes — `mechanisms/jobs.py` (`JobRuntime`), `ops/tunnel.py` (pure ASGI `RemoteAuthProxy`), `ops/remote_jobs.py`, native gzip/Bearer/`last_data_at` fixes, 2-tier `Permission Mode` (`read_only`/`coding`), and `cw jobs` CLI.
- **Phase 2B (planned)**: `ops/colab_runtime.py` (sequential multi-account failover, single-flight session lock) and `interfaces/mcp_server.py` (async multi-client MCP server).

## Documentation

- [GLOSSARY.md](GLOSSARY.md) — Canonical domain vocabulary and avoided synonyms
- [docs/adr/0000-operating-context-and-boundaries.md](docs/adr/0000-operating-context-and-boundaries.md) — Project boundary baseline: single-user operating context, trust/concurrency/failure contracts, external surfaces, and explicit non-goals
- [docs/adr/0001-layered-architecture-and-mechanisms.md](docs/adr/0001-layered-architecture-and-mechanisms.md) — Four-layer unidirectional architecture and portable Mechanisms
- [docs/adr/0002-tool-reuse-and-lean-dependencies.md](docs/adr/0002-tool-reuse-and-lean-dependencies.md) — Lean dependencies, tool reuse, Permission Modes, and schema normalization
- [docs/adr/0003-decoupled-server-adaptive-concurrency-and-release-cache.md](docs/adr/0003-decoupled-server-adaptive-concurrency-and-release-cache.md) — Decoupled Runtime Server, adaptive concurrency, and Release compile caches
- [docs/calibration-playbook.md](docs/calibration-playbook.md) — Standardized 4-layer calibration SOP for onboarding new models, quantizations, and GPU tiers
- [docs/research/01-qwen4-multiturn-benchmark.md](docs/research/01-qwen4-multiturn-benchmark.md) — Qwen4-35B-A3B empirical calibration, concurrency sweeps, and failure modes
- [docs/research/02-live-calibration-and-qwen38-27b.md](docs/research/02-live-calibration-and-qwen38-27b.md) — G4 96GB (`sm120`) live calibration, Qwen3.8-27B gate, Stage A/B evidence, 3-dir cache, Ticket 05 locked L1A/L1B defaults, and auditable parameter ledger
