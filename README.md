# colab-worker

Portable provider-neutral cloud and local multi-client worker runtime built for self-hosted OpenAI-compatible inference (e.g., vLLM on SM80/SM90/SM120 GPUs) and commercial APIs, with read-only `/metrics` multi-host routing, code-constrained workflows, and official MCP SDK integration.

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
                         server/       serve_vllm.sh | cache_sync.sh | tailscale_up.sh
                         ops/          proxy.py | ssh_transport.py | tailscale.py | remote_jobs.py
```

Key design properties:

- **Single unified entry**: Every Mechanism calls `core/worker.py` and inherits hard `thinking_token_budget` clamping, two-stage hybrid Prefix-Cache-safe context compaction (`85%` Stage-1 micro-compaction with `80%` anti-thrash escalation / `92%` Stage-2 LLM semantic handoff), pre-call `core/schema.py` normalization, loop guards, and append-only Trajectory telemetry.
- **Two Execution Planes**: `local` executes tools against the caller's workspace over a remote inference URL (optionally fronted by `ops/proxy.py` `InferenceProxy`); `remote` runs detached `nohup` snapshots against `127.0.0.1` on the Runtime Server host.
- **Server-owned capacity & read-only `/metrics` routing**: Per-node serving capacity is configured purely in server deployment profiles (`MAX_NUM_SEQS`, `MAX_NUM_BATCHED_TOKENS`, `GPU_MEM_UTIL`); commercial API HTTP 429 retry stays native in `core/client.py`, and multi-host job-level routing uses read-only Prometheus `/metrics` snapshots (`parse_vllm_metrics()`).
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
│       ├── sm80-40g.env             # [VERIFIED] SM80 40GB AWQ-W4A16 profile (covers A100 40GB & 80GB)
│       ├── sm90-80g.env             # [UNVERIFIED] SM90 80GB FP8 profile
│       └── sm120-96g.env            # [VERIFIED] SM120 96GB FP8 + NVFP4 KV (GPU_MEM_UTIL=auto)
├── server/                          # serve_vllm.sh, cache_sync.sh (Release caches), tailscale_up.sh
├── src/colab_worker/
│   ├── __main__.py                  # python -m colab_worker entry point
│   ├── core/                        # client, context, schema, trajectory, worker, tools/
│   ├── mechanisms/                  # dispatch.py, workflow.py, jobs.py (JobRuntime)
│   ├── ops/                         # proxy.py (:8081), ssh_transport.py, tailscale.py, remote_jobs.py, remote_entry.py
│   └── interfaces/                  # _endpoint.py, cli.py (cw presets/run/workflow/jobs/cache/mcp), mcp_server.py
├── tests/                           # Zero-CU offline unit + mock OpenAI + workflow + MCP tests
└── docs/
    ├── deployment.md                # Tailscale mesh, OAuth/ACL, local host & GPU cold-start guide
    ├── calibration-playbook.md      # Standardized 4-layer calibration SOP (model & GPU onboarding)
    ├── agents/                      # Repository conventions
    ├── adr/                         # Accepted architectural decisions
    └── research/                    # Primary-source benchmarks & calibration ledger (§§8, 10–11)
```

## Quick Start (CLI)

```bash
cw presets --json
cw cache key --profile-env profiles/qwen4-35b-a3b/sm80-40g.env
cw run --base-url http://127.0.0.1:8000/v1 --target-root . --preset qwen4-high --prompt "Summarize this repo"
cw workflow --base-url http://127.0.0.1:8000/v1 --target-root . --preset qwen4-high --script-file flow.py
cw jobs list
cw run --tailscale-tag tag:qwen4-35b-a3b-fp8 --compress-requests --target-root . --preset qwen4-high --prompt "Summarize this repo"
cw mcp --transport streamable-http --host 127.0.0.1 --port 8765 --tailscale-tag tag:qwen4-35b-a3b-fp8
```

See [docs/deployment.md](docs/deployment.md) for the complete Tailscale mesh, OAuth/ACL, `server/tailscale_up.sh`, and `:8081` proxy deployment guide.

## Roadmap

- **Phase 0 (done)**: Governance template, `GLOSSARY.md`, ADRs, and Qwen4 calibration research baseline.
- **Phase 1 (done)**: `profiles/`, `server/`, complete `core/` (including `tools/registry.py`, `builtins.py`, `mcp_bridge.py`), `mechanisms/` (`dispatch.py`, `workflow.py`), `interfaces/cli.py`, and offline test suite.
- **v0.3 / Phase 2A (done)**: Unified `local` and `remote` Execution Planes — `mechanisms/jobs.py` (`JobRuntime`), `ops/proxy.py` (pure ASGI `InferenceProxy` with optional `--no-auth` + CIDR bind guard), `ops/remote_jobs.py`, native gzip/Bearer/`last_data_at` fixes, 2-tier `Permission Mode` (`read_only`/`coding`), and `cw jobs` CLI.
- **v0.4 (done)**: Provider-neutral decoupling & SM profile cleanup, `ops/ssh_transport.py`, `ops/tailscale.py` (read-only `/metrics` 4-tier routing), shared `interfaces/_endpoint.py`, and `interfaces/mcp_server.py` (thin async MCP 2.x server). Cloud GPU provisioning and teardown stay strictly external to `colab-worker`.
- **v0.5 (done)**: Ephemeral dual-mode `server/tailscale_up.sh` (Auth Key + self-owning `tag:cw-worker` OAuth double-tagging), `docs/deployment.md`, live-calibrated `:8081` default proxy/probe port, Windows OpenSSH `os.devnull` KnownHosts fix, `5.0s` probe timeout, MCP `ToolAnnotations`, and live gateway + Colab T4 full-chain acceptance.

## Documentation

- [GLOSSARY.md](GLOSSARY.md) — Canonical domain vocabulary and avoided synonyms
- [docs/deployment.md](docs/deployment.md) — End-to-end Tailscale mesh, ACL/OAuth, local control host, persistent VM, and ephemeral cloud GPU cold-start guide
- [docs/adr/0000-operating-context-and-boundaries.md](docs/adr/0000-operating-context-and-boundaries.md) — Project boundary baseline: single-user operating context, trust/concurrency/failure contracts, external surfaces, and explicit non-goals
- [docs/adr/0001-layered-architecture-and-mechanisms.md](docs/adr/0001-layered-architecture-and-mechanisms.md) — Four-layer unidirectional architecture and portable Mechanisms
- [docs/adr/0002-tool-reuse-and-lean-dependencies.md](docs/adr/0002-tool-reuse-and-lean-dependencies.md) — Lean dependencies, tool reuse, Permission Modes, and schema normalization
- [docs/adr/0003-decoupled-server-adaptive-concurrency-and-release-cache.md](docs/adr/0003-decoupled-server-adaptive-concurrency-and-release-cache.md) — Decoupled Runtime Server, server-side capacity, and Release compile caches
- [docs/calibration-playbook.md](docs/calibration-playbook.md) — Standardized 4-layer calibration SOP for onboarding new models, quantizations, and GPU tiers
- [docs/research/01-qwen4-multiturn-benchmark.md](docs/research/01-qwen4-multiturn-benchmark.md) — Qwen4-35B-A3B empirical calibration, concurrency sweeps, and failure modes
- [docs/research/02-live-calibration-and-qwen38-27b.md](docs/research/02-live-calibration-and-qwen38-27b.md) — G4 96GB (`sm120`) live calibration, Qwen3.8-27B gate, Stage A/B evidence, 3-dir cache, Ticket 05 locked L1A/L1B defaults, and auditable parameter ledger
