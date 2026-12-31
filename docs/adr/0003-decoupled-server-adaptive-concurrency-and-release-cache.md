---
status: accepted
---

# Decoupled Runtime Server, server-side capacity, and Release compile caches

`colab-worker` treats the GPU inference backend as a persistent Runtime Server decoupled from individual tasks, subagents, or MCP calls. Cloud compute provisioning, multi-account allocation/failover, and teardown live strictly outside `colab-worker`; server shutdown is strictly explicit. Execution relies on detached `nohup` remote jobs so client disconnects never abort long runs.

Both Execution Planes—`local` (local workspace tools + remote inference URL) and `remote` (detached `nohup` snapshot + `127.0.0.1` inference)—share the exact same `core/worker.py`. Per-node serving capacity belongs strictly to server deployment configs (`MAX_NUM_SEQS`, `MAX_NUM_BATCHED_TOKENS`, `GPU_MEM_UTIL`), not client-side KV admission gating or AIMD concurrency throttling. Commercial API HTTP 429 retry remains handled natively in `core/client.py`, while multi-host job-level routing uses read-only Prometheus `/metrics` snapshots (`vllm:kv_cache_usage_perc`, `vllm:num_requests_waiting`, `vllm:num_requests_running`) when available.

Multi-turn context management uses a Prefix-Cache-safe Stage-1 batch watermark (provisionally 70% of `max_model_len`, configurable via policy rather than hardcoded as an architectural constant): below the Stage-1 watermark, prompts are strictly append-only (preserving 83%–88% vLLM prefix cache hit rates); at or above it, a single batch edit trims older reasoning traces, deduplicates repeated `read_file` payloads, and truncates oversized middle tool outputs while preserving turn 0 and the most recent turns.

Reusable GPU compile caches (e.g., Triton caches) are stored as GitHub Releases Assets on this repository—never committed to the Git tree—keyed by a multi-dimensional Compile Cache Key (`sm_arch__model__rev8__vllm__torch__cuda__py__engine_opts`). Datacenter GPUs pull public cache assets directly and push newly compiled caches using an ephemeral least-privilege PAT injected per upload, with zero local bandwidth transit.

Model Presets expose black-box discrete tiers mapped 1:1 to each model family's native RL-trained effort ladder—production callers pass only a Preset name, never raw sampling/budget knobs—and the framework does not synthesize artificial cross-model intermediate tiers (each model's concrete tier list lives strictly in its declarative `profiles/<model>/presets.json`).

## Considered Options

- **Per-turn sliding thinking window**: Rejected. Mutating historical turns on every request invalidates the shared prefix and destroys vLLM prefix cache hit rates.
- **Google Drive mount for model weights or caches**: Rejected. FUSE read throughput underperforms direct datacenter HuggingFace downloads (~104s for AWQ weights), hits capacity/quota limits across accounts, and breaks headless CLI automation.
- **In-repo cloud GPU provisioning & parallel multi-account racing**: Rejected. Couples the worker runtime to a single cloud vendor and risks hidden double-billing races on timed-out assignments; compute lifecycle stays external to `colab-worker`.
- **Client-side KV admission gating and AIMD concurrency throttling**: Rejected. Duplicates server-side scheduling owned by vLLM (`MAX_NUM_SEQS`, continuous batching) and leaks hardware `.env` tuning into client execution paths. Job-level multi-host routing inspects read-only `/metrics` snapshots without client-side slot gating.
- **Synthetic intermediate presets (e.g., synthetic medium on models lacking native medium effort)**: Rejected. Once a model's native tier is locked at its empirical Pareto budget knee, a tighter synthetic intermediate tier is strictly dominated by either the next lower native tier or that native tier itself.

## Consequences

- `git clone` stays lightweight (source, Profiles, and docs only); compile caches download on demand only when the exact Compile Cache Key matches, falling back safely to cold compilation on mismatch.
- `core/` must never couple to a specific cloud provider, maintain client-side KV concurrency controllers, hardcode calibration thresholds (`0.70`, etc.) as immutable constants instead of configurable policy parameters calibrated per empirical benchmark data, or commit cache binaries/credentials to Git.
