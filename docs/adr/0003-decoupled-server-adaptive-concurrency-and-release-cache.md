---
status: accepted
---

# Decoupled Runtime Server, adaptive concurrency, and Release compile caches

`colab-worker` treats the GPU inference backend as a persistent Runtime Server decoupled from individual tasks, subagents, or MCP calls. Server shutdown is strictly explicit (with `0.00/hr` / zero active assignment verification). Cloud operations use sequential multi-account failover, single-flight serialized CLI calls per session (preventing concurrent WebSocket drops), and detached `nohup` remote jobs so client disconnects never abort long runs.

Both Execution Planes—`local` (local workspace tools + remote inference URL) and `remote` (detached `nohup` snapshot + `127.0.0.1` inference)—share the exact same `core/worker.py`. Caller concurrency is decoupled from backend VRAM through adaptive concurrency control: against backends exposing `/v1/models` and Prometheus `/metrics`, admission gates on configurable policy thresholds (provisionally `vllm:kv_cache_usage_perc < 0.80` and `vllm:num_requests_waiting == 0`); against commercial APIs without `/metrics`, it falls back to a semaphore with HTTP 429 AIMD backoff.

Multi-turn context management uses a Prefix-Cache-safe Stage-1 batch watermark (provisionally 70% of `max_model_len`, configurable via policy rather than hardcoded as an architectural constant): below the Stage-1 watermark, prompts are strictly append-only (preserving 83%–88% vLLM prefix cache hit rates); at or above it, a single batch edit trims older reasoning traces, deduplicates repeated `read_file` payloads, and truncates oversized middle tool outputs while preserving turn 0 and the most recent turns.

Reusable GPU compile caches (e.g., Triton caches) are stored as GitHub Releases Assets on this repository—never committed to the Git tree—keyed by a multi-dimensional Compile Cache Key (`sm_arch__model__rev8__vllm__torch__cuda__py__engine_opts`). Datacenter GPUs pull public cache assets directly and push newly compiled caches using an ephemeral least-privilege PAT injected per upload, with zero local bandwidth transit.

Model Presets expose black-box discrete tiers mapped 1:1 to each model family's native RL-trained effort ladder—production callers pass only a Preset name, never raw sampling/budget knobs—and the framework does not synthesize artificial cross-model intermediate tiers (each model's concrete tier list lives strictly in its declarative `profiles/<model>/presets.json`).

## Considered Options

- **Per-turn sliding thinking window**: Rejected. Mutating historical turns on every request invalidates the shared prefix and destroys vLLM prefix cache hit rates.
- **Google Drive mount for model weights or caches**: Rejected. FUSE read throughput underperforms direct datacenter HuggingFace downloads (~104s for AWQ weights), hits capacity/quota limits across accounts, and breaks headless CLI automation.
- **Parallel multi-account GPU allocation racing**: Rejected. Risks hidden double-billing races on timed-out server assignments and elevates anti-abuse/CAPTCHA triggers.
- **Static per-GPU concurrency constants**: Rejected. Actual KV usage varies widely by active context length (e.g., 41.7K vs 126K tokens); real-time `/metrics` admission generalizes across A100, H100, G4, and future models without manual sweeps.
- **Synthetic intermediate presets (e.g., synthetic medium on models lacking native medium effort)**: Rejected. Once a model's native tier is locked at its empirical Pareto budget knee, a tighter synthetic intermediate tier is strictly dominated by either the next lower native tier or that native tier itself.

## Consequences

- `git clone` stays lightweight (source, Profiles, and docs only); compile caches download on demand only when the exact Compile Cache Key matches, falling back safely to cold compilation on mismatch.
- `core/` must never assume fixed concurrency, hardcode calibration thresholds (`0.80`, `0.70`, etc.) as immutable constants instead of configurable policy parameters calibrated per empirical benchmark data, or commit cache binaries/credentials to Git.
