# Calibration Playbook

Standard operating procedure for calibrating new models, new quantizations, and new GPU tiers in `colab-worker`. Empirical benchmark records and historical raw tables live solely in:

- [docs/research/01-qwen4-multiturn-benchmark.md](research/01-qwen4-multiturn-benchmark.md)
- [docs/research/02-live-calibration-and-qwen38-27b.md](research/02-live-calibration-and-qwen38-27b.md)

This playbook fixes **methodology, required workloads, and pass/fail gates** without binding specific target repositories or duplicating raw numbers.

## 1. Four-Layer Ownership Matrix

Re-calibrate **only** the layers invalidated by a change; keep verified `L2` and `L3` frozen across model and GPU additions.

| Layer | Canonical Files | Same Model, New GPU | New Model or Quantization | When Frozen |
| :--- | :--- | :--- | :--- | :--- |
| **L1A · Model × Quant** | `profiles/<model>/presets.json` | Reuse as-is (zero sweep) | **Calibrate** (Section 2) | Once budgets + `compaction_preset` pass |
| **L1B · Model × GPU** | `profiles/<model>/<gpu>.env`, `server/` | **Calibrate** (Section 3) | **Calibrate** (Section 3) | Once cache + watermarks pass dual gate |
| **L2 · Hybrid Compaction** | `src/colab_worker/core/context.py` | Freeze (zero sweep) | Freeze (zero sweep) | After one-time `>1.5×` live regression (Section 4) |
| **L3 · Guardrails** | `core/`, `server/` timeouts & caps | Freeze (zero sweep) | Freeze (zero sweep) | Generous defaults; widen only on real false kill |

## 2. L1A Calibration — Model & Quantization (`presets.json`)

Execute only when onboarding a new model family or new quantization weight.

### 2.1 Protocol & Quality Gate (Fail Fast)

1. Pin exact Hugging Face `MODEL_ID` and immutable `MODEL_REV` commit SHA.
2. Verify `chat_template`, native `reasoning_effort` tier names (drop synthetic pseudo-tiers), reasoning parser, tool-call parser, SSE reasoning field (`reasoning` vs `reasoning_content`), and `preserve_thinking` behavior.
3. Verify `thinking_token_budget` enforcement and confirm the saturation tolerance predicate matches observed engine stop behavior.
4. Run a small high-signal accuracy gate covering tricky formatting/escaping and multi-file code reasoning. Abort onboarding immediately if the gate fails.

### 2.2 Unbounded Thinking-Cap Calibration

1. Select 2–3 complex repositories large enough for deep cross-module synthesis and run **unsharded (`M=1`)** full-repo defect audits—never rely solely on sharded comfort-zone runs that finish at low prompt depth.
2. Run all native reasoning tiers concurrently with **`thinking_token_budget=None`** and a high safety `max_tokens` floor so legitimate reasoning never clips prematurely.
3. Inspect the **Top-5 longest reasoning turns per tier** manually in raw text to separate two boundaries:
   - `valid_max`: longest turn performing productive, non-repetitive engineering reasoning.
   - `spin_onset`: earliest turn showing semantic looping or repetitive self-doubt.
4. Set each tier's stop-loss `thinking_token_budget` **comfortably above `valid_max` and below `spin_onset`** (avoid razor-tight fitting; normal turns finish early at zero extra latency).
5. Add a **`+16K` body reserve** on top of `thinking_token_budget` to set `max_tokens`.

### 2.3 Compaction Summary Preset A/B (`compaction_preset`)

1. Capture 2–3 real long multi-turn conversation histories (ideally near high prompt depth) from the audit runs above.
2. Run a **controlled same-input A/B** comparing the non-thinking fast tier against the lightest thinking tier using identical summarization prompts.
3. Audit latency, exact `file:line` citation count/uniqueness, factual drift, and retention of open clues and constraints.
4. Declare the winning tier via top-level `"compaction_preset"` in `profiles/<model>/presets.json`. Keep all model-specific wire fields out of `core/worker.py`.

## 3. L1B Calibration — Model × GPU (`<gpu>.env` & `server/`)

Execute for every new `(model, GPU tier)` pair. Always bind one canonical profile and compile-cache identity per `(compute_cap × min_vram)` architecture tier; fail fast on unsupported low-VRAM GPUs.

### 3.1 Serving Baseline & `GPU_MEM_UTIL=auto`

1. Configure canonical engine settings (target `MAX_MODEL_LEN`, KV cache dtype, indexer KV dtype if applicable, language-model-only flag, `TRUST_REMOTE_CODE`, CPU offload config, speculative decoding, `MAX_NUM_SEQS`, `MAX_NUM_BATCHED_TOKENS`, optional `HF_OVERRIDES`).
2. Default to **`GPU_MEM_UTIL=auto`** (omits `--gpu-memory-utilization` on dedicated single-tenant GPUs) so modern vLLM `extensible_kv_cache` reclaims unused VRAM cleanly.
3. Verify zero OOM, absence of unused-VRAM sizing warnings, exact committed KV block count, and total usable KV tokens.
4. When testing candidate serving speedups (`MAX_NUM_SEQS`, `MAX_NUM_BATCHED_TOKENS`, or speculative flags), require **both** meaningful multi-stream gain and zero accuracy regression before adopting; archive rejected candidates as negative results.

### 3.2 Architecture-Bound 3-Directory Compile Cache

1. Pack the three JIT cache directories (`triton`, `flashinfer`, `torchinductor`) under the full 7-dimensional Compile Cache Key (including `MAX_NUM_BATCHED_TOKENS` and `HF_OVERRIDES`).
2. Publish to the repository's GitHub Releases cache tag using an authenticated host upload or an ephemeral in-memory token (never written to disk, argv, or logs).
3. Wipe all three local directories, pull unauthenticated over HTTPS, verify SHA-256 parity, and record cold-restart speedup.

### 3.3 Dual-Gate Warm Concurrency Sweep & Burst Admission

1. Run full-window **two-turn** sweeps (Turn-1 cold prefill + Turn-2 warm prefix-cache hit) across increasing concurrency `N` until approaching the theoretical KV pool capacity.
2. Enforce a **mandatory dual gate** when selecting safe concurrency (never rely on preemption count alone, because LRU prefix-cache eviction collapses throughput while `preemptions` stays `0`):
   - **Gate A**: `num_preemptions_total` delta equals `0`.
   - **Gate B**: Warm Turn-2 `prefix_cache_hit_rate` and aggregate decode throughput show **no cliff/drop** relative to `N - 1`.
3. Choose `KV_PAUSE_THRESHOLD`, `KV_RESUME_THRESHOLD`, and `WAITING_KV_GATE` to hold healthy headroom (typically ~10–12% KV) below the highest clean `N` so long multi-turn reasoning stays clear of the red zone and eviction cliff.
4. Run a fixed-size burst-admission sweep (e.g., 20 medium prompts at varying `MAX_ADMIT_PER_WINDOW`) to pick the lowest-ramp value with zero preemptions and balanced `TTFT`.
5. Lock all verified serving and concurrency watermark fields in `profiles/<model>/<gpu>.env`.

## 4. L2 One-Time Architecture Regression (`core/context.py`)

Run **once** whenever `core/context.py` compaction logic changes—not per new model or GPU.

### 4.1 Mandatory Workload

- Run a single-stream (`M=1`) task against a target whose **non-archive substantive source volume exceeds `1.5×` `max_model_len`** (exclude `.scratch/` logs, generated bundles, or historical ledgers when sizing, so the agent naturally crosses both Stage-1 and Stage-2 watermarks without artificial window shrinking).

### 4.2 Required Verification Checks

1. Zero `HTTP 400` context-overflow errors across cold start and every compaction event.
2. Confirm Turn-1 tokenizer `bytes_per_token` self-calibrates safely from the cold-start default.
3. Verify Stage-1 micro-compaction drop ratio and anti-thrash escalation (escalates straight to Stage-2 instead of oscillating inside the upper band).
4. Verify Stage-2 handoff preserves the Turn-0 goal, exact `file:line` citations, and prior handoff blocks on repeated compactions, with clean post-compaction continuation quality.
5. Verify post-compaction reasoning token consumption remains within the locked L1A stop-loss budgets.

## 5. L3 Guardrails, Billing & Repository Hygiene

- **L3 Guardrails**: Do **not** run parameter sweeps on timeouts, retry counts, `max_turns`, loop-guard windows, bash/read/search output caps, `lazy_threshold`, or `HEALTH_TIMEOUT_S`. Keep generous fail-safe margins and widen only when real workloads expose a false kill.
- **Explicit GPU Lifecycle Approval**: Obtain explicit user confirmation before launching or shutting down billable cloud GPUs.
- **Mandatory Zero-Burn Shutdown Verification**: After every live session, stop all assigned runtimes, clear task-pool bindings, and verify **`Active assignments: 0`** and **`0.00/hr`** across **every** configured account (zero ghost VMs).
- **Zero-Leak Hygiene**: Before committing, verify pure LF line endings (`CR=0`) and scan all tracked files to guarantee zero account names, emails, personal local paths, endpoint IDs, tunnel URLs, PATs, bearer tokens, or `.scratch/` files enter Git.
- **Single Source of Truth**: Record all raw measurements, negative results, and calibration dates in `docs/research/NN-<slug>.md`, then reference those sections from profiles and PRs instead of copying numbers.

### 5.1 Calibration Run Checklist

- [ ] Active layer(s) identified via Section 1 (frozen `L2`/`L3` skipped when unchanged).
- [ ] User approval obtained before spinning up or shutting down any billable GPU.
- [ ] Raw logs, trajectories, and negative results archived in `docs/research/NN-<slug>.md`.
- [ ] Compile cache pushed under the full 7-dim key and verified via unauthenticated SHA-256 pull.
- [ ] All accounts verified at `Active assignments: 0` and `0.00/hr` before closing the session.
- [ ] Offline `pytest -v`, `bash -n server/*.sh`, `CR=0`, and zero-leak scans pass prior to commit.
