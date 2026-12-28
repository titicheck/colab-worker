# Live Calibration on G4 96GB (`sm120`): Platform Probes, Qwen3.8-27B Gate, and Qwen4-35B-A3B-FP8 Full-Power Validation

> **Status: Ticket 04 Verified & Committed (Ticket 05 Pending — L1A Extreme 512K Budgets, L2 Hybrid Compaction, `GPU_MEM_UTIL=auto` & Mode A Windows)** — G4 96GB (`sm120`) Stage 0–1 platform calibration, `Qwen/Qwen3.8-27B-FP8` Gate decision (Option A), `Qwen/Qwen4-35B-A3B-FP8` + `NVFP4` KV + `MTP-3` Group G validation, 512K full-window benchmark, parallel full-repo Target 3 blind run, Stage A controlled calibration (`A1`, `A2`, `A3-fix`, `X-Pareto`, `A4`, `A5`, `A5-step1-fix`), and Stage B sweeps (`B1a`, `B1b`, `B2a`, `B2b–B2d`) are all complete and recorded below. G4 96GB has been shut down (`Active assignments: 0`, `0.00/hr` across all 3 Colab accounts). §7 and §10 track every **`[VERIFIED (T04)]`** offline writeback item alongside **`[DEFERRED -> T05]`** items (L1A `presets.json` budgets, entire L2 `core/context.py`, G4 `GPU_MEM_UTIL=auto` switch + final KV/admission watermarks, Mode A local Windows validation).

Companion primary-source baseline: [01-qwen4-multiturn-benchmark.md](01-qwen4-multiturn-benchmark.md) (A100-SXM4-40GB `AWQ-W4A16`, Targets 1–3, 3,599 clean turns, §8 calibration ledger). All experiments below ran on a Colab G4 96GB runtime (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97,887 MiB` VRAM, `sm120`, driver `580.82.07`, `176 GiB` host RAM, `236 GB` free disk, `12.35 CU/hr`) with read-only `git archive` snapshots and unmodified downstream multi-pass workflows (`prism_chamber.py`).

## 1. Hardware, Software Stack, and G4 96GB (`sm120`) Serving Baselines

- **Shared Platform**: `python=3.13.18`, `torch=2.14.0+cu130`, `cuda=13.0`, `vllm=0.36.0`, `tokenizers=0.23.3`, `httpx=0.29.0`, `openai=2.54.0`, `mcp=2.4.1`, `hf-transfer=0.1.9`, `colab-worker=0.1.0`; preinstalled `uv`, `rg`, `curl`, `jq`, `git`.
- **Compile Cache Repository**: `titicheck/colab-worker@compile-caches` (GitHub Releases, unauthenticated pull via `server/cache_sync.sh`, ephemeral token passed in memory via `CW_CACHE_PAT` for push).

### 1.1 Side-by-Side Serving Baselines (`max_model_len=524,288`)

| Dimension | `Qwen/Qwen3.8-27B-FP8` (Stage 0–1) | `Qwen/Qwen4-35B-A3B-FP8` (Group G / 512K / Target 3) |
| :--- | :--- | :--- |
| HF Commit SHA (`MODEL_REV`) | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` |
| Architecture | `Qwen3_5ForConditionalGeneration` (64 layers: 48 `linear_attention` + 16 `full_attention`, `kv_heads=4`, `head_dim=256`) | `Qwen4MoeForConditionalGeneration` (`qwen4_moe_text`, 40 layers: 30 `linear_attention` + 10 `full_attention`, `kv_heads=2`, `head_dim=256`, 256 experts / 8 active) |
| `transformers` Version | `5.24.1` | `5.27.1` |
| Native Context / Override | `262,144` → `524,288` via YaRN `factor=2.0` (`text_config.rope_parameters`) | `1,048,576` native → `524,288` (no YaRN needed) |
| KV Cache Dtype | `fp8` | **`nvfp4`** (zero fallback) + `INDEXER_KV_DTYPE=fp8` |
| Vision Encoder | `--language-model-only` (`LANGUAGE_MODEL_ONLY=1`) | `--language-model-only` (`LANGUAGE_MODEL_ONLY=1`) |
| Speculative Decoding | None (baseline; `mtp_num_hidden_layers=1` present) | **`MTP-3`** (`{"method":"mtp","num_speculative_tokens":3}`) |
| Parsers / Remote Code | `--reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-auto-tool-choice` | `--reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice` + **`--trust-remote-code`** |
| Model Weights VRAM | `27.58 GiB` | `36.79 GiB` |
| Usable KV Cache Pool | `60.56 GiB` / **`1,831,118` tokens** (`3.49×` full 524K) | `50.41 GiB` / **`6,717,675` tokens** (**`12.81×` full 524K**) |
| Cold Start (`ready_s`) | `293.777s` (`download=102.44s`, `load=106.40s`, `compile=1.0s`) | `295.9s` (`download=190.09s`, `load=209.22s`, `cuda_graph=5.0s`) |
| Warm Restart (`ready_s`) | **`54.356s`** (`load=5.09s`, **`5.4×` faster**) | **`98.63s`** (`load=15.47s`, **`3.0×` faster**) |
| Max Sequences / Batched Tokens | `--max-num-seqs 24`, `--max-num-batched-tokens 16384` | `--max-num-seqs 24`, `--max-num-batched-tokens 16384` |
| Native `reasoning_effort` | `["low", "medium", "xhigh"]` (default `xhigh`); non-thinking: `reasoning_effort: null` + `enable_thinking: false` | `["low", "high", "xhigh"]` (plus `enable_thinking: false`) |

### 1.2 Measured Compile Cache Directories & GitHub Releases `cache_sync.sh`

| Directory | `Qwen3.8-27B-FP8` (`sm120`) | `Qwen4-35B-A3B-FP8` (`sm120`) | Note |
| :--- | ---: | ---: | :--- |
| `/root/.triton/cache` | `22,979,191 B` (`3,596,286 B` gz) | `56,392 B` post-cold / **`44,913,145 B`** post-warm (`7,341,148 B` gz) | Currently the only dir synced by `server/cache_sync.sh` |
| `/root/.cache/flashinfer` | `17,749,654 B` | `17,750,568 B` (post-cold) / `17,751,025 B` (post-warm, `+457 B` delta) | Holds **`~138s`** of `sm120` cold JIT compile (`CPDeltaRuleSm120` ~57s, `sampling` ~51s, `batch_prefill` ~20s, `xqa` ~10s) |
| `/tmp/torchinductor_root` | not measured separately | **`46,605,285 B`** | Missed by current `cache_sync.sh` |
| `/root/.cache/vllm` | `1,045 B` | `3,083 B` | Negligible |
| `/root/.cache/torch` | `0 B` | `0 B` | Empty |
| `/root/.nv` | — | `5,335 B` | Negligible |

- **Releases Push/Pull Verification (`titicheck/colab-worker@compile-caches`)**:
  - Qwen3.8 key: `sm120__qwen-qwen3.8-27b-fp8__c3a462cc__vllm0.36.0__torch2.14.0-cu130__cu13.0.3__py3.13.18__eng3b1f3822` — push `rc=0`, **`9.63s`** (Release ID `499221050`); wipe (`0 B`) + unauthenticated pull `rc=0`, **`1.364s`**, restored **`22,979,191 B` exact match**.
  - Qwen4 key: `sm120__qwen-qwen4-35b-a3b-fp8__96ea0a85__vllm0.36.0__torch2.14.0-cu130__cu13.0.3__py3.13.18__engfb6838d0` — push `rc=0`, **`3.52s`**; immediate pull returned transient CDN 404 (`1.011s`); recheck 1 min later succeeded `rc=0`, **`1.574s`**, restored **`44,913,145 B` exact match**.

## 2. Block 1 Platform Calibration Results (Probes 1–5)

Model-agnostic platform probes executed via live `colab_worker` against G4 96GB (`Qwen3.8-27B-FP8 @ 524,288` for Probes 1–4; `Qwen4-35B-A3B-FP8 @ 524,288` for full 20-cell Probe 5 + parallel Target 3):

- **Group A (`core/client.py` — SSE, `+16K` reserve, 4-stage timeouts)**:
  - `sse_reasoning_field="reasoning"` confirmed for both `qwen3` and `qwen4` reasoning parsers.
  - Probe 2 SSE streaming: `sse_chunk_count=239`, `ttft_s=0.0529`, `max_inter_chunk_idle_s=0.0641`, `stream_total_s=5.1201`.
  - `+16K` body reserve verified on Qwen3.8 (`4096/20480` → `rt=322`, `ct=4,616`, `body_tokens_est=4,294`, `content_len_chars=16,679`, `finish_reason="stop"`, `98.513s`) and on Qwen4 (`16384/32768` → `rt=126`, `ct=1,491`, `stop`, `7.584s`; `24576/40960` → `rt=451`, `ct=2,018`, `stop`, `9.936s`).
  - `thinking_token_budget` enforcement verified: Qwen3.8 `1024 → rt=975, ct=2,089, stop`, `4096 → rt=777, ct=1,808, stop`. Gate 2 runs capped at **`budget - 1`** (`6143/6144`, `6142/6144`, `24575/24576`), exposing an off-by-one bug in `core/client.py` (`budget_saturated` checks `>= budget_effective`, missing `budget - 1`).
  - 4-stage timeout empirical findings: default `first_token_timeout_s=180.0`, `stream_idle_timeout_s=90.0`, and `request_timeout_s=600.0` are too tight for slow dense models under heavy uncached prefills or `qwen3_coder` XML `<tool_call>` buffering (see §3 and §6). Raising to **`first_token=600.0` / `stream_idle=600.0` / `request=1800.0`** eliminated all false timeouts across Group G, 512K, and Target 3.
- **Group B (`core/context.py` — Stage-1/2 compaction & prefix cache)**:
  - Probe 4 (`synthetic_max_model_len=24576`, `wm1=14745`, `wm2=16957`):
    - Stage 1: `19,794 → 12,727` tokens (`reasoning_stripped=4`, `deduped_reads=2`, `trimmed_tool_outputs=2`).
    - Stage 2: `101,208 → 25,814` tokens (`reasoning_stripped=6`, `trimmed_tool_outputs=0`).
  - Live tokenization calibration: `live_turn1_prompt_tokens=7,707`, `live_turn2_prompt_tokens=7,707`, **`observed_bytes_per_token=5.29`**.
  - Prefix cache delta: `hits=6,400 / queries=15,414` (`0.4152` combined, i.e., **turn-2 `83.04%`**), `preemptions_delta=0.0`, `http_400_count=0`.
- **Group D (`AdaptiveConcurrencyController`)**:
  - Live `/metrics` closed-loop sweep on `Qwen4-35B-A3B-FP8` (`32K–262K × 4..24`): **`20/20` cells completed, `errors=0`, `total_preemptions_delta=0.0`** (§4.3).
  - Process-wide singleton proven live in parallel Target 3: `controller_id_match=true` (`140181870281456`), shared cleanly by concurrent `qwen4-high` and `qwen4-xhigh` workflows (`max_running=16`, `max_waiting=0`, `max_kv_usage=37.52%`, `preemptions_delta=0.0`).
  - Partial Qwen3.8 Probe 5 (before `1800s` watcher timeout on final `196K × 24` cell) confirmed controller capped `run=12..14` near `kv=0.80..0.88` with `wait=0.0`.
- **Group E (`core/tools/` — builtins, discovery, `MCPBridge`, live worker)**:
  - Probe 3 **all checks `true`**: `glob_ok`, `read_ok`, `grep_ok`, `bash_ok`, `bash_truncated_16kb`, `bash_timeout_killed` (1s), `leading_slash_has_hint`, `lazy_threshold_16` (`lazy_count_before=2`, `search_found_17=true`, `enable_ok=true`, `unlocked_call_ok=true`), `mcp_bridge` (real stdio `calib_ping → PONG:LIVE`), `live_worker` (`status=ok`, `turns=3`, `tool_errors=0`, `arg_norm=0`).
- **Group F (`server/cache_sync.sh`)**:
  - Verified live key generation, push, wipe, and unauthenticated pull (§1.2) on both Qwen3.8 and Qwen4 (`exact_match=true`). Identified `/root/.cache/flashinfer` and `/tmp/torchinductor_root` as missing cache directories (§6).

## 3. `Qwen/Qwen3.8-27B-FP8` Evaluation & Gate Decision (Option A — Skip Stage 2)

- **HF Inspection Facts (`stage0_inspect.json`, `stage0_template_notes.json`)**:
  - `Qwen3_5ForConditionalGeneration` (VLM; `--language-model-only` applied), `native_max_position_embeddings=262,144`.
  - YaRN `524,288` (`factor=2.0`) requires **`text_config.rope_parameters`** (NOT `rope_scaling`): `mrope_interleaved=true`, `mrope_section=[11,11,10]`, `rope_type="yarn"`, `rope_theta=10000000`, `partial_rotary_factor=0.25`, `factor=2.0`, `original_max_position_embeddings=262144`.
  - `chat_template.jinja` native `reasoning_effort` values: `["low", "medium", "xhigh"]` (default `xhigh`; template raises on `"high"` or `"none"`). Non-thinking requires `reasoning_effort: null` + `chat_template_kwargs: {"enable_thinking": false}`. `preserve_thinking` defaults `true`; Gate 1D verified both `False` and `True` echoed `ALPHA-11` (`rt=54→44`, `86→43`).
  - Official recommended sampling: thinking `T=1.0, top_p=0.95, top_k=20`; non-thinking `T=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`.
- **Gate 2 Manual Raw Audit (`T1_CM61_BACKTICK` `` `a\` `` — overriding buggy heuristic regex)**:

| Preset | `rt` / `ct` | Latency | `finish_reason` | `budget_saturated` (raw) | Heuristic | **Manual Audit Verdict** |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `qwen38-none` | `0 / 4,096` | `96.625s` | `length` | `false` | `true` *(FP)* | **FAIL** — waffled on Q1, wrongly claimed Q2 `"is buggy"` (escaped closing backtick) |
| `qwen38-low` | `6,143 / 7,227` | `169.537s` | `stop` | `false` *(off-by-1)* | `false` | **FAIL** — wrongly claimed Q2 `"Bug."` (closing backtick escape unchecked) |
| `qwen38-medium` | `8,466 / 9,637` | `225.882s` | `stop` | `false` | `true` *(FP)* | **FAIL** — wrongly claimed Q2 `"The function is buggy."` |
| **`qwen38-xhigh`** | `24,575 / 25,409` | `588.172s` | `stop` | `false` *(off-by-1)* | `false` *(FN)* | **PASS** — exact Q1 `[]` vs `[(2, 5)]`, exact Q2 `"Current function is correct"`, exact minimal run-shift fix |

- All 4 tiers passed `T2_D21_NESTED_IMG` heuristically (`xhigh`: `rt=24,575`, `ct=28,532`, `656.328s`).
- **No-MTP Decode Throughput & Timeout Bottlenecks**:
  - From `vllm_warm.log` steady-state generation samples (`n=1,006`): `Running=1` median **`46.8 tok/s`** (`n=55`), `Running=2` median `73.2 tok/s` (`n=267`; bursts up to `86.8 tok/s`), `Running=4` median **`116.0 tok/s`** (`n=376`; ~`29 tok/s/stream`).
  - Probe 6 (Target 3 hard-2-file gate) **failed twice** before producing `final_p` (376 turns logged across `stage1_b_attempt1_600s_timeout/` and `stage1_b/`): Attempt 1 hit `request_timeout_s=600.0` on `qwen38-xhigh`; Attempt 2 hit `stream_idle_timeout_s=90.0` on both tiers (`medium` 75 turns / `2,170.5s`, `xhigh` 145 turns / `3,277.5s`) while vLLM stayed healthy (`qwen3_coder` buffered large XML `<tool_call>` payloads with zero SSE chunks for >90s).
- **Option A Gate Decision — Skip Stage 2 for `Qwen3.8-27B-FP8`**:
  - Only `qwen38-xhigh` passed `` `a\` ``, taking `588.2s` per short prompt with no-MTP decode roughly `4–4.5×` slower than `Qwen4-35B-A3B-FP8 + MTP-3`. Rather than burn CU on full Stage 2 sweeps for a dense model severely bottlenecked on 512K multi-stream throughput, we pivoted immediately on the hot G4 to **`Qwen4-35B-A3B-FP8 + NVFP4 KV + MTP-3`** (Group G).

## 4. `Qwen/Qwen4-35B-A3B-FP8` + `NVFP4` KV + `MTP-3` Group G & 512K Benchmarks

### 4.1 Short-Prompt Decode Scaling & MTP-3 Acceptance (`qwen4-none`, `max_tokens=512`)

| Streams `N` | Wall Time | Aggregate `tok/s` | Per-Stream `tok/s` | `TTFT p50` | MTP-3 Accept Rate | Mean Accepted Length |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `2.660s` | **`192.45`** | **`192.45`** | `0.0342s` | `40.09%` | `2.2026` |
| `2` | `3.267s` | **`313.40`** | `156.70` | `0.0492s` | `42.07%` | `2.2621` |
| `4` | `4.041s` | **`506.81`** | `126.70` | `0.0872s` | `43.24%` | `2.2971` |
| `8` | `6.578s` | **`622.65`** | `77.83` | `1.5148s` | `42.41%` | `2.2723` |
| `16` | `6.638s` | **`1,234.08`** | **`77.13`** | `0.1637s` | `40.67%` | `2.2202` |

Compared to no-MTP `Qwen3.8-27B-FP8` on the same G4 GPU, `Qwen4-35B-A3B-FP8 + MTP-3` is **`4.1×` faster single-stream** (`192.45` vs `46.8 tok/s`) and **`4.4×` faster at 4 streams** (`506.81` vs `116.0 tok/s`).

### 4.2 Gate 2 NVFP4 Precision Sanity (`qwen4-high`, Manual Raw Audit)

- **`T1_CM61_BACKTICK` (`` `a\` ``)**: **MANUAL REAL PASS** (`rt=16,382`, `ct=18,644`, `finish_reason="stop"`, `budget_saturated=false` *[off-by-1]*, **`103.726s`**). Exact Q1 (`[]` vs `[2, 5)` `"a"`), exact Q2 (`"This is correct"` — plain scan, backslash inside code span is literal), exact Q3 run-shift fix (`r_start = rs + 1`). Heuristic regex returned `false` on Q2 phrasing.
- **`T2_D21_NESTED_IMG`**: **MANUAL REAL PASS** (`rt=16,384`, `ct=19,310`, `finish_reason="stop"`, `budget_saturated=true`, **`108.425s`**).
- **Significance**: Reverses the A100 4-bit AWQ `0/4` failure (`01-qwen4-multiturn-benchmark.md` §3) in **`103.7s`** (**`5.7×` faster** than `Qwen3.8-27B xhigh` at `588.2s`), proving both **zero degradation from `NVFP4` KV** and real reasoning recovery from native `FP8` weights over 4-bit AWQ.

### 4.3 Full 20-Cell `AdaptiveConcurrencyController` Sweep (`32K–262K × 4..24`)

All `20/20` cells completed with **`error_count=0`** and **`total_preemptions_delta=0.0`**:

| Target Ctx | Actual `pt` Mean | `N` | Elapsed | Agg `tok/s` | Per-Stream `tok/s` | `p50` / `p95` | `kv_usage` | `run / wait` | Preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `32,768` | `39,357.0` | `4` | `5.381s` | `47.02` | `11.76` | `4.64s / 5.109s` | `0.00%` | `0 / 0` | `0` |
| `32,768` | `39,357.0` | `8` | `10.478s` | `48.29` | `6.04` | `8.566s / 10.031s` | `3.71%` | `3 / 3` | `0` |
| `32,768` | `39,358.2` | `12` | `15.432s` | `51.84` | `4.32` | `11.517s / 14.661s` | `6.15%` | `5 / 5` | `0` |
| `32,768` | `39,358.4` | `16` | `20.178s` | `42.22` | `2.64` | `13.572s / 17.086s` | `6.43%` | `5 / 8` | `0` |
| `32,768` | `39,358.6` | `24` | `30.494s` | `73.06` | `3.04` | `22.016s / 27.624s` | `12.36%` | `10 / 12` | `0` |
| `98,304` | `118,001.0` | `4` | `15.414s` | `13.95` | `3.49` | `14.042s / 15.204s` | `0.00%` | `0 / 0` | `0` |
| `98,304` | `118,001.0` | `8` | `30.579s` | `23.22` | `2.90` | `28.294s / 29.853s` | `2.44%` | `1 / 5` | `0` |
| `98,304` | `118,002.2` | `12` | `45.505s` | `16.88` | `1.41` | `34.967s / 41.895s` | `3.96%` | `2 / 8` | `0` |
| `98,304` | `118,002.4` | `16` | `60.865s` | `21.41` | `1.34` | `46.230s / 55.777s` | `4.75%` | `2 / 12` | `0` |
| `98,304` | `118,002.6` | `24` | `91.007s` | `22.53` | `0.94` | `55.580s / 81.846s` | `7.05%` | `3 / 19` | `0` |
| `196,608` | `235,966.0` | `4` | `32.438s` | `12.39` | `3.10` | `31.272s / 32.032s` | `0.00%` | `0 / 0` | `0` |
| `196,608` | `235,966.0` | `8` | `64.062s` | `10.07` | `1.26` | `56.944s / 61.898s` | `2.44%` | `1 / 5` | `0` |
| `196,608` | `235,967.2` | `12` | `96.410s` | `9.95` | `0.83` | `66.161s / 91.200s` | `3.23%` | `1 / 9` | `0` |
| `196,608` | `235,967.4` | `16` | `128.600s` | `10.54` | `0.66` | `89.987s / 121.069s` | `4.02%` | `1 / 13` | `0` |
| `196,608` | `235,967.6` | `24` | `192.869s` | `10.55` | `0.44` | `118.657s / 179.231s` | `6.32%` | `2 / 20` | `0` |
| `262,144` | `314,610.0` | `4` | `44.405s` | `6.33` | `1.58` | `38.210s / 42.717s` | `0.00%` | `0 / 0` | `0` |
| `262,144` | `314,610.0` | `8` | `87.357s` | `3.93` | `0.49` | `59.424s / 83.116s` | `2.44%` | `1 / 5` | `0` |
| `262,144` | `314,611.2` | `12` | `134.055s` | `7.03` | `0.59` | `96.359s / 128.560s` | `3.23%` | `1 / 9` | `0` |
| `262,144` | `314,611.4` | `16` | `178.104s` | `6.33` | `0.40` | `102.757s / 171.141s` | `4.02%` | `1 / 13` | `0` |
| `262,144` | `314,611.6` | `24` | `267.622s` | `6.80` | `0.28` | `154.654s / 254.084s` | `6.09%` | `2 / 20` | `0` |

Note: `kv_usage` / `running` / `waiting` above are end-of-cell snapshots from `kv_sweep_live.json` (while `max_kv` during active `315K` bursts reached `~17%`), and all 20 cells completed with `0` errors and `0` preemptions. Notice that cold uncached prefill dominates end-to-end `tok/s` here, motivating the split Regime A / Regime B 512K benchmark below.

### 4.4 512K Full-Window Benchmark (`~511K` Actual Tokens, `bench_512k.json`)

Calibrated via dry probe (`chars_per_token=3.287311`, `target_chars=1,676,477`, `510,938` prompt tokens in `18.458s`). `0` errors and `0` preemptions across all 8 cells (`max_tokens=512`, `effort_none`).

**Regime A — Uncached Cold-Prefill + Decode (`pt_mean=510,938`, `hit_rate=0.0%`)**

| `N` | Wall Time | `TTFT p50` / `max` | Prefill Agg `tok/s` | Decode `p50` / Agg (`sum`) | Peak KV | Wait Peak | MTP Accept (`mean_len`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `20.697s` | `18.3724s` / `18.3724s` | `27,810.08` | `221.11` / `221.11` (`221.11`) | `7.55%` | `0` | `53.13%` (`2.5939`) |
| `2` | `41.166s` | `28.7833s` / `38.6612s` | `26,431.56` | `114.52` / `46.02` (`229.05`) | `14.74%` | `1` | `62.72%` (`2.8817`) |
| `4` | `82.384s` | `49.4070s` / `79.3166s` | `25,767.01` | `17.43` / `31.95` (`203.88`) | `29.40%` | `3` | `57.07%` (`2.7122`) |
| `8` | `164.084s` | `90.0493s` / `160.8211s` | `25,416.47` | `7.21` / `28.04` (`214.56`) | `49.99%` | `7` | `58.63%` (`2.7590`) |

*(Note: low Regime A `decode_agg` for `N >= 2` is expected because early-finishing streams decode while queued streams execute chunked cold prefills.)*

**Regime B — Warm Prefix-Cached Multi-Turn Decode (`pt_mean=511,474–511,480`, `hit_rate=99.98%`)**

| `N` | Wall Time | `TTFT p50` / `max` | **Decode `p50` (per-stream)** | **Decode Agg (`sum`)** | Peak KV | Wait Peak | MTP Accept (`mean_len`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `2.301s` | **`0.1922s`** / `0.1922s` | **`243.83 tok/s`** | **`243.83 tok/s`** (`243.83`) | `7.33%` | `0` | `61.30%` (`2.8389`) |
| `2` | `2.833s` | **`0.2147s`** / `0.2246s` | **`195.93 tok/s`** | **`380.18 tok/s`** (`391.85`) | `14.66%` | `0` | `59.93%` (`2.7978`) |
| `4` | `3.582s` | **`0.3131s`** / `0.3156s` | **`159.89 tok/s`** | **`564.46 tok/s`** (`635.02`) | `29.32%` | `0` | `63.47%` (`2.9042`) |
| `8` | **`5.278s`** | **`0.4772s`** / `0.4909s` | **`114.82 tok/s`** | **`805.46 tok/s`** (`910.36`) | **`58.64%`** | **`0`** | `60.47%` (`2.8141`) |

At `N=8` full `511K` streams (`4.09M` active tokens), Prefix Caching yields a **`31.1×` wall-time speedup** (`5.278s` vs `164.084s`), `0.48s` TTFT, `114.82 tok/s` per stream, and `805.46 tok/s` aggregate decode throughput at `58.64%` KV usage with zero preemptions.

### 4.5 Scoped `sharding.py` FP8+NVFP4 Control (`group_g/`)

- Run: `status=ok`, `final_status=UNVERIFIED_AT_CAP` (`UNRESOLVED_OPEN_CLUES`, `m_shards=1`, `waves_executed=1`, `passes_executed=4`, `elapsed_s=1,199.888s`, `final_p_bytes=14,640`).
- Telemetry: `calls=13`, `turns=213`, `prompt_tokens=7,157,743`, `completion_tokens=345,081`, `reasoning_tokens` (`p50=171.0`, `p95=5,681.0`, `p99=13,575.2`, `max=16,384`), `budget_saturation=1` (`0.47%`), `arg_norm=0`, `schema_retries=1`, `context_edits=0`, `loop_detected=0`, **`prefix_cache_hit_rate=88.92%`** (`6,364,800 / 7,157,743`), `preemptions_delta=0.0`.
- **Verified findings**: **5 real `MINOR/PERF_OOM_SCALE` defects (`D-02..D-06`) + 5 verified cuts (`CUT-01..CUT-05`)**, plus self-retracted Pass-1 false positive `D-01`:
  - `D-02`: `_iter_clue_tags` `[L1459-L1484]` quadratic rescan on unterminated `[UNPROBED-UPSTREAM` header.
  - `D-03`: `plan_followup_wave_shards` `[L2423-L2450]` uncapped quadratic pairwise merge probes.
  - `D-04`: `partition_target_object_provinces` `[L635-L654]` unbounded fanin-batch `O(s^2)` load recompute.
  - `D-05`: `expand_clue_segment` `[L1690-L1711]` unbounded BFS `_probe_load` fallback scans.
  - `D-06`: `plan_wave1_shards` `[L1329-L1349]` unbounded per-province `extract_subgraph` loop.
- **Honest harness caveat**: `tool_errors=52` (`perm_lines=57`, `coord_perm=28`) occurred because the Group G test harness omitted `out_path.parent` (`coord_index/`) from `allowed_roots` when invoking `run_workflow`. Fixing `allowed_roots=[target_root, out_path.parent]` completely eliminated `coord_index` rejections (`0`) in the full Target 3 run below.

## 5. G4 Full-Power Parallel Target 3 Blind Validation (`qwen4-high` + `qwen4-xhigh`)

Unmodified `prism_chamber.py` on `cogprism @ e2418db` (53 files / `1,659.2 KB`), native 512K shard cap (`716,800 B` / `700 KB`), `allowed_roots=[target_root, out_path.parent]`, `WorkerPolicy(max_turns=120)`, `max_parallel_workers=16`. Both tiers ran **concurrently** via `asyncio.gather` sharing one process-wide `AdaptiveConcurrencyController` singleton (`controller_id=140181870281456`, `controller_id_match=true`).

- **Shared Serving Timeline (`661` samples @ 10s, total parallel wall `6,618.254s` / `110.3 min`)**:
  - `max_kv_usage=37.52%`, `max_running=16`, `max_waiting=0`, **`preemptions_delta=0.0`**.
  - Overall **`prefix_cache_hit_rate=92.38%`** (`125,117,824 / 135,431,906` prompt tokens; `4,782,471` generated tokens).

### 5.1 Side-by-Side vs A100 40GB AWQ Baseline

| Metric | A100 `high` (AWQ / 256K) | **G4 `high` (FP8+NVFP4 / 512K)** | A100 `xhigh` (AWQ / 256K) | **G4 `xhigh` (FP8+NVFP4 / 512K)** |
| :--- | ---: | ---: | ---: | ---: |
| Wall Time | `58.6 min` (serial) | **`62.6 min` (`3,757.321s`, parallel)** | `235.8 min` (serial) | **`110.3 min` (`6,617.639s`, parallel)** |
| Total Run Wall (both tiers) | `294.4 min` sequential | **`110.3 min` parallel (`2.67×` faster)** | — | — |
| Shards (`shard_pack_cap_kb`) | `9` (`350 KB`) | **`4` (`700 KB` native)** | `9` (`350 KB`) | **`5` (`700 KB` native)** |
| Waves / Passes | `2` / `22` | `2` / `17` | `3` / `39` | `4` / `17` |
| Workers / Turns (`p50/p95/p99/max`) | `76` / `—/28/—/69` | `61` / `10/29/36.4/40` | `125` / `—/35/—/67` | `62` / `17/36.95/47.29/54` |
| `prompt_tokens` / `completion_tokens` | `—` / `1,477,973` | `42,732,282` / `1,308,934` | `—` / `6,223,559` | `92,699,624` / `3,473,537` |
| `arg_norm` (format drift) | `191` | **`1`** | `1,782` | **`2`** |
| `schema_retries` / `context_edits` | `7` / `9` | **`3` / `0`** | `39` / `29` | **`21` / `0`** |
| `tool_errors` / `coord_index` `PermErr` | `3` / — | `106` / **`0`** | `22` / — | `123` / **`0`** |
| `loop_detected` / `preemptions` | `0` / `0` | **`0` / `0`** | `0` / `0` | **`0` / `0`** |
| `budget_saturation` | `3/829` (`0.36%`) | **`1/793` (`0.13%`)** | `13/1,909` (`0.68%`) | **`7/1,130` (`0.62%`)** |
| Final Ledger (`final_p_bytes`) | `48.1 KB` | **`68,302 B`** | `203.6 KB` | **`107,897 B`** |
| Section-1 Defect Bullets / `MAJOR` / CUT Bullets | `15` raw / — / `7` | `23` / `2` / `9` | `33` raw / — / `12` | `18` / `6` / `12` |
| Termination Reason | `OPEN_CLUES_EMPTY` | `UNRESOLVED_OPEN_CLUES` (`5`) | `UNRESOLVED_OPEN_CLUES` (`3`) | `UNRESOLVED_OPEN_CLUES` (`9`) |

*(Note: combined parallel run `prefix_cache_hit_rate=92.38%` from `target3_parallel_summary.json` `/metrics` delta. All `128` / `158` `PermissionError` JSONL lines were `read_only` shell sandboxing on `|`, `;`, `&`, `>`, `git -C`, and non-read-only `git`; **`0`** were `coord_index` errors.)*

### 5.2 G4 FP8 `reasoning_tokens` Pareto Re-Verification

| Preset (Tested Budget / Cap) | Turns `n` | `p50` | `p75` | `p90` | `p95` | `p98` | `p99` | `max` | Saturation | Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4-high` (`16,384 / 32,768`) | `793` | `586` | `1,588` | `3,205` | **`4,714`** | **`7,306`** | **`9,288`** | `16,384` | `1` (`0.13%`) | **`99.87%`** |
| `qwen4-xhigh` (`24,576 / 40,960`) | `1,130` | `1,109` | `3,216` | `6,806` | **`10,189`** | **`17,157`** | **`23,612`** | `24,576` | `7` (`0.62%`) | **`99.38%`** |

- **Tail distribution breakdown**:
  - `qwen4-high` (`n=793`, `budget=16,384`): `>8K: 12 (1.51%)`, `>10K: 5 (0.63%)`, `>12K: 4 (0.50%)`, `>14K: 1 (0.13%)`; the sole `16,384` hit was `OP-1-G1` (turn 4), while all `OP-2` / `OP-3` / `Recombine` turns peaked naturally at `13,588` (`0` saturations).
  - `qwen4-xhigh` (`n=1,130`, `budget=24,576`): `>=24,500: 10 (0.88%)` (`6` in `OP-1`, `4` in `OP-2` / `Recombine`).

### 5.3 Objective Defect Recall vs Historical `Hydrogen High` R9–R13

- **Controlled-variable confound in initial G4 Target 3 blind run**:
  - Historical `Hydrogen High` R9–R13 ran with **`q2=True`** (live read-only Python/`pytest` counterexample execution), **`max_passes=8`**, `g0="Audit the entire cogprism repository."`, `x0=""`, and **5 iterative fix-and-reaudit rounds (`R9–R13`)**.
  - The initial G4 Target 3 run used **`q2=False`**, `permission_mode="read_only"` (`106`/`123` wasted `bash` rejections), **`max_passes=3`**, and custom `BLIND_G0` / `BLIND_X0` in **1 single pass**. Any recall gap against R9–R13 must therefore be re-tested under strict 1:1 controlled alignment (§8 Stage A).
- **Orthogonal Recall Validation (`v3.1.3` R14–R17)**:
  - Five orthogonal real defects caught in 1 blind static pass by G4 `qwen4-high` / `xhigh` — missed across all 5 `Hydrogen High` R9–R13 rounds — were independently confirmed and fixed in later `v3.1.3` self-audits:
    - `graph.py:L983` cross-file nonlocal `uncovered_lines_count == 0` corruption (`high` & `xhigh`, fixed in `v3.1.3` R14 `D29`);
    - `graph.py:L1012-L1031` `>2MB` `gt2mb:{size}` stale OP-1 cache & `coverage_audit=0` blind spot (`high` & `xhigh`, fixed in `v3.1.3` R14);
    - `chamber_core.py:_validate_ledger_format` missing `{1,2,3,4}` subset check & indented-header bypass (`high` & `xhigh`, fixed in `v3.1.3` R14);
    - `common.py::is_quota_error` bare `'capacity'` false quota abort (`high`, fixed in `v3.1.3` R17);
    - `frontends/python.py:L2507-L2510` silent `except RecursionError: pass` (`xhigh`, fixed in `v3.1.3` R14).
- **Additional Recovery over A100 AWQ**:
  - **R11 `prism_chamber.py::run_cogprism_chamber`**: **RECOVERED by both tiers** (missed entirely on A100 AWQ).
  - **Gate 2 CommonMark §6.1 `` `a\` ``**: `qwen4-high` **3/3 PASS** (`103.7s`, reversing A100 AWQ `0/4`).
  - **Other engineering/contract audit hits**: `chamber_core.py` (resume `max_passes` reset, hollow `[{}]` dict bypass), `graph.py` (silent symlink/`os.stat` drops, case-collision last-wins), `prism_funnel.py` (positional `parallel()` unpack), and `test_markdown_links` UNC-rooted path bypass (`high`).
- **Remaining ~3B-Active Ceiling (under `q2=False`)**:
  - **`0/3` recall** on R9 core algorithmic `MAJOR`s in `sharding.py` (both tiers).
  - **`0` defects** on the deep `frontends/python.py` AST symbol-resolution cluster (both tiers).
  - **`0` hits** on `test_package_contracts.py::_strip_markdown_code` in full-repo blind scanning.
- **Estimated Parity vs `Hydrogen High` & Tier Selection**:
  - Routine engineering / contract / state / IO / test auditing: **`80%–85%+`** (while surpassing typical cloud single-stream speed at `114.8–243.8 tok/s` even at full 512K).
  - Full-scope parity including deepest algorithmic & AST semantics: **`70%–75%`**.
  - **Why `qwen4-high` beats `qwen4-xhigh` as the Pareto sweet-spot workhorse**: `62.6m` vs `110.3m`, `1.31M` vs `3.47M` completion tokens, `schema_retries=3` vs `21`, `2` vs `4` waves, `arg_norm=1` vs `2`, `sat=0.13%` vs `0.62%`, and `0/3` R9 `sharding.py` gain from `xhigh`, while `high` uniquely caught `gt2mb` stale OP-1 cache, `is_quota_error`, empty `final_p=''` resume miss, and R10/R11 cuts.

## 6. Live Bugs & Negative Results Catalog (for Ticket 04)

1. **`core/client.py` — `budget_saturated` off-by-one & tight default timeouts**:
   - `ThinkingTokenBudgetLogitsProcessor` stops at `budget - 1` (`6143/6144`, `16382/16384`, `24575/24576`), so `reasoning_tokens >= budget_effective` misses saturated turns. Fix: check `>= budget_effective - 1` (or confirm exact vLLM processor behavior).
   - Default `first_token_timeout_s=180.0`, `stream_idle_timeout_s=90.0`, and `request_timeout_s=600.0` falsely aborted healthy requests (heavy uncached prefills and `qwen3_coder` XML `<tool_call>` buffering). Relax defaults to generous guardrails (`first_token=600.0`, `stream_idle=600.0`, `request=1800.0`).
2. **`server/serve_vllm.sh` — missing `--trust-remote-code` & optional `HF_OVERRIDES`**:
   - `Qwen/Qwen4-35B-A3B-FP8` ships custom `tokenization_qwen4.py`/`tiktoken.model` without a root `tokenizer.json`; vLLM fails startup without `--trust-remote-code`.
   - `Qwen/Qwen3.8-27B-FP8` 512K YaRN requires optional `--hf-overrides` using `text_config.rope_parameters` (not `rope_scaling`).
3. **`server/cache_sync.sh` — missing FlashInfer and TorchInductor cache directories**:
   - Syncing only `/root/.triton/cache` misses `/root/.cache/flashinfer` (`~17.8 MB`, **`~138s`** of G4 `sm120` cold JIT compile) and `/tmp/torchinductor_root` (`~46.6 MB`). Include all three directories in the Release tarball.
4. **`core/tools/builtins.py` — `read_only` mode `bash` friction**:
   - Exposing `bash` in `read_only` mode while blocking `|`, `;`, `&`, `>`, `git -C`, and non-read-only `git` triggered **`106` (`high`) / `123` (`xhigh`)** wasted tool errors across Target 3. Tighten tool description / guidance to steer searches to `grep`/`glob`/`read_file` and document bare read-only `git` constraints explicitly.
5. **`mechanisms/workflow.py` / caller ergonomics — `allowed_roots` for out-of-repo artifacts**:
   - Workflows that write coordinate/index files outside `target_root` (e.g., `coord_index/`) must include `out_path.parent` in `allowed_roots` or workers get blocked (`28` `coord_index` `PermissionError` lines in Group G control vs **`0`** once added in Target 3).
6. **Heuristic regex grader pitfalls (Gate 2 & Probe 6)**:
   - Regex graders misclassified **3/4** Qwen3.8 Gate 2 `T1` runs (`medium`/`none` false positives, `xhigh` false negative), misclassified Qwen4 Gate 2 `T1` (false negative on `"Escapes do not work"` wording), and misclassified Probe 6 empty `final_p` (matched `scope_paths` metadata). Always audit raw model responses for specification benchmarks.
7. **PowerShell 5.1 UTF-8 BOM `\ufeff` hygiene pitfall**:
   - Piping `gh auth token` through Windows PowerShell 5.1 prepended a 3-byte UTF-8 BOM (`\ufeff`, `len=41`), triggering an `httpx` `UnicodeEncodeError` traceback during an initial push attempt (not persisted to repo or downloaded artifacts; subsequent runs stripped `\ufeff` and suppressed tracebacks). Rotate ephemeral CLI tokens if ever echoed in local terminal logs, and always strip `\ufeff` + validate length/ASCII on piped tokens.
8. **`core/worker.py` (`ConcurrencyPolicy.max_concurrency=16` hidden throttle & `max_admit_per_window=2`)**:
   - Hardcoding `max_concurrency=16` artificially capped G4 Target 3 at `max_running=16` while KV usage was only `37.5%` and vLLM `MAX_NUM_SEQS=24`. Fix in Ticket 04: treat `max_concurrency` as a Layer-3 generous client-side safety fuse (raise default `16 -> 64`) so closed-loop `/metrics` KV watermarks govern actual GPU concurrency without premature client throttling, and calibrate `max_admit_per_window` (`2` vs `4`) under 512K bursts.

## 7. Locked Architectural Decisions & 4-Layer Parameter Ownership Model

To keep configuration minimal, physics-faithful, and decoupled across models, GPUs, and internal engineering guardrails (so moving to H100 80GB with the same FP8 weights only requires a short L1B hardware probe instead of re-running multi-turn budget sweeps), `colab-worker` uses a **4-layer parameter ownership model**, split between offline Ticket 04 (`[VERIFIED (T04)]`) and follow-up Ticket 05 (`[DEFERRED -> T05]`):

| Layer | Repository Location | Owned Parameters | Ticket Split & Calibration Policy |
| :--- | :--- | :--- | :--- |
| **L1A · `Model × Quantization`** | `profiles/<model>/presets.json`, `core/client.py` | `budget_saturated` predicate (`>= budget_effective - 2`), native `reasoning_effort`, sampling parameters, `echo_reasoning`, `preserve_thinking`, `min_thinking_budget=1024`, `min_body_reserve=512`, thinking budgets & `+16K` body reserve | **`[VERIFIED (T04)]`**: `budget_saturated - 2` fix; sampling/`preserve_thinking`/`min_*` unchanged. **`[DEFERRED -> T05]`**: 4-tier `presets.json` budgets (re-calibrated on 3 unsharded 512K repos with `budget=None`, separating `valid_max` vs `spin_onset`). Reusable across GPUs of the same weight/quantization. |
| **L1B · `Model × GPU`** | Single canonical `<gpu>.env` per GPU + `server/` + `cli.py` | Serving engine (`MODEL_ID/REV`, `MAX_MODEL_LEN`, `KV_CACHE_DTYPE`, `INDEXER_KV_DTYPE`, `LANGUAGE_MODEL_ONLY`, `TRUST_REMOTE_CODE`, `ENGRAM_CONFIG='{"cpu_offload":true}'`, `HF_OVERRIDES`, `SPEC_CONFIG`, `MAX_NUM_SEQS`, `MAX_NUM_BATCHED_TOKENS`, `GPU_MEM_UTIL`); strict 3-row `(compute_cap × min_vram)` routing; 3-dir compile cache & **7-dim cache key**; per-GPU KV/admission watermarks (`KV_PAUSE_THRESHOLD`, `KV_RESUME_THRESHOLD`, `WAITING_KV_GATE`, `MAX_ADMIT_PER_WINDOW`) | **`[VERIFIED (T04)]`**: single G4 baseline (`FP8 + NVFP4 KV + INDEXER_KV_DTYPE=fp8 + MTP-3 + LANGUAGE_MODEL_ONLY=1 + --trust-remote-code + ENGRAM_CONFIG='{"cpu_offload":true}' + 24/16384`, no `index_share`), strict 3-row routing (A100 40G/80G share `sm80`), 3-dir cache + 7-dim key (`MAX_NUM_BATCHED_TOKENS` & `HF_OVERRIDES`), provisional `GPU_MEM_UTIL=0.95`. **`[DEFERRED -> T05]`**: uncapped `GPU_MEM_UTIL=auto` drain, `512K × N=12..14` KV cliff recalibration, final G4 KV/admission watermarks, refreshed cache upload. |
| **L2 · Two-Stage Hybrid Compaction** | `core/context.py` (+ `core/worker.py` Stage-2 hook) | Drop raw-window `0.70/0.85`; monotonic `eff_input_cap = max_model_len - max_tokens - 2048`; `initial_bytes_per_token=2.4`; `0.85` Stage-1 deterministic micro-compaction + `0.92` Stage-2 LLM semantic summary compaction (non-thinking fast tier `max_tokens=8192` + fail-closed deterministic fallback) | **`[DEFERRED -> T05]`**: entire `core/context.py` excluded from Ticket 04; implement + unit-test offline first, then stress-test live across 3 unsharded 512K repos on G4. |
| **L3 · Decoupled Engineering Guardrails** | `core/client.py`, `core/worker.py`, `core/tools/`, `interfaces/cli.py`, `server/` | `ConcurrencyPolicy.max_concurrency=64` + `from_env_file()` (conservative defaults `0.80/0.75/0.65/2`), `refresh_interval_s=1.0`, `min_concurrency=1`, AIMD (`8/2s/30s/metrics_timeout=2s`); unified 4-stage timeouts (`15/600/600/1800s`), `transport_max_retries=3`, `max_turns=120`, `turn_budget_notice_window=10`, `schema_max_retries=5`, loop (`8/3/4`), `bash` (`16 KB/60s/300s`) + tightened `read_only` guidance, `read_file` (`800L/46 KB`), `search` (`8.8 KB`), `lazy_threshold=16`, MCP (`15s/60s`), `HEALTH_TIMEOUT_S=720`, `CACHE_HTTP_TIMEOUT_S=120`, CLI `--allowed-root` & `--profile-env` | **`[VERIFIED (T04)]`**: generous non-flaky safety margins; no grid-sweep tuning required. Mode A Windows `bash` (`shell=True` -> `cmd.exe`) pre-check queued in Ticket 05. |

## 8. Executed Controlled-Variable Calibration Plan (Stage A + Stage B + Conditional `xhigh`)

*Executed on the live G4 96GB runtime prior to user-approved shutdown (`0.00/hr`). See §9 for complete empirical results and §10 for the `[DRAFT]` auditable parameter ledger.*

### Stage A — Co-Scheduled on Live Hot G4 (Zero vLLM Restart, `max_concurrency=24/64`, Shared Controller)

1. **Main Controlled Experiment (Single Variable = Model)**: `qwen4-high` 1:1 aligned to historical `Hydrogen High` R9 on a clean disposable copy of `cogprism @ e2418db`:
   - `g0="Audit the entire cogprism repository."`, `x0=""`, `q2=True`, `permission_mode="verify"` (`edit_file` / `write_file` disabled; read-only `python3 -B -c` / `pytest` enabled; post-run 0-mutation check; pre-verify `pytest` installed), `max_passes=8`, `graph_mode="full"`, `scope_paths=[]`, `shard_pack_cap_kb=700`, `max_parallel_workers=24`.
   - Wide zero-truncation probe budget: `thinking_token_budget=32768 / max_tokens=49152` (so `q2=True` reasoning tails are never truncated while measuring real Pareto distribution).
2. **Co-Scheduled #1 — G4 FP8 `qwen4-low` Full Pareto Calibration**: Target 1 (`fastkit`) + Target 2 (`wave-delivery`), wide cap `16384 / 32768`, `q2=True` / `verify`, `max_passes=8`.
3. **Co-Scheduled #2 — `qwen4-low` `OP-1` Text-Causal Adjudication Check**: 257-group accuracy & speedup check vs `qwen4-high` and historical R9.
4. **Co-Scheduled #3 — `budget_saturated` Exact Off-by-One Probe**: `budget=1024 / 2048` confirming exact stop index (`budget - {0, 1, 2}`).
5. **Co-Scheduled #4 — Real `512K` Window Monotonic Compaction Probe**: `core/context.py` `0.80 / 0.92 * eff_input_cap` with `max_tokens=49152`, verifying `0` HTTP 400 and `<0.80` zero-edit prefix cache retention.

### Stage B — Post-Stage-A Only (High-KV & vLLM Restart)

6. **High-KV (`75%–95%`) Saturation & Prefix-Cache Cliff**: `512K × N=10..13` + `max_admit_per_window` (`2` vs `4` vs `6`) → lock G4 `KV_PAUSE_THRESHOLD` / `KV_RESUME_THRESHOLD` / `WAITING_KV_GATE` / `MAX_ADMIT_PER_WINDOW` and true 512K max safe concurrency.
7. **3-Directory Compile Cache Cold-Restart + vLLM Speedup A/B**: bundle `/root/.triton/cache` + `/root/.cache/flashinfer` + `/tmp/torchinductor_root` → push / wipe / pull cold restart timing; A/B `index_share_for_mtp_iteration: true` + `MAX_NUM_SEQS=32` + `MAX_NUM_BATCHED_TOKENS=32768` at 512K (`N=1, 4, 8, 10`) + Gate 2 smoke.

### Conditional Branch

8. **Controlled `qwen4-xhigh`**: Full R9 re-audit skipped after A1 achieved `Hydrogen High` parity (speed + verified defect yield); wide-cap `qwen4-xhigh` thinking-budget Pareto sweep (`49,152 / 65,536` on Targets 1 & 2) **executed** per user decision (§9.2).

## 9. Stage A & Stage B Controlled Calibration Results (Complete Live Evidence)

All raw artifacts reside under `.scratch/v02-live-calibration/runs/g4-stage-a-controlled/` (`35` files, `LEAKS=0`) and `.scratch/v02-live-calibration/runs/g4-stage-b-and-xhigh/` (`part1/`: `23` files; `part2/`: `15` files; `38` non-gz files scanned, `LEAKS=0`).

### 9.1 Stage A — A1 Controlled `qwen4-high` vs Historical `Hydrogen High` R9

Single-variable comparison (`model` only) on `cogprism @ e2418db` with `q2=True`, `permission_mode="verify"`, `max_passes=8`, `shard_pack_cap_kb=700`, `g0="Audit the entire cogprism repository."`, `x0=""`, wide zero-truncation probe `32,768 / 49,152`, sharing singleton `AdaptiveConcurrencyController(max_concurrency=24)` (`controller_id=135179366481408`, `controller_id_match=true`). Co-scheduled timeline (`415` samples): `max_kv_usage=30.50%`, `max_running=16`, `max_waiting=0`, `preemptions_delta=0.0`, **`prefix_cache_hit_rate=90.13%`** (`73,350,784 / 81,379,843`).

| Metric | Historical `Hydrogen High` R9 | G4 `qwen4-high` A1 (1:1 Controlled) | Notes |
| :--- | ---: | ---: | :--- |
| Total Wall Time | `4,011.96s` (`66.9m`) | **`3,262.54s` (`54.4m`)** | **`18.7%` faster** while co-running A2 Targets 1 & 2 |
| Shards / Waves / Passes | `4` + `W2` / `2` / `15` | `6` + `W2` / `2` / `22` | **`7/7` shards `CONVERGED/ZERO_EDITS`** (`0` hit `max_passes=8`; top-level `UNVERIFIED_AT_CAP` solely from 1 open upstream clue `W2-D-02`) |
| Tool Errors / Loop / Mutation | `q2=True` live probes | **`7`** (down from `106` in `read_only`) / `0` / `mutation_clean=True` | `calls=76`, `turns=1,008`, `arg_norm=1`, `schema_retries=4`, `context_edits=0` |
| `reasoning_tokens` (`32K` wide cap) | — | `p50=608.5` / `p75=1,599.3` / `p90=2,767.8` / `p95=4,001.5` / `p98=6,223.5` / **`p99=7,977.7`** / **`max=15,541`** | **`0.00%` saturation** (`>16,384: 0`, `>12,288: 2`, `>8,192: 8`) |
| Turns per Worker | — | `p50=10.5` / `p95=32.25` / `p99=37.5` / `max=48` | Well inside `max_turns=120` |
| OP-1 Causal Ledger | `257` groups | `257` groups (`84 CAUSAL / 173 NON_CAUSAL`) | Baseline for §9.2 `A3-fix` comparison |

- **Verified Defect Quality (`16` verified live-probe defects: `5 MAJOR + 11 MINOR`, `0` hallucinations)**:
  - **6+ defects missed in historical `Hydrogen High` R9**:
    - `S1 D-01 [MAJOR]`: `chamber_core.py` resume path ignores `max_passes` (`passes_executed=6 vs max_passes=2`) and fingerprint omits `max_passes`;
    - `S1 D-02 [MAJOR]`: `graph.py` silently drops symlinks and `os.stat` errors without logging `skipped_files`;
    - `S1 D-03 [MAJOR]`: `graph.py` `>2MB` `gt2mb:{size}` stale OP-1 cache prunes real edges (fixed later in `v3.1.3` R14);
    - `W2-D-01 [MAJOR]`: `chamber_core.py::_validate_ledger_format` accepts single-section empty ledgers & indented `## Section 4` smuggling (fixed later in `v3.1.3` R14);
    - `S6 D-01 [MAJOR]`: `test_prism_chamber_behavior.py` 3 hollow cancellation tests (`asyncio.gather`/`asyncio.run` auto-cancel siblings);
    - `S1 D-04`: `common.py::is_quota_error` false quota abort on bare `'capacity'` (fixed later in `v3.1.3` R17); plus `S5 D-04/D-05` and `W2-D-02/W2-D-03 [MINOR]` hitting `sharding.py` (`extract_wave_cross_shard_handoff` `L1951/L2012` silent `settled=1`, `_parse_ledger_section_items` indented/Section-4 resurrection, `plan_followup_wave_shards` `L2186/L2225` clue drops). `S2 D-01` self-downgraded to `WONTFIX` after checking all 10 callers.
  - **Honest diff vs R9's 4 verbatim `MAJOR`s**: A1 missed R9 `S3 D-01/D-03` (`plan_followup_wave_shards` `sg_all_set` / non-disjoint `object_ids` dual-shard collision) and `W2-D-02` (`prism_funnel` empty-dir passthrough); on `S4 D-01` (`extract_wave_cross_shard_handoff` `L1951/L2012` silent settled), A1 hit the same lines via a distinct trigger path (`S5 D-04`).
  - **Branch decision**: Full R9 `qwen4-xhigh` re-audit was **skipped** (prior Target 3 showed `xhigh` `1.76×` slower with `7×` schema retries and `0/3` R9 `sharding.py` gain), while the **unconstrained `qwen4-xhigh` wide-cap Pareto sweep (`49,152 / 65,536`)** was executed to avoid capping `xhigh` at `24K` (§9.2).

### 9.2 Stage A2 + A3-fix + X-Pareto — Unconstrained G4 FP8 Thinking-Budget Distributions

All sweeps ran with `q2=True`, `permission_mode="verify"`, `max_passes=8`, `mutation_clean=True` on clean disposable copies of Target 1 (`fastkit`) and Target 2 (`wave-delivery`).

| Tier / Workload | Wide Cap (`budget / max_tok`) | `n` | `p50` | `p75` | `p90` | `p95` | `p98` | `p99` | `max` | Tail & Notes |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`qwen4-low` A2** (combined) | `16,384 / 32,768` | `513` | `569` | `1,705` | `3,446` | `5,482` | `8,350` | **`11,221`** | `16,384` | `>6K: 3.70%` · `>8K: 2.34%` · `>10K: 1.36%` · **`>12K: 0.97%`** (`sat=2` reported; `tool_errors=4`, `schema_retries=2`) |
| ↳ `fastkit` (`8` passes, `3,993.2s`) | `16,384 / 32,768` | `261` | `615` | `2,186` | `4,131` | `6,568` | `11,192` | `15,506` | `16,384` | `UNVERIFIED_AT_CAP`; `sat=2` (+1 at `16,383`, `delta=1`) |
| ↳ `wave-delivery` (`7` passes, `2,702.6s`) | `16,384 / 32,768` | `252` | `526` | `1,344` | `3,007` | `3,987` | `5,798` | `7,259` | `9,751` | `CONVERGED`; `sat=0` |
| **`qwen4-low` A3-fix OP-1** (`257` groups, `151.9s`) | `16,384 / 32,768` | `63` | `339` | `1,354` | `2,290` | `3,184` | `4,753` | `5,743` | **`6,662`** | `0% >8K`; `72 CAUSAL / 185 NON_CAUSAL` vs A1 `84 / 173` (`201/257 = 78.21%` exact agree; `34` A1=CAUSAL→A3=NON_CAUSAL misses, `22` over-calls) |
| **`qwen4-high` A1** (R9 full repo) | `32,768 / 49,152` | `1,008` | `609` | `1,599` | `2,768` | `4,001` | `6,223` | `7,978` | **`15,541`** | `>16,384: 0.00% (0)` · `sat=0` |
| **`qwen4-xhigh` X-Pareto** (combined) | **`49,152 / 65,536`** | `801` | `1,020` | `2,462` | `4,729` | `7,383` | `12,577` | `15,433` | **`31,779`** | `0` saturations; `>16K: 1.00% (8)` · `>24K: 0.75% (6)` · `>28K: 0.37% (3)` · **`>32,768: 0.00% (0)`** (`schema_retries=9`, `tool_errors=3`, `arg_norm=0`) |
| ↳ `fastkit` (`3` passes, `2,769.8s`) | `49,152 / 65,536` | `180` | `1,072` | `3,138` | `7,473` | `12,591` | `25,801` | `28,224` | `31,779` | `CONVERGED`; `>16K: 5`, `>24K: 5`, `>32K: 0` |
| ↳ `wave-delivery` (`8` passes, `5,290.8s`) | `49,152 / 65,536` | `621` | `997` | `2,330` | `4,129` | `5,831` | `9,569` | `12,626` | `30,313` | `CONVERGED`; `>16K: 3`, `>24K: 1`, `>32K: 0` |

- **OP-1 tier caveat (`A3-fix`)**: `qwen4-low` ran 257-group adjudication in `151.862s` (`sha_mismatches=0`) with `78.21%` exact agreement vs A1 `qwen4-high`, missing `34` `CAUSAL` edges (e.g., `AGENTS.md -> docs/agents/triage-labels.md` and ADR evidence citations) while over-calling `22` historical supersession notes. Keep `qwen4-high` for security/audit-critical OP-1 adjudication.
- **Note on `qwen4-low` draft choice**: Per user decision, `qwen4-low` does **not** force a `1:2` ladder; the draft adopts **`12,288 / 28,672`** (`p99` conservative, covering `99.03%` of A2 turns & `100%` of A3 OP-1 turns).

### 9.3 Stage A4 (`budget_saturated`) & A5 / A5-step1-fix (`512K` Monotonic Compaction)

- **A4 (`a4_budget_saturated_probe.json`, `143.67s`)**: 4/4 deep-reasoning trials stopped at exact **`delta=0`** (`1024/1024`, `1024/1024`, `2048/2048`, `2048/2048`, `finish=stop`, `client_budget_saturated=True`). Combined with A2 `fastkit` (`16383/16384`, `delta=1`) and prior Group G (`16382/16384`, `delta=2`), the vLLM stopping boundary is **`budget - {0, 1, 2}`**. Fix predicate to **`reasoning_tokens >= budget_effective - 2`**.
- **A5 & A5-step1-fix (real `524,288` window, `max_tokens=49,152`, `eff_input_cap=473,088`, `wm1=378,470`, `wm2=435,240`)**:
  - **Negative discovery (initial `a5_compaction_512k_probe.json`)**: Synthetic SHA1-hex payload tokenized at **`1.97 bytes/tok`** instead of `3.287 bpt`, so `1,161,068 B` estimated at `353,230` tokens hit `589,077` actual tokens and returned `HTTP 400` on cold Turn 0 before calibration (`step1b`: `1,167,666 B -> 592,192`, `HTTP 400`). **Fix**: lower cold-start `initial_bytes_per_token` from `3.2` to **`2.4`** (still self-calibrated on Turn 1).
  - **Stage 0 (`a5_step1_fix.json`, realistic Python code density, `observed_bpt=3.36995`, `chars_per_token=3.27547`)**: `step1a` (`351,900` tok, `stage=0`, `edited=False`) -> `HTTP 200` (`11.969s`); `step1b` (`353,911` tok, `stage=0`, `edited=False`) -> `HTTP 200` (`0.287s`, **`98.99%` prefix cache hit rate** = `350,336 / 353,911`).
  - **Stage 1 (`a5_compaction_512k_probe.json`)**: `edited=True`, `400,368 -> 32,454` est -> `HTTP 200` (`prompt_tokens=51,671`, `1.6s`).
  - **Stage 2 (`a5_compaction_512k_probe.json`)**: `edited=True`, `440,365 -> 193,273` est -> `HTTP 200` (`prompt_tokens=303,232`; `303,232 + 49,152 = 352,384 <= 524,288`, `10.149s`).
- *(Initial `A3` attempt in Stage A failed in `0.011s` due to remote `cogprism_scripts` snapshot omitting `persist_ledger`; fixed cleanly in `A3-fix` above.)*

### 9.4 Stage B1 — High-KV Saturation (`B1a`: `512K × N=10..13`) & Burst Admission (`B1b`: `W=2/4/6`)

Ran on baseline G4 serving config (`MAX_NUM_SEQS=24`, `MAX_NUM_BATCHED_TOKENS=16384`, `NVFP4` KV = `6,717,675` tokens, `MTP-3`, zero vLLM restart).

**`B1a` High-KV Saturation (`b1a_high_kv_cliff.json`, `~511K` tokens, `cliff_triggered_at_n=None`, `0` errors / `0` preemptions across all cells, `984.5s`)**:

| `N` | Cold Wall | Cold `TTFT p50` | Cold `dec_agg` | Cold KV Peak (`wait`) | Warm Wall | Warm `TTFT p50` | Warm `dec_p50` (per-stream) | **Warm `dec_agg`** | **Warm KV Peak** | Warm Hit Rate | Warm MTP Accept |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `10` | `204.78s` | `110.39s` | `27.49` | `54.45%` (`9`) | `5.65s` | `0.550s` | `103.93` | **`909.98`** | `73.29%` | `99.98%` | `59.14%` |
| `11` | `225.18s` | `120.69s` | `27.32` | `51.61%` (`10`) | `5.92s` | `0.565s` | `99.76` | **`988.37`** | `80.62%` | `99.98%` | `60.80%` |
| `12` | `245.65s` | `130.72s` | `27.11` | `50.86%` (`11`) | `6.04s` | `0.590s` | `95.71` | **`981.43`** | **`87.95%`** | `99.98%` | `58.33%` |
| `13` | `266.17s` | `140.82s` | `26.93` | `51.78%` (`12`) | `6.33s` | `0.597s` | `91.93` | **`1,083.73`** | **`95.28%`** | **`99.98%`** | **`61.76%`** |

Zero preemptions or cache eviction occurred even at **`N=13` (`95.28%` KV)**. Setting G4 overrides to `KV_PAUSE=0.88 / KV_RESUME=0.82 / WAITING_KV_GATE=0.75` admits `N=12` full `512K` streams comfortably while keeping `~7.3%` (~1 full `512K` slot) of headroom below `95.3%`.

**`B1b` Burst Admission (`b1b_burst_admit_ab.json`, `20 × 64K`, `max_concurrency=64`, `0` errors / `0` preemptions, `kv_peak=31.06%`)**:

| `MAX_ADMIT_PER_WINDOW` | Burst Wall | Admit Ramp (`1st / 10th / 20th`) | `waiting_peak` | `TTFT p50` / `p95` | `dec_agg` |
| :---: | ---: | :---: | ---: | :---: | ---: |
| `2` | `42.802s` | `0.004s / 4.056s / 9.139s` | `14` | `16.97s / 29.62s` | `127.34` |
| **`4`** | `42.877s` | `0.004s / 2.023s / 4.057s` | `17` | `19.52s / 34.72s` | `127.10` |
| `6` | `42.891s` | `0.004s / 1.007s / 3.038s` | `18` | `20.54s / 35.75s` | `127.07` |

### 9.5 Stage B2 — 3-Dir Compile Cache Cold Restart & Candidate Speedup A/B Rejection (Negative Result)

- **`B2a` 3-Dir Compile Cache Cold Restart (`b2a_cache_cold_restart.json`, `b2a_pack_info.json`)**:
  - Bundle contents: `/root/.triton/cache` (`47,329,450 B`, `1,265` files) + `/root/.cache/flashinfer` (`17,751,025 B`, `66` files) + `/tmp/torchinductor_root` (`46,605,285 B`, `1,256` files) = **`111,685,760 B` (`2,587` files)** → **`23,282,769 B` (`23.28 MB`)** gzipped tarball.
  - Asset published to `titicheck/colab-worker@compile-caches`: `sm120__qwen-qwen4-35b-a3b-fp8__96ea0a85__vllm0.36.0__torch2.14.0-cu130__cu13.0__py3.13.18__engccdf45b8__3dir.tar.gz` (SHA256 `2e201f59d92f9ae6976d4362158e4f798e6c95dea948eb61bf932ded1bff11a4`).
  - Push: **`2.244s`** (`HTTP 201`, ephemeral `0600` curl `-K` header removed in `finally:`). Wipe all 3 dirs (`all_zero=True`) → unauthenticated HTTPS pull **`0.598s`** + extract **`0.614s`** (`sha256_match=True`, `byte_parity=True`).
  - Cold restart: **`ready_s=114.73s`** (`load_time_s=13.86s`, **`compile_time_s=5.0s`**) vs prior cold start `295.9s` (**`2.58×` faster**).
- **`B2b / B2c / B2d` Candidate Speedup (`32 / 32768 / MTP-3 + index_share_for_mtp_iteration=true`) — REJECTED (Negative Result)**:
  - Confirmed `vllm 0.36.0` `SpeculativeConfig` exposes `index_share_for_mtp_iteration`. Candidate started cleanly (`ready_s=74.48s`, `load=13.69s`, `compile=6.0s`, `0` errors / `0` preemptions across all cells).

| Metric (`~511K` full window) | Baseline (`24 / 16384 / MTP-3`) | Candidate (`32 / 32768 / MTP-3 + index_share`) | Delta / Verdict |
| :--- | ---: | ---: | :--- |
| Usable KV Pool | **`6,717,675` tok (`50.41 GiB`)** | `6,204,703` tok (`47.71 GiB`) | **`-512,972` tok (`-7.6%`, ~1 full `512K` slot lost)** |
| Cold `N=1 / N=8 / N=10` Wall | `20.70s` / `164.08s` / `204.78s` | `20.28s` / `160.93s` / `201.14s` | Only `1.8%–2.0%` faster |
| Warm `N=1` Decode (`TTFT`) | `243.83 tok/s` (`0.192s`) | `262.19 tok/s` (`0.174s`, `+7.5%`) | Single-stream only |
| Warm `N=8` Agg (`per-stream` / KV) | `805.46` (`114.82` / `58.64%`) | `816.33` (`114.37` / `63.48%`) | `+1.3%` agg, `+4.84%` higher KV |
| Warm `N=10` Agg (`KV`) | **`909.98 tok/s` (`73.29%`)** | `907.47 tok/s` (`79.36%`) | **`-0.3%` slower at `+6.07%` higher KV** |
| `B2c` Burst `20×64K` (`W=4 / W=6`) | `42.88s` / `42.89s` (`kv=31.06%`) | `41.74s` / `41.90s` (`kv=33.63%`) | `2.3%–2.6%` wall delta |
| `B2d` Gate 2 `T1_CM61_BACKTICK` | **MANUAL PASS** (Group G, §4.2) | **GENUINE FAIL** (`rt=16,384`, `ct=17,926`, `79.39s`) | Raw text misstated §6.1: *"candidate closer at index 3 is preceded by `\` at index 2, which §6.1 explicitly disqualifies"* (`T2_D21_NESTED_IMG` passed) |

  - **Decision**: Candidate **REJECTED** (negligible multi-stream gain, `-513K` KV capacity loss, genuine `T1` logic failure; candidate tarball `engb46eddaa` left unpublished). Retain clean baseline **`24 / 16384 / MTP-3`** without `index_share_for_mtp_iteration`.

### 9.6 Additional Log/Codebase Audit Findings & Verified G4 Shutdown

- **Verified `vllm_b2a_baseline_restored.log` findings (Engram default & `extensible_kv_cache` headroom)**:
  1. **Engram CPU offload is ALREADY enabled by default in vLLM `0.36.0`** (L23: `Resolved Engram configuration: EngramConfig(cpu_offload=True, ...)`; L36: `ngram_embedding: weight_dtype=torch.float8_e4m3fn, weight_device=cpu, pinned=True`; L39 vs L98: `56.03 GiB` disk checkpoint → `36.79 GiB` VRAM, ~18–19 GiB PLE `ngram_embedding` pinned in host CPU RAM). Enabling `ENGRAM_CONFIG='{"cpu_offload":true}'` adds zero new KV headroom over the current baseline, but `g4-96g.env` explicitly pins it in Ticket 04 to guard against future vLLM default changes.
  2. **`extensible_kv_cache` `2.59 GiB` unused VRAM warning** (L130–L132): `gpu_memory_utilization=0.95` capped the instance at `90.22 GiB`, keeping `2.59 GiB` of free device memory out of KV (`50.41 GiB` used vs `53.41 GiB` max, `~+400K` NVFP4 KV tokens / `~13.5×` 524K; `2.76 GiB` already reserved for transient activations after warmup + CUDA Graph capture). Queued for Ticket 05 uncapped VRAM + `512K × N=12..14` KV cliff re-test.
- **Codebase gaps discovered during full parameter scan**:
  1. `server/cache_sync.sh` & `src/colab_worker/interfaces/cli.py`: 7-dim compile cache key omits **`MAX_NUM_BATCHED_TOKENS`** and **`HF_OVERRIDES`** — add both alongside the 3-dir bundle (`[VERIFIED (T04)]`).
  2. `server/serve_vllm.sh`: `select_profile_env()` 2-way VRAM/SM check (`>=75000` + `>=10.0`) misroutes A100 80GB (`sm80`) to `h100-80g.env` — replace with strict **3-row `(compute_cap × min_vram)`** binding table (`>=10.0 & >=75000` G4 / `9.0..10.0 & >=75000` H100 / `8.0..9.0 & >=36000` A100, else fail-fast) (`[VERIFIED (T04)]`).
  3. `ClientConfig` (`core/client.py`) vs `WorkerPolicy` (`core/worker.py`): duplicate timeout defaults — unify on **`15 / 600 / 600 / 1800s`** (`[VERIFIED (T04)]`).
  4. `src/colab_worker/interfaces/cli.py`: `cw run` and `cw workflow` omit repeatable **`--allowed-root`** and optional **`--profile-env`** (`[VERIFIED (T04)]`); `cw cache` omits `--max-num-batched-tokens` and `--hf-overrides` (`[VERIFIED (T04)]`).
  5. Windows Mode A pre-check: `core/tools/builtins.py` invokes `bash` with `shell=True`, which runs `cmd.exe` on Windows — resolve Git Bash routing or host-OS/shell guidance before Windows `verify` probes (`[DEFERRED -> T05]`).
  6. Scratch ops note: fixed Linux `<defunct>` zombie-process detection in `.scratch/v02-live-calibration/scripts/supervise_job.py` (`/proc/{pid}/stat` state `'Z'`/`'X'`).
- **User-Approved G4 Shutdown Verified (`0.00/hr`)**: After explicit user sign-off, G4 96GB was stopped and **all 3 Colab accounts** were verified via both `colab usage` and `list_assignments()` to hold **`Active assignments: 0`** and **`Usage rate: 0.00/hr`** (ticket `.scratch/v02-live-calibration/issues/03-stage2-budgets-and-qwen4-fp8.md` closed as `Status: done`).

## 10. Auditable Parameter Ledger (Ticket 04 Verified vs Ticket 05 Deferred)

> **Status note**: Rows marked **`[VERIFIED (T04)]`** were finalized offline in Ticket 04; rows finalized offline in Ticket 05 are marked **`[VERIFIED (T05)]`** and backed by the raw Wave 1 & Wave 2 evidence in **`§11`** below. **Only** the organic `>374K` / `512K` natural Stage-1/Stage-2 compaction live crossing remains open in **Ticket 06** (`.scratch/v02-live-calibration/issues/06-live-512k-natural-compaction-verification.md`).

| Layer & Parameter | Raw Measured Data & Artifact Path | Physical / Pareto Rationale | Target / Locked Value | Status |
| :--- | :--- | :--- | :--- | :---: |
| **L1A** · `budget_saturated` predicate | A4 4/4 `delta=0` (`a4_budget_saturated_probe.json`), A2 `fastkit` `delta=1`, Group G `delta=2` | vLLM stops reasoning at `budget - {0, 1, 2}` | `reasoning_tokens >= budget_effective - 2` | `[VERIFIED (T04)]` |
| **L1A** · Sampling / `preserve_thinking` / `echo_reasoning` / `min_*` | Gate 1D `6/6`, Gate 1A `1024`, A100 + G4 thousands of turns zero repetition | Unchanged verified defaults | Keep existing `presets.json` non-budget fields & `1024 / 512` floors | `[VERIFIED (T04)]` |
| **L1A** · `qwen4-none` | Group G / 512K warm `N=1` `243.83 tok/s` (`runs/g4-target3-parallel/bench_512k.json`) | Official non-thinking baseline; zero reasoning overhead | **`budget=null / max_tokens=4096`** | `[VERIFIED (T05)]` |
| **L1A** · **`qwen4-low`** | Wave 2 `M=1` unsharded `n=70`: `p95=8,087 / p99=15,889 / max=17,301` (zero spin, §11.4) | Loose stop-loss covering `17.3K` `valid_max` (`+42%` headroom) + `+16K` body reserve | **`24,576 / 40,960`** | `[VERIFIED (T05)]` |
| **L1A** · **`qwen4-high`** | Wave 2 `M=1` unsharded `n=74`: `p99=12,627 / max=19,258` (zero spin); A100 hist `27,354` (§11.4) | Loose stop-loss covering both G4 `19.3K` and A100 `27.4K` + `+16K` body reserve | **`32,768 / 49,152`** | `[VERIFIED (T05)]` |
| **L1A** · **`qwen4-xhigh`** | Wave 2 `M=1` unsharded `n=104`: `p99=28,699 / max=36,724` (zero spin, §11.4) | Loose stop-loss covering `36.7K` `valid_max` (`+34%` headroom) + `+16K` body reserve | **`49,152 / 65,536`** | `[VERIFIED (T05)]` |
| **L1A** · **`compaction_preset`** | Wave 2 controlled A/B on real `225K–278K` histories (§11.5): `26` & `23` unique citations vs `20` & `3` | Decouples model summary tier from `core/worker.py`; `+0.47s–6.33s` buys major fidelity gain | **`"compaction_preset": "qwen4-low"`** | `[VERIFIED (T05)]` |
| **L1B** · G4 Model & Quant (`g4-96g.env`) | §1.1, §4.1–4.4: `Qwen4-35B-A3B-FP8` (`rev=96ea0a85`), `524,288`, `NVFP4` KV (`6,723,333` tok under `auto`), `INDEXER_KV_DTYPE=fp8`, `LANGUAGE_MODEL_ONLY=1`, `TRUST_REMOTE_CODE=1` | Single canonical G4 config (no dual FP8/NVFP4 variants); Gate 2 `3/3` PASS | Locked base env (`HF_OVERRIDES=''`) | `[VERIFIED (T04)]` |
| **L1B** · `ENGRAM_CONFIG` (`g4-96g.env`) | `vllm_b2a_baseline_restored.log` L23/L36/L39/L98: default `cpu_offload=True` (`56.03 GiB` disk → `36.79 GiB` VRAM, ~18–19 GiB PLE in host RAM) | Explicit pin prevents vLLM upgrade default changes from blowing VRAM | `ENGRAM_CONFIG='{"cpu_offload":true}'` | `[VERIFIED (T04)]` |
| **L1B** · G4 Serving Knobs (`g4-96g.env`) | B2b/B2c/B2d A/B rejected `32/32768 + index_share` (`-512,972` KV, `N=10` `-0.3%`, `Gate 2 T1` genuine fail) (`part2_summary.json`) | Baseline maximizes KV (`12.82×` 512K), retains `N=10` throughput, avoids `index_share` risk | **`MAX_NUM_SEQS=24` / `MAX_NUM_BATCHED_TOKENS=16384` / `MTP-3`** (no `index_share`) | `[VERIFIED (T04)]` |
| **L1B** · 3-Dir Cache & 7-Dim Key | B2a (`2.58×` cold restart) + Wave 1 refreshed `eng582e0ca5` (`11,347,333 B`, §11.1) | Eliminates `~140–180s` `sm120` FlashInfer/Inductor JIT; prevents chunk-size / YaRN cache collisions | 3 dirs (`triton + flashinfer + torchinductor`) + **`MAX_NUM_BATCHED_TOKENS` & `HF_OVERRIDES`** in key | `[VERIFIED (T04/T05)]` |
| **L1B** · `serve_vllm.sh` GPU Routing & Flags | Code audit: 2-way check misroutes A100 80GB (`sm80`) to `h100-80g.env` | Strict 1:1 arch×profile×cache binding; T4/L4 fail-fast; explicit `auto` omits flag without blank `.env` values | 3-row `(compute_cap × min_vram)` table + `--trust-remote-code` + `HF_OVERRIDES=''` + `GPU_MEM_UTIL` | `[VERIFIED (T04)]` |
| **L1B** · `GPU_MEM_UTIL` Drain (`g4-96g.env`) | Wave 1 `vllm_t05_auto.log` (§11.1): `55.16 GiB` initial / `50.86 GiB` committed (`3565` blocks, `6,723,333` tok / `12.82×`), warning eliminated, `0` OOM | Clean official `extensible_kv_cache` invocation with zero unused-VRAM warning | **`GPU_MEM_UTIL=auto`** | `[VERIFIED (T05)]` |
| **L1B** · G4 KV & Admission Watermarks | Wave 1 `512K × N=12..14` (§11.2): `N=12` `87.54%` KV / `99.60%` hit, `N=13` `97.03%` red zone, `N=14` `56.91%` LRU eviction cliff; `20×64K` `W=4` | Keeps `~12.5%` headroom below `N=13` red zone and `N=14` `33×` eviction cliff | **`0.88 / 0.82 / 0.75 / 4`** | `[VERIFIED (T05)]` |
| **L2** · `core/context.py` Two-Stage Hybrid Compaction | Wave 2 A/B + tight-window e2e + offline hardening (Upgrades A/B/D + decoupled `4K` thinking cap + fallback tail-trim guard, §11.5) | Monotonic `0.85/0.92`, anti-thrash `0.80` relief, Turn-0 `task_goal`, UTF-8 byte cap protecting prior handoffs, `2.4 bpt` cold start | Implemented & unit-tested; **organic `>374K` / `512K` live run pending T06** | `[T05 CODE DONE; LIVE -> T06]` |
| **L3** · `ConcurrencyPolicy.max_concurrency` & `.env` loader | T3 capped at `16` streams while KV was `37.5%` (`target3_parallel_summary.json`) | Client-side safety fuse + per-GPU `.env` override support | **`64`** (up from `16`) + `ConcurrencyPolicy.from_env_file()` (`0.80/0.75/0.65/2` defaults) | `[VERIFIED (T04)]` |
| **L3** · Unified 4-Stage Timeouts | Qwen3.8 Probe 6 hit `90s` idle / `600s` req; duplicate defaults found in `client.py` & `worker.py` | Single source of generous defaults across `ClientConfig` and `WorkerPolicy` | **`15 / 600 / 600 / 1800s`** (`stream=True`, `retries=3`, `safety_margin=2048`) | `[VERIFIED (T04)]` |
| **L3** · `read_only` `bash` & Other Guardrails | T3 `read_only`: `106`/`123` errors; Wave 2 `read_only`: `20` errors (all self-corrected) → mode-aware description in T05 | Eliminates misleading `"Execute a command"` opener in `read_only` while preserving 6-primitive ADR-0002 surface | `max_turns=120`, loop `8/3/4`, `bash 16KB/60s/300s`, `lazy=16`, MCP `15/60s`, `HEALTH_TIMEOUT_S=720`, `CACHE_HTTP_TIMEOUT_S=120` | `[VERIFIED (T04/T05)]` |
| **L3** · CLI `--allowed-root` & `--profile-env` | Code audit (`interfaces/cli.py`); Group G hit 28 out-of-repo path errors | Expose existing API capability and `.env` loader at CLI boundary | Add repeatable `--allowed-root` and optional `--profile-env` to `cw run` & `cw workflow` | `[VERIFIED (T04)]` |
| **Mode A** · Windows Execution Plane & `bash` hardening | Wave 2 (`344/344` HTTP 200, `0` retries, §11.3) + T05 Upgrades C & E (`builtins.py`) | Git Bash routing (`shell=False`, skip WSL shim), fallback-only `PATH` insert before `WindowsApps`, `MSYS_NO_PATHCONV=1` / `MSYS2_ARG_CONV_EXCL=*` | Verified offline + live Windows `verify`; `ops/tunnel.py` requirements queued in Phase 2 Ticket 06 | `[VERIFIED (T05)]` |

---

## 11. Ticket 05 Live Calibration Evidence (Wave 1 `GPU_MEM_UTIL=auto` & Wave 2 Mode A Unsharded 512K — Ticket 05 Locked, Ticket 06 Pending 512K Natural Compaction)

> **Status**: Wave 1 and Wave 2 measurements below are locked as the canonical **Ticket 05** L1A/L1B defaults in `profiles/qwen4-35b-a3b/{presets.json,g4-96g.env}` alongside Ticket 05 offline hardening upgrades (Upgrades A–E + 2 Pass-3 guards). **Only** the organic `>374K` / `512K` natural Stage-1/Stage-2 compaction live verification remains open in **Ticket 06** (`.scratch/v02-live-calibration/issues/06-live-512k-natural-compaction-verification.md`). The G4 96GB instance has been shut down (`0.00 CU/hr` verified across all active Colab accounts; see §11.6).

### 11.1 Wave 1 — `GPU_MEM_UTIL=auto` Full-VRAM Drain & Refreshed 3-Dir Compile Cache

Compared `GPU_MEM_UTIL=auto` (omitting `--gpu-memory-utilization`; `vllm_t05_auto.log`) directly against Ticket 03's `GPU_MEM_UTIL=0.95` baseline (`vllm_b2a_baseline_restored.log`) on the same G4 96GB (`94.97 GiB` usable) running `Qwen/Qwen4-35B-A3B-FP8` (`rev=96ea0a85`, `524,288`, `nvfp4` KV, `MTP-3`, `24 / 16384`):

| Startup Metric | `GPU_MEM_UTIL=0.95` (T03 B2a) | **`GPU_MEM_UTIL=auto` (T05 Wave 1)** | Delta / Observation |
| :--- | ---: | ---: | :--- |
| `--gpu-memory-utilization` flag | `0.95` (`90.22 GiB` cap) | **omitted** (`1.0`, `94.97 GiB`) | Clean official `extensible_kv_cache` invocation |
| `EngramConfig` & GPU weights | `cpu_offload=True` (`36.79 GiB`) | `cpu_offload=True` (`36.79 GiB`) | Confirmed (`ngram_embedding` pinned on host CPU RAM) |
| Initial `Available KV cache memory` | `50.41 GiB` | **`55.16 GiB`** | **`+4.75 GiB`** initial sizing headroom |
| `extensible_kv_cache.py:703` warning | **WARNING** (`2.59 GiB` unused) | **Eliminated** | Zero unused-VRAM warning |
| Transient activation headroom | `2.76 GiB` (`44.84 GiB` max reserve) | `2.76 GiB` (`42.26 GiB` max reserve) | Identical transient safety reserve |
| Final committed KV blocks / pool | `3562` blocks (`48.28 GiB`) | **`3565` blocks (`50.86 GiB`)** | `+3` blocks (`+2.58 GiB` reported) |
| Usable KV tokens (`524,288` slots) | `6,717,675` tok (`12.81×`) | **`6,723,333` tok (`12.82×`)** | `+5,658` tok (nearly identical; zero OOM) |

- **Refreshed 3-dir compile cache pushed (Ticket 04 updated 7-dim key)**:
  - Asset: `sm120__qwen-qwen4-35b-a3b-fp8__96ea0a85__vllm0.36.0__torch2.14.0-cu130__cu13.0.3__py3.13.18__eng582e0ca5.tar.gz`
  - Published to `titicheck/colab-worker@compile-caches`: **`11,347,333 B`**, `state=uploaded`, `sha256:44fc403e595fabf75c2cbd9a555cd16b92222abe7bdc28325b0c1adcc2e28b0f` (uploaded via local `gh release upload` using keyring auth; zero PAT ever passed to Colab, argv, or logs).
- **Finding**: Under `0.95`, vLLM `0.36.0`'s `extensible_kv_cache` had already reclaimed most block-aligned headroom post-warmup (`12.81× -> 12.82×`). Switching to `GPU_MEM_UTIL=auto` eliminates the startup warning, keeps zero OOM, and yields the clean canonical configuration.

### 11.2 Wave 1 — `512K × N=12, 13, 14` High-KV Saturation, Prefix-Cache Retention & Burst Sanity (`W=4/6`)

Measured on live G4 (`kv_cliff_summary.json`, `target_tokens=510,000`, calibrated `dry_tokens=510,938`, `max_tokens=256`, `reasoning_effort="none"`, `0` HTTP errors across all cells, `elapsed=1,072.303s`):

| `N` Streams (`~511K`) | Cold Wall / `TTFT p50` / `dec_agg` | Cold KV Peak (`wait`) | Warm Wall / `TTFT p50` / `TTFT p95` | **Warm `dec_p50` / `dec_agg`** | **Warm KV Peak** | **Warm Hit Rate** | Preempt | Regime Verdict |
| ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| **`12`** | `253.67s` / `136.06s` / `13.13` | `29.46%` (`11`) | **`3.93s`** / `1.36s` / `1.45s` | **`92.37` / `740.02 tok/s`** | **`87.54%`** | **`99.60%`** | `0` | **Safe sweet spot** (`~12.5%` / `~840K` tok headroom for thinking) |
| **`13`** | `274.81s` / `146.59s` / `13.05` | `28.76%` (`12`) | **`4.18s`** / `1.38s` / `1.49s` | **`82.43` / `776.59 tok/s`** | **`97.03%`** | **`99.60%`** | `0` | **Red zone** (only `~3%` / `~200K` total headroom; risky under 13× long thinking) |
| **`14`** | `295.97s` / `157.32s` / `12.98` | `30.67%` (`13`) | **`129.73s`** / `1.56s` / `115.50s` | **`4.74` / `23.53 tok/s`** | `73.18%` (`wait=5`) | **`56.91%`** | `0` | **Hard LRU Prefix-Cache eviction cliff** (`33×` aggregate throughput collapse) |

- **Critical negative observation (`N=14`)**: `7.15M` requested tokens exceeded the `6.72M` KV pool, triggering **LRU Prefix-Cache eviction** (`hit_rate` collapsed `99.60% -> 56.91%`, `dec_agg` collapsed `776.59 -> 23.53 tok/s`, warm wall `4.18s -> 129.73s`) while `preemptions_delta` stayed **`0.0`**. Client concurrency admission therefore **cannot** rely on `num_preemptions_total` alone and must gate on KV usage headroom. *(Note: the automated summary field `part_b_prefix_retention` selected `N=14` because it filtered solely on `preemptions_delta == 0`; the true highest zero-eviction, zero-preemption concurrency is **`N=13`**.)*
- **Part C burst sanity (`20 × 64,119` tok, `max_tokens=256`, `0` errors / `0` preemptions)**:
  - `W=4`: `wall=43.293s`, `admit_t_10th=2.02s / 20th=4.06s`, `kv_peak=31.20%`, `wait_peak=17`, `ttft_p50=19.67s / p95=34.99s`, `dec_agg=125.86 tok/s`.
  - `W=6`: `wall=43.275s`, `admit_t_10th=1.01s / 20th=3.04s`, `kv_peak=31.03%`, `wait_peak=17`, `ttft_p50=20.70s / p95=36.03s`, `dec_agg=125.91 tok/s`.
- **Locked G4 L1B values (Ticket 05)**: **`GPU_MEM_UTIL=auto`** + **`KV_PAUSE_THRESHOLD=0.88 / KV_RESUME_THRESHOLD=0.82 / WAITING_KV_GATE=0.75 / MAX_ADMIT_PER_WINDOW=4`** (aligns with `N=12`'s `87.54%` sweet spot while keeping `~12.5%` headroom below the `N=13` red zone and `N=14` eviction cliff).

### 11.3 Wave 2 — Mode A Local Windows Execution Plane & Authenticated Tunnel Telemetry (for Phase 2 `ops/tunnel.py`)

Validated end-to-end Mode A execution (local Windows `colab-worker` reading local repos directly + remote G4 inference over an authenticated Cloudflare Quick Tunnel):

- **Tunnel & auth architecture validated**:
  - Remote Bearer-authenticated SSE proxy on G4 front-ending `127.0.0.1:8000` (configured with `20s` `: keepalive\n\n` heartbeat; verified unauthenticated `HTTP 401` rejection on both `/v1/*` and `/metrics`).
  - Cloudflare Quick Tunnel + local Windows loopback bridge (`127.0.0.1:18000`) injecting the `Bearer` header uniformly for **both** `/v1/*` and `/metrics` (reusable pattern for Phase 2 `ops/tunnel.py`).
  - Ephemeral tunnel credentials and remote proxy/tunnel processes were torn down and deleted cleanly after Wave 2 completed.
- **Exact tunnel telemetry (`tunnel_metrics.json`, `uptime_s=833.078s`)**:
  - Total requests: **`344/344` HTTP `200`** (`0` retries, `0` request errors, `0` HTTP `400/502/524`).
  - Path breakdown: `/v1/models`: `13`, `/metrics`: `74`, `/v1/chat/completions`: `257`.
  - `/metrics` polling: **`74/74` OK** (`0` errors); latency `p50=1.492s`, `p75=1.793s`, `p90=2.115s`, `p95=2.371s`, `p98=2.579s`, `p99=2.917s`, `max=3.578s`.
  - Chat SSE first-byte latency (`n=257`): `p50=1.766s`, `p75=2.344s`, `p90=2.943s`, `p95=3.400s`, `p98=3.977s`, `p99=8.422s`, `max=11.031s`.
  - SSE stream lifecycle: `257` started, `249` completed, `8` post-`[DONE]` early client disconnects (`0` errors), **`keepalive_lines_seen=0`** (no idle stream exceeded the `20s` keepalive interval during this wave).
- **Windows `builtins.py` Git Bash routing smoke (`smoke_test_result.json` / `wave2_audit_summary.json["smoke_test"]`)**:
  - `verify` mode smoke passed in `3` turns (`5.031s`, `tool_error_count=0`, `all_4_tools_called=True`: `glob`, `grep`, `read_file`, `bash`; UTF-8 intact across all tools).
  - **Negative finding for Phase 2 / Windows docs**: Inside Git Bash invoked with `shell=False` (`[git_bash, "-c", ...]`), the inherited `PATH` did **not** expose a `python` binary (`python -c ... | grep world` exited `1`); fallback POSIX piping (`printf ... | grep world`) succeeded and printed `world`.

### 11.4 Wave 2 — Extreme Unsharded (`M=1`) 9-Worker No-Budget Thinking-Cap Calibration & Top-5 Manual Audit

Ran 3 full local repositories **unsharded (`M=1`)** concurrently from local Windows (`read_only` mode, zero modifications to target repos) under identical unbounded conditions (`thinking_token_budget=None`, hard floor `max_tokens=81,920`; `wave2_audit_summary.json`):

- **Overall run**: **`9/9` `status="ok"`**, `total_elapsed_s=833.41s`, `0` HTTP `400`, `0` loop detections, `0` retries, peak GPU KV **`30.72%`**, `requests_running_peak=9`, `requests_waiting_peak=0`, `preemptions_delta=0.0` (`71` metric samples).

| Worker (`M=1` unsharded) | Status | Turns | Tool Err | Elapsed | `max_prompt_tokens` | `first -> final bpt` | HTTP 400 |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `cogprism_low` | `ok` | `28` | `3` | `430.00s` | `256,913` | `1.4717 -> 3.2092` | `0` |
| `cogprism_high` | `ok` | `28` | `2` | `458.67s` | `229,009` | `1.4717 -> 3.2464` | `0` |
| `cogprism_xhigh` | `ok` | `47` | `3` | `733.84s` | **`339,379`** | `1.4702 -> 3.3034` | `0` |
| `wave-delivery_low` | `ok` | `25` | `2` | `327.11s` | `236,063` | `1.4841 -> 3.3337` | `0` |
| `wave-delivery_high` | `ok` | `30` | `2` | `376.27s` | `237,392` | `1.4841 -> 3.3372` | `0` |
| `wave-delivery_xhigh` | `ok` | `32` | `1` | `707.98s` | `310,038` | `1.4827 -> 3.3174` | `0` |
| `orchestrator_low` | `ok` | `11` | `1` | `353.42s` | `96,271` | `1.4822 -> 3.4268` | `0` |
| `orchestrator_high` | `ok` | `16` | `1` | `493.58s` | `121,429` | `1.4822 -> 3.3734` | `0` |
| `orchestrator_xhigh` | `ok` | `25` | `5` | `693.70s` | `285,063` | `1.4808 -> 3.2700` | `0` |

- Note on tokenizer density (`bpt` = bytes/token): Turn-1 cold requests measured `1.47–1.48 bpt` (tool schema/framing overhead on small initial prompts) and self-calibrated smoothly to `3.21–3.43 bpt` as repository files filled the context.

**Per-tier unbounded `reasoning_tokens` distribution & Top-5 manual raw-text audit**:

| Tier (`budget=None`, floor `81,920`) | `n` | `p50` | `p75` | `p90` | `p95` | `p98` | `p99` | **`max`** (origin) | Top-5 `ngram8_repeat_ratio` | Manual Audit (`valid_max` vs `spin_onset`) | Draft Stop-Loss (`budget / max_tokens`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- | :--- |
| **`qwen4-low`** | `70` | `24.5` | `91.0` | `1,166.8` | `8,087.1` | `13,913.2` | `15,889.3` | **`17,301`** (`wave-delivery t=24`) | `0.0000–0.0017` | **Zero spin** across Top-5 (`17,301 / 15,255 / 11,724 / 9,978 / 5,776`); full-repo candidate verification | **`24,576 / 40,960`** (`+42%` over `valid_max`) |
| **`qwen4-high`** | `74` | `0.0` | `238.5` | `5,783.5` | `7,608.6` | `9,407.3` | `12,627.4` | **`19,258`** (`wave-delivery t=29`; A100 hist: `27,354`) | `0.0000–0.0017` | **Zero spin** across Top-5 (`19,258 / 10,175 / 8,506 / 7,710 / 7,554`); synthesis & cross-file checks | **`32,768 / 49,152`** (covers both G4 `19.3K` and A100 `27.4K`) |
| **`qwen4-xhigh`** | `104` | `67.0` | `617.0` | `6,115.6` | `12,538.3` | `16,987.0` | `28,699.2` | **`36,724`** (`orchestrator t=16`, `132,078` chars, `tool_calls`) | `0.0013–0.0051` | **Zero spin** across Top-5 (`36,724 / 29,059 / 17,065 / 15,765 / 12,899`); `t=16` audited 0%→96% across `paginate_blocks`, envelope nesting, link tests, CRLF/BOM & `harnesses.md` contracts | **`49,152 / 65,536`** (`+34%` over `valid_max`; leaves `~456K` input cap at 512K) |

- **Interpretation**: Earlier sharded-comfort-zone drafts (`6K / 16K / 24K`) would truncate legitimate unsharded full-repo synthesis turns (`17.3K` on `low`, `36.7K` on `xhigh`). Because `p50 <= 67` and `p90 <= 6,116`, raising the stop-loss caps to `24,576 / 32,768 / 49,152` adds **zero latency** to normal turns while preventing premature truncation and still bounding true spin-loops.

### 11.5 Wave 2 — L2 Two-Stage Hybrid Compaction, Offline Hardening & Controlled Stage-2 A/B (`qwen4-none` vs `qwen4-low`)

- **L1A / L2 decoupling & Ticket 05 offline hardening upgrades**:
  - `profiles/qwen4-35b-a3b/presets.json` declares `"compaction_preset": "qwen4-low"`; `src/colab_worker/core/worker.py` holds zero Qwen4-specific parameters (`reasoning_effort` / `preserve_thinking` hardcoding removed) and fails fast (`KeyError`) on unknown explicit `WorkerPolicy.compaction_preset` values (Pass-3 Guard #1).
  - `src/colab_worker/core/context.py` drops raw-window `0.70/0.85` ratios and uses monotonic `eff_input_cap` watermarks (`stage1_eff_ratio=0.85`, `stage1_relief_ratio=0.80`, `stage2_eff_ratio=0.92`, `reserve_safety_margin=2048`, `initial_bytes_per_token=2.4`, `stage2_summary_max_tokens=8192`, `stage2_summary_thinking_cap=4096`, `stage2_goal_max_bytes=8192`, fail-closed deterministic fallback with tail-trim parity [Pass-3 Guard #2]).
  - **Upgrades A–E absorbed during Ticket 05 closure**:
    - *Upgrade A*: Read-only Turn-0 `<task_goal>` (`<= 8192` UTF-8 bytes) passed into `build_compaction_summary_messages` before `<history>`.
    - *Upgrade B*: Strict UTF-8 byte-budget capping aligned with `TokenEstimator.bytes_per_token`, shrinking ordinary entries before touching prior `[CONTEXT COMPACTION HANDOFF ...]` blocks.
    - *Upgrade C*: Windows non-`read_only` `bash` leaves `PATH` untouched when a real non-`WindowsApps` `python.exe` already precedes any `WindowsApps` stub; promotes an existing shadowed real `python.exe` entry ahead of a `WindowsApps\python.exe` stub (avoiding Microsoft Store exit code 49 without injecting `sys.executable`'s venv); and inserts `Path(sys.executable).parent` immediately before the first `WindowsApps` entry (or appends if none) only when no real `python.exe` exists on `PATH`.
    - *Upgrade D*: Stage-1 anti-thrash escalation (`est_after >= stage1_relief_ratio * eff_input_cap` escalates immediately to Stage-2 instead of oscillating between `0.85` and `0.92`).
    - *Upgrade E*: Injects `MSYS_NO_PATHCONV=1` and `MSYS2_ARG_CONV_EXCL=*` when launching Windows Git Bash in non-`read_only` `bash`.
  - Future models plug in via `presets.json` without re-sweeping L2 watermarks.
- **Controlled Stage-2 summary A/B on identical real 225K–278K histories (`stage2_ab_none_vs_low.json`)**:

| Real History Case | Variant | Latency | Prompt / Comp / `rt` | Chars / Sections | `file:line` Citations (Total / Unique) | Key Qualitative Audit Findings |
| :--- | :--- | ---: | :---: | :---: | :---: | :--- |
| **`cogprism_xhigh`** (`orig=339,379` tok) | `qwen4-none` | `18.031s` | `277,632 / 1,878 / 0` | `6,004 / 5/5` | `20 / 20` | **Misread Block 2 as "NOT yet implemented"**; missed renamed symbols |
| **`cogprism_xhigh`** (`orig=339,379` tok) | **`qwen4-low`** | `24.359s` (`+6.33s`) | `277,631 / 3,625 / 433` | `9,222 / 5/5` | **`30 / 26`** | Correctly caught refactored `Binding("dyn_sym")` / `Binding("ext")`, obsolete spec line numbers, and `ADR-0016` symbol drift |
| **`wave-delivery_xhigh`** (`orig=310,038` tok) | `qwen4-none` | `14.344s` | `225,229 / 1,658 / 0` | `5,725 / 5/5` | `3 / 3` | Wrote "Open Clues: None identified" — dropped pending unread docs & issue backlog |
| **`wave-delivery_xhigh`** (`orig=310,038` tok) | **`qwen4-low`** | `14.813s` (`+0.47s`) | `225,228 / 1,749 / 63` | `5,231 / 5/5` | **`23 / 23` (`7.7×`)** | Preserved 2 unread research docs, `read_only` shell constraint, and `.scratch/v013` 13-issue ledger inventory |

- **Live Mode A `run_worker(compaction_preset="qwen4-low")` e2e (`live_compaction_qwen4_low_trajectory.jsonl`)**:
  - `status="ok"`, `turns=6`, `context_edits_count=2`, `stage2_presets_used=["qwen4-low", "qwen4-low"]`.
  - Turn 3: `stage=2, summarized=True, fallback=False, est_before=21,093 -> est_after=3,695` (`prompt_tokens=2,207`).
  - Turn 4: `stage=2, summarized=True, fallback=False, est_before=10,784 -> est_after=3,337` (`prompt_tokens=2,459`).
- **Honest empirical boundary (handed off to Ticket 06)**: All 9 unsharded `M=1` audits converged naturally in `11–47` turns with `max_prompt_tokens=339,379 < stage1 (374,272)`, so **organic `>374K` Stage-1/Stage-2 crossing was not triggered by the 9 workers**. Stage-1/Stage-2 behavior is verified by offline unit tests + the 2 real `225K–278K` history A/B cases above + the tight-window live Mode A e2e test. The single remaining live verification (`>1.5×` `524K` non-archive repo crossing `0.85` / `0.92` organically) is tracked in Ticket 06 (`.scratch/v02-live-calibration/issues/06-live-512k-natural-compaction-verification.md`).

### 11.6 Consolidated Locked Decision Table (Ticket 05 Closed Offline) & Verified G4 Shutdown

> All rows below are finalized and committed as part of Ticket 05 offline closure. Only the natural `>374K` / `512K` live compaction run remains open in Ticket 06.

| Layer / File | Locked Value | Evidence Anchor | Repo State |
| :--- | :--- | :--- | :--- |
| **L1A** · `profiles/qwen4-35b-a3b/presets.json` | `qwen4-none=null/4096`, `qwen4-low=24576/40960`, `qwen4-high=32768/49152`, `qwen4-xhigh=49152/65536` | §11.4 Top-5 audit (`valid_max` `17.3K / 19.3K (A100 27.4K) / 36.7K`, zero spin) | Locked (`[VERIFIED]`) |
| **L1A** · `profiles/qwen4-35b-a3b/presets.json` | `"compaction_preset": "qwen4-low"` | §11.5 A/B (`26` & `23` unique citations vs `20` & `3`; `+0.47s–6.33s`) | Locked (`[VERIFIED]`) |
| **L1B** · `profiles/qwen4-35b-a3b/g4-96g.env` | `GPU_MEM_UTIL=auto` + `KV_PAUSE=0.88 / KV_RESUME=0.82 / WAITING_KV_GATE=0.75 / MAX_ADMIT_PER_WINDOW=4` | §11.1 (`50.86 GiB / 12.82×`, warning gone, 0 OOM) & §11.2 (`N=12` `87.54%`, `N=13` `97.03%`, `N=14` eviction cliff) | Locked (`[VERIFIED]`) |
| **L1B** · Compile cache release asset | Keep `eng582e0ca5` 3-dir tarball (`11,347,333 B`) | §11.1 uploaded to `compile-caches` under T04 7-dim key | Published on GitHub Releases |
| **L2** · `src/colab_worker/core/{context,worker,client,__init__}.py` | Monotonic `0.85 / 0.80 relief / 0.92`, `initial_bytes_per_token=2.4`, decoupled `4K` thinking cap + `8K` body, Turn-0 `task_goal`, UTF-8 byte cap protecting prior handoffs, fail-closed fallback with tail-trim parity, fail-fast `compaction_preset` validation | §11.5 A/B + live Mode A e2e + offline unit tests (organic `>374K` live run queued in T06) | Locked offline (`LIVE -> T06`) |
| **Mode A** · `src/colab_worker/core/tools/builtins.py` | Mode-aware `read_only` `bash` description, Windows Git Bash routing (`shell=False`, skip WSL shim), fallback-only `PATH` insert before `WindowsApps` (Upgrade C), `MSYS_NO_PATHCONV=1` / `MSYS2_ARG_CONV_EXCL=*` (Upgrade E) | §11.3 (`344/344` HTTP 200, `0` retries, `verify` smoke) + unit tests | Locked (`[VERIFIED]`) |
| **SOP** · `docs/calibration-playbook.md` | Lean 4-layer onboarding playbook (dual-gate L1B sweep, unbounded L1A Top-5 + A/B, `>1.5×` L2 regression, `0.00/hr` & zero-leak hygiene) | §§11.1–11.5 | Committed & linked from `README.md` |

- **Verified G4 Shutdown (`0.00 CU/hr`)**: Upon explicit user approval, the Ticket 05 G4 96GB instance was stopped via `colab_release_card(..., action="stop")`, Colab Task Pool entry was marked `done` (`100%`, GPU bindings cleared), and `colab_status()` confirmed **all 3 active Colab accounts at `active=0` and `0.00 CU/hr`** (zero active or ghost runtimes).
