# Qwen4-35B-A3B Multi-Turn Agentic Code Audit Benchmark

> **Historical Snapshot (A100 40GB Baseline)**: Chronological primary-source log from the initial A100-SXM4-40GB (`AWQ-W4A16`) calibration. Later G4 96GB (`sm120`) calibrations, locked `presets.json` budgets, and L2 hybrid compaction defaults supersede provisional numbers here; see [02-live-calibration-and-qwen38-27b.md](02-live-calibration-and-qwen38-27b.md) and active `profiles/` for current settings.

Empirical primary-source validation evaluating open-weight `Qwen/Qwen4-35B-A3B` served via vLLM on Colab GPUs as a multi-turn agentic worker model behind `colab-worker`. Downstream review and signoff workflow policies remain the caller's concern. All calibration data below was collected on read-only `git archive` snapshots with unmodified downstream multi-pass workflows.

## 1. Hardware, Software Stack, and Serving Telemetry

- **GPU & Quantization**: NVIDIA A100-SXM4-40GB (83 GiB host RAM) serving `Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16` (`rev=b1b8a6f06c929b5c54a3ff3054a72bfb04b782ef`) with `--engram-config '{"cpu_offload":true}'`, `--kv-cache-dtype fp8`, `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`, `--gpu-memory-utilization 0.95`, `--enable-prefix-caching`, `--reasoning-parser qwen4`, and `--tool-call-parser qwen4`.
- **Verified Software Stack**: `python=3.13.18`, `torch=2.14.0+cu130`, `cuda=13.0`, `vllm=0.36.0`, `transformers=5.27.1`.
- **Impact of `--language-model-only`**:
  - Baseline (with vision encoder loaded): weights `24.91 GiB`, usable KV pool `7.13 GiB` (`293,741` tokens).
  - With `--language-model-only`: weights `24.07 GiB` (`174.4s` load), usable KV pool **`9.26 GiB` (`605,085` tokens)** at `max_model_len=262144` (2.31× full-window concurrency, >2× KV capacity).
- **Serving Efficiency**:
  - Prefix cache hit rate: `84.3%` last (`87.0%` peak) on Target 1; **`87.9%`** on Target 2 clean `xhigh`.
  - MTP-3 mean acceptance length: `1.97–3.07` (Target 1 tail `2.93–3.04`; Target 2 clean `xhigh` tail `2.42–2.93`).
  - Cold startup breakdown (baseline): HF AWQ download `104.2s`, disk-to-VRAM load `62.8s`, JIT/`torch.compile`/Triton/CuTeDSL warmup `256.6s`; Target 1 `--language-model-only` engine init `235.93s`.
- **Measured Cache Sizes (for GitHub Releases compile cache)**:
  - `/root/.triton/cache`: **`112 MB`**
  - `/root/.cache/vllm`: `16 KB`
  - `/tmp/torchinductor_root`: `4.0 KB`
  - `/root/.cache/huggingface/hub`: `36 GB` (weights are pulled directly from HuggingFace, never cached in Git or Releases)
- **Observed Warning**: `Using a slow tokenizer.` (noted for follow-up inspection).

## 2. Gate 1A–1D: Control Primitives and Multi-Turn Stability

- **Gate 1A (`thinking_token_budget`)**: Verified native GPU logit-level execution via vLLM log warning: `Triton kernel JIT compilation during inference: _thinking_budget_kernel`. Probe `primary_budget_1024` accepted (`ok=true`, `finish_reason="stop"`, `1,116` completion tokens, `999` reasoning chars, `918` content chars, `7.36s`).
- **Response Field**: Confirmed vLLM `0.36.0` `--reasoning-parser qwen4` returns thinking content under `"reasoning"` (not `"reasoning_content"`).
- **Gate 1D (`vLLM #72149` 6-cell multi-turn matrix)**: **`6/6 exact_correct=True`** across `low`, `high`, and `xhigh` × (`preserve_thinking=False`, `preserve_thinking=True`) with zero loops, zero schema retries, and zero tool errors.

## 3. Gate 2 Negative Result: Base World-Knowledge Ceiling

Across 8 runs (`qwen4-low`, legacy `qwen4-med`, `qwen4-high`, `qwen4-xhigh`), all runs terminated cleanly with `8/8 finish_reason="stop"` and zero truncation (up to `84,814` reasoning chars / `28,654` completion tokens). All tiers passed Markdown link edge case T2 and T1-Q1, **but all 4 tiers failed T1-Q2** (CommonMark §6.1 literal backslash inside a code span: `` `a\` ``).

**Implication**: Multi-turn reasoning depth does not eliminate base-model specification-memorization blind spots on Qwen4-35B-A3B; callers running spec-sensitive workflows should account for this base-model boundary in their own verification strategy.

## 4. Gate 4 Short-Context and Long-Context Concurrency Sweeps

### 4.1 Short-Context Throughput (4,533-byte shared prefix, 0 errors)

| Concurrency `N` | Wall Time | Aggregate `tok/s` | Per-Stream `tok/s` | p50 Latency | p95 Latency |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | `7.29s` | `280.9` | `144.3` | `7.10s` | `7.27s` |
| `4` | `8.94s` | `413.5` | `117.0` | `8.54s` | `8.91s` |
| `8` | `10.96s` | `747.6` | `97.6` | `10.50s` | `10.93s` |

### 4.2 Long-Context KV Scaling Sweep (A100 40GB, `605,085` KV pool, 0 errors)

| Context Target | Avg Prompt Tokens | `N` | Peak KV `%` | `run / wait` | Preemptions | Aggregate `tok/s` | Per-Stream `tok/s` | p95 Latency |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `32K` | `41,743` | `4` | `45.2%` | `4 / 3` | `0` | `81.3` | `20.5` | `12.6s` |
| `32K` | `41,729` | `8` | **`90.5%`** | `8 / 7` | `0` | `86.8` | `11.1` | `23.5s` |
| `96K` | `125,839` | `2` | `46.7%` | `2 / 1` | `0` | `28.2` | `14.3` | `18.1s` |
| `96K` | `126,068` | `4` | **`89.9%`** | `4 / 3` | `0` | `29.3` | `7.4` | `34.9s` |
| `96K` | `126,008` | `6` | **`93.2%`** | **`4 / 5`** | `0` | `29.1` | `5.6` | `52.7s` |

### 4.3 Verified vLLM `0.36.0` Prometheus `/metrics` Names (88 unique metrics)

- `vllm:kv_cache_usage_perc`
- `vllm:num_requests_running`
- `vllm:num_requests_waiting`
- `vllm:num_preemptions_total`
- `vllm:prefix_cache_hits_total`
- `vllm:prefix_cache_queries_total`

These exact metric names and the linear KV saturation curve support gating adaptive admission provisionally at `vllm:kv_cache_usage_perc < 0.80` and `vllm:num_requests_waiting == 0` (provisional pending Target 3 scoring; see ADR-0003).

## 5. Multi-Turn Full-Repo Pareto Calibration (Targets 1 & 2, 861 Clean Turns)

Calibration used read-only full-repo snapshots with uniform Preset across all operators (`op1=same`, `serial_tiers=True`):

- **Target 1**: `fastkit @ 30c9c5b` (`v0.2.6`, 19 files / `397.7 KB`, `M=1`), graded against `v0.3.0` diff (`fa54ed7`) and R1–R3 audit ledgers.
- **Target 2**: `wave-delivery @ e01ef1f` (`v0.1.1`, 19 files / `543.7 KB`, `M=1`), graded against `v0.1.3` diff (`b56262a`) and R10–R16 audit ledgers.

### 5.1 Per-Run Outcome Summary

| Target | Preset | Final Status | Passes | Elapsed | Workers | Tool Err | Arg Norm | Ctx Edits | Sat | Retries | Loop | Verified Highlights |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Target 1 | `qwen4-low` (`32K` probe) | `CONVERGED` (`ZERO_EDITS`) | 3 | `637.42s` | 11 | 25 | 6 | 0 | 0 | 0 | 0 | 2 real defects (incl. R2 `D-08` colon-in-filename regex bug) |
| Target 1 | `qwen4-high` (`32K` probe) | `CONVERGED` (`ZERO_EDITS`) | 2 | `1142.45s` | 9 | 25 | 0 | 1 | 0 | 0 | 0 | 3 real defects (`>2MB` silent skip, `alias.*` gap + F3 gate) |
| Target 1 | `qwen4-xhigh` (`32K` probe) | `UNVERIFIED_AT_CAP` | 3 | `3900.03s` | 13 | 155 | 80 | 13 | 2 | 5 | 0 | 5 real defects; caught R3 `MAJOR` `build_git_env` env escape + R1 `D-08` `_outline_markdown` |
| Target 2 | `qwen4-low` (`6144`) | `UNVERIFIED_AT_CAP` | 3 | `543.35s` | 10 | 7 | 13 | 0 | 0 | 0 | 0 | 6/6 real defects (incl. `_render_impact_pipe` `R16 D-05`) |
| Target 2 | `qwen4-high` (`16384`) | `UNVERIFIED_AT_CAP` | 3 | `979.21s` | 10 | 11 | 10 | 0 | 0 | 0 | 0 | 7/7 real defects (incl. `write_graph_pipe_text` TOCTOU `R16 D-17`) |
| Target 2 | `qwen4-xhigh` (`max_turns=35`) | `ERROR` (`RuntimeError`) | 0 | `743.74s` | 4 | 1 | 1 | 3 | 0 | 0 | 0 | Negative result: `P1 OP-2` hit `max_turns=35` twice |
| Target 2 (clean) | `qwen4-xhigh` (`24576`, `max_turns=60`) | `UNVERIFIED_AT_CAP` | 3 | `2070.42s` | 10 | 1 | 368 | 4 | 0 | 4 | 0 | 4 real defects (unique `EXCLUDED_DIRS` bare-dirname prune) + 3 Verified Cuts (`CUT-01..03`); peaked at `50` turns |

### 5.2 Combined Natural `reasoning_tokens` Distribution (Linear Interpolation)

| Pool | Turns | `p50` | `p75` | `p90` | `p95` | `max` | Candidate Budget | Coverage | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `qwen4-low` (T1+T2) | 168 | `331` | `1,262` | `3,114` | **`3,996`** | `13,405` | **`6144`** (`max_tokens=14336`) | **`98.2%`** | +~47s avg vs `4096`; cuts 3× truncation risk |
| `qwen4-high` (T1+T2) | 193 | `598` | `2,231` | `5,561` | **`7,556`** | `27,354` | **`16384`** (`max_tokens=28672`) | **`99.0%`** | +~98s avg vs `10240`; preserves key `Recombine`/P2 turns |
| `qwen4-xhigh` (T2 clean) | 243 | `873` | `2,382` | `4,189` | **`5,965`** | `14,242` | — | `100.0%` at `16K` | Zero `max_turns` aborts at `60`; peaked at `50` turns |
| `qwen4-xhigh` (T1+T2 clean) | 500 | `926` | `3,069` | `6,494` | **`9,119`** | `32,768` | **`24576`** (`max_tokens=36864`) | **`99.4%`** | Protects deep synthesis while halting 29K–32K runaway loops |

*(Total clean turns across calibration sets: `168 + 193 + 500 = 861`; aborted Target 2 `max_turns=35` run excluded.)*

Based on Target 2 clean `xhigh` peaking at `50` turns (`P2 OP-2`) and `41` turns (`P3 OP-2`), the provisional default safety ceiling is set to **`max_turns = 80`** (with a `[TURN_BUDGET_NOTICE]` prompt injected in the final 5 turns); both `max_turns = 80` and adaptive concurrency thresholds remain provisional pending Target 3 scoring.

## 6. Harness Failure Modes and Fixes (Negative Results)

1. **Relative path `read_file` errors (`126` `OP-1` failures on Target 1)**: The benchmark toolchain resolved paths without a base root, rejecting relative paths emitted by `OP-1`. Fixed by resolving relative paths strictly within jailed `allowed_roots`; `OP-1` path errors dropped to `0` on Target 2.
2. **`shlex.split` corrupting regex backslashes**: `shlex.split(q, posix=True)` stripped `\s`, `\.`, and quotes in regex searches, causing false `(no matches)` results. Replaced with raw quote-aware token splitting; formal `colab-worker` delegates search directly to `rg`.
3. **Stringified JSON `finish` payloads**: Model occasionally wrapped the structured `finish` object as a JSON string, triggering schema retries. Fixed by automatic code-fence stripping and `json.loads` unwrapping when the schema expects an object or array.
4. **Digit-string integer arguments (`arg_norm=368` on clean `xhigh`)**: Model frequently passed `StartLine`/`EndLine` as quoted digit strings (e.g., `"1564"`), plus occasional single-string `queries`. Fixed by schema-driven coercion in pre-call normalization.
5. **`max_turns=35` guillotining `xhigh`**: Clean Target 2 `xhigh` failed twice in `P1 OP-2` despite `tool_err=1`, `retries=0`, `sat=0`. Fixed by raising `max_turns` to `60` (and `80` default after observing a 50-turn natural peak) with final-5-turn wrap-up notices.
6. **Concurrent Colab CLI calls dropping WebSocket**: Overlapping `download` and `exec` on the same Colab session severed the session WebSocket. Operational rule: serialize all CLI operations per session via a single-flight lock.
7. **CLI G4 allocation hang (`google-colab-cli #273/#292`)**: Direct `new --gpu G4` calls hung past 105s when G4 was out of capacity. Operational workaround: attach to browser-allocated runtimes and use sequential multi-account failover rather than parallel racing.
8. **Synthetic `qwen4-med` dropped**: Native Qwen4 supports only `none`, `low`, `high`, and `xhigh`. Once `qwen4-high` is locked at `16384`, an intermediate `high` preset adds complexity without value.
9. **Leading-slash pseudo-root path probes on large repos**: Target 3 residual tool errors (`qwen4-high`: 3, `qwen4-xhigh`: 22) were predominantly leading-`/` probes (e.g., `'/AGENTS.md'`, `'/'`, `'/workspace'`) rejected by the path jail. `core/tools/builtins.py` keeps strict fail-closed jailing and returns an actionable error message instructing the model to retry with relative workspace paths (without a leading `/`).
10. **Custom-config browser-bound session shutdown trap**: Bare `stop --all` returned `No active sessions.` for a runtime bound via `--config <live_cfg>`, leaving billing active until stopped with the matching `--config` file. `ops/` must pass the active config path when stopping and always verify `usage -> Active assignments: 0 & 0.00/hr` as the sole terminal shutdown check.

## 7. Target 3 Multi-Shard Blind Validation

- **Target**: `cogprism @ e2418db` (`v3.1.1`, 53 files / `1,659.2 KB`, 9 shards at `shard_pack_cap_kb=350`, `max_turns=80`, `max_passes=3`, `max_parallel=4`, `op1=same`, `serial_tiers=True`).
- **Tiers Evaluated**: `qwen4-high` (`budget=16384`, `max_tokens=28672`) and `qwen4-xhigh` (`budget=24576`, `max_tokens=36864`) vs historical `Hydrogen High` R9–R13 audit ledgers (`v3.1.2` diff `59edf7e`).
- **vLLM Serving Telemetry**: `2,790` log samples across the full run, max KV cache usage **`92.9%`**, **`0` preemptions**, zero OOMs.

### 7.1 Target 3 Execution Summary

| Metric | `qwen4-high` (`16384 / 28672`) | `qwen4-xhigh` (`24576 / 36864`) |
| :--- | ---: | ---: |
| Wall time | `3,513.14s` (`58.6m`) | `14,146.41s` (`3.93h`) |
| Waves / Shards / Passes | `2` waves / `9+1` shards / `22` passes | `3` waves / `16` shards (`9+6+1`) / `39` passes |
| Workers / Turns (`p95` / `max`) | `76` / `p95=28`, `max=69` | `125` / `p95=35`, `max=67` |
| `arg_norm` / `ctx_ed` / `loop` | `191` / `9` / `0` | `1,782` / `29` / `0` |
| Budget saturation | `3/829` (`0.36%`) | `13/1,909` (`0.68%`) |
| Schema retries / Tool errs | `7` (`max 4/worker`) / `3` | `39` / `22` |
| Completion tokens | `1,477,973` | `6,223,559` |
| Final ledger size | `48.1 KB` | `203.6 KB` |
| Findings (raw / ~unique + CUTs) | `15` raw / `~11` unique defects + `7` CUTs | `33` raw / `~19` unique defects + `12` CUTs |
| Convergence / Termination | Wave 2 `OPEN_CLUES_EMPTY` (`MAX_PASSES_REACHED`) | `UNRESOLVED_OPEN_CLUES=3` |

### 7.2 Combined T1+T2+T3 Clean `reasoning_tokens` Distribution (`3,599` Turns)

| Preset | Clean Turns `n` | `p95` | `p98` | `p99` | Tested Budget | Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4-low` | `168` | `3,996` | `5,698` | — | `6144` | `98.2%` |
| `qwen4-high` | `1,022` | `6,037` | `9,913` | `12,312` | `16384` | `99.6%` |
| `qwen4-xhigh` | `2,409` | `9,440` | `14,218` | `21,130` | `24576` | `99.5%` |

*(Total clean turns: `168 + 1,022 + 2,409 = 3,599`.)*

### 7.3 Combined 264-Worker Turn-Peak Distribution (T1+T2+T3)

| Preset | Workers `n` | `p50` | `p90` | `p95` | `p99` | Natural `max` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4-low` | `21` | `7` | `15` | `15` | `18` | `19` |
| `qwen4-high` | `95` | `8` | `20` | `27` | `32` | `69` |
| `qwen4-xhigh` | `148` | `13` | `32` | `36` | `60` | `67` |

*(Total clean workers: `21 + 95 + 148 = 264`. Target 3 peaks of `69` and `67` prove `max_turns=60` truncates real deep dives and `max_turns=80` leaves thin headroom.)*

### 7.4 Objective Grading vs Historical `Hydrogen High` R9–R13 (`v3.1.2` diff `59edf7e`)

- **High precision & orthogonal real defects (directly verified in `e2418db`)**:
  - `chamber_core.py::_validate_ledger_format` (L526 rejecting `__` IDs, L536 skipping missing Section 1..4 checks)
  - `graph.py::build_target_object_graph` (L983 nonlocal undercount, L996 `except OSError: continue` silent drop, L1010 read error mislabeled `gt_2mb_binary`, L1034 `>2MB` text stub bypassing audit)
  - `sharding.py::_build_empty_stop` (L2225 dropping `exhausted_clues`)
  - `tests/test_prism_chamber_behavior.py` (L7699 dead predicate `"-W2-"`)
- **Clear 3B-active base-model deep-reasoning ceiling**:
  - **`0/3` recall** on R9 core `sharding.py` algorithmic `MAJOR`s (both `qwen4-high` and `qwen4-xhigh`).
  - **`0` defects** reported on the `frontends/python.py` AST symbol-resolution cluster (both tiers).
  - Missed `prism_chamber.py::run_cogprism_chamber` (R11 `MAJOR`) and `test_package_contracts.py::_strip_markdown_code` (CommonMark backtick rule, echoing Gate 2).
- **`qwen4-high` vs `qwen4-xhigh` verdict**:
  - `qwen4-xhigh` consumed **`4.0×` wall time** (`14,146.41s` vs `3,513.14s`) and **`4.2×` completion tokens** (`6,223,559` vs `1,477,973`) relative to `qwen4-high` with **`0` additional hits** on those core clusters, while amplifying format drift (`9.3×` `arg_norm`: `1,782` vs `191`) and multi-wave divergence (`3` waves / `16` shards vs `2` waves / `10` shards).
  - **`qwen4-high`** is the clear default workhorse for multi-shard and general tasks; **`qwen4-xhigh`** is best reserved for focused single-shard deep dives.

## 8. Master Parameter Calibration Ledger: `[VERIFIED]` vs `[UNVERIFIED]`

> **Calibration Rule**: Every `[UNVERIFIED]` parameter default implemented in Phase 1/2 code or config **must** carry a greppable `# [UNVERIFIED]` marker (or JSON/doc annotation) referencing `docs/research/01-qwen4-multiturn-benchmark.md` §8 so subsequent empirical calibration sweeps can locate and update every unverified knob systematically.

### 8.1 `[VERIFIED]` Parameters (Directly Proven on A100 Targets 1–3 / 4 Gates)

| Layer / File | Parameter(s) | Verified Value(s) | Empirical Basis |
| :--- | :--- | :--- | :--- |
| `profiles/qwen4-35b-a3b/presets.json` | `qwen4-none` | `effort=none`, `budget=None`, `max_tokens=4096` | Gate 1/2 native non-thinking tier |
| `profiles/qwen4-35b-a3b/presets.json` | `qwen4-low` | `budget=6144`, `max_tokens=14336` | T1+T2 `n=168`, `98.2%` coverage (`p98=5,698`) |
| `profiles/qwen4-35b-a3b/presets.json` | `qwen4-high` (budget & tested cap) | `budget=16384`; `max_tokens=28672` tested | T1+T2+T3 `n=1,022`, `99.6%` coverage (`p99=12,312`, sat `0.36%`) |
| `profiles/qwen4-35b-a3b/presets.json` | `qwen4-xhigh` (budget & tested cap) | `budget=24576`; `max_tokens=36864` tested | T1+T2+T3 `n=2,409`, `99.5%` coverage (`p99=21,130`, sat `0.68%`) |
| `profiles/qwen4-35b-a3b/presets.json` | Official Qwen4 sampling params | Thinking: `temp=1.0, top_p=0.95, top_k=20`; `none`: `temp=0.7, top_p=0.8, top_k=20, presence_penalty=1.5` | `3,599` clean turns, zero repetition loops |
| `profiles/qwen4-35b-a3b/a100-40g.env` | A100 serving profile | `AWQ-W4A16`, `max_model_len=262144`, `--kv-cache-dtype fp8`, `--language-model-only` (`605,085` KV tokens), `--max-num-seqs 8`, `--max-num-batched-tokens 8192`, `--gpu-memory-utilization 0.95`, MTP-3 (`num_speculative_tokens=3`), `--engram-config '{"cpu_offload":true}'` | `2,790` vLLM samples, max KV `92.9%`, `0` OOM, `0` preemptions; `41.7K × N=8` hits `90.5%` KV |
| `core/context.py` | Base compaction ratios & window | Stage-1 `0.70`, Stage-2 `0.85`, `keep_recent_turns=4` at `262K` | `55+` compactions across T1–T3, `0` HTTP 400, `84%–88%` prefix cache hit |
| `core/tools/builtins.py` | Output truncation caps | `read_file`: `800` lines / `46,080` bytes; `grep`/`batch_search`: `8,800` bytes | Verified across T1–T3 without context blowout |
| `core/worker.py` | Prometheus `/metrics` names & KV curve | `vllm:kv_cache_usage_perc`, `vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:num_preemptions_total`, `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total` | vLLM `0.36.0` scrape (`88` unique metrics) + §4.2 sweep |
| `core/worker.py` | `schema_max_retries` lower bound | `>= 4` | Target 3 `qwen4-high` succeeded on attempt `5` (after `4` retries) |
| `server/` | Compile cache size & cold start | `/root/.triton/cache` = `112 MB`; cold start `423–460s` | Proves `HEALTH_TIMEOUT_S=360` fails on uncached cold starts |
| `ops/` | Token refresh & shutdown contract | `token_refresh_interval_s=2400` (40m vs 60m proxy expiry across 5 chunks); `--config <cfg> stop --all` + `usage -> Active assignments: 0 & 0.00/hr` | Target 3 resumed run + caught bare `stop --all` trap (§6 item 10) |

### 8.2 `[UNVERIFIED]` Parameters (First-Principles Initial Values — Tag `# [UNVERIFIED]` in Code/Config)

| Layer / File | Parameter(s) | Initial Value(s) | Rationale / Calibration Needed |
| :--- | :--- | :--- | :--- |
| `profiles/qwen4-35b-a3b/presets.json` | Body-reserve bump (`+12K` -> `+16K`) | `qwen4-high max_tokens=32768`, `qwen4-xhigh max_tokens=40960` | Motivated by Target 3 `S7` `39.5 KB` single-turn output; only `28672`/`36864` were live-tested |
| `profiles/qwen4-35b-a3b/h100-80g.env`, `g4-96g.env` | H100 / G4 serving profiles | `FP8`, `max_model_len=524288`, `fp8`/`nvfp4` KV, `--max-num-seqs 24`, `--max-num-batched-tokens 16384`, `--gpu-memory-utilization 0.95` | Never live-tested on H100 or G4 hardware |
| `server/` | Startup/cache timeouts & key hash | `HEALTH_TIMEOUT_S=720`, `cache_http_timeout_s=120`, 7-dim `engine_opts` normalized SHA-256 hash, Release cache pull/push speedup | Only cold start duration (`423–460s`) & `112 MB` size were measured; end-to-end Release cache flow untested |
| `core/client.py` | SSE streaming, 4-stage timeouts & retries | Default internal SSE `stream=True` aggregation; `connect=15s`, `first_token=180s`, `stream_idle=90s`, `request_timeout=600s`; `worker_timeout_s=None`; `transport_max_retries=3` (`2s/4s/8s` + jitter on `429/502/503/504`/disconnect) | First-principles tunnel resilience; not yet live-tested under Mode A proxy jitter |
| `core/context.py` | Output-reserve-aware watermarks & trim | `eff_input_cap = max_model_len - max_tokens - 2048`; Stage-1 `min(0.70*len, 0.80*eff_input_cap)`, Stage-2 `min(0.85*len, 0.92*eff_input_cap)`; head+tail `2000+2000` char middle-tool trim; Stage-2 fallback `stage2_keep_recent_turns=2`, `750+750` char trim | Only flat `0.70/0.85` at `262K` & `keep_recent_turns=4` were exercised live |
| `core/worker.py` | `WorkerPolicy` ceilings & loop guard | `max_turns=120` + final-`10`-turn `[TURN_BUDGET_NOTICE]`; `schema_max_retries=5` ceiling; sliding-window loop guard (`loop_window=8`, `loop_warn_count=3`, `loop_abort_count=4`) | T3 `69` peak proved `60` too tight & `80` thin; `120/10` awaits 512K & `coding` calibration; only lower bound `>=4` retries and consecutive `3/4` loop were tested |
| `core/worker.py` | `AdaptiveConcurrencyController` | `refresh_interval_s=1.0`, pause `kv>=0.80`, resume `kv<0.75`, `waiting>0` throttle only when `kv>=0.65`, `max_admit_per_window=2`, `min_concurrency=1`, 429 AIMD (`halve / 8 wins +1`), process-wide singleton shared across nested `mechanisms` | Control-theoretic design grounded in §4.2 sweep; closed-loop dynamics never live-tested |
| `core/tools/` | `bash`, MCP, discovery & path hint | `bash`: `command_timeout_s=60` (max `300`), `16 KB` head+tail cap; `lazy_threshold=16`; `mcp_startup_timeout_s=15`, `mcp_tool_timeout_s=60`; actionable leading-`/` error hint | First-principles defaults; leading-`/` hint not yet re-tested against Qwen4 |
| `ops/` (Phase 2) | Allocation & lock timeouts | `alloc_timeout_s=90`, `single_flight_timeout_s=300` | Initial values based on `#273/#292` `105s+` hang observation; not yet soak-tested |
