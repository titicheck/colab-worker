# Qwen4-35B-A3B Multi-Turn Agentic Code Audit Benchmark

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

## 7. Target 3 Multi-Shard Blind Validation (Pending Final Parameter Lock)

- **Target**: `cogprism @ e2418db` (`v3.1.1`, 53 files / `1,659.2 KB`, multi-shard `M >= 2`).
- **Tiers Under Evaluation**: Frozen candidate `qwen4-high` (`16384`) and `qwen4-xhigh` (`24576`) vs historical `Hydrogen High` R9–R13 audit ledgers (`v3.1.2` diff `59edf7e`).
- **Status**: Pending completion. Final `profiles/qwen4-35b-a3b/presets.json` values, `max_turns = 80`, and adaptive concurrency thresholds are provisional and will be locked after Target 3 scoring is appended here.
