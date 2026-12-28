"""Thin Phase 1 CLI (``cw presets``, ``cw run``, ``cw workflow``, ``cw cache``)."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from colab_worker.core.client import ProfileRegistry, parse_env_file
from colab_worker.core.worker import ConcurrencyPolicy, get_concurrency_controller
from colab_worker.mechanisms.dispatch import dispatch_one
from colab_worker.mechanisms.workflow import run_workflow

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CACHE_REPO = "titicheck/colab-worker"
_DEFAULT_CACHE_TAG = "compile-caches"
_DEFAULT_CACHE_DIR = "/root/.triton/cache"
_DEFAULT_FLASHINFER_CACHE_DIR = "/root/.cache/flashinfer"
_DEFAULT_TORCHINDUCTOR_CACHE_DIR = "/tmp/torchinductor_root"

__all__ = [
    "build_parser",
    "compute_compile_cache_key",
    "main",
    "parse_env_file",
]


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", str(value or "").strip().lower()).strip("-")
    return cleaned or "unknown"


def _rev_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "", str(value or "").strip().lower())
    return cleaned[:8] or "unknown"


def _canonical_json_or_str(raw: str) -> Any:
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        return json.loads(text)
    except Exception:
        return text


def _int_or_str(raw: str | int | None) -> int | str:
    text = str(raw if raw is not None else "").strip()
    if text.isdigit():
        return int(text)
    return text


def compute_compile_cache_key(
    *,
    sm_arch: str = "",
    model_id: str = "",
    model_rev: str = "",
    vllm_version: str = "",
    torch_version: str = "",
    cuda_version: str = "",
    python_version: str = "",
    kv_cache_dtype: str = "",
    indexer_kv_dtype: str = "",
    max_num_seqs: str | int = "",
    max_num_batched_tokens: str | int = "",
    max_model_len: str | int = "",
    language_model_only: str | int = "",
    spec_config: str = "",
    engram_config: str = "",
    hf_overrides: str = "",
) -> str:
    """Compute the deterministic 7-dim Compile Cache Key matching ``server/cache_sync.sh``."""
    # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §9.5
    engine_opts = {
        "engram_config": _canonical_json_or_str(engram_config),
        "hf_overrides": _canonical_json_or_str(hf_overrides),
        "indexer_kv_dtype": str(indexer_kv_dtype or "").strip(),
        "kv_cache_dtype": str(kv_cache_dtype or "").strip(),
        "language_model_only": str(language_model_only if language_model_only is not None else "").strip(),
        "max_model_len": _int_or_str(max_model_len),
        "max_num_batched_tokens": _int_or_str(max_num_batched_tokens),
        "max_num_seqs": _int_or_str(max_num_seqs),
        "spec_config": _canonical_json_or_str(spec_config),
    }
    canonical = json.dumps(engine_opts, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    eng_sha8 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]
    return (
        f"{_slug(sm_arch)}__{_slug(model_id)}__{_rev_slug(model_rev)}"
        f"__vllm{_slug(vllm_version)}__torch{_slug(torch_version)}__cu{_slug(cuda_version)}"
        f"__py{_slug(python_version)}__eng{eng_sha8}"
    )


def _json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _resolve_cache_env(args: argparse.Namespace) -> dict[str, str]:
    merged: dict[str, str] = {}
    if args.profile_env:
        merged.update(parse_env_file(args.profile_env))

    override_map = {
        "SM_ARCH": args.sm_arch,
        "MODEL_ID": args.model_id,
        "MODEL_REV": args.model_rev,
        "VLLM_VERSION": args.vllm_version,
        "TORCH_VERSION": args.torch_version,
        "CUDA_VERSION": args.cuda_version,
        "PYTHON_VERSION": args.python_version,
        "KV_CACHE_DTYPE": args.kv_cache_dtype,
        "INDEXER_KV_DTYPE": args.indexer_kv_dtype,
        "MAX_NUM_SEQS": args.max_num_seqs,
        "MAX_NUM_BATCHED_TOKENS": args.max_num_batched_tokens,
        "MAX_MODEL_LEN": args.max_model_len,
        "LANGUAGE_MODEL_ONLY": args.language_model_only,
        "SPEC_CONFIG": args.spec_config,
        "ENGRAM_CONFIG": args.engram_config,
        "HF_OVERRIDES": args.hf_overrides,
    }
    for env_name, cli_val in override_map.items():
        if cli_val is not None:
            merged[env_name] = str(cli_val)
        elif env_name in os.environ and os.environ[env_name] != "":
            merged[env_name] = os.environ[env_name]
    return merged


def _cmd_presets(args: argparse.Namespace) -> int:
    registry = ProfileRegistry(profiles_dir=args.profiles_dir)
    names = registry.list_presets()
    if args.json:
        print(json.dumps(names))
    else:
        for name in names:
            print(name)
    return 0


def _read_text_arg(inline: str | None, file_path: str | None, label: str) -> str:
    if (inline is None) == (file_path is None):
        raise ValueError(f"Specify exactly one of --{label} or --{label}-file.")
    if file_path is not None:
        return Path(file_path).read_text(encoding="utf-8")
    assert inline is not None
    return inline


def _load_optional_json(raw: str | None, file_path: str | None, label: str) -> Any | None:
    if raw is not None and file_path is not None:
        raise ValueError(f"Specify at most one of --{label} or --{label}-file.")
    if file_path is not None:
        return json.loads(Path(file_path).read_text(encoding="utf-8"))
    if raw is not None:
        return json.loads(raw)
    return None


def _resolve_allowed_roots(target_root: str, extra_roots: Sequence[str] | None) -> list[str] | None:
    if not extra_roots:
        return None
    roots: list[str] = []
    seen: set[str] = set()
    for root in (target_root, *extra_roots):
        if root not in seen:
            roots.append(root)
            seen.add(root)
    return roots


def _resolve_profile_controller(base_url: str, profile_env: str | None) -> Any | None:
    if not profile_env:
        return None
    policy = ConcurrencyPolicy.from_env_file(profile_env)
    return get_concurrency_controller(base_url, policy=policy)


def _cmd_run(args: argparse.Namespace) -> int:
    prompt = _read_text_arg(args.prompt, args.prompt_file, "prompt")
    schema = (
        json.loads(Path(args.schema_file).read_text(encoding="utf-8"))
        if args.schema_file
        else None
    )
    profile_registry = ProfileRegistry(profiles_dir=args.profiles_dir) if args.profiles_dir else None
    allowed_roots = _resolve_allowed_roots(args.target_root, args.allowed_root)
    controller = _resolve_profile_controller(args.base_url, args.profile_env)

    result = asyncio.run(
        dispatch_one(
            args.base_url,
            args.target_root,
            args.preset,
            prompt,
            json_schema=schema,
            permission_mode=args.permission_mode,
            allowed_roots=allowed_roots,
            include_batch_search_alias=bool(args.batch_search_alias),
            profile_registry=profile_registry,
            controller=controller,
            trajectory_path=args.trajectory,
            api_key=args.api_key,
        )
    )

    if args.json:
        payload = {
            "status": result.status,
            "result": result.result,
            "text": result.text,
            "role": result.role,
            "preset": result.preset,
            "elapsed_s": result.elapsed_s,
            "finish_unwrapped": result.finish_unwrapped,
            "loop_detected": result.loop_detected,
            "summary": result.summary,
        }
        print(json.dumps(payload, default=_json_default))
    else:
        if result.result is not None:
            print(json.dumps(result.result, ensure_ascii=False, indent=2, default=_json_default))
        else:
            print(result.text)
    return 0 if result.status == "ok" else 1


def _cmd_workflow(args: argparse.Namespace) -> int:
    script = _read_text_arg(args.script, args.script_file, "script")
    wf_args = _load_optional_json(args.args, args.args_file, "args")
    if wf_args is not None and not isinstance(wf_args, Mapping):
        raise ValueError("--args / --args-file must decode to a JSON object.")
    model_map = json.loads(args.model_map) if args.model_map else None
    if model_map is not None and not isinstance(model_map, Mapping):
        raise ValueError("--model-map must decode to a JSON object.")
    profile_registry = ProfileRegistry(profiles_dir=args.profiles_dir) if args.profiles_dir else None
    allowed_roots = _resolve_allowed_roots(args.target_root, args.allowed_root)
    controller = _resolve_profile_controller(args.base_url, args.profile_env)

    result = asyncio.run(
        run_workflow(
            base_url=args.base_url,
            target_root=args.target_root,
            default_preset=args.preset,
            script=script,
            args=wf_args,
            permission_mode=args.permission_mode,
            allowed_roots=allowed_roots,
            include_batch_search_alias=bool(args.batch_search_alias),
            model_map=model_map,
            profile_registry=profile_registry,
            controller=controller,
            trajectory_path=args.trajectory,
            api_key=args.api_key,
        )
    )

    if args.json:
        payload = {
            "status": result.status,
            "value": result.value,
            "output": result.output,
            "logs": result.logs,
            "elapsed_s": result.elapsed_s,
            "trajectory_path": result.trajectory_path,
            "summary": result.summary,
            "workers": result.workers,
        }
        print(json.dumps(payload, default=_json_default))
    else:
        if result.output:
            print(result.output, end="" if result.output.endswith("\n") else "\n")
        if result.value is not None:
            print(json.dumps(result.value, ensure_ascii=False, indent=2, default=_json_default))
    return 0 if result.status == "ok" else 1


def _cmd_cache(args: argparse.Namespace) -> int:
    env_values = _resolve_cache_env(args)
    if args.cache_action == "key":
        key = compute_compile_cache_key(
            sm_arch=env_values.get("SM_ARCH", ""),
            model_id=env_values.get("MODEL_ID", ""),
            model_rev=env_values.get("MODEL_REV", ""),
            vllm_version=env_values.get("VLLM_VERSION", ""),
            torch_version=env_values.get("TORCH_VERSION", ""),
            cuda_version=env_values.get("CUDA_VERSION", ""),
            python_version=env_values.get("PYTHON_VERSION", ""),
            kv_cache_dtype=env_values.get("KV_CACHE_DTYPE", ""),
            indexer_kv_dtype=env_values.get("INDEXER_KV_DTYPE", ""),
            max_num_seqs=env_values.get("MAX_NUM_SEQS", ""),
            max_num_batched_tokens=env_values.get("MAX_NUM_BATCHED_TOKENS", ""),
            max_model_len=env_values.get("MAX_MODEL_LEN", ""),
            language_model_only=env_values.get("LANGUAGE_MODEL_ONLY", ""),
            spec_config=env_values.get("SPEC_CONFIG", ""),
            engram_config=env_values.get("ENGRAM_CONFIG", ""),
            hf_overrides=env_values.get("HF_OVERRIDES", ""),
        )
        print(key)
        return 0

    script_path = _DEFAULT_REPO_ROOT / "server" / "cache_sync.sh"
    if not script_path.is_file():
        print(f"cache_sync.sh not found at {script_path}", file=sys.stderr)
        return 1

    child_env = dict(os.environ)
    child_env.update(env_values)
    child_env["RELEASE_REPO"] = args.repo
    child_env["RELEASE_TAG"] = args.tag
    child_env["TRITON_CACHE_DIR"] = args.cache_dir
    child_env["FLASHINFER_CACHE_DIR"] = args.flashinfer_cache_dir
    child_env["TORCHINDUCTOR_CACHE_DIR"] = args.torchinductor_cache_dir

    cmd = ["bash", str(script_path), args.cache_action]
    if args.profile_env:
        cmd.extend(["--profile-env", args.profile_env])
    proc = subprocess.run(cmd, env=child_env, check=False)
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``cw`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="cw",
        description="colab-worker Phase 1 CLI (presets, run, workflow, cache).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_presets = sub.add_parser("presets", help="List discovered black-box Preset names.")
    p_presets.add_argument("--profiles-dir", default=None, help="Directory containing <model>/presets.json.")
    p_presets.add_argument("--json", action="store_true", help="Emit JSON array output.")
    p_presets.set_defaults(handler=_cmd_presets)

    p_run = sub.add_parser("run", help="Dispatch a single task through mechanisms.dispatch.dispatch_one.")
    p_run.add_argument("--base-url", required=True)
    p_run.add_argument("--target-root", required=True)
    p_run.add_argument("--preset", required=True)
    p_run.add_argument("--prompt", default=None)
    p_run.add_argument("--prompt-file", default=None)
    p_run.add_argument("--schema-file", default=None)
    p_run.add_argument("--permission-mode", choices=("read_only", "verify", "coding"), default="read_only")
    p_run.add_argument("--allowed-root", action="append", default=None, help="Additional allowed root directory (repeatable).")
    p_run.add_argument("--profile-env", default=None, help="Optional hardware Profile .env file for concurrency overrides.")
    p_run.add_argument("--batch-search-alias", action="store_true")
    p_run.add_argument("--trajectory", default=None)
    p_run.add_argument("--profiles-dir", default=None)
    p_run.add_argument("--api-key", default=None)
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(handler=_cmd_run)

    p_wf = sub.add_parser("workflow", help="Execute a workflow script via mechanisms.workflow.run_workflow.")
    p_wf.add_argument("--base-url", required=True)
    p_wf.add_argument("--target-root", required=True)
    p_wf.add_argument("--preset", required=True)
    p_wf.add_argument("--script", default=None)
    p_wf.add_argument("--script-file", default=None)
    p_wf.add_argument("--args", default=None)
    p_wf.add_argument("--args-file", default=None)
    p_wf.add_argument("--permission-mode", choices=("read_only", "verify", "coding"), default="read_only")
    p_wf.add_argument("--allowed-root", action="append", default=None, help="Additional allowed root directory (repeatable).")
    p_wf.add_argument("--profile-env", default=None, help="Optional hardware Profile .env file for concurrency overrides.")
    p_wf.add_argument("--batch-search-alias", action="store_true")
    p_wf.add_argument("--model-map", default=None)
    p_wf.add_argument("--trajectory", default=None)
    p_wf.add_argument("--profiles-dir", default=None)
    p_wf.add_argument("--api-key", default=None)
    p_wf.add_argument("--json", action="store_true")
    p_wf.set_defaults(handler=_cmd_workflow)

    p_cache = sub.add_parser("cache", help="Compute or sync 7-dim Compile Cache Keys.")
    p_cache.add_argument("cache_action", choices=("key", "pull", "push"))
    p_cache.add_argument("--profile-env", default=None)
    p_cache.add_argument("--repo", default=_DEFAULT_CACHE_REPO)
    p_cache.add_argument("--tag", default=_DEFAULT_CACHE_TAG)
    p_cache.add_argument("--cache-dir", default=_DEFAULT_CACHE_DIR)
    p_cache.add_argument("--flashinfer-cache-dir", default=_DEFAULT_FLASHINFER_CACHE_DIR)
    p_cache.add_argument("--torchinductor-cache-dir", default=_DEFAULT_TORCHINDUCTOR_CACHE_DIR)
    p_cache.add_argument("--sm-arch", default=None)
    p_cache.add_argument("--model-id", default=None)
    p_cache.add_argument("--model-rev", default=None)
    p_cache.add_argument("--vllm-version", default=None)
    p_cache.add_argument("--torch-version", default=None)
    p_cache.add_argument("--cuda-version", default=None)
    p_cache.add_argument("--python-version", default=None)
    p_cache.add_argument("--kv-cache-dtype", default=None)
    p_cache.add_argument("--indexer-kv-dtype", default=None)
    p_cache.add_argument("--max-num-seqs", default=None)
    p_cache.add_argument("--max-num-batched-tokens", default=None)
    p_cache.add_argument("--max-model-len", default=None)
    p_cache.add_argument("--language-model-only", default=None)
    p_cache.add_argument("--spec-config", default=None)
    p_cache.add_argument("--engram-config", default=None)
    p_cache.add_argument("--hf-overrides", default=None)
    p_cache.set_defaults(handler=_cmd_cache)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``cw`` and ``python -m colab_worker``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
