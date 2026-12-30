#!/usr/bin/env bash
# GitHub Releases compile-cache sync helper (fail-open on miss/error).
# Never commits caches to Git and never writes or prints PAT tokens.
set -uo pipefail

_cw_source_env_defaults() {
  local _cw_env_file="$1"
  local _cw_env_k _cw_env_v _cw_env_x _cw_env_done=0
  while IFS= read -r -d '' _cw_env_k && IFS= read -r -d '' _cw_env_v && IFS= read -r -d '' _cw_env_x; do
    if [[ "$_cw_env_k" == "__CW_ENV_DONE__" ]]; then
      _cw_env_done=1
      break
    fi
    if [[ -z "${!_cw_env_k+x}" ]]; then
      printf -v "$_cw_env_k" '%s' "$_cw_env_v"
      if [[ "$_cw_env_x" == "x" ]]; then
        export "$_cw_env_k"
      fi
    else
      export "$_cw_env_k"
    fi
  done < <(
    env -u BASH_ENV -u ENV -u IFS -u PROMPT_COMMAND "${BASH:-bash}" -c '
      _cw_nl="" _cw_b="" _cw_k="" _cw_d="" _cw_flags="" _cw_x=""
      printf -v _cw_nl "\n"
      _cw_b="${_cw_nl}$(compgen -v)${_cw_nl}"
      # shellcheck disable=SC1090
      source "$1" >/dev/null || exit 1
      while IFS= read -r _cw_k; do
        case "$_cw_k" in
          _cw_*|BASH_*|FUNCNAME|PIPESTATUS|OLDPWD|PWD|SHLVL|_|IFS|OPTIND|OPTARG|REPLY|RANDOM|SRANDOM|SECONDS|EPOCHREALTIME|EPOCHSECONDS|LINENO|HISTCMD|__CW_ENV_DONE__) continue ;;
        esac
        [[ "$_cw_b" == *"${_cw_nl}${_cw_k}${_cw_nl}"* ]] && continue
        [[ -n "${!_cw_k+x}" ]] || continue
        _cw_d="$(declare -p -- "$_cw_k" 2>/dev/null)" || continue
        _cw_flags="${_cw_d#declare }"
        _cw_flags="${_cw_flags%% *}"
        case "$_cw_flags" in
          *[aAn]*) continue ;;
          *x*) _cw_x="x" ;;
          *) _cw_x="s" ;;
        esac
        printf "%s\0%s\0%s\0" "$_cw_k" "${!_cw_k}" "$_cw_x"
      done < <(compgen -v)
      printf "__CW_ENV_DONE__\0\0\0"
    ' _ "$_cw_env_file"
  )
  [[ "$_cw_env_done" -eq 1 ]] || return 1
  return 0
}
_cw_normalize_source_path() {
  local _p="$1"
  if command -v cygpath >/dev/null 2>&1; then
    _p="$(cygpath -u "$_p")"
  fi
  if [[ -n "$_p" && "$_p" != */* ]]; then
    _p="./$_p"
  fi
  printf '%s' "$_p"
}

usage() {
  cat <<'EOF'
Usage: cache_sync.sh <key|pull|push> [--profile-env <path>] [options]

Options:
  --profile-env <path>             Source a declarative hardware Profile .env file
  --repo <owner/repo>              GitHub repository (default: titicheck/colab-worker)
  --tag <tag>                      GitHub Release tag (default: compile-caches)
  --cache-dir <path>               Local Triton cache directory (default: /root/.triton/cache)
  --flashinfer-cache-dir <path>    Local FlashInfer cache directory (default: /root/.cache/flashinfer)
  --torchinductor-cache-dir <path> Local TorchInductor cache directory (default: /tmp/torchinductor_root)
EOF
}

PY_BIN="${CW_PYTHON:-}"
if [[ -z "$PY_BIN" ]]; then
  for _py in python3 python; do
    if command -v "$_py" >/dev/null 2>&1 && "$_py" -c "" >/dev/null 2>&1; then
      PY_BIN="$_py"
      break
    fi
  done
  PY_BIN="${PY_BIN:-python3}"
fi

_CW_TMP_ARCHIVE=""
_cw_cleanup_tmp_archive() {
  if [[ -n "${_CW_TMP_ARCHIVE:-}" ]]; then
    rm -f "$_CW_TMP_ARCHIVE"
  fi
}
_cw_setup_tmp_archive() {
  local key="$1"
  _CW_TMP_ARCHIVE="$(mktemp "${TMPDIR:-/tmp}/${key}.XXXXXX")"
  if command -v cygpath >/dev/null 2>&1; then
    _CW_TMP_ARCHIVE="$(cygpath -m "$_CW_TMP_ARCHIVE")"
  fi
  trap _cw_cleanup_tmp_archive EXIT
}
_cw_github_curl() {
  local esc_token="$1"
  shift
  printf 'header = "Authorization: Bearer %s"\n' "$esc_token" | curl "$@"
}

_cw_cache_py() {
  local mode="$1"
  local archive_path="$2"
  local triton_dir="$3"
  local flashinfer_dir="$4"
  local inductor_dir="$5"
  "$PY_BIN" - "$mode" "$archive_path" "$triton_dir" "$flashinfer_dir" "$inductor_dir" <<'PY'
import os
import shutil
import stat
import sys
import tarfile
import tempfile

mode, archive_path, triton_dir, flashinfer_dir, inductor_dir = sys.argv[1:6]
sources = [
    ("triton", triton_dir),
    ("flashinfer", flashinfer_dir),
    ("torchinductor", inductor_dir),
]
targets = dict(sources)


def _is_link_or_reparse(path: str) -> bool:
    try:
        if os.path.islink(path):
            return True
    except OSError:
        return False
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction):
        try:
            if isjunction(path):
                return True
        except OSError:
            return False
    if os.name == "nt":
        try:
            st = os.lstat(path)
        except OSError:
            return False
        tag = getattr(st, "st_reparse_tag", None)
        if tag is not None:
            return tag in (0xA000000C, 0xA0000003)
        return bool(
            getattr(st, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        )
    return False


if mode == "pack":
    files_to_pack = []
    active_prefixes = set()
    for prefix, src_dir in sources:
        if _is_link_or_reparse(src_dir) or not os.path.isdir(src_dir):
            continue
        try:
            for root, dirs, files in os.walk(src_dir, followlinks=False):
                dirs[:] = sorted(
                    d
                    for d in dirs
                    if not (root == src_dir and d.startswith(".cw_tmp_"))
                    and not _is_link_or_reparse(os.path.join(root, d))
                )
                files.sort()
                for fname in files:
                    full = os.path.join(root, fname)
                    if _is_link_or_reparse(full) or not os.path.isfile(full):
                        continue
                    rel = os.path.relpath(full, src_dir).replace(os.sep, "/")
                    files_to_pack.append((prefix, full, f"{prefix}/{rel}"))
                    active_prefixes.add(prefix)
        except OSError:
            continue

    if not files_to_pack:
        sys.exit(3)

    with tarfile.open(archive_path, "w:gz") as tf:
        for _prefix, full, arcname in files_to_pack:
            tf.add(full, arcname=arcname, recursive=False)
    print(" ".join(p for p, _ in sources if p in active_prefixes))
    sys.exit(0)

if mode != "extract":
    raise ValueError(f"Unknown cache helper mode: {mode!r}")

MAX_TOTAL_BYTES = 512 * 1024 * 1024
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_MEMBERS = 50_000
CHUNK_BYTES = 64 * 1024
ALLOWED_TYPES = (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE)
WINDOWS_RESERVED = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _is_within_root(target_real: str, root_real: str) -> bool:
    try:
        t_cmp = os.path.normcase(target_real)
        r_cmp = os.path.normcase(root_real)
        return os.path.commonpath([r_cmp, t_cmp]) == r_cmp
    except ValueError:
        return False


def _validate_member_path(raw_member_name: str) -> list[str] | None:
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_member_name):
        raise ValueError(f"Control character in archive entry rejected: {raw_member_name!r}")
    if ":" in raw_member_name:
        raise ValueError(f"Colon in archive entry rejected: {raw_member_name!r}")
    raw_name = raw_member_name.replace("\\", "/")
    if raw_name.startswith("/"):
        raise ValueError(f"Absolute archive entry rejected: {raw_member_name!r}")
    clean_parts: list[str] = []
    for seg in raw_name.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            raise ValueError(f"Path traversal archive entry rejected: {raw_member_name!r}")
        if seg.endswith(".") or seg.endswith(" "):
            raise ValueError(f"Trailing dot or space in archive entry rejected: {raw_member_name!r}")
        stem = seg.split(".", 1)[0].rstrip(" ").upper()
        if stem in WINDOWS_RESERVED:
            raise ValueError(f"Windows reserved name in archive entry rejected: {raw_member_name!r}")
        clean_parts.append(seg)
    return clean_parts or None


def _assert_safe_dest(base_real: str, rel_parts: list[str], *, is_dir: bool) -> str:
    cur = base_real
    for i, part in enumerate(rel_parts):
        cur = os.path.join(cur, part)
        is_last = i == len(rel_parts) - 1
        if _is_link_or_reparse(cur):
            raise ValueError(f"Refusing to traverse or overwrite symlink path: {'/'.join(rel_parts)!r}")
        if not is_last and os.path.lexists(cur) and not os.path.isdir(cur):
            raise ValueError(f"Refusing to traverse non-directory ancestor: {'/'.join(rel_parts)!r}")
        if is_last and not is_dir and os.path.isdir(cur):
            raise ValueError(f"Refusing to overwrite directory with file: {'/'.join(rel_parts)!r}")
        if is_last and is_dir and os.path.lexists(cur) and not os.path.isdir(cur):
            raise ValueError(f"Refusing to replace file with directory: {'/'.join(rel_parts)!r}")
    parent_real = os.path.realpath(os.path.dirname(cur))
    if not _is_within_root(parent_real, base_real):
        raise ValueError(f"Archive entry escapes destination root: {'/'.join(rel_parts)!r}")
    return cur


stage_dirs: dict[str, str] = {}
restored_prefixes: set[str] = set()

try:
    with tarfile.open(archive_path, "r:gz") as tf:
        # First pass streams and validates entries, staging files per target dir without touching live files.
        file_keys: set[tuple[str, str]] = set()
        dir_keys: set[tuple[str, str]] = set()
        total_bytes = 0
        member_count = 0

        pending_entries: list[tuple[str, list[str], bytes, str | None]] = []
        for idx, m in enumerate(tf):
            member_count += 1
            if member_count > MAX_MEMBERS:
                raise ValueError(f"Archive exceeded max_members={MAX_MEMBERS}.")
            if m.type not in ALLOWED_TYPES:
                raise ValueError(f"Unsafe archive entry type: {m.name!r}")
            if m.size < 0:
                raise ValueError(f"Negative archive entry size: {m.name!r}")
            parts = _validate_member_path(m.name)
            if parts is None:
                if m.type != tarfile.DIRTYPE:
                    raise ValueError(f"Unsafe root archive entry: {m.name!r}")
                continue
            if parts[0] not in targets:
                raise ValueError(f"Unknown cache target prefix in archive entry rejected: {m.name!r}")
            if len(parts) < 2:
                if m.type == tarfile.DIRTYPE:
                    continue
                raise ValueError(f"Top-level non-directory archive entry rejected: {m.name!r}")

            is_dir = m.type == tarfile.DIRTYPE
            if is_dir:
                pending_entries.append((m.name, parts, m.type, None))
                continue

            if m.size > MAX_FILE_BYTES:
                raise ValueError(f"Archive entry {m.name!r} exceeded max_file_bytes={MAX_FILE_BYTES}.")
            src = tf.extractfile(m)
            if src is None:
                raise ValueError(f"Unable to read regular archive entry: {m.name!r}")

            # Stage directly into target dir (same-FS zero-EXDEV).
            stage_key = parts[0]
            if stage_key not in stage_dirs:
                target_root = targets[stage_key]
                os.makedirs(target_root, exist_ok=True)
                sdir = tempfile.mkdtemp(dir=os.path.realpath(target_root), prefix=".cw_tmp_")
                stage_dirs[stage_key] = sdir
            stage_file = os.path.join(stage_dirs[stage_key], f"f_{idx}")
            file_written = 0
            with src, open(stage_file, "wb") as out:
                while True:
                    chunk = src.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    file_written += len(chunk)
                    if file_written > MAX_FILE_BYTES:
                        raise ValueError(f"Archive entry {m.name!r} exceeded max_file_bytes={MAX_FILE_BYTES}.")
                    total_bytes += len(chunk)
                    if total_bytes > MAX_TOTAL_BYTES:
                        raise ValueError(f"Archive exceeded max_total_bytes={MAX_TOTAL_BYTES}.")
                    out.write(chunk)
            pending_entries.append((m.name, parts, m.type, stage_file))

    # Archive EOF reached cleanly; validate collisions & destination paths before committing.
    commit_dirs: list[tuple[str, str]] = []
    commit_files: list[tuple[str, str, str]] = []
    for _raw_name, parts, mtype, stage_file in pending_entries:
        prefix = parts[0]
        rel_parts = parts[1:]

        if not rel_parts:
            continue
        rel_norm = os.path.normcase("/".join(rel_parts))
        for i in range(1, len(rel_parts)):
            anc_key = (prefix, os.path.normcase("/".join(rel_parts[:i])))
            if anc_key in file_keys:
                raise ValueError(f"Archive file-vs-directory collision at: {prefix}/{'/'.join(rel_parts)!r}")
            dir_keys.add(anc_key)

        entry_key = (prefix, rel_norm)
        base_real = os.path.realpath(targets[prefix])
        if mtype == tarfile.DIRTYPE:
            if entry_key in file_keys:
                raise ValueError(f"Archive file-vs-directory collision at: {prefix}/{'/'.join(rel_parts)!r}")
            dir_keys.add(entry_key)
            dest = _assert_safe_dest(base_real, rel_parts, is_dir=True)
            commit_dirs.append((prefix, dest))
        else:
            if entry_key in dir_keys:
                raise ValueError(f"Archive file-vs-directory collision at: {prefix}/{'/'.join(rel_parts)!r}")
            if entry_key in file_keys:
                raise ValueError(f"Duplicate archive entry rejected: {prefix}/{'/'.join(rel_parts)!r}")
            file_keys.add(entry_key)
            dest = _assert_safe_dest(base_real, rel_parts, is_dir=False)
            assert stage_file is not None
            commit_files.append((prefix, stage_file, dest))

    for _prefix, dest in commit_dirs:
        os.makedirs(dest, exist_ok=True)
    for prefix, stage_file, dest in commit_files:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if _is_link_or_reparse(dest) or os.path.isdir(dest):
            raise ValueError(f"Refusing to overwrite unsafe destination: {dest!r}")
        os.replace(stage_file, dest)
        restored_prefixes.add(prefix)
finally:
    for sdir in stage_dirs.values():
        shutil.rmtree(sdir, ignore_errors=True)

print(" ".join(sorted(restored_prefixes)))
PY
}

pack_cache_archive() {
  _cw_cache_py pack "$1" "$2" "$3" "$4"
}

extract_cache_archive() {
  _cw_cache_py extract "$1" "$2" "$3" "$4"
}

compute_key() {
  export _CW_SM_ARCH="${SM_ARCH:-}"
  export _CW_MODEL_ID="${MODEL_ID:-}"
  export _CW_MODEL_REV="${MODEL_REV:-}"
  export _CW_VLLM_VERSION="${VLLM_VERSION:-}"
  export _CW_TORCH_VERSION="${TORCH_VERSION:-}"
  export _CW_CUDA_VERSION="${CUDA_VERSION:-}"
  export _CW_PYTHON_VERSION="${PYTHON_VERSION:-}"
  export _CW_KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}"
  export _CW_INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-}"
  export _CW_MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
  export _CW_MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
  export _CW_MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
  export _CW_LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-}"
  export _CW_SPEC_CONFIG="${SPEC_CONFIG:-}"
  export _CW_ENGRAM_CONFIG="${ENGRAM_CONFIG:-}"
  export _CW_HF_OVERRIDES="${HF_OVERRIDES:-}"

  # 7-dim Compile Cache Key with canonical engine_opts SHA-256 hash [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §9.5
  "$PY_BIN" - <<'PY'
import hashlib
import json
import os
import platform
import re
import subprocess


def slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", str(value or "").strip().lower()).strip("-")
    return cleaned or "unknown"


def rev_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "", str(value or "").strip().lower())
    return cleaned[:8] or "unknown"


def canonical_json_or_str(raw: str):
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except Exception:
        return text
    return parsed


def int_or_str(raw: str):
    text = str(raw or "").strip()
    if text.isascii() and text.isdigit():
        return int(text)
    return text


def detect_sm_arch() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()[0].strip()
        if out:
            return "sm" + out.replace(".", "")
    except Exception:
        pass
    return "unknown"


def detect_torch_cuda() -> tuple[str, str]:
    try:
        import torch  # type: ignore
        return str(torch.__version__), str(getattr(torch.version, "cuda", None) or "none")
    except Exception:
        return "unknown", "unknown"


def detect_vllm() -> str:
    try:
        import vllm  # type: ignore
        return str(vllm.__version__)
    except Exception:
        return "unknown"


sm_arch = os.environ.get("_CW_SM_ARCH", "").strip() or detect_sm_arch()
model_id = os.environ.get("_CW_MODEL_ID", "").strip()
model_rev = os.environ.get("_CW_MODEL_REV", "").strip()
vllm_ver = os.environ.get("_CW_VLLM_VERSION", "").strip() or detect_vllm()
torch_ver = os.environ.get("_CW_TORCH_VERSION", "").strip()
cuda_ver = os.environ.get("_CW_CUDA_VERSION", "").strip()
if not torch_ver or not cuda_ver:
    det_torch, det_cuda = detect_torch_cuda()
    torch_ver = torch_ver or det_torch
    cuda_ver = cuda_ver or det_cuda
py_ver = os.environ.get("_CW_PYTHON_VERSION", "").strip() or platform.python_version()

engine_opts = {
    "engram_config": canonical_json_or_str(os.environ.get("_CW_ENGRAM_CONFIG", "")),
    "hf_overrides": canonical_json_or_str(os.environ.get("_CW_HF_OVERRIDES", "")),
    "indexer_kv_dtype": os.environ.get("_CW_INDEXER_KV_DTYPE", "").strip(),
    "kv_cache_dtype": os.environ.get("_CW_KV_CACHE_DTYPE", "").strip(),
    "language_model_only": os.environ.get("_CW_LANGUAGE_MODEL_ONLY", "").strip(),
    "max_model_len": int_or_str(os.environ.get("_CW_MAX_MODEL_LEN", "")),
    "max_num_batched_tokens": int_or_str(os.environ.get("_CW_MAX_NUM_BATCHED_TOKENS", "")),
    "max_num_seqs": int_or_str(os.environ.get("_CW_MAX_NUM_SEQS", "")),
    "spec_config": canonical_json_or_str(os.environ.get("_CW_SPEC_CONFIG", "")),
}
canonical = json.dumps(engine_opts, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
eng_sha8 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]

key = (
    f"{slug(sm_arch)}__{slug(model_id)}__{rev_slug(model_rev)}"
    f"__vllm{slug(vllm_ver)}__torch{slug(torch_ver)}__cu{slug(cuda_ver)}"
    f"__py{slug(py_ver)}__eng{eng_sha8}"
)
print(key)
PY
}

cache_sync_main() {
  local ACTION=""
  local PROFILE_ENV_ARG="${PROFILE_ENV:-}"
  local _CLI_HAS_RELEASE_REPO=0 _CLI_VAL_RELEASE_REPO=""
  local _CLI_HAS_RELEASE_TAG=0 _CLI_VAL_RELEASE_TAG=""
  local _CLI_HAS_TRITON_CACHE_DIR=0 _CLI_VAL_TRITON_CACHE_DIR=""
  local _CLI_HAS_FLASHINFER_CACHE_DIR=0 _CLI_VAL_FLASHINFER_CACHE_DIR=""
  local _CLI_HAS_TORCHINDUCTOR_CACHE_DIR=0 _CLI_VAL_TORCHINDUCTOR_CACHE_DIR=""

  while [[ $# -gt 0 ]]; do
    case "$1" in
      key|pull|push)
        if [[ -z "$ACTION" ]]; then
          ACTION="$1"
          shift
        else
          echo "[CACHE_ERROR] Unexpected extra action: $1" >&2
          exit 2
        fi
        ;;
      --profile-env)
        if [[ $# -lt 2 ]]; then echo "[CACHE_ERROR] Missing value for $1" >&2; exit 2; fi
        PROFILE_ENV_ARG="$2"
        shift 2
        ;;
      --repo)
        if [[ $# -lt 2 ]]; then echo "[CACHE_ERROR] Missing value for $1" >&2; exit 2; fi
        _CLI_HAS_RELEASE_REPO=1
        _CLI_VAL_RELEASE_REPO="$2"
        shift 2
        ;;
      --tag)
        if [[ $# -lt 2 ]]; then echo "[CACHE_ERROR] Missing value for $1" >&2; exit 2; fi
        _CLI_HAS_RELEASE_TAG=1
        _CLI_VAL_RELEASE_TAG="$2"
        shift 2
        ;;
      --cache-dir)
        if [[ $# -lt 2 ]]; then echo "[CACHE_ERROR] Missing value for $1" >&2; exit 2; fi
        _CLI_HAS_TRITON_CACHE_DIR=1
        _CLI_VAL_TRITON_CACHE_DIR="$2"
        shift 2
        ;;
      --flashinfer-cache-dir)
        if [[ $# -lt 2 ]]; then echo "[CACHE_ERROR] Missing value for $1" >&2; exit 2; fi
        _CLI_HAS_FLASHINFER_CACHE_DIR=1
        _CLI_VAL_FLASHINFER_CACHE_DIR="$2"
        shift 2
        ;;
      --torchinductor-cache-dir)
        if [[ $# -lt 2 ]]; then echo "[CACHE_ERROR] Missing value for $1" >&2; exit 2; fi
        _CLI_HAS_TORCHINDUCTOR_CACHE_DIR=1
        _CLI_VAL_TORCHINDUCTOR_CACHE_DIR="$2"
        shift 2
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "[CACHE_ERROR] Unknown argument: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
  done

  if [[ -z "$ACTION" ]]; then
    usage >&2
    exit 2
  fi

  if [[ -n "$PROFILE_ENV_ARG" ]]; then
    PROFILE_ENV_ARG="$(_cw_normalize_source_path "$PROFILE_ENV_ARG")"
    if [[ ! -f "$PROFILE_ENV_ARG" ]]; then
      echo "[CACHE_WARN] Profile env file not found: $PROFILE_ENV_ARG" >&2
      if [[ "$ACTION" == "key" ]]; then
        exit 1
      fi
      exit 0
    fi
    _cw_source_env_defaults "$PROFILE_ENV_ARG" || exit 1
  fi

  # Strict precedence: CLI > caller env > PROFILE_ENV > defaults (zero eval).
  if [[ "$_CLI_HAS_RELEASE_REPO" == "1" ]]; then RELEASE_REPO="$_CLI_VAL_RELEASE_REPO"; fi
  if [[ "$_CLI_HAS_RELEASE_TAG" == "1" ]]; then RELEASE_TAG="$_CLI_VAL_RELEASE_TAG"; fi
  if [[ "$_CLI_HAS_TRITON_CACHE_DIR" == "1" ]]; then TRITON_CACHE_DIR="$_CLI_VAL_TRITON_CACHE_DIR"; fi
  if [[ "$_CLI_HAS_FLASHINFER_CACHE_DIR" == "1" ]]; then FLASHINFER_CACHE_DIR="$_CLI_VAL_FLASHINFER_CACHE_DIR"; fi
  if [[ "$_CLI_HAS_TORCHINDUCTOR_CACHE_DIR" == "1" ]]; then TORCHINDUCTOR_CACHE_DIR="$_CLI_VAL_TORCHINDUCTOR_CACHE_DIR"; fi

  CACHE_HTTP_TIMEOUT_S="${CACHE_HTTP_TIMEOUT_S:-120}"  # [VERIFIED] (pull 0.6-1.6s, push 2.2-9.6s) — see docs/research/02-live-calibration-and-qwen38-27b.md §§1.2, 9.5
  RELEASE_REPO="${RELEASE_REPO:-titicheck/colab-worker}"
  RELEASE_TAG="${RELEASE_TAG:-compile-caches}"
  # 3-dir compile cache bundle [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §§1.2, 9.5
  TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/root/.triton/cache}"
  FLASHINFER_CACHE_DIR="${FLASHINFER_CACHE_DIR:-/root/.cache/flashinfer}"
  TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_root}"

  local KEY
  KEY="$(compute_key)" || {
    if [[ "$ACTION" == "key" ]]; then
      exit 1
    fi
    echo "[CACHE_MISS] Failed to compute Compile Cache Key; proceeding with cold compile." >&2
    exit 0
  }

  if [[ "$ACTION" == "key" ]]; then
    echo "$KEY"
    exit 0
  fi

  local ASSET_NAME="${KEY}.tar.gz"
  local DOWNLOAD_URL="https://github.com/${RELEASE_REPO}/releases/download/${RELEASE_TAG}/${ASSET_NAME}"

  if [[ "$ACTION" == "pull" ]]; then
    _cw_setup_tmp_archive "$KEY"
    if ! curl -fsSL --max-time "$CACHE_HTTP_TIMEOUT_S" -o "$_CW_TMP_ARCHIVE" "$DOWNLOAD_URL"; then
      echo "[CACHE_MISS] Could not pull ${ASSET_NAME} from ${RELEASE_REPO}@${RELEASE_TAG}; proceeding with cold compile." >&2
      exit 0
    fi
    local RESTORED
    if ! RESTORED="$(extract_cache_archive "$_CW_TMP_ARCHIVE" "$TRITON_CACHE_DIR" "$FLASHINFER_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR")"; then
      echo "[CACHE_MISS] Failed to extract ${ASSET_NAME}; proceeding with cold compile." >&2
      exit 0
    fi
    echo "[CACHE_HIT] Restored ${ASSET_NAME} (${RESTORED:-none}) into triton=${TRITON_CACHE_DIR} flashinfer=${FLASHINFER_CACHE_DIR} torchinductor=${TORCHINDUCTOR_CACHE_DIR}"
    exit 0
  fi

  if [[ "$ACTION" == "push" ]]; then
    local TOKEN="${CW_CACHE_PAT:-${GITHUB_TOKEN:-}}"
    if [[ -z "$TOKEN" ]]; then
      echo "[CACHE_PUSH_SKIP] No CW_CACHE_PAT or GITHUB_TOKEN set; skipping upload for ${ASSET_NAME}." >&2
      exit 0
    fi
    if [[ "$TOKEN" == *$'\n'* || "$TOKEN" == *$'\r'* ]]; then
      echo "[CACHE_PUSH_WARN] Token contains invalid CR/LF character; skipping upload." >&2
      exit 0
    fi
    local ESC_TOKEN="${TOKEN//\\/\\\\}"
    ESC_TOKEN="${ESC_TOKEN//\"/\\\"}"

    _cw_setup_tmp_archive "$KEY"
    local PACKED pack_rc
    PACKED="$(pack_cache_archive "$_CW_TMP_ARCHIVE" "$TRITON_CACHE_DIR" "$FLASHINFER_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR")"
    pack_rc=$?
    if [[ "$pack_rc" -eq 3 ]]; then
      echo "[CACHE_PUSH_SKIP] All compile cache directories missing or empty." >&2
      exit 0
    fi
    if [[ "$pack_rc" -ne 0 ]]; then
      echo "[CACHE_PUSH_WARN] Failed to pack compile caches; skipping upload." >&2
      exit 0
    fi

    # Pass Authorization header via stdin (-K -) so the token never appears on argv or disk.
    # Only HTTP 404 may trigger POST /releases; fail closed on 401/403/5xx/network errors.
    local RELEASE_RESP RELEASE_HTTP_CODE RELEASE_JSON RELEASE_INFO STATUS_WORD RELEASE_ID
    RELEASE_RESP="$(
      _cw_github_curl "$ESC_TOKEN" \
        -sS --max-time "$CACHE_HTTP_TIMEOUT_S" -K - \
        -w '\n%{http_code}' \
        -H "Accept: application/vnd.github+json" \
        "https://api.github.com/repos/${RELEASE_REPO}/releases/tags/${RELEASE_TAG}" 2>/dev/null || true
    )"
    if [[ "$RELEASE_RESP" == *$'\n'* ]]; then
      RELEASE_HTTP_CODE="${RELEASE_RESP##*$'\n'}"
      RELEASE_JSON="${RELEASE_RESP%$'\n'*}"
    else
      RELEASE_HTTP_CODE="$RELEASE_RESP"
      RELEASE_JSON=""
    fi

    if [[ "$RELEASE_HTTP_CODE" == "404" ]]; then
      STATUS_WORD="MISSING"
      RELEASE_ID="MISSING"
    elif [[ "$RELEASE_HTTP_CODE" == "200" ]]; then
      RELEASE_INFO="$(
        printf '%s' "$RELEASE_JSON" | "$PY_BIN" -c '
import json, sys
asset_name = sys.argv[1]
raw = sys.stdin.read()
try:
    data = json.loads(raw)
except Exception:
    print("INVALID")
    sys.exit(0)
rel_id = data.get("id") if isinstance(data, dict) else None
if not rel_id:
    print("INVALID")
    sys.exit(0)
for asset in data.get("assets") or []:
    if asset.get("name") == asset_name:
        print(f"EXISTS {rel_id}")
        sys.exit(0)
print(f"OK {rel_id}")
' "$ASSET_NAME"
      )"
      STATUS_WORD="${RELEASE_INFO%% *}"
      RELEASE_ID="${RELEASE_INFO#* }"
      if [[ "$STATUS_WORD" == "INVALID" ]]; then
        echo "[CACHE_PUSH_WARN] Invalid GitHub Release JSON response (HTTP 200); skipping upload." >&2
        exit 0
      fi
    else
      echo "[CACHE_PUSH_WARN] Release lookup failed (HTTP ${RELEASE_HTTP_CODE:-network}); skipping upload." >&2
      exit 0
    fi

    if [[ "$STATUS_WORD" == "EXISTS" ]]; then
      echo "[CACHE_PUSH_SKIP] Asset ${ASSET_NAME} already exists on ${RELEASE_REPO}@${RELEASE_TAG}."
      exit 0
    fi

    if [[ "$STATUS_WORD" == "MISSING" ]]; then
      local CREATE_BODY CREATED_JSON
      CREATE_BODY="$("$PY_BIN" -c 'import json,sys; print(json.dumps({"tag_name": sys.argv[1], "name": sys.argv[1], "draft": False, "prerelease": False}))' "$RELEASE_TAG")"
      CREATED_JSON="$(
        _cw_github_curl "$ESC_TOKEN" \
          -sS --max-time "$CACHE_HTTP_TIMEOUT_S" -K - \
          -X POST \
          -H "Accept: application/vnd.github+json" \
          -H "Content-Type: application/json" \
          -d "$CREATE_BODY" \
          "https://api.github.com/repos/${RELEASE_REPO}/releases" 2>/dev/null || true
      )"
      RELEASE_ID="$(
        printf '%s' "$CREATED_JSON" | "$PY_BIN" -c '
import json, sys
try:
    data = json.loads(sys.stdin.read())
    print(data.get("id") if isinstance(data, dict) and data.get("id") else "")
except Exception:
    print("")
'
      )"
    fi

    if [[ -z "${RELEASE_ID:-}" || "$RELEASE_ID" == "MISSING" ]]; then
      echo "[CACHE_PUSH_WARN] Could not resolve or create Release ${RELEASE_TAG} on ${RELEASE_REPO}; skipping upload." >&2
      exit 0
    fi

    local UPLOAD_URL="https://uploads.github.com/repos/${RELEASE_REPO}/releases/${RELEASE_ID}/assets?name=${ASSET_NAME}"
    if _cw_github_curl "$ESC_TOKEN" \
         -fsSL --max-time "$CACHE_HTTP_TIMEOUT_S" -K - \
         -X POST \
         -H "Accept: application/vnd.github+json" \
         -H "Content-Type: application/gzip" \
         --data-binary "@${_CW_TMP_ARCHIVE}" \
         "$UPLOAD_URL" >/dev/null; then
      echo "[CACHE_PUSH_OK] Uploaded ${ASSET_NAME} (${PACKED}) to ${RELEASE_REPO}@${RELEASE_TAG}."
    else
      echo "[CACHE_PUSH_WARN] Upload failed for ${ASSET_NAME}; continuing without cache upload." >&2
    fi
    exit 0
  fi
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  cache_sync_main "$@"
fi
