"""Offline cross-platform tests for server/cache_sync.sh key parity, safety, and curl protocol."""

from __future__ import annotations

import io
import os
import tarfile
from pathlib import Path
from typing import Any

from colab_worker.core.client import parse_env_file
from colab_worker.interfaces.cli import compute_compile_cache_key
from conftest import _create_win_junction, _remove_win_junction, bash_env, require_bash, run_bash, write_tar_gz

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN4_DIR = REPO_ROOT / "profiles" / "qwen4-35b-a3b"
CACHE_SH = REPO_ROOT / "server" / "cache_sync.sh"


def _g4_cache_key(**overrides: Any) -> str:
    parsed = parse_env_file(QWEN4_DIR / "sm120-96g.env")
    kwargs: dict[str, Any] = {
        "sm_arch": "sm120", "model_id": parsed["MODEL_ID"], "model_rev": parsed["MODEL_REV"],
        "vllm_version": "0.36.0", "torch_version": "2.14.0+cu130", "cuda_version": "13.0", "python_version": "3.13.18",
        "kv_cache_dtype": parsed["KV_CACHE_DTYPE"], "indexer_kv_dtype": parsed["INDEXER_KV_DTYPE"],
        "max_num_seqs": parsed["MAX_NUM_SEQS"], "max_num_batched_tokens": parsed["MAX_NUM_BATCHED_TOKENS"],
        "max_model_len": parsed["MAX_MODEL_LEN"], "language_model_only": parsed["LANGUAGE_MODEL_ONLY"],
        "spec_config": parsed["SPEC_CONFIG"], "engram_config": parsed["ENGRAM_CONFIG"],
        "hf_overrides": parsed.get("HF_OVERRIDES", ""),
    }
    kwargs.update(overrides)
    return compute_compile_cache_key(**kwargs)


def _g4_base_env() -> dict[str, str]:
    env = bash_env(
        SM_ARCH="sm120", VLLM_VERSION="0.36.0", TORCH_VERSION="2.14.0+cu130",
        CUDA_VERSION="13.0", PYTHON_VERSION="3.13.18",
    )
    env.pop("INDEXER_KV_DTYPE", None)
    return env


def test_cache_sync_python_bash_key_parity() -> None:
    bash_bin = require_bash()
    cache_sh = CACHE_SH.as_posix()
    env_path = QWEN4_DIR / "sm80-40g.env"
    parsed = parse_env_file(env_path)
    base_kwargs: dict[str, Any] = {
        "sm_arch": "sm80", "model_id": parsed["MODEL_ID"], "model_rev": parsed["MODEL_REV"],
        "vllm_version": parsed["VLLM_VERSION"], "torch_version": "2.14.0+cu130",
        "cuda_version": "13.0", "python_version": "3.13.18",
        "kv_cache_dtype": parsed["KV_CACHE_DTYPE"], "indexer_kv_dtype": parsed["INDEXER_KV_DTYPE"],
        "max_num_seqs": parsed["MAX_NUM_SEQS"], "max_num_batched_tokens": parsed["MAX_NUM_BATCHED_TOKENS"],
        "max_model_len": parsed["MAX_MODEL_LEN"], "language_model_only": parsed["LANGUAGE_MODEL_ONLY"],
        "spec_config": parsed["SPEC_CONFIG"], "engram_config": parsed["ENGRAM_CONFIG"],
        "hf_overrides": parsed.get("HF_OVERRIDES", ""),
    }
    hf_json = '{"text_config":{"rope_parameters":{"factor":2.0}}}'
    expected = [
        compute_compile_cache_key(**base_kwargs),
        compute_compile_cache_key(**{**base_kwargs, "max_num_seqs": "16"}),
        compute_compile_cache_key(**{**base_kwargs, "max_num_batched_tokens": "32768", "hf_overrides": hf_json}),
        compute_compile_cache_key(
            sm_arch="sm80", model_id="m", model_rev="abcdef12", vllm_version="0.36.0",
            torch_version="2.14.0+cu130", cuda_version="13.0", python_version="3.13.18", max_model_len="²",
        ),
    ]
    script = (
        f'source "{cache_sh}"; '
        'k1="$(SM_ARCH=sm80 TORCH_VERSION=2.14.0+cu130 CUDA_VERSION=13.0 PYTHON_VERSION=3.13.18 '
        '  cache_sync_main key --profile-env "$1")" || exit 11; '
        'k2="$(SM_ARCH=sm80 TORCH_VERSION=2.14.0+cu130 CUDA_VERSION=13.0 PYTHON_VERSION=3.13.18 '
        '  MAX_NUM_SEQS=16 cache_sync_main key --profile-env "$1")" || exit 12; '
        'k3="$(SM_ARCH=sm80 TORCH_VERSION=2.14.0+cu130 CUDA_VERSION=13.0 PYTHON_VERSION=3.13.18 '
        '  MAX_NUM_BATCHED_TOKENS=32768 HF_OVERRIDES="$TEST_HF_OVERRIDES" cache_sync_main key --profile-env "$1")" || exit 13; '
        'k4="$(SM_ARCH=sm80 MODEL_ID=m MODEL_REV=abcdef12 VLLM_VERSION=0.36.0 '
        '  TORCH_VERSION=2.14.0+cu130 CUDA_VERSION=13.0 PYTHON_VERSION=3.13.18 '
        '  MAX_MODEL_LEN="$TEST_MAX_MODEL_LEN" compute_key)" || exit 14; '
        'printf "%s\\n%s\\n%s\\n%s\\n" "$k1" "$k2" "$k3" "$k4"'
    )
    proc = run_bash(
        bash_bin,
        script,
        env_path.as_posix(),
        env=bash_env(TEST_HF_OVERRIDES=hf_json, TEST_MAX_MODEL_LEN="²"),
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert proc.stdout.splitlines() == expected


def test_cache_sync_presence_precedence_and_error_guards(tmp_path: Path) -> None:
    bash_bin = require_bash()
    cache_sh = CACHE_SH.as_posix()
    g4_env = (QWEN4_DIR / "sm120-96g.env").as_posix()
    key_unset = _g4_cache_key()
    key_empty = _g4_cache_key(indexer_kv_dtype="")
    bad_env = tmp_path / "broken.env"
    bad_env.write_text('BROKEN="unterminated\n', encoding="utf-8", newline="\n")
    prof = tmp_path / "prec.env"
    prof.write_text(
        "RELEASE_REPO=from/profile\nRELEASE_TAG=prof-tag\nMODEL_ID=m/prof\nINDEXER_KV_DTYPE=fp8\n"
        "SM_ARCH=sm80\nVLLM_VERSION=0.36.0\nTORCH_VERSION=2.14.0\nCUDA_VERSION=13.0\nPYTHON_VERSION=3.13.0\n",
        encoding="utf-8",
        newline="\n",
    )
    expected_prec = compute_compile_cache_key(
        sm_arch="sm80", model_id="m/prof", vllm_version="0.36.0",
        torch_version="2.14.0", cuda_version="13.0", python_version="3.13.0", indexer_kv_dtype="",
    )
    out_dir = tmp_path / "prec_out"
    out_dir.mkdir()
    script = (
        'out_dir="$1"; g4_env="$2"; bad_env="$3"; prec_env="$4"; '
        f'( source "{cache_sh}"; '
        '  ( unset INDEXER_KV_DTYPE; cache_sync_main key --profile-env "$g4_env" ) '
        '    >"$out_dir/out_unset.txt" 2>"$out_dir/err_unset.txt"; echo "CASE=unset RC=$?"; '
        '  ( INDEXER_KV_DTYPE=""; export INDEXER_KV_DTYPE; cache_sync_main key --profile-env "$g4_env" ) '
        '    >"$out_dir/out_empty.txt" 2>"$out_dir/err_empty.txt"; echo "CASE=empty RC=$?"; '
        '  ( cache_sync_main key --repo ) '
        '    >"$out_dir/out_missing.txt" 2>"$out_dir/err_missing.txt"; echo "CASE=missing RC=$?"; '
        '  ( cache_sync_main key --profile-env "$bad_env" ) '
        '    >"$out_dir/out_broken.txt" 2>"$out_dir/err_broken.txt"; echo "CASE=broken RC=$?"; '
        '); '
        '( set -u; unset SM_ARCH VLLM_VERSION TORCH_VERSION CUDA_VERSION PYTHON_VERSION; '
        '  RELEASE_REPO="from/caller"; INDEXER_KV_DTYPE=""; export RELEASE_REPO INDEXER_KV_DTYPE; '
        f'  source "{cache_sh}"; '
        '  [[ -z "${RELEASE_TAG+x}" ]] || { echo "LEAK_RELEASE_TAG"; exit 9; }; '
        '  [[ -z "${TRITON_CACHE_DIR+x}" ]] || { echo "LEAK_TRITON"; exit 9; }; '
        '  echo "PRE_REPO=${RELEASE_REPO} PRE_IDX=[${INDEXER_KV_DTYPE}]"; '
        '  key_out="$(cache_sync_main key --profile-env "$prec_env")" || exit 8; '
        '  echo "KEY=${key_out}"; '
        '  key_cli="$(cache_sync_main key --profile-env "$prec_env" --repo from/cli)" || exit 6; '
        '  echo "KEY_CLI=${key_cli}"; '
        '  _cw_source_env_defaults "$prec_env" || exit 7; '
        '  echo "POST_REPO=${RELEASE_REPO} POST_TAG=${RELEASE_TAG} POST_IDX=[${INDEXER_KV_DTYPE}]"; '
        ') >"$out_dir/out_prec.txt" 2>"$out_dir/err_prec.txt"; echo "CASE=prec RC=$?"'
    )
    res = run_bash(
        bash_bin, script, out_dir.as_posix(), g4_env, bad_env.as_posix(), prof.as_posix(), env=_g4_base_env()
    )
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    statuses = dict(line.split() for line in res.stdout.splitlines() if line.startswith("CASE="))
    assert statuses == {
        "CASE=unset": "RC=0", "CASE=empty": "RC=0", "CASE=missing": "RC=2",
        "CASE=broken": "RC=1", "CASE=prec": "RC=0",
    }
    assert (out_dir / "out_unset.txt").read_text(encoding="utf-8").strip() == key_unset
    assert key_unset.endswith("__eng582e0ca5")
    assert (out_dir / "out_empty.txt").read_text(encoding="utf-8").strip() == key_empty
    assert key_empty.endswith("__eng4e0b2853")
    assert "Missing value" in (out_dir / "err_missing.txt").read_text(encoding="utf-8")
    prec_out = (out_dir / "out_prec.txt").read_text(encoding="utf-8")
    for expected in (
        "PRE_REPO=from/caller PRE_IDX=[]",
        f"KEY={expected_prec}",
        f"KEY_CLI={expected_prec}",
        "POST_REPO=from/caller POST_TAG=prof-tag POST_IDX=[]",
    ):
        assert expected in prec_out


def test_cache_sync_pack_and_extract_roundtrip(tmp_path: Path) -> None:
    cache_text = CACHE_SH.read_text(encoding="utf-8")
    assert "_cw_cache_py()" in cache_text
    assert "tempfile.mkdtemp" in cache_text

    bash_bin = require_bash()
    cache_sh = CACHE_SH.as_posix()
    base_env = bash_env()

    src_t, src_f, src_i = tmp_path / "src" / "triton", tmp_path / "src" / "flashinfer", tmp_path / "src" / "inductor"
    (src_t / "sub").mkdir(parents=True)
    src_f.mkdir(parents=True)
    src_i.mkdir(parents=True)
    (src_t / "sub" / "kernel.cubin").write_bytes(b"triton-bytes-123")
    (src_f / "sm120.so").write_bytes(b"flashinfer-bytes-456")
    (src_i / "graph.py").write_bytes(b"inductor-bytes-789")
    (src_t / ".cw_tmp_leftover").mkdir()
    (src_t / ".cw_tmp_leftover" / "junk.bin").write_bytes(b"junk")
    (src_t / "sub" / ".cw_tmp_nested").mkdir(parents=True)
    (src_t / "sub" / ".cw_tmp_nested" / "inner.bin").write_bytes(b"inner")

    archive = tmp_path / "bundle.tar.gz"
    dst_t, dst_f, dst_i = tmp_path / "dst" / "triton", tmp_path / "dst" / "flashinfer", tmp_path / "dst" / "inductor"
    rt = run_bash(
        bash_bin,
        (
            f'source "{cache_sh}"; '
            'pack_cache_archive "$1" "$2" "$3" "$4" || exit 11; '
            'echo "---EXT---"; '
            'extract_cache_archive "$1" "$5" "$6" "$7" || exit 12'
        ),
        archive.as_posix(),
        src_t.as_posix(),
        src_f.as_posix(),
        src_i.as_posix(),
        dst_t.as_posix(),
        dst_f.as_posix(),
        dst_i.as_posix(),
        env=base_env,
    )
    assert rt.returncode == 0, f"stdout={rt.stdout!r} stderr={rt.stderr!r}"
    with tarfile.open(archive, "r:gz") as tf:
        assert sorted(tf.getnames()) == [
            "flashinfer/sm120.so",
            "torchinductor/graph.py",
            "triton/sub/.cw_tmp_nested/inner.bin",
            "triton/sub/kernel.cubin",
        ]
    assert (dst_t / "sub" / "kernel.cubin").read_bytes() == b"triton-bytes-123"
    assert (dst_t / "sub" / ".cw_tmp_nested" / "inner.bin").read_bytes() == b"inner"
    assert not (dst_t / ".cw_tmp_leftover").exists()
    assert (dst_f / "sm120.so").read_bytes() == b"flashinfer-bytes-456"
    assert (dst_i / "graph.py").read_bytes() == b"inductor-bytes-789"

    if os.name == "nt":
        jt, jf, ji, ext_dir = tmp_path / "jt", tmp_path / "jf", tmp_path / "ji", tmp_path / "j_ext"
        for d in (jt, jf, ji, ext_dir):
            d.mkdir()
        (ext_dir / "secret.bin").write_bytes(b"SECRET")
        (jt / "ok.bin").write_bytes(b"OK")
        j_sub = jt / "j_sub"
        _create_win_junction(j_sub, ext_dir)
        try:
            packed = tmp_path / "j_pack.tar.gz"
            evil_arch = write_tar_gz(tmp_path / "j_evil.tar.gz", [("triton/j_sub/pwn.bin", b"PWN")])
            jr = run_bash(
                bash_bin,
                (
                    f'source "{cache_sh}"; '
                    'pack_cache_archive "$1" "$3" "$4" "$5" || exit 21; '
                    'if extract_cache_archive "$2" "$3" "$4" "$5" 2>/dev/null; then exit 22; fi; '
                    'echo "JUNCTION_OK"'
                ),
                packed.as_posix(),
                evil_arch.as_posix(),
                jt.as_posix(),
                jf.as_posix(),
                ji.as_posix(),
                env=base_env,
            )
            assert jr.returncode == 0 and "JUNCTION_OK" in jr.stdout, jr.stderr
            with tarfile.open(packed, "r:gz") as tf:
                assert tf.getnames() == ["triton/ok.bin"]
            assert not (ext_dir / "pwn.bin").exists()
        finally:
            _remove_win_junction(j_sub)


def test_cache_sync_extract_safety_and_strict_prefix(tmp_path: Path) -> None:
    bash_bin = require_bash()
    cache_sh = CACHE_SH.as_posix()
    base_env = bash_env()

    bad_names = (
        "./C:foo", "a.txt:stream", "CON.txt", "trail.", "bad\x01name",
        "con .txt", "nul .log", "triton/aux .bin", "triton/CONIN$", "triton/CONOUT$",
    )
    reject_archives: list[tuple[str, str]] = [
        (f"bad_{i}", write_tar_gz(tmp_path / f"bad_{i}.tar.gz", [(name, b"x")]).as_posix())
        for i, name in enumerate(bad_names)
    ]

    good_buf = io.BytesIO()
    with tarfile.open(fileobj=good_buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo(name="triton/should_not_appear.bin")
        ti.size = 1024
        tf.addfile(ti, io.BytesIO(b"a" * 1024))
    trunc_arch = tmp_path / "trunc.tar.gz"
    trunc_arch.write_bytes(good_buf.getvalue()[:40])
    reject_archives.extend([
        ("trunc", trunc_arch.as_posix()),
        ("dot_triton", write_tar_gz(tmp_path / "dot_triton.tar.gz", [(".triton/legacy.bin", b"abc")]).as_posix()),
        ("flat_names", write_tar_gz(tmp_path / "flat_names.tar.gz", [("torchinductor", b"TI"), ("flashinfer", b"FI")]).as_posix()),
        ("legacy_flat", write_tar_gz(tmp_path / "legacy_flat.tar.gz", [("triton/", None), ("foo.cubin", b"CUBIN")]).as_posix()),
        ("dup_file", write_tar_gz(tmp_path / "dup.tar.gz", [("triton/dup.bin", b"1"), ("triton/dup.bin", b"2")]).as_posix()),
    ])

    ok_arch = write_tar_gz(tmp_path / "prefixed_ok.tar.gz", [("triton/", None), ("triton/foo.cubin", b"CUBIN")])
    work_root = tmp_path / "ext_cases"
    work_root.mkdir()
    script = (
        f'source "{cache_sh}"; '
        'root="$1"; ok_arch="$2"; shift 2; idx=0; '
        'for arch in "$@"; do '
        '  d="$root/c_$idx"; mkdir -p "$d/t" "$d/f" "$d/i"; '
        '  out="$(extract_cache_archive "$arch" "$d/t" "$d/f" "$d/i" 2>/dev/null)"; rc=$?; '
        '  echo "REJ=$idx RC=$rc OUT=[$out]"; '
        "  idx=$((idx + 1)); "
        "done; "
        'mkdir -p "$root/ok/t" "$root/ok/f" "$root/ok/i"; '
        'extract_cache_archive "$ok_arch" "$root/ok/t" "$root/ok/f" "$root/ok/i" >/dev/null || exit 9; '
        'echo "OK_RC=0"'
    )
    res = run_bash(
        bash_bin,
        script,
        work_root.as_posix(),
        ok_arch.as_posix(),
        *(p for _, p in reject_archives),
        env=base_env,
    )
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    lines = res.stdout.splitlines()
    for i, (label, _) in enumerate(reject_archives):
        assert f"REJ={i} RC=" in lines[i] and "RC=0 " not in lines[i] and "OUT=[]" in lines[i], (label, lines[i])
        case_dir = work_root / f"c_{i}"
        assert all(list((case_dir / sub).iterdir()) == [] for sub in ("t", "f", "i")), label
    assert lines[-1] == "OK_RC=0"
    assert (work_root / "ok" / "t" / "foo.cubin").read_bytes() == b"CUBIN"


def test_cache_sync_push_and_pull_curl_protocol(tmp_path: Path) -> None:
    bash_bin = require_bash()
    cache_sh = CACHE_SH.as_posix()
    g4_env = (QWEN4_DIR / "sm120-96g.env").as_posix()
    key_unset = _g4_cache_key()

    empty_t, empty_f, empty_i = tmp_path / "et", tmp_path / "ef", tmp_path / "ei"
    nonempty_t, pull_t, pull_f, pull_i = tmp_path / "nt", tmp_path / "pull_t", tmp_path / "pull_f", tmp_path / "pull_i"
    fake_bin, out_dir = tmp_path / "fake_bin", tmp_path / "out"
    for d in (empty_t, empty_f, empty_i, nonempty_t, fake_bin, out_dir):
        d.mkdir()
    (nonempty_t / "k.bin").write_bytes(b"ok")

    captured_cfg = tmp_path / "curl_cfg.txt"
    sample_tar = write_tar_gz(tmp_path / "sample_pull.tar.gz", [("triton/restored.bin", b"pulled-triton-data")])
    fake_curl = fake_bin / "curl"
    fake_curl.write_text(
        f"""#!/usr/bin/env bash
set -u
out_file="" url="" method="GET" prev=""
for a in "$@"; do
  if [[ "$prev" == "-o" ]]; then out_file="$a"; fi
  if [[ "$prev" == "-X" ]]; then method="$a"; fi
  prev="$a"; url="$a"
done
echo "${{method}} ${{url}}" >> "${{FAKE_CALL_LOG}}"
case "${{FAKE_CURL_MODE:-exists}}" in
  exists)
    cat > '{captured_cfg.as_posix()}'
    printf '{{"id": 123, "assets": [{{"name": "{key_unset}.tar.gz"}}]}}\\n200'
    ;;
  push_ok)
    cat >/dev/null
    if [[ "$url" == *"/releases/tags/"* ]]; then printf '{{"id": 456, "assets": []}}\\n200'; else printf '{{"id": 789}}'; fi
    ;;
  push_404)
    cat >/dev/null
    if [[ "$url" == *"/releases/tags/"* ]]; then printf '{{"message": "Not Found"}}\\n404'
    elif [[ "$url" == *"/releases" && "$method" == "POST" ]]; then printf '{{"id": 999}}'
    else printf '{{"id": 1000}}'; fi
    ;;
  push_401) cat >/dev/null; printf '{{"message": "Bad credentials"}}\\n401' ;;
  push_403) cat >/dev/null; printf '{{"message": "Forbidden"}}\\n403' ;;
  push_500) cat >/dev/null; printf '{{"message": "Internal error"}}\\n500' ;;
  pull_ok) cp '{sample_tar.as_posix()}' "$out_file" ;;
esac
""",
        encoding="utf-8",
        newline="\n",
    )
    fake_curl.chmod(0o755)
    script = (
        'PATH="$(cygpath -u "$1" 2>/dev/null || printf "%s" "$1"):$PATH"; export PATH; '
        'g4_env="$2"; out_dir="$3"; et="$4"; ef="$5"; ei="$6"; nt="$7"; pt="$8"; pf="$9"; pi="${10}"; '
        f'source "{cache_sh}"; '
        'run_c() { '
        '  local name="$1" action="$2" mode="$3" pat="$4" t="$5" f="$6" i="$7"; '
        '  local clog="$out_dir/calls_${name}.txt"; : > "$clog"; '
        '  ( export CW_CACHE_PAT="$pat" FAKE_CURL_MODE="$mode" FAKE_CALL_LOG="$clog"; '
        '    cache_sync_main "$action" --profile-env "$g4_env" '
        '      --cache-dir "$t" --flashinfer-cache-dir "$f" --torchinductor-cache-dir "$i"; '
        '  ) >"$out_dir/out_${name}.txt" 2>"$out_dir/err_${name}.txt"; '
        '  echo "CASE=${name} RC=$?"; '
        '}; '
        'run_c empty_push push exists "tok_test" "$et" "$ef" "$ei"; '
        'run_c crlf_pat push exists "$PAT_CRLF" "$et" "$ef" "$ei"; '
        'run_c exists push exists "$PAT_ESC" "$nt" "$ef" "$ei"; '
        'run_c push_ok push push_ok "tok_ok" "$nt" "$ef" "$ei"; '
        'run_c push_404 push push_404 "tok_ok" "$nt" "$ef" "$ei"; '
        'run_c push_401 push push_401 "tok_ok" "$nt" "$ef" "$ei"; '
        'run_c push_403 push push_403 "tok_ok" "$nt" "$ef" "$ei"; '
        'run_c push_500 push push_500 "tok_ok" "$nt" "$ef" "$ei"; '
        'run_c pull_ok pull pull_ok "" "$pt" "$pf" "$pi"'
    )
    env = {**_g4_base_env(), "PAT_CRLF": "bad\ntoken", "PAT_ESC": 'ab\\c"d'}
    res = run_bash(
        bash_bin, script, str(fake_bin), g4_env, out_dir.as_posix(),
        empty_t.as_posix(), empty_f.as_posix(), empty_i.as_posix(), nonempty_t.as_posix(),
        pull_t.as_posix(), pull_f.as_posix(), pull_i.as_posix(), env=env,
    )
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    names = ("empty_push", "crlf_pat", "exists", "push_ok", "push_404", "push_401", "push_403", "push_500", "pull_ok")
    statuses = dict(line.split() for line in res.stdout.splitlines() if line.startswith("CASE="))
    assert statuses == {f"CASE={n}": "RC=0" for n in names}

    assert "CACHE_PUSH_SKIP" in (out_dir / "err_empty_push.txt").read_text(encoding="utf-8")
    assert "CR/LF" in (out_dir / "err_crlf_pat.txt").read_text(encoding="utf-8")
    assert 'header = "Authorization: Bearer ab\\\\c\\"d"' in captured_cfg.read_text(encoding="utf-8")
    assert "CACHE_PUSH_OK" in (out_dir / "out_push_ok.txt").read_text(encoding="utf-8")
    assert "CACHE_PUSH_OK" in (out_dir / "out_push_404.txt").read_text(encoding="utf-8")
    assert "POST https://api.github.com/repos/" in (out_dir / "calls_push_404.txt").read_text(encoding="utf-8")
    for mode, expected_code in (("push_401", "401"), ("push_403", "403"), ("push_500", "500")):
        err_text = (out_dir / f"err_{mode}.txt").read_text(encoding="utf-8")
        assert "CACHE_PUSH_WARN" in err_text and expected_code in err_text
        assert "POST " not in (out_dir / f"calls_{mode}.txt").read_text(encoding="utf-8")
    assert "CACHE_HIT" in (out_dir / "out_pull_ok.txt").read_text(encoding="utf-8")
    assert (pull_t / "restored.bin").read_bytes() == b"pulled-triton-data"
