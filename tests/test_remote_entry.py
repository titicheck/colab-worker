"""Offline unit and integration tests for colab_worker.ops.remote_entry."""

from __future__ import annotations

import ast
import builtins
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import _create_win_junction, _remove_win_junction, init_git_repo, run_git, write_json, write_tar_gz

from colab_worker.ops import remote_entry


def test_remote_entry_pure_stdlib_ast() -> None:
    entry_path = Path(remote_entry.__file__).resolve()
    tree = ast.parse(entry_path.read_text(encoding="utf-8"))
    allowed_stdlib = sys.stdlib_module_names | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("colab_worker"), alias.name
                assert alias.name.split(".")[0] in allowed_stdlib, alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            assert not node.module.startswith("colab_worker"), node.module
            assert node.module.split(".")[0] in allowed_stdlib, node.module


def test_validate_job_id_and_archive_path_reserved_names() -> None:
    assert remote_entry.validate_job_id("job_01-ok.v1") == "job_01-ok.v1"
    for bad_id in (
        "", ".", "..", "a/b", "a\\b", "a\x00b", "C:foo", "job:ads",
        "job.", "job ", "job\n", "CON", "nul.txt", "LPT1 ", "CONIN$", "CONOUT$",
        "conin$.txt", "conout$.log",
    ):
        with pytest.raises(ValueError):
            remote_entry.validate_job_id(bad_id)

    for bad in ("con .txt", "nul .log", "dir/prn .dat", "dir/CONIN$", "dir/CONOUT$", "dir/conin$.txt", "dir/conout$.log"):
        with pytest.raises(ValueError, match="reserved"):
            remote_entry._validate_archive_path(bad)


def test_archive_safety_caps_collisions_overwrite_rollback_and_symlink_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "extract_out"
    for i, name in enumerate(("./C:foo", "a.txt:stream", "CON.txt", "nul", "trail.", "trail ", "bad\x01c", "../esc")):
        arch = write_tar_gz(tmp_path / f"bad_name_{i}.tar.gz", [(name, b"x")])
        with pytest.raises(ValueError):
            remote_entry.extract_archive_safely(arch, out_dir)

    for bad_type, label in (
        (tarfile.SYMTYPE, "sym"),
        (tarfile.LNKTYPE, "lnk"),
        (tarfile.FIFOTYPE, "fifo"),
        (tarfile.CONTTYPE, "cont"),
        (tarfile.GNUTYPE_SPARSE, "sparse"),
    ):
        ti = tarfile.TarInfo(name=f"entry_{label}")
        ti.type = bad_type
        ti.linkname = "target"
        with pytest.raises(ValueError, match="Unsafe archive entry type"):
            remote_entry.extract_archive_safely(write_tar_gz(tmp_path / f"bad_type_{label}.tar.gz", [(ti, None)]), out_dir)

    arch_two = write_tar_gz(tmp_path / "two.tar.gz", [("a.txt", b"12345"), ("b.txt", b"67890")])
    with pytest.raises(ValueError, match="max_members"):
        remote_entry.extract_archive_safely(arch_two, out_dir, max_members=1)
    with pytest.raises(ValueError, match="max_file_bytes"):
        remote_entry.extract_archive_safely(arch_two, out_dir, max_file_bytes=4)
    with pytest.raises(ValueError, match="max_total_bytes"):
        remote_entry.extract_archive_safely(arch_two, out_dir, max_total_bytes=8)

    arch_clash = write_tar_gz(tmp_path / "clash.tar.gz", [("clash", b"f"), ("clash/child.txt", b"c")])
    with pytest.raises(ValueError, match="collision"):
        remote_entry.extract_archive_safely(arch_clash, out_dir)

    pull_dest = tmp_path / "pull_dest"
    arch_v1 = write_tar_gz(tmp_path / "v1.tar.gz", [("sub", None), ("sub/data.txt", b"v1")])
    arch_v2 = write_tar_gz(tmp_path / "v2.tar.gz", [("sub", None), ("sub/data.txt", b"v2-updated")])
    assert remote_entry.extract_archive_safely(arch_v1, pull_dest) == ["sub/data.txt"]
    assert (pull_dest / "sub" / "data.txt").read_bytes() == b"v1"
    assert remote_entry.extract_archive_safely(arch_v2, pull_dest) == ["sub/data.txt"]
    assert (pull_dest / "sub" / "data.txt").read_bytes() == b"v2-updated"

    bad_ti = tarfile.TarInfo(name="bad_sym")
    bad_ti.type = tarfile.SYMTYPE
    bad_ti.linkname = "/etc/passwd"
    arch_rb = write_tar_gz(tmp_path / "rb.tar.gz", [("should_rollback.txt", b"nope"), (bad_ti, None)])
    with pytest.raises(ValueError):
        remote_entry.extract_archive_safely(arch_rb, pull_dest)
    assert not (pull_dest / "should_rollback.txt").exists()
    assert not any(p.name.startswith(".cw_stage_") for p in pull_dest.iterdir())

    orig_islink = os.path.islink
    with monkeypatch.context() as mp:
        mp.setattr(os.path, "islink", lambda p: True if os.path.basename(os.fspath(p)) == "sub" else orig_islink(p))
        with pytest.raises(ValueError, match="symlink"):
            remote_entry.extract_archive_safely(arch_v2, pull_dest)


def test_pack_pull_archive_allowlist_and_symlink_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jdir = tmp_path / "rj"
    (jdir / "artifacts").mkdir(parents=True)
    for fname in (
        "result.json", "messages.json", "trajectory.jsonl", "base_commit.txt",
        "entry.log", "job_spec.json", "meta.json", "job.pid", ".api_key",
    ):
        (jdir / fname).write_text("x\n", encoding="utf-8", newline="\n")
    (jdir / "artifacts" / "remote.patch").write_text("diff\n", encoding="utf-8", newline="\n")
    with tarfile.open(remote_entry._pack_pull_archive(jdir), "r:gz") as tf:
        names = set(tf.getnames())
    assert {"entry.log", "result.json", "artifacts/remote.patch"}.issubset(names)
    for forbidden in ("job_spec.json", "meta.json", "job.pid", ".api_key"):
        assert forbidden not in names

    jdir_sym = tmp_path / "rj_sym"
    (jdir_sym / "artifacts").mkdir(parents=True)
    (jdir_sym / "result.json").write_text("{}\n", encoding="utf-8", newline="\n")
    (jdir_sym / "entry.log").write_text("sym\n", encoding="utf-8", newline="\n")
    (jdir_sym / "artifacts" / "good.txt").write_text("ok\n", encoding="utf-8", newline="\n")
    (jdir_sym / "artifacts" / "sym.txt").write_text("bad\n", encoding="utf-8", newline="\n")
    orig_islink = os.path.islink
    with monkeypatch.context() as mp:
        mp.setattr(
            os.path, "islink",
            lambda p: True if os.path.basename(os.fspath(p)) in ("entry.log", "sym.txt") else orig_islink(p),
        )
        pull_tar_sym = remote_entry._pack_pull_archive(jdir_sym)
    with tarfile.open(pull_tar_sym, "r:gz") as tf:
        assert set(tf.getnames()) == {"result.json", "artifacts/good.txt"}


def test_remote_entry_early_crash_synthesizes_error_result(tmp_path: Path) -> None:
    entry_path = Path(remote_entry.__file__).resolve()
    crash_dir = tmp_path / "crash_job"
    crash_dir.mkdir()
    stale = crash_dir / "artifacts_pull.tar.gz"
    stale.write_bytes(b"stale-archive")
    (crash_dir / "remote_entry.py").write_bytes(entry_path.read_bytes())
    (crash_dir / "job_spec.json").write_text("{bad json", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(crash_dir / "remote_entry.py")],
        cwd=str(crash_dir), capture_output=True, text=True, check=False,
    )
    assert proc.returncode != 0
    res_data = json.loads((crash_dir / "result.json").read_text(encoding="utf-8"))
    assert res_data["status"] == "error"
    assert res_data["error_kind"] == "remote_entry_error"
    assert res_data["plane"] == "remote"
    assert stale.read_bytes() != b"stale-archive"
    with tarfile.open(stale, "r:gz") as tf:
        assert "result.json" in tf.getnames()


def test_export_git_patch_special_names_stale_unlink_and_non_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "special_ws"
    base_sha = init_git_repo(ws)
    (ws / "file with spaces & (parens).txt").write_text("special content\n", encoding="utf-8", newline="\n")
    changed_any, patch_rel, changed = remote_entry.export_git_patch(ws, tmp_path / "art", base_sha, patch_name="remote.patch")
    assert changed_any is True and patch_rel == "artifacts/remote.patch"
    assert "file with spaces & (parens).txt" in changed
    assert (tmp_path / "art" / "remote.patch").is_file()

    pws = tmp_path / "pws"
    p_base = init_git_repo(pws)
    art_dir = pws / "artifacts"
    art_dir.mkdir()
    stale = art_dir / "remote.patch"
    stale.write_bytes(b"stale diff")
    (pws / ".gitignore").write_text("artifacts/\n", encoding="utf-8", newline="\n")
    run_git(pws, "add", ".gitignore")
    run_git(pws, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "ig")
    head_sha = run_git(pws, "rev-parse", "HEAD").stdout.strip()
    assert remote_entry.export_git_patch(pws, art_dir, head_sha)[:2] == (False, None)
    assert not stale.exists()

    stale.write_bytes(b"stale diff 2")
    (pws / "app.txt").write_text("changed\n", encoding="utf-8", newline="\n")
    orig_popen = subprocess.Popen

    class _EmptyDiffPopen:
        def __init__(self) -> None:
            self.stdout = io.BytesIO(b"")
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def poll(self) -> int:
            return 0

    def _empty_diff_popen(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and cmd and cmd[0] == "git" and "diff" in cmd and "--binary" in cmd:
            return _EmptyDiffPopen()
        return orig_popen(cmd, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(remote_entry.subprocess, "Popen", _empty_diff_popen)
        changed_any2, patch_rel2, _ = remote_entry.export_git_patch(pws, art_dir, p_base)
    assert changed_any2 is True and patch_rel2 is None and not stale.exists()

    orig_sub_run = subprocess.run

    def _bad_utf8_names(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if isinstance(cmd, list) and cmd and cmd[0] == "git" and "diff" in cmd and "--name-only" in cmd and "--cached" not in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"bad_\xff_name.txt\x00", stderr=b"")
        if isinstance(cmd, list) and cmd and cmd[0] == "git" and "diff" in cmd and "--binary" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"diff --git a/x b/x\n", stderr=b"")
        return orig_sub_run(cmd, *args, **kwargs)

    u_ws = tmp_path / "u_ws"
    u_base = init_git_repo(u_ws)
    (u_ws / "app.txt").write_text("mod\n", encoding="utf-8", newline="\n")
    with monkeypatch.context() as mp:
        mp.setattr(remote_entry.subprocess, "run", _bad_utf8_names)
        _, _, changed_u = remote_entry.export_git_patch(u_ws, tmp_path / "u_art", u_base)
    json.dumps(changed_u, ensure_ascii=False).encode("utf-8")
    assert changed_u == ["bad_\ufffd_name.txt"]


def test_main_patch_export_error_flips_result_preserving_attempt_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    re_dir = tmp_path / "re_patch_err"
    re_base = init_git_repo(re_dir / "workspace")
    (re_dir / "base_commit.txt").write_text(re_base + "\n", encoding="utf-8", newline="\n")
    write_json(re_dir / "job_spec.json", {"job_id": "re1", "attempt_id": "att99999", "permission_mode": "coding"})
    events_order: list[str] = []
    orig_pack = remote_entry._pack_pull_archive
    orig_popen = subprocess.Popen

    class _FakeChild:
        def wait(self, timeout: float | None = None) -> int:
            write_json(re_dir / "result.json", {"job_id": "re1", "status": "ok", "patch_path": None})
            return 0

        def poll(self) -> int | None:
            return 0

    def _spy_pack(jdir: Path) -> Path:
        assert (jdir / "job.pid").is_file()
        events_order.append("pack")
        return orig_pack(jdir)

    with monkeypatch.context() as mp:
        mp.setattr(remote_entry, "__file__", str(re_dir / "remote_entry.py"))
        mp.setattr(
            remote_entry.subprocess, "Popen",
            lambda cmd, *a, **kw: _FakeChild() if isinstance(cmd, list) and "_remote-exec" in cmd else orig_popen(cmd, *a, **kw),
        )
        mp.setattr(remote_entry, "export_git_patch", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("diff exploded")))
        mp.setattr(remote_entry, "_pack_pull_archive", _spy_pack)
        rc_re = remote_entry.main()
    assert rc_re == 1 and events_order == ["pack"] and not (re_dir / "job.pid").exists()
    res_re = json.loads((re_dir / "result.json").read_text(encoding="utf-8"))
    assert res_re["status"] == "error" and res_re["error_kind"] == "patch_export_error"
    assert res_re["attempt_id"] == "att99999"


def test_export_git_patch_hostile_config_no_index_worktree_and_revert(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    init_git_repo(repo, initial_file="keep.txt", content="base\n", commit_message="base")
    (repo / "rm_cached.txt").write_text("to-remove\n", encoding="utf-8", newline="\n")
    run_git(repo, "add", "rm_cached.txt")
    run_git(repo, "commit", "-q", "--no-gpg-sign", "-m", "add rm_cached")
    base_sha = run_git(repo, "rev-parse", "HEAD").stdout.strip()

    for key, val in (
        ("diff.noprefix", "true"),
        ("diff.mnemonicPrefix", "true"),
        ("diff.relative", "true"),
        ("core.quotepath", "true"),
        ("color.ui", "always"),
        ("diff.external", "false"),
        ("diff.evil.textconv", "false"),
    ):
        run_git(repo, "config", key, val)
    (repo / ".gitattributes").write_text("*.txt diff=evil\n", encoding="utf-8", newline="\n")

    (repo / "keep.txt").write_text("modified\n", encoding="utf-8", newline="\n")
    run_git(repo, "rm", "-q", "rm_cached.txt")
    cjk_name, glob_name = "测试.txt", "a[1].txt"
    (repo / cjk_name).write_text("cjk\n", encoding="utf-8", newline="\n")
    (repo / glob_name).write_text("glob\n", encoding="utf-8", newline="\n")

    live_idx = repo / ".git" / "index"
    idx_hash_before = hashlib.sha256(live_idx.read_bytes()).hexdigest()
    artifacts = tmp_path / "artifacts"
    changed_any, patch_rel, changed_files = remote_entry.export_git_patch(repo, artifacts, base_sha)
    assert hashlib.sha256(live_idx.read_bytes()).hexdigest() == idx_hash_before
    assert changed_any is True and patch_rel == "artifacts/remote.patch"
    assert {"rm_cached.txt", cjk_name, glob_name}.issubset(changed_files)
    assert all("cw_git_idx_" not in f for f in changed_files)

    patch_path = artifacts / "remote.patch"
    patch_text = patch_path.read_text(encoding="utf-8")
    assert "deleted file mode" in patch_text and "a/rm_cached.txt" in patch_text and "cw_git_idx_" not in patch_text

    wt_repo = tmp_path / "wt_rm_cached"
    wt_base = init_git_repo(wt_repo, initial_file="still_here.txt", content="same\n")
    run_git(wt_repo, "rm", "--cached", "-q", "still_here.txt")
    assert remote_entry.export_git_patch(wt_repo, tmp_path / "wt_art", wt_base) == (False, None, [])

    clean_clone = tmp_path / "clean_apply"
    run_git(tmp_path, "clone", "-q", str(repo), str(clean_clone))
    run_git(clean_clone, "checkout", "-q", base_sha)
    apply_check = run_git(clean_clone, "apply", "--check", str(patch_path), check=False)
    assert apply_check.returncode == 0, apply_check.stderr

    live_idx.unlink()
    no_idx_any, no_idx_rel, no_idx_changed = remote_entry.export_git_patch(
        repo, artifacts, base_sha, patch_name="no_idx.patch"
    )
    assert no_idx_any is True and no_idx_rel == "artifacts/no_idx.patch" and "keep.txt" in no_idx_changed
    assert not live_idx.exists()

    wt_dir = tmp_path / "linked_wt"
    run_git(repo, "worktree", "add", "-q", "-b", "wt-branch", str(wt_dir), base_sha)
    try:
        assert (wt_dir / ".git").is_file()
        assert remote_entry._git_local_head_sha(wt_dir) == base_sha
        (wt_dir / "keep.txt").write_text("wt-mod\n", encoding="utf-8", newline="\n")
        wt_idx_proc = run_git(wt_dir, "rev-parse", "--git-path", "index").stdout.strip()
        wt_idx = Path(wt_idx_proc) if Path(wt_idx_proc).is_absolute() else (wt_dir / wt_idx_proc)
        wt_idx_before = hashlib.sha256(wt_idx.read_bytes()).hexdigest()
        wt_any, wt_patch_rel, wt_changed = remote_entry.export_git_patch(
            wt_dir, artifacts, base_sha, patch_name="wt.patch"
        )
        assert hashlib.sha256(wt_idx.read_bytes()).hexdigest() == wt_idx_before
        assert wt_any is True and wt_patch_rel == "artifacts/wt.patch" and "keep.txt" in wt_changed
    finally:
        run_git(repo, "worktree", "remove", "--force", str(wt_dir), check=False)

    rev_repo = tmp_path / "rev_repo"
    c1 = init_git_repo(rev_repo, initial_file="x.txt", content="v1\n", commit_message="c1")
    for msg, body in (("c2", "v2\n"), ("c3", "v1\n")):
        (rev_repo / "x.txt").write_text(body, encoding="utf-8", newline="\n")
        run_git(rev_repo, "add", ".")
        run_git(rev_repo, "commit", "-q", "--no-gpg-sign", "-m", msg)
    stale_patch = artifacts / "rev.patch"
    stale_patch.write_text("stale\n", encoding="utf-8", newline="\n")
    assert remote_entry.export_git_patch(rev_repo, artifacts, c1, patch_name="rev.patch") == (False, None, [])
    assert not stale_patch.exists()


def test_git_local_head_sha_init_baseline_and_streaming_patch_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = tmp_path / "outer"
    outer_sha = init_git_repo(outer)
    assert remote_entry._git_local_head_sha(outer) == outer_sha

    missing_nested = outer / "nested_no_git"
    missing_nested.mkdir()
    assert remote_entry._git_local_head_sha(missing_nested) is None

    corrupt_nested = outer / "nested_corrupt_git"
    (corrupt_nested / ".git").mkdir(parents=True)
    assert remote_entry._git_local_head_sha(corrupt_nested) is None

    unborn_ws = tmp_path / "unborn_ws"
    unborn_ws.mkdir()
    run_git(unborn_ws, "init", "-q")
    assert remote_entry._git_local_head_sha(unborn_ws) is None

    hooks_dir = tmp_path / "hooks"
    hooks_dir.mkdir()
    pre_commit = hooks_dir / "pre-commit"
    pre_commit.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8", newline="\n")
    pre_commit.chmod(0o755)
    bl_job = tmp_path / "bl_job"
    bl_ws = bl_job / "workspace"
    bl_ws.mkdir(parents=True)
    (bl_ws / ".gitignore").write_text("ignored.dat\n", encoding="utf-8", newline="\n")
    (bl_ws / "ignored.dat").write_text("must-be-tracked\n", encoding="utf-8", newline="\n")
    with monkeypatch.context() as mp:
        mp.setenv("GIT_CONFIG_COUNT", "1")
        mp.setenv("GIT_CONFIG_KEY_0", "core.hooksPath")
        mp.setenv("GIT_CONFIG_VALUE_0", hooks_dir.as_posix())
        bl_sha = remote_entry._init_baseline(bl_ws, bl_job)
    assert len(bl_sha) == 40
    assert "ignored.dat" in run_git(bl_ws, "ls-files").stdout.splitlines()

    jdir_unborn = tmp_path / "job_unborn"
    ws_unborn = jdir_unborn / "workspace"
    ws_unborn.mkdir(parents=True)
    (ws_unborn / "hello.txt").write_text("hi\n", encoding="utf-8", newline="\n")
    run_git(ws_unborn, "init", "-q")
    (jdir_unborn / "base_commit.txt").write_text("HEAD\n", encoding="utf-8", newline="\n")
    new_sha = remote_entry._init_baseline(ws_unborn, jdir_unborn)
    assert len(new_sha) == 40 and all(ch in "0123456789abcdef" for ch in new_sha)
    assert (jdir_unborn / "base_commit.txt").read_text(encoding="utf-8").strip() == new_sha
    (jdir_unborn / "base_commit.txt").write_text("0" * 40 + "\n", encoding="utf-8", newline="\n")
    assert remote_entry._init_baseline(ws_unborn, jdir_unborn) == new_sha
    assert (jdir_unborn / "base_commit.txt").read_text(encoding="utf-8").strip() == new_sha

    with pytest.raises(RuntimeError, match="no valid local git HEAD"):
        remote_entry.export_git_patch(missing_nested, tmp_path / "art_miss", outer_sha)
    with pytest.raises(RuntimeError, match="no valid local git HEAD"):
        remote_entry.export_git_patch(corrupt_nested, tmp_path / "art_corr", outer_sha)

    clean_art = tmp_path / "clean_art"
    assert remote_entry.export_git_patch(ws_unborn, clean_art, new_sha)[:2] == (False, None)
    assert not clean_art.exists()

    (ws_unborn / "big.txt").write_text("X" * 4096, encoding="utf-8", newline="\n")
    cap_art = tmp_path / "cap_art"
    with pytest.raises(RuntimeError, match="exceeds 128 bytes"):
        remote_entry.export_git_patch(ws_unborn, cap_art, new_sha, max_bytes=128)
    assert not (cap_art / "remote.patch").exists()
    assert not cap_art.exists() or list(cap_art.iterdir()) == []


def test_detach_protocol_ready_crash_drop_cancel_and_pack_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sig_job = tmp_path / "sig_job"
    write_json(sig_job / "job_spec.json", {"job_id": "sig_job", "permission_mode": "read_only"})
    spawned = {"called": False}

    def _cancel_in_baseline(_ws: Path, _jd: Path) -> str:
        remote_entry._CANCELLED_SIG = 15
        return "0" * 40

    def _forbid_popen(*_a: Any, **_kw: Any) -> Any:
        spawned["called"] = True
        raise AssertionError("Popen must not be called when _CANCELLED_SIG is set")

    with monkeypatch.context() as mp:
        mp.setattr(remote_entry, "_CANCELLED_SIG", None)
        mp.setattr(remote_entry, "__file__", str(sig_job / "remote_entry.py"))
        mp.setattr(remote_entry, "_init_baseline", _cancel_in_baseline)
        mp.setattr(remote_entry.subprocess, "Popen", _forbid_popen)
        mp.setattr(remote_entry.signal, "signal", lambda *_a, **_kw: None)
        assert remote_entry.main([]) == 128 + 15
    assert spawned["called"] is False

    entry_src = Path(remote_entry.__file__).resolve()
    d_fast = tmp_path / "detach_fast"
    d_fast.mkdir()
    shutil.copy2(entry_src, d_fast / "remote_entry.py")
    write_json(d_fast / "job_spec.json", {"job_id": "dfast", "permission_mode": "read_only"})
    p_fast = subprocess.run(
        [sys.executable, str(d_fast / "remote_entry.py"), "--detach"],
        capture_output=True, text=True, timeout=15,
    )
    assert p_fast.returncode == 0
    deadline = time.monotonic() + 10.0
    while (d_fast / "job.pid").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not (d_fast / "job.pid").exists() and (d_fast / "entry.log").exists()

    d_crash = tmp_path / "detach_crash"
    d_crash.mkdir()
    (d_crash / "remote_entry.py").write_text(
        "import sys\nsys.stderr.write('boom-early\\n')\nsys.exit(42)\n", encoding="utf-8", newline="\n"
    )
    crash_driver = tmp_path / "crash_driver.py"
    crash_driver.write_text(
        f"import sys; sys.path.insert(0, {str(entry_src.parent)!r})\n"
        f"import remote_entry\n"
        f"remote_entry.__file__ = {str(d_crash / 'remote_entry.py')!r}\n"
        f"raise SystemExit(remote_entry.main(['--detach']))\n",
        encoding="utf-8", newline="\n",
    )
    p_crash = subprocess.run([sys.executable, str(crash_driver)], capture_output=True, text=True, timeout=15)
    assert p_crash.returncode == 42 and "boom-early" in p_crash.stderr

    d_drop = tmp_path / "detach_drop"
    d_drop.mkdir()
    shutil.copy2(entry_src, d_drop / "remote_entry.py")
    (d_drop / ".api_key").write_text("secret-untouched\n", encoding="utf-8")
    write_json(d_drop / "job_spec.json", {"job_id": "ddrop", "permission_mode": "read_only"})
    drop_proc = subprocess.Popen(
        [sys.executable, str(d_drop / "remote_entry.py"), "--detached-child"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert drop_proc.stdout is not None and drop_proc.stderr is not None
    drop_proc.stdout.close()
    drop_proc.wait(timeout=15)
    drop_proc.stderr.close()
    assert drop_proc.returncode in (99, 120)
    assert not (d_drop / "job.pid").exists() and (d_drop / ".api_key").is_file()

    d_pack = tmp_path / "detach_pack_fail"
    write_json(d_pack / "job_spec.json", {"job_id": "dpack", "permission_mode": "read_only"})

    class _OkChild:
        def wait(self, timeout: float | None = None) -> int:
            return 0

        def poll(self) -> int:
            return 0

    orig_popen = subprocess.Popen
    with monkeypatch.context() as mp:
        mp.setattr(remote_entry, "__file__", str(d_pack / "remote_entry.py"))
        mp.setattr(remote_entry, "_pack_pull_archive", lambda _jd: (_ for _ in ()).throw(RuntimeError("disk full")))
        mp.setattr(
            remote_entry.subprocess, "Popen",
            lambda cmd, *a, **kw: _OkChild() if isinstance(cmd, list) and "_remote-exec" in cmd else orig_popen(cmd, *a, **kw),
        )
        mp.setattr(sys, "argv", ["pytest", "-k", "something", "--verbose"])
        rc_pack = remote_entry.main()
    assert rc_pack == 0 and not (d_pack / "job.pid").exists()


def test_reparse_and_junction_baseline_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert remote_entry._is_link_or_reparse(tmp_path / "does_not_exist") is False
    normal_file = tmp_path / "normal.txt"
    normal_file.write_text("ok\n", encoding="utf-8", newline="\n")
    assert remote_entry._is_link_or_reparse(normal_file) is False

    if os.name == "nt":
        orig_lstat = os.lstat

        def _fake_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
            if os.fspath(path) == str(normal_file):
                return SimpleNamespace(st_mode=0o100666, st_reparse_tag=0x9000301A, st_file_attributes=0x400)
            return orig_lstat(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", _fake_lstat)
        assert remote_entry._is_link_or_reparse(normal_file) is False
        monkeypatch.setattr(os, "lstat", orig_lstat)

        ext_repo = tmp_path / "ext_repo"
        init_git_repo(ext_repo, initial_file="secret.txt", content="do-not-delete\n", commit_message="ext")
        secret_file = ext_repo / "secret.txt"

        live_junc = tmp_path / "live_junc"
        dangling_target = tmp_path / "gone_target"
        dangling_target.mkdir()
        dangling_junc = tmp_path / "dangling_junc"
        _create_win_junction(live_junc, ext_repo)
        _create_win_junction(dangling_junc, dangling_target)
        os.rmdir(dangling_target)
        try:
            assert remote_entry._is_link_or_reparse(live_junc) is True
            assert remote_entry._is_link_or_reparse(dangling_junc) is True

            j_job = tmp_path / "j_job"
            j_ws = j_job / "workspace"
            j_ws.mkdir(parents=True)
            j_dot_git = j_ws / ".git"
            _create_win_junction(j_dot_git, ext_repo / ".git")
            try:
                assert remote_entry._git_local_head_sha(j_ws) is None
                assert len(remote_entry._init_baseline(j_ws, j_job)) == 40
                assert secret_file.read_text(encoding="utf-8") == "do-not-delete\n"
                assert (ext_repo / ".git" / "HEAD").is_file()
            finally:
                if os.path.lexists(j_dot_git) and remote_entry._is_link_or_reparse(j_dot_git):
                    _remove_win_junction(j_dot_git)

            dj_job = tmp_path / "dj_job"
            dj_ws = dj_job / "workspace"
            dj_ws.mkdir(parents=True)
            dj_target = tmp_path / "dj_gone_git"
            dj_target.mkdir()
            dj_dot_git = dj_ws / ".git"
            _create_win_junction(dj_dot_git, dj_target)
            os.rmdir(dj_target)
            try:
                assert remote_entry._git_local_head_sha(dj_ws) is None
                assert len(remote_entry._init_baseline(dj_ws, dj_job)) == 40
            finally:
                if os.path.lexists(dj_dot_git) and remote_entry._is_link_or_reparse(dj_dot_git):
                    _remove_win_junction(dj_dot_git)
        finally:
            _remove_win_junction(live_junc)
            _remove_win_junction(dangling_junc)


def test_subreaper_proc_stat_and_sweep_anti_suicide(monkeypatch: pytest.MonkeyPatch) -> None:
    assert remote_entry._parse_proc_stat("42 (python3) S 10 20 10 0 -1") == ("S", 10, 20)
    assert remote_entry._parse_proc_stat("42 (my (weird) proc) R 10 99 10 0 -1") == ("R", 10, 99)
    assert remote_entry._parse_proc_stat("43 (dead) Z 10 20") == ("Z", 10, 20)
    for bad in ("", "42 python3 S 10 20", "42 (no space)S 10 20", "42 (short) S 10", "42 (bad) S xx 20"):
        assert remote_entry._parse_proc_stat(bad) is None

    for plat in ("win32", "darwin"):
        with monkeypatch.context() as mp:
            mp.setattr(remote_entry.sys, "platform", plat)
            assert remote_entry._enable_child_subreaper() is False

    round_idx = 0
    kill_calls: list[tuple[int, int]] = []
    reap_events: list[int] = []
    round1_stats = {
        "/proc/100/stat": "100 (entry) S 1 100 100 0 -1",
        "/proc/101/stat": "101 (setsid-child) S 100 200 200 0 -1",
        "/proc/102/stat": "102 (same pgid (x)) S 100 100 100 0 -1",
        "/proc/103/stat": "103 (pgid-one) S 100 1 1 0 -1",
        "/proc/104/stat": "104 (zombie) Z 100 300 300 0 -1",
        "/proc/105/stat": "105 (dead) X 100 400 400 0 -1",
        "/proc/106/stat": "106 (other) S 999 500 500 0 -1",
    }
    real_open, real_isdir = builtins.open, os.path.isdir
    sigkill = getattr(signal, "SIGKILL", 9)

    def _fake_waitpid(_pid: int, _opts: int) -> tuple[int, int]:
        nonlocal round_idx
        if round_idx == 0 and not reap_events:
            reap_events.append(101)
            return (101, 0)
        round_idx += 1
        raise ChildProcessError

    with monkeypatch.context() as mp:
        mp.setattr(remote_entry.sys, "platform", "linux")
        mp.setattr(remote_entry.os.path, "isdir", lambda p: True if str(p) == "/proc" else real_isdir(p))
        mp.setattr(
            remote_entry.os, "listdir",
            lambda p: (
                ["100", "101", "102", "103", "104", "105", "106", "self"]
                if round_idx == 0 else ["100", "106", "self"]
            ),
        )
        mp.setattr(remote_entry.os, "getpid", lambda: 100)
        mp.setattr(remote_entry.os, "getpgrp", lambda: 100, raising=False)
        mp.setattr(remote_entry.os, "kill", lambda pid, sig: kill_calls.append((pid, sig)))
        mp.setattr(remote_entry.os, "waitpid", _fake_waitpid, raising=False)
        mp.setattr(remote_entry.os, "WNOHANG", 1, raising=False)
        mp.setattr(remote_entry.signal, "SIGKILL", sigkill, raising=False)
        mp.setattr(remote_entry.time, "sleep", lambda _s: None)
        mp.setattr(builtins, "open", lambda path, *a, **kw: io.StringIO(round1_stats[str(path)]) if str(path).startswith("/proc/") else real_open(path, *a, **kw))
        killed = remote_entry._sweep_reparented_children()

    assert killed == 3
    for target in (-200, 101, 102, 103):
        assert (target, sigkill) in kill_calls
    for untouched in (-100, -1, 100, 104, 105, 106, -300, -400, -500):
        assert (untouched, sigkill) not in kill_calls


def test_main_subreaper_lifecycle_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for mode in ("normal", "cancelled"):
        events: list[str] = []
        jdir = tmp_path / f"re_order_{mode}"
        (jdir / "workspace").mkdir(parents=True)
        write_json(
            jdir / "job_spec.json",
            {"job_id": f"j_{mode}", "attempt_id": "a1", "mechanism": "subagent", "permission_mode": "coding"},
        )

        class _OrderChild:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                events.append("spawn")
                self._waits = 0

            def poll(self) -> int | None:
                return 0 if mode == "normal" and self._waits > 0 else None

            def terminate(self) -> None:
                events.append("terminate")

            def wait(self, timeout: float | None = None) -> int:
                self._waits += 1
                if mode == "cancelled" and self._waits == 1 and timeout is not None:
                    remote_entry._CANCELLED_SIG = signal.SIGTERM
                    raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
                return -15 if mode == "cancelled" else 0

        with monkeypatch.context() as mp:
            mp.setattr(remote_entry, "_CANCELLED_SIG", None)
            mp.setattr(remote_entry, "__file__", str(jdir / "remote_entry.py"))
            mp.setattr(remote_entry, "_init_baseline", lambda _ws, _jd: "deadbeef")
            mp.setattr(remote_entry, "_enable_child_subreaper", lambda: (events.append("enable_subreaper"), True)[1])
            mp.setattr(remote_entry, "_sweep_reparented_children", lambda **_kw: (events.append("sweep"), 0)[1])
            mp.setattr(
                remote_entry, "export_git_patch",
                lambda *_a, **_kw: (events.append("export_patch"), (False, None, []))[1],
            )
            mp.setattr(remote_entry, "_pack_pull_archive", lambda _jd: _jd / "artifacts_pull.tar.gz")
            mp.setattr(remote_entry.subprocess, "Popen", _OrderChild)
            rc = remote_entry.main([])

        assert events.index("enable_subreaper") < events.index("spawn"), (mode, events)
        assert events.index("spawn") < events.index("sweep"), (mode, events)
        assert events.index("sweep") < events.index("export_patch"), (mode, events)
        assert rc == (0 if mode == "normal" else 128 + signal.SIGTERM)


def test_export_git_patch_two_pass_adversarial_and_clean_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "adv_repo"
    init_git_repo(repo, initial_file="base.txt", content="base\n")
    (repo / ".gitignore").write_text("*.ign\n", encoding="utf-8", newline="\n")
    (repo / "rm_recreate.txt").write_text("orig\n", encoding="utf-8", newline="\n")
    (repo / "swap_file").write_text("was-file\n", encoding="utf-8", newline="\n")
    (repo / "swap_dir").mkdir()
    (repo / "swap_dir" / "inner.txt").write_text("was-dir\n", encoding="utf-8", newline="\n")
    run_git(repo, "add", ".gitignore", "rm_recreate.txt", "swap_file", "swap_dir/inner.txt")
    run_git(repo, "commit", "-q", "--no-gpg-sign", "-m", "setup")
    base_sha = run_git(repo, "rev-parse", "HEAD").stdout.strip()

    for name, body in (("kept.ign", "kept-v1\n"), ("gone.ign", "gone-v1\n"), ("dir_repl.ign", "file-v1\n"), ("orig.ign", "moved-v1\n")):
        (repo / name).write_text(body, encoding="utf-8", newline="\n")
    run_git(repo, "add", "-f", "kept.ign", "gone.ign", "dir_repl.ign", "orig.ign")
    run_git(repo, "commit", "-q", "--no-gpg-sign", "-m", "add ignored")

    (repo / "kept.ign").write_text("kept-v2\n", encoding="utf-8", newline="\n")
    (repo / "gone.ign").unlink()
    (repo / "dir_repl.ign").unlink()
    (repo / "dir_repl.ign").mkdir()
    (repo / "dir_repl.ign" / "nested.ign").write_text("should-not-leak\n", encoding="utf-8", newline="\n")
    run_git(repo, "mv", "-f", "orig.ign", "moved.ign")
    run_git(repo, "commit", "-q", "--no-gpg-sign", "-m", "rename ignored")

    run_git(repo, "rm", "-q", "rm_recreate.txt")
    (repo / "rm_recreate.txt").write_text("recreated\n", encoding="utf-8", newline="\n")
    (repo / "swap_file").unlink()
    (repo / "swap_file").mkdir()
    (repo / "swap_file" / "child.txt").write_text("now-dir\n", encoding="utf-8", newline="\n")
    shutil.rmtree(repo / "swap_dir")
    (repo / "swap_dir").write_text("now-file\n", encoding="utf-8", newline="\n")
    (repo / "untracked_secret.ign").write_text("must-ignore\n", encoding="utf-8", newline="\n")

    poison_dir = tmp_path / "poison_git"
    poison_dir.mkdir()
    poison_idx = tmp_path / "poison.idx"
    poison_idx.write_bytes(b"corrupt")
    with monkeypatch.context() as mp:
        mp.setenv("GIT_DIR", str(poison_dir))
        mp.setenv("GIT_INDEX_FILE", str(poison_idx))
        mp.setenv("GIT_WORK_TREE", str(tmp_path))
        changed_any, patch_rel, changed = remote_entry.export_git_patch(repo, tmp_path / "adv_art", base_sha)

    assert changed_any is True and patch_rel == "artifacts/remote.patch"
    assert {"kept.ign", "moved.ign", "rm_recreate.txt", "swap_file/child.txt", "swap_dir"}.issubset(changed)
    assert "gone.ign" not in changed and "untracked_secret.ign" not in changed
    assert not any("nested.ign" in c for c in changed)

    clean_clone = tmp_path / "adv_clean"
    run_git(tmp_path, "clone", "-q", str(repo), str(clean_clone))
    run_git(clean_clone, "checkout", "-q", base_sha)
    chk = run_git(clean_clone, "apply", "--check", str(tmp_path / "adv_art" / "remote.patch"), check=False)
    assert chk.returncode == 0, chk.stderr


def test_remote_entry_dup_archive_case_collision_and_detach_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dup_tar = write_tar_gz(tmp_path / "dup.tar.gz", [("a.txt", b"1"), ("a.txt", b"2")])
    with pytest.raises(ValueError, match="Duplicate"):
        remote_entry.extract_archive_safely(dup_tar, tmp_path / "dest_dup")

    darwin_tar = write_tar_gz(tmp_path / "darwin.tar.gz", [("dir", b"file"), ("Dir/a.txt", b"x")])
    with monkeypatch.context() as mp:
        mp.setattr(remote_entry.sys, "platform", "darwin")
        with pytest.raises(ValueError, match="collision"):
            remote_entry.extract_archive_safely(darwin_tar, tmp_path / "dest_darwin")

    linux_tar = write_tar_gz(tmp_path / "linux.tar.gz", [("dir", b"file"), ("Dir/a.txt", b"x")])
    with monkeypatch.context() as mp:
        mp.setattr(remote_entry.sys, "platform", "linux")
        mp.setattr(remote_entry.os.path, "normcase", lambda p: p)
        if os.name != "nt":
            assert sorted(remote_entry.extract_archive_safely(linux_tar, tmp_path / "dest_linux")) == ["Dir/a.txt", "dir"]

    killed: list[str] = []
    waited: list[float | None] = []
    closed: list[str] = []

    class _HungPipe:
        def __init__(self, name: str) -> None:
            self.name = name

        def readline(self, _size: int = -1) -> bytes:
            time.sleep(2.0)
            return b""

        def read(self) -> bytes:
            return b""

        def close(self) -> None:
            closed.append(self.name)

    class _HungProc:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.stdout = _HungPipe("stdout")
            self.stderr = _HungPipe("stderr")
            self.returncode: int | None = None

        def kill(self) -> None:
            killed.append("kill")
            self.returncode = -9

        def wait(self, timeout: float | None = None) -> int:
            waited.append(timeout)
            return -9

    stderr_buf = io.StringIO()
    with monkeypatch.context() as mp:
        mp.setattr(remote_entry, "_DETACH_READY_TIMEOUT_S", 0.05)
        mp.setattr(remote_entry.subprocess, "Popen", _HungProc)
        mp.setattr(remote_entry.sys, "stderr", stderr_buf)
        rc = remote_entry.main(["--detach"])
    assert rc == 1 and killed == ["kill"] and waited == [5.0]
    assert set(closed) == {"stdout", "stderr"} and "READY" in stderr_buf.getvalue()
