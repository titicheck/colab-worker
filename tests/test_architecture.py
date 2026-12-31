"""Architecture boundary tests (unidirectional imports, private-import guard, and PermissionMode)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from colab_worker.core.tools import ALL_PERMISSION_MODES, ToolRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG_ROOT = REPO_ROOT / "src" / "colab_worker"
LAYER_NAMES = ("ops", "core", "mechanisms", "interfaces")


def _module_name_for_file(py_file: Path) -> str:
    rel = py_file.relative_to(REPO_ROOT / "src").with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _layer_of_module(mod_name: str) -> str | None:
    parts = mod_name.split(".")
    if len(parts) >= 2 and parts[0] == "colab_worker" and parts[1] in LAYER_NAMES:
        return parts[1]
    return None


def _resolve_import_from_target(py_file: Path, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module
    cur_mod = _module_name_for_file(py_file)
    cur_pkg_parts = cur_mod.split(".") if py_file.name == "__init__.py" else cur_mod.split(".")[:-1]
    up = node.level - 1
    if up > len(cur_pkg_parts):
        return None
    base_parts = cur_pkg_parts[: len(cur_pkg_parts) - up]
    if node.module:
        return ".".join([*base_parts, node.module])
    return ".".join(base_parts)


def test_unidirectional_import_boundaries_and_two_tier_permission_mode() -> None:
    assert ALL_PERMISSION_MODES == frozenset({"read_only", "coding"})
    with pytest.raises(ValueError, match="verify"):
        ToolRegistry(permission_mode="verify")  # type: ignore[arg-type]

    ops_dir = SRC_PKG_ROOT / "ops"
    for py_file in ops_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("colab_worker.core"), py_file
                assert not node.module.startswith("colab_worker.mechanisms"), py_file
                assert not node.module.startswith("colab_worker.interfaces"), py_file
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("colab_worker.core"), py_file
                    assert not alias.name.startswith("colab_worker.mechanisms"), py_file
                    assert not alias.name.startswith("colab_worker.interfaces"), py_file

    core_dir = SRC_PKG_ROOT / "core"
    for py_file in core_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("colab_worker.mechanisms"), py_file
                assert not node.module.startswith("colab_worker.interfaces"), py_file
                assert not node.module.startswith("colab_worker.ops"), py_file
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("colab_worker.mechanisms"), py_file
                    assert not alias.name.startswith("colab_worker.interfaces"), py_file
                    assert not alias.name.startswith("colab_worker.ops"), py_file


def test_no_cross_layer_private_imports() -> None:
    violations: list[str] = []
    for layer in LAYER_NAMES:
        layer_dir = SRC_PKG_ROOT / layer
        if not layer_dir.is_dir():
            continue
        for py_file in sorted(layer_dir.rglob("*.py")):
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        dst_layer = _layer_of_module(alias.name)
                        if dst_layer is None or dst_layer == layer:
                            continue
                        if any(seg.startswith("_") for seg in alias.name.split(".")[2:]):
                            violations.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    target = _resolve_import_from_target(py_file, node)
                    if not target:
                        continue
                    dst_layer = _layer_of_module(target)
                    if dst_layer is None or dst_layer == layer:
                        continue
                    if any(seg.startswith("_") for seg in target.split(".")[2:]):
                        violations.append(f"{rel}:{node.lineno}: from {target} import ...")
                    for alias in node.names:
                        if alias.name.startswith("_"):
                            violations.append(f"{rel}:{node.lineno}: from {target} import {alias.name}")
    assert violations == [], "Cross-layer private imports detected:\n" + "\n".join(violations)
