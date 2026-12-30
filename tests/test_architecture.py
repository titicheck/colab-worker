"""Architecture boundary tests (unidirectional imports and two-tier PermissionMode)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from colab_worker.core.tools import ALL_PERMISSION_MODES, ToolRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_unidirectional_import_boundaries_and_two_tier_permission_mode() -> None:
    assert ALL_PERMISSION_MODES == frozenset({"read_only", "coding"})
    with pytest.raises(ValueError, match="verify"):
        ToolRegistry(permission_mode="verify")  # type: ignore[arg-type]

    ops_dir = REPO_ROOT / "src" / "colab_worker" / "ops"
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

    core_dir = REPO_ROOT / "src" / "colab_worker" / "core"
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
