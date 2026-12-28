"""Shared pytest fixtures isolating colab-worker persistence away from the user's home."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_colab_worker_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLAB_WORKER_HOME", str(tmp_path / ".colab-worker-test"))
