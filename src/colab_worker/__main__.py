"""Module entry point for ``python -m colab_worker``."""

from __future__ import annotations

import sys

from colab_worker.interfaces.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
