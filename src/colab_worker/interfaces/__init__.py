"""Layer 4 thin multi-client interfaces over colab_worker.mechanisms."""

from colab_worker.interfaces.cli import (
    build_parser,
    compute_compile_cache_key,
    main,
)

__all__ = [
    "build_parser",
    "compute_compile_cache_key",
    "main",
]
