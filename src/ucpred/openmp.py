"""Guard against two OpenMP runtimes in one process on macOS.

LightGBM and XGBoost link Homebrew's ``libomp`` while torch bundles its own copy. When both are
loaded, XGBoost deadlocks or aborts ("OMP: System error #22") if torch came first, and torch
segfaults in multi-threaded ops if the Homebrew copy came first. The fix is a single runtime:
``.env`` points ``DYLD_LIBRARY_PATH`` at torch's ``lib`` directory, so every library resolves
``@rpath/libomp.dylib`` to torch's copy. dyld only reads the variable at process start, so it
must be set by the launcher (``uv run --env-file .env``), not from Python.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def torch_lib_dir() -> Path:
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("torch is not installed")
    return Path(spec.submodule_search_locations[0]).resolve() / "lib"


def require_single_runtime() -> None:
    """Raise before torch is imported on macOS unless all libraries share torch's libomp."""
    if sys.platform != "darwin":
        return
    paths = {Path(p).resolve() for p in os.environ.get("DYLD_LIBRARY_PATH", "").split(os.pathsep) if p}
    if torch_lib_dir() not in paths:
        raise RuntimeError(
            "torch and LightGBM/XGBoost would load two OpenMP runtimes and crash. "
            "Start the process with `uv run --env-file .env ...` (see ucpred/openmp.py)."
        )
