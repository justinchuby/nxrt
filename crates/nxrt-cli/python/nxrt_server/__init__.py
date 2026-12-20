"""Native CLI entry point with optional MLX plugin discovery."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

def _package_directory(name: str) -> Path | None:
    """Locate a top-level package without executing its initialization code."""
    specification = importlib.util.find_spec(name)
    if specification is None or specification.origin is None:
        return None
    return Path(specification.origin).resolve().parent


def _configure_optional_libraries() -> None:
    """Locate the optional plugin without importing it."""
    if sys.platform == "darwin" and not os.environ.get("ONNX_GENAI_METAL_EP_LIB"):
        package = _package_directory("onnxruntime_ep_mlx")
        if package is not None:
            library = package / "libonnxruntime_mlx_ep.dylib"
            if library.is_file():
                os.environ["ONNX_GENAI_METAL_EP_LIB"] = str(library)


def main() -> int:
    """Dispatch to the compiled CLI; Native does not require an ORT install."""
    _configure_optional_libraries()
    from ._nxrt_server import _run_cli

    return _run_cli(sys.argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
