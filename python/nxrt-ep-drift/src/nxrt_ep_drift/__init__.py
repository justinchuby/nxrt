"""Locate the bundled Drift EP and register it with ONNX Runtime."""

import sys
from pathlib import Path

_PREFIX = "" if sys.platform == "win32" else "lib"
_SUFFIX = {"win32": ".dll", "darwin": ".dylib", "linux": ".so"}[sys.platform]
_DEFAULT = "metal" if sys.platform == "darwin" else "opencl"
REGISTRATION_NAME = f"ml_drift:{_DEFAULT}"


def get_library_path() -> str:
    """Return the absolute plugin path suitable for a native host."""
    plugin = (
        Path(__file__).resolve().with_name(f"{_PREFIX}nxrt_ep_drift_plugin{_SUFFIX}")
    )
    if not plugin.is_file():
        raise FileNotFoundError(f"Missing {plugin}. Reinstall the nxrt-ep-drift wheel.")
    return str(plugin)


def register(session_options=None, registration_name: str = REGISTRATION_NAME) -> str:
    """Register the backend selected by ml_drift:<backend> and return the plugin path."""
    import onnxruntime as ort

    path = get_library_path()
    host = (
        session_options
        if hasattr(session_options, "register_execution_provider_library")
        else ort
    )
    host.register_execution_provider_library(registration_name, path)
    return path
