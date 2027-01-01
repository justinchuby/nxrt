"""Package the native build-ep output without embedding build-machine paths."""

import shutil
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from package_native import stage  # noqa: E402


ARTIFACTS = Path(__file__).resolve().parents[2] / "drift-artifacts"


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


class Bundle(build_py):
    def run(self):
        super().run()
        prefix, suffix, default = {
            "darwin": ("lib", ".dylib", "metal"),
            "linux": ("lib", ".so", "opencl"),
            "win32": ("", ".dll", "opencl"),
        }[sys.platform]
        plugin = f"{prefix}nxrt_ep_drift{suffix}"
        backend = f"{prefix}nxrt_drift_{default}{suffix}"
        names = [plugin, backend, "ML-Drift-LICENSE"]
        if (
            sys.platform == "linux"
            and (ARTIFACTS / "libnxrt_drift_opengl_es.so").is_file()
        ):
            names.append("libnxrt_drift_opengl_es.so")
        dest = Path(self.build_lib) / "nxrt_ep_drift"
        for name in names:
            path = ARTIFACTS / name
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {path}. Run cargo xtask build-ep drift with --bundle-runtime first."
                )
        for stem in ("nxrt_drift", "nxrt_ep_drift"):
            for old in dest.glob(f"{prefix}{stem}_*{suffix}"):
                if old.name not in names:
                    old.unlink()
        for name in names:
            if name == plugin:
                stage(ARTIFACTS / name, dest / name)
            else:
                shutil.copy2(ARTIFACTS / name, dest / name)
        for notice in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            shutil.copy2(ARTIFACTS.parent / notice, dest / notice)


setup(
    cmdclass={"build_py": Bundle, "bdist_wheel": PlatformWheel},
    distclass=BinaryDistribution,
)
