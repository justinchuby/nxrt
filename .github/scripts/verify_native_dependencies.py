"""Keep ORT execution out of shipped NXRT dependency trees."""

import subprocess

PRODUCTS = (
    "nxrt",
    "nxrt-engine",
    "nxrt-serving",
    "nxrt-server",
    "nxrt-cli",
    "nxrt-capi",
    "nxrt-genai-capi",
    "nxrt-python",
)
# ABI declarations in nxrt-ort-sys are needed to host existing EP plugins.
REFERENCE_ONLY = {"nxrt-ort", "nxrt-ort-testkit"}


def check(label, *features):
    command = ["cargo", "tree", "--locked", "--edges", "normal,build"]
    command.extend(("--prefix", "none", "--format", "{p} [{f}]"))
    for product in PRODUCTS:
        command.extend(("-p", product))
    output = subprocess.check_output([*command, *features], text=True)
    packages = {line.split()[0] for line in output.splitlines() if line.strip()}
    for line in output.splitlines():
        if line.startswith("nxrt-ort-sys ") and "reference-runtime" in line.rsplit("[", 1)[-1]:
            raise SystemExit(f"{label} enables ORT discovery via {line}")
    if missing := set(PRODUCTS) - packages:
        raise SystemExit(f"{label} missing product roots {sorted(missing)}")
    if leaked := packages & REFERENCE_ONLY:
        raise SystemExit(f"{label} links reference dependencies {sorted(leaked)}")
    print(f"{label} verified {len(PRODUCTS)} product roots")


if __name__ == "__main__":
    check("default")
    check("minimal", "--no-default-features")
    check("CUDA", "--features", "nxrt-engine/native-cuda,nxrt-python/cuda,nxrt/cuda")
