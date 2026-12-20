"""Keep ORT execution out of shipped NXRT dependency trees."""

import subprocess

PRODUCTS = ("nxrt", "nxrt-engine", "nxrt-serving", "nxrt-server", "nxrt-cli", "nxrt-capi", "nxrt-genai-capi", "nxrt-python")
# ABI declarations in nxrt-ort-sys are needed to host existing EP plugins.
REFERENCE_ONLY = {"nxrt-ort", "nxrt-ort-testkit"}


def check(label, *features):
    command = ["cargo", "tree", "--locked", "--edges", "normal,build", "--prefix", "none"]
    for product in PRODUCTS:
        command.extend(("-p", product))
    output = subprocess.check_output([*command, *features], text=True)
    packages = {line.split()[0] for line in output.splitlines() if line.strip()}
    if missing := set(PRODUCTS) - packages:
        raise SystemExit(f"{label} missing product roots {sorted(missing)}")
    if leaked := packages & REFERENCE_ONLY:
        raise SystemExit(f"{label} links reference dependencies {sorted(leaked)}")
    print(f"{label} verified {len(PRODUCTS)} product roots")


if __name__ == "__main__":
    check("default")
    check("minimal", "--no-default-features")
    check("CUDA", "--features", "nxrt-engine/native-cuda,nxrt-python/cuda,nxrt/cuda")
