"""Keep ORT and optional context policy out of shipped NXRT dependency trees."""

import json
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
CONTEXT_POLICY = "nxrt-context-compaction"
REFERENCE_ONLY = {"nxrt-ort-sys", "nxrt-ort", "nxrt-ort-testkit"}


def check_workspace_manifests():
    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--locked", "--format-version", "1"]
        )
    )
    defaults = set(metadata["workspace_default_members"])
    if any(p["id"] in defaults and p["name"] == CONTEXT_POLICY for p in metadata["packages"]):
        raise SystemExit(f"Keep {CONTEXT_POLICY} out of default-members")
    if any(p["id"] in defaults and p["name"] in REFERENCE_ONLY for p in metadata["packages"]):
        raise SystemExit("Keep ORT reference packages out of default-members")
    abi = next(p for p in metadata["packages"] if p["name"] == "nxrt-api")
    if abi["dependencies"] or any("custom-build" in t["kind"] for t in abi["targets"]):
        raise SystemExit("Keep nxrt-api dependency-free and move ABI tooling to nxrt-ort-sys examples")


def check(label, *features):
    command = ["cargo", "tree", "--locked", "--edges", "normal,build"]
    command.extend(("--prefix", "none", "--format", "{p} [{f}]"))
    for product in PRODUCTS:
        command.extend(("-p", product))
    output = subprocess.check_output([*command, *features], text=True)
    packages = {line.split()[0] for line in output.splitlines() if line.strip()}
    if missing := set(PRODUCTS) - packages:
        raise SystemExit(f"{label} missing product roots {sorted(missing)}")
    if CONTEXT_POLICY in packages:
        raise SystemExit(f"{label} links {CONTEXT_POLICY}. Supply context policy from the application")
    if leaked := packages & REFERENCE_ONLY:
        raise SystemExit(f"{label} links reference dependencies {sorted(leaked)}")
    print(f"{label} verified {len(PRODUCTS)} product roots")


if __name__ == "__main__":
    check_workspace_manifests()
    check("default")
    check("minimal", "--no-default-features")
    check("CUDA", "--features", "nxrt-engine/native-cuda,nxrt-python/cuda,nxrt/cuda")
