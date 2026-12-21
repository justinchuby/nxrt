"""Fetch pinned metadata and run the opt-in CPU fixture."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.request

MODEL = (
    "https://huggingface.co/Qwen/Qwen2.5-Omni-3B/raw/"
    "f75b40e3da2003cdd6e1829b1f420ca70797c34e/"
)
PROJECTOR = (
    "https://huggingface.co/ggml-org/Qwen2.5-Omni-3B-GGUF/resolve/"
    "75f1b73b657a50f5092502799457ccb4a4a1f9df/mmproj-Qwen2.5-Omni-3B-f16.gguf"
)
SELECTOR = "qwen2a_encoded_contract::original_qwen2a_encoded_frontend_validates_lengths_and_graph_geometry"
FORWARD_SELECTOR = "qwen2a_encoded_contract::original_qwen2a_encoded_single_window_runs_projector_on_native_cpu"
WEIGHTS_SHA256 = "f6d9276e9fa4f060c7abdbe886786cf31a8911b62770f8a54b7581b7b99fa27e"


def original_weights(path):
    path = path.resolve(strict=True)
    if path.stat().st_size != 2_623_983_328:
        raise RuntimeError(f"{path} does not have the original projector size")
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise RuntimeError(f"{path} does not match the pinned original projector SHA-256")
    return str(path)


def fetch(path, url, expected_sha, limit, content_range=None):
    headers = {"Accept-Encoding": "identity"}
    if content_range:
        headers["Range"] = f"bytes=0-{limit - 1}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=45) as response:
        if content_range and (
            response.status != 206 or response.headers.get("Content-Range") != content_range
        ):
            raise RuntimeError(f"{url} did not return the pinned header range")
        data = response.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != expected_sha:
        raise RuntimeError(f"Unexpected size or SHA-256 for {url}")
    path.write_bytes(data)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projector-weights", type=Path, help="execute on CPU with this local original projector (never downloaded by the runner)")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[4]
    selector = FORWARD_SELECTOR if args.projector_weights else SELECTOR
    with tempfile.TemporaryDirectory(prefix="nxrt-qwen2a-fixture-") as tmp:
        root = Path(tmp)
        env = os.environ.copy()
        env["QWEN2A_PREPROCESSOR_CONFIG"] = fetch(
            root / "preprocessor.json",
            MODEL + "preprocessor_config.json",
            "b47055ce61463ce143e9aab741d55c0aa520801a0a5d63be73c5b17cecb6bc69",
            1 << 20,
        )
        env["QWEN2A_THINKER_CONFIG"] = fetch(
            root / "config.json",
            MODEL + "config.json",
            "20790f362c37a1718a3e764f597ae33dfc20177399762018dffaabf8321d4dd1",
            1 << 20,
        )
        env["QWEN2A_OMNI_MMPROJ"] = original_weights(args.projector_weights) if args.projector_weights else fetch(
            root / "mmproj-header.bin",
            PROJECTOR,
            "d6ecfc43b92ca5c3fb1e0c2a206300ccee08fc2e873afff1a79692c05bc54ddc",
            1 << 19,
            "bytes 0-524287/2623983328",
        )
        result = subprocess.run(
            [
                "cargo", "test", "--locked", "-p", "nxrt-mobius", "--test",
                "gguf_mmproj_multimodal", selector, "--", "--exact", "--ignored", "--show-output",
            ],
            cwd=repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        print(result.stdout, end="")
        result.check_returncode()
        if (
            f"test {selector} ... ok" not in result.stdout
            or "test result: ok. 1 passed;" not in result.stdout
        ):
            raise RuntimeError("The exact ignored fixture did not execute and pass")


if __name__ == "__main__":
    main()
