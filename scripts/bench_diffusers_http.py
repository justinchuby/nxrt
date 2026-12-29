#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pillow", "safetensors"]
# ///
"""Replay fixed noise against one resident local nxrt serve --parallel 1.

scripts/hostlock.sh run --owner bench --reason diffusion -- uv run \
    scripts/bench_diffusers_http.py --port 8080 --prompt "mountain lake" \
    --case 512x512=a.safetensors --case 768x768=b.safetensors

Each file must contain a float32 tensor named noise in the package input layout.
Use a fresh server per placement. First use may hit persistent compiler caches.
"""

import argparse
import base64
import hashlib
import http.client
import io
import json
import math
import statistics
import time
from pathlib import Path


def prepare(case, prompt, negative_prompt, steps, guidance):
    import numpy as np
    from safetensors import safe_open

    size, _, path = case.partition("=")
    width, height = map(int, size.split("x"))
    if min(width, height) <= 0 or not path:
        raise ValueError("expected positive WIDTHxHEIGHT=noise.safetensors")
    with safe_open(path, framework="numpy") as tensors:
        noise = tensors.get_tensor("noise")
    if noise.dtype != "<f4" or not noise.size or not np.isfinite(noise).all():
        raise ValueError(f"{path} requires finite, nonempty float32 noise")
    raw = noise.tobytes()
    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "steps": steps,
        "cfg_scale": guidance,
        "width": width,
        "height": height,
        "application_inputs": {
            "noise": {
                "dtype": "float32",
                "shape": noise.shape,
                "data_b64": base64.b64encode(raw).decode(),
            }
        },
    }
    return (
        (width, height),
        json.dumps(payload).encode(),
        hashlib.sha256(raw).hexdigest(),
    )


def request(port, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        start = time.perf_counter()
        conn.request(
            "POST", "/sdapi/v1/txt2img", body, {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        raw = response.read()
        seconds = time.perf_counter() - start
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw[:512]!r}")
    finally:
        conn.close()
    images = json.loads(raw)["images"]
    if not isinstance(images, list) or len(images) != 1:
        raise ValueError("expected exactly one image")
    return seconds, base64.b64decode(images[0], validate=True)


def pixels(png, size):
    from PIL import Image

    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        if image.size != size:
            raise ValueError(f"expected {size}, got {image.size}")
        return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def replay(port, cases, rounds, output=None):
    if rounds < 2 or not cases or len({size for size, _, _ in cases}) != len(cases):
        raise ValueError("supply distinct sizes and at least two warm rounds")
    # First use and immediate repeat, then revisit each shape in the same process.
    order = [case for case in cases for _ in range(2)] + cases * (rounds - 1)
    samples = []
    results = {}
    for size, body, noise_hash in order:
        key = f"{size[0]}x{size[1]}"
        seconds, png = request(port, body)
        digest = pixels(png, size)
        first = key not in results
        if first:
            results[key] = {
                "noise_sha256": noise_hash,
                "request_sha256": hashlib.sha256(body).hexdigest(),
                "rgba_sha256": digest,
                "first_s": seconds,
                "warm_s": [],
            }
            if output:
                (output / f"{key}.png").write_bytes(png)
        else:
            if digest != results[key]["rgba_sha256"]:
                raise ValueError(
                    f"decoded pixels changed at request {len(samples) + 1} ({key})"
                )
            results[key]["warm_s"].append(seconds)
        samples.append({"size": key, "first": first, "http_s": seconds})
    for result in results.values():
        result["warm_median_s"] = statistics.median(result["warm_s"])
    return {"samples": samples, "sizes": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--case", action="append", required=True, metavar="WxH=FILE")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--output", type=Path, help="new directory for first PNG per size"
    )
    args = parser.parse_args()
    if args.steps < 1 or not math.isfinite(args.guidance):
        parser.error("steps must be positive and guidance finite")
    cases = [
        prepare(case, args.prompt, args.negative_prompt, args.steps, args.guidance)
        for case in args.case
    ]
    if args.output:
        args.output.mkdir(parents=True)
    report = replay(args.port, cases, args.rounds, args.output)
    print(
        json.dumps(dict(steps=args.steps, guidance=args.guidance, **report), indent=2)
    )


if __name__ == "__main__":
    main()
