# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf==0.19.0", "numpy==2.6.0"]
# ///
"""Replay finite FP32 draft activations against a trusted BF16 GGUF matrix.

This is a CPU recall oracle for approximate proposal experiments. Never use
the shortlist in place of a target distribution. Supply little-endian raw
FP32 rows in projection input order, without padding or a file header.
"""

import argparse
import itertools
from pathlib import Path

import gguf
import numpy as np


def bf16(values):
    """Round finite FP32 values to BF16 with ties to even, expanded to FP32."""
    bits = values.astype("f4").view("u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view("f4")


def scores(weights, inputs):
    """Compute one-bit row scores and full scores in bounded weight tiles."""
    rows, width = weights.shape
    if not rows or not width or width % 128:
        raise ValueError(
            f"Expected positive rows and width divisible by 128, got {weights.shape}"
        )
    if inputs.ndim != 2 or inputs.shape[1] != width or not len(inputs):
        raise ValueError(
            f"Expected one or more FP32 rows of width {width}, got {inputs.shape}"
        )
    if not np.isfinite(inputs).all():
        raise ValueError("Capture finite projection inputs before selecting candidates")
    blocks = inputs.reshape(len(inputs), -1, 32)
    scale = np.abs(blocks).max(axis=2, keepdims=True) / 127
    scale[scale == 0] = 1
    quantized = (np.rint(blocks / scale) * scale).reshape(inputs.shape)
    totals = inputs.reshape(len(inputs), -1, 128).sum(axis=2)
    coarse = np.empty((len(inputs), rows), dtype="f4")
    full = np.empty_like(coarse)
    for start in range(0, rows, 2048):
        tile = slice(start, start + 2048)
        values = (weights[tile].astype("u4") << 16).view("f4")
        if not np.isfinite(values).all():
            raise ValueError(
                f"Expected finite BF16 weights in tile starting at row {start}"
            )
        groups = values.reshape(len(values), -1, 128)
        above = groups > groups.mean(axis=2, keepdims=True)
        count = above.sum(axis=2)
        high_sum = (groups * above).sum(axis=2)
        low = (groups.sum(axis=2) - high_sum) / np.maximum(1, 128 - count)
        gap = bf16(high_sum / np.maximum(count, 1) - low)
        selected = (above * gap[:, :, None]).reshape(values.shape)
        coarse[:, tile] = quantized @ selected.T + totals @ bf16(low).T
        full[:, tile] = inputs @ values.T
    return coarse, full


def rescore(coarse, full, buckets, *, strided):
    """Keep one maximum per bucket and break exact ties by lowest row ID."""
    rows = coarse.shape[1]
    if not 1 <= buckets <= rows:
        raise ValueError(f"Choose between 1 and {rows} buckets, got {buckets}")
    if strided:
        tail = -rows % buckets
        padded = np.pad(coarse, ((0, 0), (0, tail)), constant_values=-np.inf)
        indices = padded.reshape(len(coarse), -1, buckets).argmax(axis=1)
        ids = indices * buckets + np.arange(buckets)
    else:
        edges = np.arange(buckets + 1) * rows // buckets
        ids = np.stack(
            [a + coarse[:, a:b].argmax(axis=1) for a, b in itertools.pairwise(edges)],
            axis=1,
        )
    ids.sort(axis=1)
    best = np.take_along_axis(full, ids, axis=1).argmax(axis=1)
    return ids[np.arange(len(ids)), best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--tensor", default="output.weight")
    parser.add_argument("--buckets", type=int, nargs="+", required=True)
    args = parser.parse_args()
    reader = gguf.GGUFReader(args.model)
    tensor = next((t for t in reader.tensors if t.name == args.tensor), None)
    if (
        tensor is None
        or tensor.tensor_type != gguf.GGMLQuantizationType.BF16
        or len(tensor.shape) != 2
        or reader.endianess != gguf.GGUFEndian.LITTLE
    ):
        parser.error(
            f"Choose a rank-two BF16 --tensor in a little-endian GGUF, got {args.tensor!r}"
        )
    width = int(tensor.shape[0])
    if (
        not width
        or not args.inputs.stat().st_size
        or args.inputs.stat().st_size % (4 * width)
    ):
        parser.error(
            f"Supply complete FP32 input rows of width {width} in {args.inputs}"
        )
    weights = tensor.data.view("<u2").reshape(-1, width)
    inputs = np.memmap(args.inputs, mode="r", dtype="<f4").reshape(-1, width)
    matches = {
        (count, layout): 0
        for count in args.buckets
        for layout in ("strided", "contiguous")
    }
    if any(not 1 <= count <= len(weights) for count in args.buckets):
        parser.error(
            f"Choose --buckets between 1 and {len(weights)}, got {args.buckets}"
        )
    try:
        for start in range(0, len(inputs), 128):
            coarse, full = scores(weights, inputs[start : start + 128])
            reference = full.argmax(axis=1)
            for count, layout in matches:
                ids = rescore(coarse, full, count, strided=layout == "strided")
                matches[count, layout] += int((ids == reference).sum())
            del coarse, full
        print("buckets,layout,matches,rows")
        for (count, layout), hits in matches.items():
            print(f"{count},{layout},{hits},{len(inputs)}")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
