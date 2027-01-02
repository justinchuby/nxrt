# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf==0.19.0", "numpy==2.6.0"]
# ///
"""Prepare a local GGUF copy for a draft projection precision experiment.

Use a trusted, standalone little-endian GGUF. Only the named BF16 matrix
is requantized. This changes draft predictions and is never applied on load.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np


def q8_blocks(raw: np.ndarray) -> np.ndarray:
    """Encode blocks of 32 with float32 division and ties to even."""
    values = (raw.view("<u2").astype("<u4") << 16).view("<f4").reshape(-1, 32)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite BF16 projection weights")
    scales = np.abs(values).max(axis=1, keepdims=True) / 127
    codes = np.rint(values / np.where(scales == 0, 1, scales)).astype("i1")
    with np.errstate(over="ignore"):
        stored = scales.astype("<f2")
    if not np.isfinite(stored).all() or np.any((stored == 0) & (scales != 0)):
        raise ValueError("A nonzero block scale is outside the FP16 range")
    return np.concatenate((stored.view("u1"), codes.view("u1")), axis=1)


def convert(source: Path, destination: Path, name: str) -> None:
    if destination.exists():
        raise FileExistsError(
            f"Choose a new output path. Already exists at {destination}"
        )
    # Change directory fields in private copy-on-write pages. Tensor payloads
    # remain at their original offsets in this mapping.
    reader = gguf.GGUFReader(source, mode="c")
    if sys.byteorder != "little" or reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("Use a little-endian GGUF on a little-endian host")
    if "split.count" in reader.fields:
        raise ValueError("Use a standalone GGUF without split metadata")
    tensors = sorted(reader.tensors, key=lambda t: t.data_offset)
    target = next((t for t in tensors if t.name == name), None)
    if target is None:
        raise ValueError(
            f"Missing {name!r} in {source}. Specify a BF16 matrix with --tensor"
        )
    if target.tensor_type != gguf.GGMLQuantizationType.BF16 or len(target.shape) != 2:
        raise ValueError(f"Expected a rank-two BF16 tensor for {name!r}")
    if int(target.shape[0]) % 32:
        raise ValueError("Q8_0 requires a row width divisible by 32")

    alignment = int(reader.alignment)
    end = int(reader.data_offset)
    for t in tensors:
        if t.data_offset < end or t.data_offset % alignment:
            raise ValueError(f"Overlapping or misaligned tensor {t.name!r}")
        end = t.data_offset + t.n_bytes
        if end > reader.data.size:
            raise ValueError(f"Truncated tensor {t.name!r}")

    # Rebase later tensors by a whole number of alignment units. Keep the
    # original gap, including padding, if the new block stream is shorter.
    packed = target.n_elements // 32 * 34
    saved = (target.n_bytes - packed) // alignment * alignment
    target.field.parts[-2][0] = gguf.GGMLQuantizationType.Q8_0
    for t in tensors:
        if t.data_offset > target.data_offset:
            t.field.parts[-1][0] = t.data_offset - reader.data_offset - saved

    start = target.data_offset
    stop = start + target.n_bytes
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "draft.gguf"
        with staged.open("xb") as out:
            out.write(reader.data[:start])
            chunk = 8 << 20
            for pos in range(start, stop, chunk):
                out.write(q8_blocks(reader.data[pos : min(pos + chunk, stop)]))
            out.write(bytes(target.n_bytes - packed - saved))
            out.write(reader.data[stop:])
        os.link(staged, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--tensor", default="output.weight")
    args = parser.parse_args()
    convert(args.source, args.destination, args.tensor)
