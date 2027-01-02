# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf==0.19.0", "numpy==2.6.0"]
# ///
"""Add a Q1_0 proposal scorer to a trusted Qwen4Exp MTP GGUF copy.

Preserve all original BF16 output rows for rescoring. This explicit
experiment changes the proposal distribution and requires NXRT support.
"""

import argparse
import os
import struct
import tempfile
from pathlib import Path

import gguf
import numpy as np

COUNT = "qwen4exp.nextn.draft_bucket_count"
SCORER = "nextn.draft_scorer.weight"


def q1_blocks(raw):
    values = (raw.view("<u2").astype("u4") << 16).view("f4").reshape(-1, 128)
    if not np.isfinite(values).all():
        raise ValueError("Use finite BF16 draft output rows")
    with np.errstate(over="ignore"):
        means = np.abs(values).mean(axis=1, keepdims=True)
        scales = means.astype("<f2")
    if not np.isfinite(scales).all() or ((means > 0) & (scales == 0)).any():
        raise ValueError("A nonzero Q1_0 scale is outside the FP16 range")
    signs = np.packbits(values >= 0, axis=1, bitorder="little")
    return np.concatenate((scales.view("u1"), signs), axis=1)


def key(name):
    data = name.encode()
    return struct.pack("<Q", len(data)) + data


def convert(source: Path, destination: Path, buckets: int):
    if destination.exists():
        raise FileExistsError(f"Choose an unused draft output path, got {destination}")
    reader = gguf.GGUFReader(source)
    data = reader.data
    if (
        reader.endianess != gguf.GGUFEndian.LITTLE
        or bytes(data[:8]) != b"GGUF\x03\0\0\0"
        or "split.count" in reader.fields
    ):
        raise ValueError("Supply a little-endian standalone GGUF v3 draft")
    layers = reader.fields.get("qwen4exp.nextn_predict_layers")
    if layers is None or not layers.contents():
        raise ValueError("Supply a Qwen4Exp draft declaring nextn_predict_layers")
    if COUNT in reader.fields or any(t.name == SCORER for t in reader.tensors):
        raise ValueError("Use the original draft without an existing bucket scorer")
    full = next((t for t in reader.tensors if t.name == "output.weight"), None)
    if (
        full is None
        or len(full.shape) != 2
        or full.tensor_type != gguf.GGMLQuantizationType.BF16
    ):
        raise ValueError("Use a rank-two BF16 output.weight for exact row rescoring")
    width, vocab = map(int, full.shape)
    if not width or width % 128 or not 1 <= buckets <= min(vocab, 2**32 - 1):
        raise ValueError(
            f"Expected width divisible by 128 and 1..{vocab} buckets, got width {width}, buckets {buckets}"
        )
    alignment = int(reader.alignment)
    end = int(reader.data_offset)
    for t in sorted(reader.tensors, key=lambda t: t.data_offset):
        if (
            t.data_offset < end
            or t.data_offset % alignment
            or t.data_offset + t.n_bytes > len(data)
        ):
            raise ValueError(
                f"Repair overlapping, misaligned or truncated tensor {t.name!r}"
            )
        end = t.data_offset + t.n_bytes

    # Tensor offsets are relative to the aligned payload. Grow the directory
    # and move the entire original payload intact, including inter-row gaps.
    nt, nf = struct.unpack("<QQ", data[8:24])
    first = reader.tensors[0].field.offset
    last = reader.tensors[-1].field
    directory_end = last.offset + sum(part.nbytes for part in last.parts)
    pad = (-len(data)) % alignment
    offset = len(data) + pad - reader.data_offset
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / "draft.gguf"
        with path.open("xb") as out:
            out.write(data[:8])
            out.write(struct.pack("<QQ", nt + 1, nf + 1))
            out.write(data[24:first])
            out.write(
                key(COUNT) + struct.pack("<II", gguf.GGUFValueType.UINT32, buckets)
            )
            out.write(data[first:directory_end])
            out.write(
                key(SCORER)
                + struct.pack(
                    "<IQQIQ", 2, width, vocab, gguf.GGMLQuantizationType.Q1_0, offset
                )
            )
            out.write(bytes((-out.tell()) % alignment))
            out.write(data[reader.data_offset :])
            out.write(bytes(pad))
            stop = full.data_offset + full.n_bytes
            chunk = 8 << 20
            for start in range(full.data_offset, stop, chunk):
                out.write(q1_blocks(data[start : min(start + chunk, stop)]))
            out.write(bytes((-out.tell()) % alignment))
        os.link(path, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--buckets", type=int, required=True)
    args = parser.parse_args()
    convert(args.source, args.destination, args.buckets)
