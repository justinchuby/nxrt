# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf==0.19.0", "numpy==2.6.0"]
# ///
"""Declare the capture point on a copy of a trusted standalone DFlash draft."""

import argparse
import os
import struct
import tempfile
from pathlib import Path

import gguf

KEY = "dflash.tap_reduce"


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def convert(source, destination, reduction):
    if destination.exists():
        raise FileExistsError(destination)
    reader = gguf.GGUFReader(source)
    data = reader.data
    if (
        bytes(data[:8]) != b"GGUF\x03\0\0\0"
        or reader.endianess != gguf.GGUFEndian.LITTLE
        or "split.count" in reader.fields
        or not reader.tensors
        or reader.fields["general.architecture"].contents() != "dflash"
        or "dflash.target_layers" not in reader.fields
        or KEY in reader.fields
        or reduction not in ("hc_mix", "hc_mean")
    ):
        raise ValueError(
            "Expected a standalone little-endian GGUF v3 DFlash draft without a tap declaration"
        )
    count = struct.unpack("<Q", data[16:24])[0]
    last = reader.tensors[-1].field
    end = last.offset + sum(part.nbytes for part in last.parts)
    if (
        not 0 < reader.alignment <= 65536
        or end + (-end) % reader.alignment != reader.data_offset
    ):
        raise ValueError("Invalid tensor directory alignment")
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "draft.gguf"
        with staged.open("xb") as out:
            out.write(data[:16])
            out.write(struct.pack("<Q", count + 1))
            out.write(
                string(KEY)
                + struct.pack("<I", gguf.GGUFValueType.STRING)
                + string(reduction)
            )
            out.write(data[24:end])
            out.write(bytes((-out.tell()) % reader.alignment))
            out.write(data[reader.data_offset :])
        os.link(staged, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("reduction", choices=("hc_mix", "hc_mean"))
    args = parser.parse_args()
    convert(args.source, args.destination, args.reduction)
