"""Check Android ARM64 ELF binaries before packaging or device tests."""

import struct
import sys
from pathlib import Path


def check_elf(path, data):
    # ELF64 little-endian, ET_DYN, EM_AARCH64. Inspect each program header,
    # independently of the alignment of the uncompressed entry inside the APK.
    if (
        len(data) < 64
        or data[:6] != b"\x7fELF\x02\x01"
        or struct.unpack_from("<HH", data, 16) != (3, 183)
    ):
        sys.exit(f"{path}: expected an Android ARM64 shared object or PIE")
    offset = struct.unpack_from("<Q", data, 32)[0]
    stride, count = struct.unpack_from("<HH", data, 54)
    if stride < 56 or offset + count * stride > len(data):
        sys.exit(f"{path}: invalid program header table")
    loads = 0
    for index in range(count):
        kind, _, start, address, _, _, _, alignment = struct.unpack_from(
            "<II6Q", data, offset + index * stride
        )
        if kind == 1:
            loads += 1
            if (
                alignment < 16384
                or alignment & (alignment - 1)
                or (address - start) % alignment
            ):
                sys.exit(f"{path}: incompatible 16 KB LOAD segment {index}")
    if not loads:
        sys.exit(f"{path}: missing LOAD segments")


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("Pass at least one Android ARM64 shared object or PIE")
    for filename in sys.argv[1:]:
        check_elf(filename, Path(filename).read_bytes())
        print(f"{filename}: ARM64 with 16 KB LOAD alignment")
