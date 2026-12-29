"""Validate the exact ARM64 ELF delivered from each AAR into its consumer APK."""

import hashlib
import io
import struct
import sys
import zipfile


def library(path, folder):
    name = f"{folder}/arm64-v8a/libnxrt_jni.so"
    with zipfile.ZipFile(path) as archive:
        if [f for f in archive.namelist() if f.endswith(".so")] != [name]:
            sys.exit(f"{path}: expected only {name}")
        if folder == "jni":
            with zipfile.ZipFile(io.BytesIO(archive.read("classes.jar"))) as classes:
                has_hub = "ai/nxrt/HubNative.class" in classes.namelist()
                if has_hub != (variant == "hub"):
                    sys.exit(f"{path}: unexpected Hub binding inventory")
        return archive.read(name)


variant, aar, apk = sys.argv[1:]
data = library(aar, "jni")
if data != library(apk, "lib"):
    sys.exit(f"{apk}: packaged JNI library differs from {aar}")
# ELF64 little-endian, ET_DYN, EM_AARCH64. Inspect each program header,
# independently of the alignment of the uncompressed entry inside the APK.
if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<HH", data, 16) != (3, 183):
    sys.exit(f"{apk}: expected an Android ARM64 shared library")
offset = struct.unpack_from("<Q", data, 32)[0]
stride, count = struct.unpack_from("<HH", data, 54)
loads = []
for index in range(count):
    kind, _, start, address, _, _, _, alignment = struct.unpack_from(
        "<II6Q", data, offset + index * stride
    )
    if kind == 1:
        loads.append(alignment)
        if alignment < 16384 or (address - start) % 16384:
            sys.exit(f"{apk}: incompatible 16 KB LOAD segment {index}")
if not loads:
    sys.exit(f"{apk}: missing LOAD segments")
print(f"{variant} JNI: {len(data)} bytes, SHA256 {hashlib.sha256(data).hexdigest()}")
