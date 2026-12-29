"""Validate the exact ARM64 ELF delivered from each AAR into its consumer APK."""

import hashlib
import io
import sys
import zipfile

from android_elf import check_elf
from android_jni import check_jni


def library(path, folder):
    name = f"{folder}/arm64-v8a/libnxrt_jni.so"
    with zipfile.ZipFile(path) as archive:
        if [f for f in archive.namelist() if f.endswith(".so")] != [name]:
            sys.exit(f"{path}: expected only {name}")
        data = archive.read(name)
        if folder == "jni":
            jar = archive.read("classes.jar")
            with zipfile.ZipFile(io.BytesIO(jar)) as classes:
                has_generation = "ai/nxrt/GenerationNative.class" in classes.namelist()
                if has_generation != (variant == "genai"):
                    sys.exit(f"{path}: unexpected generation binding inventory")
                has_hub = "ai/nxrt/HubNative.class" in classes.namelist()
                has_text = "ai/nxrt/TextNative.class" in classes.namelist()
                if has_text != (variant in ("text", "hubText", "genai")):
                    sys.exit(f"{path}: unexpected Text binding inventory")
                if has_hub != (variant in ("hub", "hubText", "genai")):
                    sys.exit(f"{path}: unexpected Hub binding inventory")
            check_jni(variant, jar, data)
        return data


variant, aar, apk = sys.argv[1:]
data = library(aar, "jni")
if data != library(apk, "lib"):
    sys.exit(f"{apk}: packaged JNI library differs from {aar}")
check_elf(apk, data)
print(f"{variant} JNI: {len(data)} bytes, SHA256 {hashlib.sha256(data).hexdigest()}")
