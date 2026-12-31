"""Validate compiled Kotlin native declarations against the bridge and stripped ELF."""

import os
import platform
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def jni_type(name):
    if name == "void":
        return name
    base = name.removesuffix("[]")
    if base in {"boolean", "byte", "char", "short", "int", "long", "float", "double"}:
        return f"j{base}" + ("Array" if base != name else "")
    if name.endswith("[]"):
        return "jobjectArray"
    if name.startswith("ai.nxrt."):
        return "jobject"
    sys.exit(f"Unsupported JNI type {name}")


def prototypes(jar):
    with zipfile.ZipFile(jar) as classes:
        names = [
            path[:-6].replace("/", ".")
            for path in classes.namelist()
            if path.startswith("ai/nxrt/") and path.endswith(".class")
        ]
    output = subprocess.check_output(
        ["javap", "-p", "-classpath", jar, *names], text=True
    )
    methods = {}
    owner = None
    for line in output.splitlines():
        declaration = re.search(r"\bclass (ai\.nxrt\.\w+) ", line)
        if declaration:
            owner = declaration[1]
        if line == "}":
            owner = None
        if " native " not in line:
            continue
        method = re.fullmatch(
            r"\s*public final native (\S+) ([A-Za-z0-9]+)\((.*)\);", line
        )
        if (
            not method
            or not owner
            or not re.fullmatch(r"ai\.nxrt\.[A-Za-z0-9]+", owner)
        ):
            sys.exit(f"Unsupported JNI declaration {owner} {line}")
        result, name, args = method.groups()
        symbol = f"Java_{owner.replace('.', '_')}_{name}"
        if symbol in methods:
            sys.exit(f"Overloaded native method {symbol} needs long JNI names")
        params = ["JNIEnv *", "jobject"]
        if args:
            params.extend(map(jni_type, args.split(", ")))
        methods[symbol] = (
            f'extern "C" JNIEXPORT {jni_type(result)} JNICALL {symbol}({", ".join(params)});'
        )
    if not methods:
        sys.exit("Missing JNI declarations")
    return methods


def check_jni(variant, classes, data):
    host = platform.system().lower() + "-x86_64"
    tools = (
        Path(os.environ["ANDROID_HOME"])
        / "ndk/28.2.13676358/toolchains/llvm/prebuilt"
        / host
        / "bin"
    )
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        jar = Path(tmp) / "classes.jar"
        jar.write_bytes(classes)
        methods = prototypes(jar)
        header = Path(tmp) / "bindings.h"
        header.write_text("#include <jni.h>\n" + "\n".join(methods.values()) + "\n")
        flags = []
        if variant in ("workflow", "genai"):
            flags.append("-DNXRT_WORKFLOW=1")
        if variant == "genai":
            flags.extend(["-DNXRT_GENAI=1", "-I", root / "../../crates/nxrt-genai-capi/include"])
        if variant in ("hub", "hubText", "genai"):
            flags.append("-DNXRT_HUB=1")
        if variant in ("text", "hubText", "genai"):
            flags.append("-DNXRT_TEXT=1")
        subprocess.run(
            [
                tools / "aarch64-linux-android26-clang++",
                "-std=c++17",
                "-fsyntax-only",
                "-include",
                header,
                "-I",
                root / "../../crates/nxrt-capi/include",
                *flags,
                root / "src/main/cpp/session.cpp",
            ],
            check=True,
        )
        lib = Path(tmp) / "libnxrt_jni.so"
        lib.write_bytes(data)
        output = subprocess.check_output(
            [tools / "llvm-nm", "-D", "--defined-only", "--just-symbol-name", lib],
            text=True,
        )
        exports = {s for s in output.splitlines() if s.startswith("Java_")}
        if exports != methods.keys():
            sys.exit(
                f"{variant} missing {methods.keys() - exports}, unexpected {exports - methods.keys()}"
            )
        dynamic = subprocess.check_output(
            [tools / "llvm-readelf", "-d", lib], text=True
        )
        needed = set(re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic))
        allowed = {"libandroid.so", "liblog.so", "libdl.so", "libm.so", "libc.so"}
        if not needed or needed - allowed:
            sys.exit(f"{variant} unexpected native dependencies {sorted(needed)}")
        print(
            f"{variant} verified {len(exports)} JNI methods, dependencies {sorted(needed)}"
        )
