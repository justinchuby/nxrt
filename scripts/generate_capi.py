#!/usr/bin/env python3
"""Generate the standalone NXRT C ABI from Rust. Requires Python 3.11+ and cbindgen."""

import argparse
import difflib
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "crates/nxrt-capi"
GENAI = ROOT / "crates/nxrt-genai-capi"
INCLUDE = CRATE / "include"
CORE = """#include <stddef.h>
#include <stdint.h>

/* All strings passed as C strings are NUL-terminated UTF-8.
 * A NULL status means success. Release every owned handle exactly once.
 * Serialize session access and destruction on its owner thread. */"""
TEXT = """#include "nxrt.h"

/* Requires the text feature. The caller supplies tokenizer.json bytes.
 * Release each successful tensor result with nxrt_release_value. */"""
HUB = """#include "nxrt.h"

/* Requires the hub feature. Inputs are borrowed through return.
 * Release each successful string result with nxrt_hub_release_string.
 * The host supplies transport, explicit limits and an app-private store.
 * No function here makes a network request. */"""


def version():
    with (ROOT / "Cargo.lock").open("rb") as lock:
        versions = [p["version"] for p in tomllib.load(lock)["package"] if p["name"] == "cbindgen"]
    if len(versions) != 1:
        sys.exit(f"Expected one cbindgen version in Cargo.lock, got {versions}. Resolve the pin first.")
    return versions[0]


def header(guard, preamble, body, crate="nxrt-capi"):
    return f"""/* Generated from {crate} by python3 scripts/generate_capi.py. Do not edit. */
#ifndef {guard}
#define {guard}

{preamble}

#ifdef __cplusplus
extern "C" {{
#endif

{body.strip()}

#ifdef __cplusplus
}}
#endif

#endif /* {guard} */
"""


def generate():
    pin = version()
    try:
        actual = subprocess.check_output(["cbindgen", "--version"], text=True).strip()
    except FileNotFoundError:
        actual = "no installed cbindgen"
    if actual != f"cbindgen {pin}":
        sys.exit(f"Found {actual}. Run cargo install --locked --version '={pin}' cbindgen")
    raw = subprocess.check_output(
        ["cbindgen", "--config", "cbindgen.toml", "src/lib.rs"], cwd=CRATE, text=True
    )
    # Preserve the original public enum spelling without a second list of variants.
    raw = raw.replace("NXRT_ERROR_CODE_", "NXRT_")
    # Use C handle names in Rustdoc as well as declarations.
    with (CRATE / "cbindgen.toml").open("rb") as config:
        for rust, c in tomllib.load(config)["export"]["rename"].items():
            raw = re.sub(rf"\b{rust}\b", c, raw)
    # cbindgen emits a guard per cfg item. Keep optional declarations in their
    # own header so consumers can include nxrt.h first, including Swift modules.
    core, hub, text, workflow = [], [], [], []
    groups = {"#if defined(NXRT_WORKFLOW)": workflow, "#if defined(NXRT_HUB)": hub, "#if defined(NXRT_TEXT)": text}
    target = core
    depth = 0
    for line in raw.splitlines():
        # Enum variants can repeat the enclosing feature guard.
        if line in groups and (target is core or target is groups[line]):
            target = groups[line]
            depth += 1
        elif line == "#endif" and target is not core:
            depth -= 1
            if depth == 0:
                target.append("")
                target = core
        elif line.startswith("#"):
            sys.exit(f"Unexpected cbindgen directive {line!r}. Map new feature gates explicitly.")
        elif line or (target and target[-1]):
            target.append(line)
    if target is not core or not all([core, hub, text, workflow]):
        sys.exit("Incomplete C ABI output. Check the feature mappings in cbindgen.toml.")
    genai = subprocess.check_output(
        ["cbindgen", "--config", str(CRATE / "cbindgen.toml"), "src/lib.rs"], cwd=GENAI, text=True
    )
    return {
        "onnx_genai.h": header("ONNX_GENAI_H", "#include <stddef.h>\n#include <stdint.h>",
                               genai, GENAI.name),
        "nxrt_workflow.h": header("NXRT_WORKFLOW_H", '#include "nxrt.h"', "\n".join(workflow)),
        "nxrt.h": header("NXRT_CAPI_H", CORE, "\n".join(core)),
        "nxrt_text.h": header("NXRT_TEXT_H", TEXT, "\n".join(text)),
        "nxrt_hub.h": header("NXRT_HUB_H", HUB, "\n".join(hub)),
    }


def declarations(text, prefix="nxrt_"):
    # Match function names only, ignoring Rustdoc examples in generated C comments.
    code = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return set(re.findall(rf"\b({prefix}\w+)\s*\(", code))


def exports(features, crate="nxrt-capi", prefix="nxrt_"):
    cmd = ["cargo", "rustc", "--locked", "-p", crate, "--lib",
           "--crate-type", "cdylib", "--message-format=json-render-diagnostics"]
    if features:
        cmd.extend(["--features", features])
    messages = subprocess.check_output(cmd, cwd=ROOT, text=True)
    artifacts = [json.loads(line) for line in messages.splitlines()]
    (library,) = [path for a in artifacts if a["reason"] == "compiler-artifact"
                  and a["target"]["name"] == crate.replace("-", "_") for path in a["filenames"]
                  if path.endswith((".dylib", ".so"))]
    if sys.platform == "darwin":
        args = ["nm", "-gUj", library]
    else:
        args = ["nm", "-D", "--defined-only", "--format=just-symbols", library]
    names = subprocess.check_output(args, text=True).splitlines()
    return {name.removeprefix("_") for name in names if name.removeprefix("_").startswith(prefix)}


def check_exports(headers):
    required = declarations(headers["nxrt.h"])
    hub = declarations(headers["nxrt_hub.h"])
    text = declarations(headers["nxrt_text.h"])
    if not all([required, hub, text]) or required & (hub | text) or hub & text:
        sys.exit("Expected distinct, nonempty core, Hub and Text declarations.")
    # The archive reader adds no ABI symbols. Check both the lean package
    # configuration and the combined static library used by both mobile SDKs.
    for features, extra in [
        ("workflow", declarations(headers["nxrt_workflow.h"])),
        ("", set()), ("package", set()), ("hub", hub), ("text", text),
        ("hub,text", hub | text), ("package,hub,text", hub | text),
    ]:
        expected = required | extra
        actual = exports(features)
        name = features or "core"
        if actual != expected:
            sys.exit(f"{name} ABI mismatch. Missing exports {sorted(expected - actual)}, "
                     f"undeclared exports {sorted(actual - expected)}. Check Rust cfg and no_mangle.")
        print(f"{name}: {len(expected)} declared nxrt_* symbols match the binary")

    expected = declarations(headers["onnx_genai.h"], "oge_")
    actual = exports("", GENAI.name, "oge_")
    if not expected or actual != expected:
        sys.exit(f"GenAI ABI mismatch. Missing exports {sorted(expected - actual)}, "
                 f"undeclared exports {sorted(actual - expected)}.")
    print(f"GenAI: {len(expected)} declared oge_* symbols match the binary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on stale headers without writing")
    parser.add_argument("--verify-exports", action="store_true", help="check all host variants on Linux/macOS")
    parser.add_argument("--tool-version", action="store_true", help="print the locked cbindgen version")
    args = parser.parse_args()
    if args.tool_version:
        print(version())
        return
    headers = generate()
    stale = False
    for name, text in headers.items():
        path = (GENAI / "include" if name == "onnx_genai.h" else INCLUDE) / name
        if args.check:
            previous = path.read_bytes() if path.exists() else b""
            if previous != text.encode():
                stale = True
                sys.stderr.writelines(difflib.unified_diff(
                    previous.decode(errors="replace").splitlines(True), text.splitlines(True),
                    fromfile=str(path.relative_to(ROOT)), tofile=f"generated/{name}",
                ))
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(text.encode())
    if stale:
        sys.exit("Stale NXRT headers. Run python3 scripts/generate_capi.py and commit all headers.")
    if args.verify_exports:
        check_exports(headers)


if __name__ == "__main__":
    main()
