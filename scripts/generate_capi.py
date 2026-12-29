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
INCLUDE = CRATE / "include"
CORE = """#include <stddef.h>
#include <stdint.h>

/* All strings passed as C strings are NUL-terminated UTF-8.
 * A NULL status means success. Release every owned handle exactly once.
 * Serialize session access and destruction on its owner thread. */"""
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


def header(guard, preamble, body):
    return f"""/* Generated from nxrt-capi by python3 scripts/generate_capi.py. Do not edit. */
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
    core, hub = [], []
    target = core
    for line in raw.splitlines():
        if line == "#if defined(NXRT_HUB)" and target is core:
            target = hub
        elif line == "#endif" and target is hub:
            target = core
            hub.append("")
        elif line.startswith("#"):
            sys.exit(f"Unexpected cbindgen directive {line!r}. Map new feature gates explicitly.")
        elif line or (target and target[-1]):
            target.append(line)
    if target is hub or not hub or not core:
        sys.exit("Incomplete C ABI output. Check the hub feature mapping in cbindgen.toml.")
    return {
        "nxrt.h": header("NXRT_CAPI_H", CORE, "\n".join(core)),
        "nxrt_hub.h": header("NXRT_HUB_H", HUB, "\n".join(hub)),
    }


def declarations(text):
    # Match function names only, ignoring Rustdoc examples in generated C comments.
    code = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return set(re.findall(r"\b(nxrt_\w+)\s*\(", code))


def exports(hub):
    cmd = ["cargo", "rustc", "--locked", "-p", "nxrt-capi", "--lib",
           "--crate-type", "cdylib", "--message-format=json-render-diagnostics"]
    if hub:
        cmd.extend(["--features", "hub"])
    messages = subprocess.check_output(cmd, cwd=ROOT, text=True)
    artifacts = [json.loads(line) for line in messages.splitlines()]
    (library,) = [path for a in artifacts if a["reason"] == "compiler-artifact"
                  and a["target"]["name"] == "nxrt_capi" for path in a["filenames"]
                  if path.endswith((".dylib", ".so"))]
    if sys.platform == "darwin":
        args = ["nm", "-gUj", library]
    else:
        args = ["nm", "-D", "--defined-only", "--format=just-symbols", library]
    names = subprocess.check_output(args, text=True).splitlines()
    return {name.removeprefix("_") for name in names if name.removeprefix("_").startswith("nxrt_")}


def check_exports(headers):
    required = declarations(headers["nxrt.h"])
    optional = declarations(headers["nxrt_hub.h"])
    if not required or not optional or required & optional:
        sys.exit("Expected distinct, nonempty core and Hub C declarations. Check generated headers.")
    for hub, expected in [(False, required), (True, required | optional)]:
        actual = exports(hub)
        name = "hub" if hub else "core"
        if actual != expected:
            sys.exit(f"{name} ABI mismatch. Missing exports {sorted(expected - actual)}, "
                     f"undeclared exports {sorted(actual - expected)}. Check Rust cfg and no_mangle.")
        print(f"{name}: {len(expected)} declared nxrt_* symbols match the binary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on stale headers without writing")
    parser.add_argument("--verify-exports", action="store_true", help="check both host libraries on Linux/macOS")
    parser.add_argument("--tool-version", action="store_true", help="print the locked cbindgen version")
    args = parser.parse_args()
    if args.tool_version:
        print(version())
        return
    headers = generate()
    stale = False
    for name, text in headers.items():
        path = INCLUDE / name
        if args.check:
            previous = path.read_bytes() if path.exists() else b""
            if previous != text.encode():
                stale = True
                sys.stderr.writelines(difflib.unified_diff(
                    previous.decode(errors="replace").splitlines(True), text.splitlines(True),
                    fromfile=str(path.relative_to(ROOT)), tofile=f"generated/{name}",
                ))
        else:
            INCLUDE.mkdir(exist_ok=True)
            path.write_bytes(text.encode())
    if stale:
        sys.exit("Stale NXRT headers. Run python3 scripts/generate_capi.py and commit both headers.")
    if args.verify_exports:
        check_exports(headers)


if __name__ == "__main__":
    main()
