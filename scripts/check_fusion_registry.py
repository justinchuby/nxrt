"""Audit EP registrations and optionally exercise the benchmark on a real ONNX graph."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit():
    crates = ROOT / "crates"
    source = (crates / "nxrt-optimizer/src/ablation.rs").read_text()
    rows = re.findall(r'^\s*(\w+),\s*"([\w-]+)",\s*"([\w.+-]+)",\s*"(\w+)"', source, re.M)
    errors = []
    if not rows or len(rows) != len({r[2] for r in rows}):
        errors.append("Empty or duplicate fusion names")
    names = {(owner, name) for _, owner, name, _ in rows}
    private = set()
    count = 0
    for ep in sorted(crates.glob("nxrt-ep-*")):
        owner = ep.name.removeprefix("nxrt-ep-")
        contents = []
        for path in (ep / "src").rglob("*.rs"):
            text = path.read_text()
            contents.append(text)
            for impl in re.finditer(r'\bimpl\b[^;{}]*?\bOptimizationPass\s+for\s+(\w+)[^{]*\{', text):
                if impl[1] == "Proposal" and path.name == "compile_optimizer.rs" and owner == "plugin":
                    continue  # Unit-test double.
                body = text[impl.end():].split("\n}", 1)[0]
                method = re.search(r'fn\s+name\s*\([^)]*\)[^{]*\{\s*("[^"]+"|\w+)\s*\}', body)
                if not method:
                    errors.append(f"{path}: cannot resolve {impl[1]}.name()")
                    continue
                name = method[1]
                if not name.startswith('"'):
                    value = re.search(rf'const {name}: &str = "([^"]+)"', text)
                    if value:
                        name = value[1]
                key = ("shared" if owner == "ops" else owner, name.strip('"'))
                if key not in names:
                    errors.append(f"{path}: register {key} in nxrt-optimizer/src/ablation.rs")
                private.add(key)
        joined = "\n".join(contents)
        for variant, provider, name, group in rows:
            if owner != provider:
                continue
            if group == "compiler":
                count += 1
                if not re.search(rf'(?:Fusion::|select!\(\s*){variant}\b', joined):
                    errors.append(f"{owner}: missing compiler selector {variant}")
            elif group not in ("opaque", "family") and (owner, name) not in private:
                errors.append(f"{owner}: stale pass {name}")
            elif group == "private" and ".register(&mut " not in joined:
                errors.append(f"{owner}: no policy registration")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(rows)} rules, {len(private)} provider passes, {count} compiler selectors")
    return rows


def smoke(binary, registry):
    # Listing works without driver libraries. Ensure every EP is discoverable
    # from this binary, including EPs built on a different CI host.
    for ep in sorted({row[1] for row in registry} - {"shared"}):
        listing = subprocess.check_output([binary, "ablate", "--ep", ep, "--list"], text=True)
        observed = {json.loads(line)["rule"] for line in listing.splitlines()}
        expected = {row[2] for row in registry if row[1] == ep}
        if expected - observed:
            raise SystemExit(f"{ep} missing CLI entries {sorted(expected - observed)}")


    # Minimal ModelProto. Every length and varint in this fixture fits one byte.
    def field(n, data):
        assert len(data) < 128
        return bytes([8 * n + 2, len(data)]) + data

    def value(name):
        dim = field(1, b"\x08\x04")
        tensor = field(1, b"\x08\x01" + field(2, dim))
        return field(1, name) + field(2, tensor)

    def node(op, inputs, out):
        return field(1, b"".join(field(1, x) for x in inputs) + field(2, out) + field(4, op))

    graph = node(b"Sigmoid", [b"x"], b"s") + node(b"Mul", [b"x", b"s"], b"y")
    graph += field(2, b"swish") + field(11, value(b"x")) + field(12, value(b"y"))
    with tempfile.TemporaryDirectory() as directory:
        model = Path(directory) / "swish.onnx"
        model.write_bytes(b"\x08\x0a" + field(7, graph) + field(8, b"\x10\x1d"))
        cmd = [binary, "ablate", "--model", str(model), "--fusion", "Activation", "--verify-only"]
        result = subprocess.check_output(cmd, text=True)
        rows = [json.loads(line) for line in result.splitlines()]
        if len(rows) != 2 or rows[1]["status"] != "verified" or rows[0]["plan"] == rows[1]["plan"]:
            raise SystemExit(result)
        print("Verified CPU Swish selection, fallback plan and parity")
        cmd[cmd.index("Activation")] = "CpuStorageAttentionFusion"
        negative = subprocess.run(cmd, capture_output=True, text=True, check=False)
        outcome = json.loads(negative.stdout.splitlines()[-1])
        if negative.returncode == 0 or outcome["status"] != "unverified" or "speedup" in outcome:
            raise SystemExit("Unmatched explicit request must fail without reporting speedup")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench")
    args = parser.parse_args()
    registry = audit()
    if args.bench:
        smoke(args.bench, registry)
