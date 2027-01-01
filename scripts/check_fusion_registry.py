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
    errors = []
    rows = []
    parents = {}
    imports = {}
    blocks = {"shared": source.split("portable_rules! {", 1)[1]}
    for path in crates.glob("nxrt-ep-*/src/fusion.rs"):
        text = path.read_text()
        if "fusion_rules! {" not in text:
            continue
        owner = path.parents[1].name.removeprefix("nxrt-ep-")
        block = text.split("fusion_rules! {", 1)[1]
        if not re.match(r'\s*Rules,\s*"' + owner + '"', block):
            errors.append(f"{path}: mismatched owner")
        header = re.match(r'\s*Rules,\s*"[^"]+",\s*\[([^\]]*)\]\s*;', block)
        if not header:
            errors.append(f"{path}: explicitly enumerate shared rule IDs")
            continue
        imports[owner] = re.findall(r"\w+", header[1])
        blocks[owner] = block
    pattern = r'^\s*(\w+),\s*"([\w.+-]+)",\s*"(\w+)"(?:,\s*\("([^"]+)",\s*"([^"]+)"\))?;'
    for owner, block in blocks.items():
        entries = re.findall(pattern, block.split("}", 1)[0], re.MULTILINE)
        if not entries:
            errors.append(f"{owner}: no rules")
        for variant, name, group, parent, family in entries:
            rows.append((variant, owner, name, group))
            if parent:
                parents[owner, name] = (parent, family)
            if owner != "shared" and f'"{name}"' in source:
                errors.append(f"optimizer knows private rule {owner}/{name}")
    names = {(owner, name) for _, owner, name, _ in rows}
    if len(rows) != len(names):
        errors.append("Duplicate qualified fusion names")
    for key, parent in parents.items():
        if parent not in names or parent in parents or parent[0] not in ("shared", key[0]):
            errors.append(f"{key}: invalid family {parent}")
    shared = {variant: (name, group) for variant, ep, name, group in rows if ep == "shared"}
    for owner, declared in imports.items():
        if len(set(declared)) != len(declared) or set(declared) - shared.keys():
            errors.append(f"{owner}: duplicate or unknown shared IDs {declared}")
    private = set()
    count = 0
    for ep in sorted(crates.glob("nxrt-ep-*")):
        owner = ep.name.removeprefix("nxrt-ep-")
        contents = []
        for path in (ep / "src").rglob("*.rs"):
            text = path.read_text()
            contents.append(text)
            if owner == "drift" and (
                path.name == "graph.rs" or (ep / "src/drift/graph") in path.parents
            ):
                if re.search(r"\bskipped_views\s*\.\s*(?:insert|remove|extend|clear|retain)\b", text):
                    errors.append(f"{path}: only Selection may change node ownership")
                if re.search(r"\.ablation\s*\.\s*select\s*\(", text):
                    errors.append(f"{path}: stage decisions until successful compilation")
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
                    errors.append(f"{path}: register {key} locally in src/fusion.rs")
                private.add(key)
        joined = "\n".join(contents)
        if owner in imports:
            # Every provider configuring StandardOpFusion can control its standard groups.
            # LocalSwish is a separate, opt-in EP pass.
            configured = re.search(r"\b(?:rules|r)\.with_ablation\(", joined)
            for variant, (label, role) in shared.items():
                if role == "standard" and variant != "LocalSwish" and bool(configured) != (variant in imports[owner]):
                    errors.append(f"{owner}: check StandardOpFusion selector {variant}")
        for variant, provider, name, group in rows:
            if owner != provider:
                continue
            if group == "compiler" or (group == "required" and (owner, name) not in private):
                count += 1
                if not re.search(rf'(?:Fusion::|Rules::|(?:admit|upgrade|dispatch|enabled|select)!\(\s*){variant}\b', joined):
                    errors.append(f"{owner}: missing compiler selector {variant}")
            elif group not in ("opaque", "family") and (owner, name) not in private:
                errors.append(f"{owner}: stale pass {name}")
            elif group == "private" and ".register(&mut " not in joined:
                errors.append(f"{owner}: no policy registration")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(rows)} rules, {len(private)} provider passes, {count} compiler selectors")
    catalogs = {}
    for owner, declared in imports.items():
        expected = {(ep, name) for _, ep, name, _ in rows if ep == owner}
        expected.update(("shared", shared[v][0]) for v in declared)
        expected.update({parents[key] for key in expected if key in parents})
        catalogs[owner] = expected
    return catalogs


def smoke(binary, registry, mlx_library=None, drift_library=None, amdgpu_library=None):
    # Verification must stay untimed even when an explicit request fails.
    def check_untimed(row):
        forbidden = {"default_startup", "disabled_startup", "default_ms", "disabled_ms", "speedup"}
        if forbidden.intersection(row):
            raise SystemExit(f"Unexpected timing in qualification report {row}")

    def catalog(ep, expected, *flags):
        cli = [binary, "ablate", "--ep", ep, *flags]
        listing = subprocess.check_output([*cli, "--list"], text=True)
        entries = list(map(json.loads, listing.splitlines()))
        observed = {(row["owner"], row["rule"]) for row in entries}
        if expected != observed or len(observed) != len(entries):
            raise SystemExit(f"{ep} inconsistent CLI entries {sorted(expected ^ observed)}")
        # No model or hardware is needed to reject a non-ablatable request.
        for row in entries:
            if row["group"] not in ("required", "opaque", "cleanup", "family"):
                continue
            key = f'{row["owner"]}/{row["rule"]}'
            exact = ["--exact"] if row["group"] == "family" else []
            probe = subprocess.run([*cli, "--fusion", key, "--verify-only", *exact],
                                   check=False, capture_output=True, text=True)
            if probe.returncode == 0 or probe.stdout or f"non-ablatable rule/group {key}" not in probe.stderr:
                raise SystemExit(f"Expected preflight rejection of {key}, got {probe}")

    for ep in ("cpu", "qnn"):
        catalog(ep, registry[ep])
    if amdgpu_library:
        # The strict adapter exposes only provider-local passes.
        expected = {key for key in registry["amdgpu"] if key[0] == "amdgpu"}
        catalog("amdgpu", expected, "--plugin", "--library", amdgpu_library)
        print("Verified the strict AMDGPU plugin catalog without HIP")
    if drift_library:
        catalog("ml_drift", registry["drift"], "--plugin", "--library", drift_library)
        print("Verified the Drift plugin catalog without a backend")
    if mlx_library:
        catalog("mlx", registry["mlx"], "--plugin", "--library", mlx_library)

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
        for enabled in (True, False):
            lib = Path(directory) / f"probe-{enabled}.so"
            subprocess.run([
                "cc", "-shared", "-fPIC", "-I", ROOT / "crates/nxrt-ep-api/include",
                *([] if enabled else ["-DWITHOUT_DIAGNOSTICS"]),
                ROOT / "scripts/fusion_probe.c", "-o", lib,
            ], check=True)
            probe = subprocess.run(
                [binary, "ablate", "--ep", "external", "--plugin", "--library", lib, "--list"],
                text=True, capture_output=True, check=False,
            )
            if enabled:
                if probe.returncode or json.loads(probe.stdout)["rule"] != "Example":
                    raise SystemExit(f"External discovery failed {probe.stderr}")
            elif not probe.returncode or "no V1 fusion diagnostics" not in probe.stderr:
                raise SystemExit(f"Missing capability was misreported {probe.stderr}")

        model = Path(directory) / "swish.onnx"
        model.write_bytes(b"\x08\x0a" + field(7, graph) + field(8, b"\x10\x1d"))
        cmd = [binary, "ablate", "--model", str(model), "--fusion", "Activation", "--verify-only"]
        result = subprocess.check_output(cmd, text=True)
        rows = [json.loads(line) for line in result.splitlines()]
        if len(rows) != 2 or rows[1]["status"] != "verified" or rows[0]["plan"] == rows[1]["plan"]:
            raise SystemExit(result)
        check_untimed(rows[0])
        check_untimed(rows[1])
        if not rows[1]["observed_rules"] or any(
            rows[1]["stats"][name]["skipped"] == 0 for name in rows[1]["observed_rules"]
        ):
            raise SystemExit(f"Missing evidence for disabled CPU rule {rows[1]}")
        print("Verified CPU Swish selection, fallback plan and parity")
        if mlx_library:
            # Importing before Compute misses lazy specialization and handler decisions.
            mlx = [*cmd, "--ep", "mlx", "--library", mlx_library]
            mlx[mlx.index("Activation")] = "shared/Activation"
            result = subprocess.check_output([*mlx, "--exact"], text=True)
            active, control = map(json.loads, result.splitlines())
            check_untimed(active)
            check_untimed(control)
            if (control["status"] != "verified"
                    or not all(any("path/" in item for item in row["plan"])
                               for row in (active, control))):
                raise SystemExit(result)
            mlx[mlx.index("shared/Activation")] = "mlx/MlxRegional"
            probe = subprocess.run([*mlx, "--exact"], check=False, capture_output=True, text=True)
            inactive = json.loads(probe.stdout.splitlines()[-1])
            check_untimed(inactive)
            if not probe.returncode or inactive["status"] != "unverified":
                raise SystemExit("A pure Swish graph cannot verify partial MLX capture")
            print("Verified MLX execution evidence and inactive regional control")
        cmd[cmd.index("Activation")] = "CpuStorageAttentionFusion"
        # An explicit miss must still replay the active graph and fail without timing.
        cmd[-1:] = ["--verify-reload", "--warmup", "1", "--runs", "3"]
        negative = subprocess.run(cmd, capture_output=True, text=True, check=False)
        active, outcome, replay = map(json.loads, negative.stdout.splitlines())
        for record in (active, outcome, replay):
            check_untimed(record)
        if (negative.returncode != 1 or "1 ablation arms failed validation" not in negative.stderr
                or outcome["status"] != "unverified" or outcome["observed_rules"]
                or outcome["max_abs"] != 0 or replay["status"] != "reloaded"
                or replay["plan"] != active["plan"] or replay["outputs"] != 1 or replay["bytes"] <= 0):
            raise SystemExit(negative.stdout + negative.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench")
    parser.add_argument("--mlx-library", help="trusted MLX plugin built with fusion-ablation")
    parser.add_argument("--drift-library", help="trusted Drift plugin built with fusion-ablation")
    parser.add_argument("--amdgpu-library", help="trusted AMDGPU plugin built with fusion-ablation")
    args = parser.parse_args()
    if (args.mlx_library or args.drift_library or args.amdgpu_library) and not args.bench:
        parser.error("plugin verification requires --bench")
    registry = audit()
    if args.bench:
        smoke(args.bench, registry, args.mlx_library, args.drift_library, args.amdgpu_library)
