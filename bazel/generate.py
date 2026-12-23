"""Generate the Bazel package inventory from Cargo's default workspace resolution."""

import argparse
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--check",
    action="store_true",
    help="Check the committed inventory without writing it.",
)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]


def cargo(*args):
    run = subprocess.run(
        ["cargo", *args, "--locked"],
        cwd=root,
        encoding="utf-8",
        capture_output=True,
    )
    if run.returncode:
        raise SystemExit(f"cargo {' '.join(args)} failed:\n{run.stderr}")
    return run.stdout


packages = json.loads(cargo("metadata", "--no-deps", "--format-version=1"))["packages"]
tree = cargo(
    "tree",
    "--workspace",
    "--target",
    "all",
    "-e",
    "normal",
    "--no-dedupe",
    "--depth",
    "1",
    "--prefix",
    "depth",
    "--format",
    "{p}|{f}",
)
features = {}
edges = {}
for line in tree.splitlines():
    if not line:
        continue
    package, flags = line[1:].split("|")
    name = package.split()[0]
    if line.startswith("0"):
        edges[name] = deps = set()
        features[name] = flags.split(",") if flags else []
    else:
        deps.add(name)
PLATFORMS = {
    None: "common",
    'cfg(target_os = "linux")': "linux",
    'cfg(all(target_os = "macos", target_arch = "aarch64"))': "apple",
}
# Libraries that need a local SDK. Tests that link them are opt-in.
MANUAL = {"nxrt-ep-mlx", "nxrt-mlx-sys"}


def platform_of(package, dep):
    if dep["target"] not in PLATFORMS:
        raise ValueError(
            f"{package} depends on {dep['name']} under {dep['target']}, which bazel/generate.py "
            "cannot map to a Bazel platform. Add it to PLATFORMS and a config_setting to BUILD.bazel."
        )
    return PLATFORMS[dep["target"]]


def test_features(name):
    """Workspace crate features of `cargo test -p name` beyond the default inventory."""
    tree = cargo(
        "tree",
        "-p",
        name,
        "--target",
        "all",
        "-e",
        "normal,dev",
        "--prefix",
        "none",
        "--format",
        "{p}|{f}",
    )
    extra = {}
    for line in tree.splitlines():
        package, _, flags = line.partition("|")
        crate = package.split()[0] if package else ""
        if crate not in features:
            continue
        flags = flags.removesuffix(" (*)")
        added = set(flags.split(",") if flags else []) - set(features[crate])
        if added:
            extra.setdefault(crate, set()).update(added)
    return {crate: sorted(values) for crate, values in sorted(extra.items())}


by_name = {p["name"]: p for p in packages}
# Only explicit dev-dependency features can add to the workspace resolution.
widened = sorted(
    p["name"]
    for p in packages
    if any(
        "path" in d and d["kind"] == "dev" and d["features"] for d in p["dependencies"]
    )
)
with ThreadPoolExecutor() as pool:
    widened = dict(zip(widened, pool.map(test_features, widened)))
local = {name: deps & edges.keys() for name, deps in edges.items()}
reverse = {}
for name, deps in local.items():
    for dep in deps:
        reverse.setdefault(dep, set()).add(name)


def dependents(crates):
    """Crates that must be rebuilt when the given crates change features."""
    pending, seen = list(crates), set(crates)
    while pending:
        for parent in reverse.get(pending.pop(), ()):
            if parent not in seen:
                seen.add(parent)
                pending.append(parent)
    return seen


def closure(roots):
    pending, seen = list(roots), set(roots)
    while pending:
        for dep in local[pending.pop()]:
            if dep not in seen:
                seen.add(dep)
                pending.append(dep)
    return seen


tracked = subprocess.check_output(
    ["git", "ls-files", "-z"], cwd=root, encoding="utf-8"
).split("\0")
tracked_dirs = {str(Path(f).parent.as_posix()) for f in tracked if f}
for d in list(tracked_dirs):
    while "/" in d:
        d = d.rsplit("/", 1)[0]
        tracked_dirs.add(d)
tracked_files = set(tracked)
# A relative path that climbs out of its directory and then names something.
LITERAL = re.compile(r'"/?((?:\.\./)+\.?[^"\\\n{}./][^"\\\n{}]*)"')
# A workspace-relative path such as "tests/fixtures/tiny-llm".
ROOTED = re.compile(r'"((?:tests|docs|examples|scripts|models|python)/[^"\\\n{}]+)"')


def package_sources(path):
    prefix = path + "/"
    for source in tracked:
        if source.startswith(prefix) and source.endswith(".rs"):
            yield (root / source).read_text(encoding="utf-8", errors="replace")


# Variables that test helpers read to locate a prebuilt cdylib instead of
# running a nested `cargo build`. EP plugins follow nxrt-ort-testkit's scheme.
PLUGIN_VARIABLES = {"nxrt-memory-testplugin": "NXMEM_TESTPLUGIN_PATH"}


def plugin_variable(package):
    """The variable a test reads to locate a plugin cdylib, or None."""
    if package in PLUGIN_VARIABLES:
        return PLUGIN_VARIABLES[package]
    if package.startswith("nxrt-ep-"):
        short = package.removeprefix("nxrt-ep-").replace("-", "_").upper()
        return f"NXRT_{short}_PATH"
    return None


PROGRAM = re.compile(r'Command::new\(\s*"([A-Za-z0-9_.-]+)"')
CARGO = re.compile(r'env!\("CARGO"\)|var(?:_os)?\("CARGO"\)')


def launches(path):
    """External programs that the package's Rust sources start by name."""
    found = set()
    for text in package_sources(path):
        found.update(PROGRAM.findall(text))
        if CARGO.search(text):
            found.add("cargo")
    return sorted(found)


FIND_PLUGIN = re.compile(
    r'find_plugin_cdylib(?:_with_features)?\(\s*(?:"([^"]+)"|(env!\("CARGO_PKG_NAME"\)))'
)


def plugins(name, path, cdylibs):
    """Plugin cdylibs the package's tests locate, mapped to their variables."""
    found = set()
    for text in package_sources(path):
        found.update(p for p in cdylibs if plugin_variable(p) in text)
        if "find_cpu_plugin_cdylib" in text:
            found.add("nxrt-ep-cpu-plugin")
        for package, own in FIND_PLUGIN.findall(text):
            found.add(name if own else package)
    return {p: plugin_variable(p) for p in sorted(found & set(cdylibs))}


def repository_data(path):
    """Checked-in paths outside the package that its Rust sources name.

    Tests reach them from `CARGO_MANIFEST_DIR` or the source file directory.
    Declaring them lets Bazel rebuild and rerun the tests when they change.
    """
    found = set()
    prefix = path + "/"
    for source in tracked:
        if not source.startswith(prefix) or not source.endswith(".rs"):
            continue
        text = (root / source).read_text(encoding="utf-8", errors="replace")
        candidates = [
            (literal, (Path(source).parent.as_posix(), path))
            for literal in LITERAL.findall(text)
        ] + [(literal, (".",)) for literal in ROOTED.findall(text)]
        for literal, bases in candidates:
            for base in bases:
                target = os.path.normpath(os.path.join(base, literal)).replace("\\", "/")
                target = target.rstrip("/")
                if target.startswith("..") or target == path or target.startswith(prefix):
                    continue
                if target in tracked_files:
                    found.add(target)
                elif target in tracked_dirs and target != ".":
                    found.add(target + "/**")
    dirs = [d[: -len("/**")] for d in found if d.endswith("/**")]
    return sorted(
        f
        for f in found
        if not any(f != d + "/**" and f.startswith(d + "/") for d in dirs)
    )


configs = {}
result = {}
for package in sorted(packages, key=lambda p: p["name"]):
    name = package["name"]
    entry = {
        "path": Path(package["manifest_path"]).parent.relative_to(root).as_posix(),
        "version": package["version"],
    }
    entry["features"] = features[name]
    by_platform = {}
    dev = {}
    for dep in package["dependencies"]:
        if "path" not in dep or dep["name"] == name:
            continue
        if dep["kind"] == "dev":
            dev.setdefault(platform_of(name, dep), set()).add(dep["name"])
        elif not dep["kind"] and dep["name"] in edges[name]:
            by_platform.setdefault(platform_of(name, dep), []).append(dep["name"])
    entry["deps"] = {
        key: sorted(set(values)) for key, values in sorted(by_platform.items())
    }
    for platform, values in dev.items():
        values -= set(entry["deps"].get("common", []) + entry["deps"].get(platform, []))
        if platform == "common" and any(values & set(v) for v in entry["deps"].values()):
            raise ValueError(
                f"{name} has a platform-specific normal dependency that is also a dev-dependency. "
                "Teach bazel/generate.py to split it by platform."
            )
    dev = {platform: values for platform, values in dev.items() if values}
    tests = {}
    bin_tests = []
    for t in package["targets"]:
        if not t.get("test", True):
            if set(t["kind"]) & {"lib", "rlib", "cdylib", "staticlib"}:
                raise ValueError(
                    f"{name} library sets test = false. Teach bazel/rust.bzl to skip its unit tests."
                )
            continue
        enabled = set(t.get("required-features", [])) <= set(features[name])
        if t["kind"] == ["bin"] and enabled:
            bin_tests.append(t["name"])
        if t["kind"] == ["test"]:
            if not t.get("harness", True):
                raise ValueError(
                    f"{name} test {t['name']} sets harness = false. Teach bazel/rust.bzl to run it."
                )
            # A test whose required features are off is not built by `cargo test` either.
            if enabled:
                tests[t["name"]] = Path(t["src_path"]).relative_to(root).as_posix()
    spec = {}
    cdylibs = sorted(
        p["name"]
        for p in packages
        if any("cdylib" in t["kind"] for t in p["targets"]) and plugin_variable(p["name"])
    )
    located = plugins(name, entry["path"], cdylibs)
    if located:
        spec["plugins"] = located
    programs = launches(entry["path"])
    # PyO3 test binaries load the Python runtime library from PATH on Windows.
    if any(dep["name"] == "pyo3" for dep in package["dependencies"]):
        programs = sorted(set(programs) | {"python"})
    if programs:
        spec["programs"] = programs
    data = repository_data(entry["path"])
    if data:
        spec["data"] = data
    if bin_tests:
        spec["bins"] = sorted(bin_tests)
    if tests:
        spec["tests"] = dict(sorted(tests.items()))
    if dev:
        spec["dev"] = {key: sorted(values) for key, values in sorted(dev.items())}
    extra = widened.get(name)
    if extra:
        rebuilt = dependents(extra) & closure(
            [name] + [d for values in dev.values() for d in values]
        )
        key = json.dumps(extra, sort_keys=True)
        config = configs.setdefault(key, {"name": name, "extra": extra, "variants": set()})
        config["variants"] |= rebuilt
        spec["config"] = config["name"]
    roots = {name} | {d for values in dev.values() for d in values}
    if closure(roots) & MANUAL:
        spec["tags"] = ["manual"]
    if spec:
        entry["test"] = spec
    for t in package["targets"]:
        if t["kind"] == ["bin"]:
            if set(t.get("required-features", [])) <= set(features[name]):
                entry.setdefault("bins", {})[t["name"]] = (
                    Path(t["src_path"]).relative_to(root).as_posix()
                )
        elif set(t["kind"]) & {"lib", "rlib", "cdylib", "staticlib"}:
            entry["lib"] = t["name"]
            entry["types"] = t["kind"]
            entry["src"] = Path(t["src_path"]).relative_to(root).as_posix()
    result[name] = entry
if result.keys() != edges.keys():
    raise ValueError(
        "Cargo metadata and cargo tree disagree on workspace membership. Check the workspace manifests."
    )
labels = set()
for name, entry in result.items():
    labels.update([name, name + "-lib", name + "-shared", name + "-static", name + "-test", name + "-tests", name + "-cdylib"])
    labels.update(entry.get("bins", {}))
for name, entry in result.items():
    test = entry.get("test", {})
    for label in [f"{name}-test-{t}" for t in test.get("tests", {})] + [
        f"{name}-test-bin-{b}" for b in test.get("bins", [])
    ]:
        if label in labels:
            raise ValueError(f"Bazel label {label} is ambiguous. Rename the Cargo test.")
        labels.add(label)
test_configs = {
    c["name"]: {"extra": c["extra"], "variants": sorted(c["variants"])}
    for c in sorted(configs.values(), key=lambda c: c["name"])
}
output = root / "bazel/packages.bzl"
inventory = (
    '"""Generated by bazel/generate.py from Cargo manifests."""\n\nPACKAGES = {\n'
    + "".join(
        "    " + json.dumps(n) + ": " + json.dumps(e) + ",\n" for n, e in result.items()
    )
    + "}\n\n"
    + "# Features that dev-dependencies add under `cargo test -p <name>`, and the\n"
    + "# workspace libraries rebuilt with them for that package's tests.\n"
    + "TEST_CONFIGS = {\n"
    + "".join(
        "    " + json.dumps(n) + ": " + json.dumps(c) + ",\n"
        for n, c in test_configs.items()
    )
    + "}\n"
).encode("utf-8")
if args.check:
    if not output.exists() or output.read_bytes() != inventory:
        parser.error(
            "bazel/packages.bzl is stale. Run python bazel/generate.py and commit the updated inventory."
        )
else:
    output.write_bytes(inventory)
