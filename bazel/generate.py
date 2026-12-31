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


def test_features(name, enabled=()):
    """Workspace crate features of `cargo test -p name` beyond the default inventory."""
    tree = cargo(
        "tree",
        "-p",
        name,
        *(["--features", ",".join(enabled)] if enabled else []),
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


def dependents(crates, added=None):
    """Crates that must be rebuilt when the given crates change features."""
    pending, seen = list(crates), set(crates)
    while pending:
        crate = pending.pop()
        parents = set(reverse.get(crate, ()))
        parents |= {p for p, deps in (added or {}).items() if crate in deps}
        for parent in parents:
            if parent not in seen:
                seen.add(parent)
                pending.append(parent)
    return seen


def closure(roots, added=None):
    pending, seen = list(roots), set(roots)
    while pending:
        crate = pending.pop()
        for dep in local[crate] | (added or {}).get(crate, set()):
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
INCLUDE = re.compile(r'\binclude(?:_str|_bytes)?!\s*\(\s*"([^"\\\n]+)"\s*,?\s*\)')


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
    # Shared Rust test helpers can include sibling files outside the consuming
    # crate. Resolve each literal relative to the file that contains it.
    pending = [f for f in found if f.endswith(".rs")]
    while pending:
        source = pending.pop()
        text = (root / source).read_text(encoding="utf-8", errors="replace")
        for literal in INCLUDE.findall(text):
            target = os.path.normpath(Path(source).parent / literal).replace("\\", "/")
            if (
                target in tracked_files
                and target not in found
                and not target.startswith(prefix)
            ):
                found.add(target)
                if target.endswith(".rs"):
                    pending.append(target)
    dirs = [d[: -len("/**")] for d in found if d.endswith("/**")]
    return sorted(
        f
        for f in found
        if not any(f != d + "/**" and f.startswith(d + "/") for d in dirs)
    )


def declaration(parent, child):
    """Platforms under which a workspace crate normally depends on a package."""
    found = [
        d for d in by_name[parent]["dependencies"] if d["name"] == child and not d["kind"]
    ]
    for dep in found:
        if dep.get("rename"):
            raise ValueError(
                f"{parent} renames its optional dependency {child}. Teach bazel/generate.py to alias it."
            )
    return sorted({platform_of(parent, d) for d in found})


def feature_config(name, enabled):
    """Resolve `cargo test -p name --features ...` as a test configuration.

    Returns the features, workspace edges and external crates that the
    features add to the default inventory, and the libraries rebuilt with them.
    """
    tree = cargo(
        "tree",
        "-p",
        name,
        "--features",
        ",".join(enabled),
        "--target",
        "all",
        "-e",
        "normal",
        "--prefix",
        "depth",
        "--format",
        "{p}",
    )
    deps, crates, stack = {}, {}, []
    dev_external = {
        dep["name"] for dep in by_name[name]["dependencies"]
        if dep["kind"] == "dev" and dep["target"] is None and not dep.get("rename")
    }
    also_dev = set()
    for line in tree.splitlines():
        match = re.match(r"(\d+)(\S+) v(\S+)", line)
        if not match:
            continue
        depth, crate, version = int(match[1]), match[2], match[3]
        del stack[depth:]
        parent = stack[-1] if stack else None
        stack.append(crate)
        if parent not in features or crate in edges[parent]:
            continue
        for platform in declaration(parent, crate):
            if crate in features:
                deps.setdefault(parent, {}).setdefault(platform, set()).add(crate)
            else:
                label = f"@crates//{crate}-{version}"
                crates.setdefault(parent, {}).setdefault(platform, set()).add(label)
                if parent == name and crate in dev_external:
                    also_dev.add(label)
    extra = test_features(name, enabled)
    added = {
        parent: {d for values in platforms.values() for d in values}
        for parent, platforms in deps.items()
    }
    dev = {
        d["name"]
        for d in by_name[name]["dependencies"]
        if "path" in d and d["kind"] == "dev"
    }
    changed = set(extra) | set(deps) | set(crates)
    variants = dependents(changed, added) & closure({name} | dev, added)
    nested = lambda edges: {
        crate: {platform: sorted(values) for platform, values in sorted(platforms.items())}
        for crate, platforms in sorted(edges.items())
    }
    config = {"extra": extra, "variants": sorted(variants)}
    if deps:
        config["deps"] = nested(deps)
    if crates:
        config["crates"] = nested(crates)
    if also_dev:
        config["also_dev"] = sorted(also_dev)
    config["features"] = [f"{name}/{f}" for f in enabled]
    return config


configs = {}
feature_configs = {}


def required(name, target):
    """The test configuration that enables a target's required features, or None."""
    missing = sorted(set(target.get("required-features", [])) - set(features[name]))
    if not missing:
        return None
    for feature in missing:
        if feature not in by_name[name]["features"]:
            raise ValueError(
                f"{name} target {target['name']} requires {feature}, which is not a feature of "
                "the package. Fix required-features in its Cargo.toml."
            )
    config = "+".join([name] + missing)
    if config not in feature_configs:
        feature_configs[config] = feature_config(name, missing)
    return config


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
    # An unconditional test dependency may already be supplied by a
    # platform-specific production edge. Add it only on the remaining hosts.
    common = dev.get("common", set())
    for dep in sorted(common):
        excluded = [key for key, values in entry["deps"].items() if dep in values]
        if excluded:
            common.remove(dep)
            dev.setdefault("except_" + "_".join(excluded), set()).add(dep)
    dev = {platform: values for platform, values in dev.items() if values}
    tests = {}
    test_configs_of = {}
    bin_tests = []
    for t in package["targets"]:
        if not t.get("test", True):
            if set(t["kind"]) & {"lib", "rlib", "cdylib", "staticlib"}:
                raise ValueError(
                    f"{name} library sets test = false. Teach bazel/rust.bzl to skip its unit tests."
                )
            continue
        if t["kind"] == ["bin"]:
            bin_tests.append(t["name"])
        if t["kind"] == ["test"]:
            if not t.get("harness", True):
                raise ValueError(
                    f"{name} test {t['name']} sets harness = false. Teach bazel/rust.bzl to run it."
                )
            tests[t["name"]] = Path(t["src_path"]).relative_to(root).as_posix()
            # Skipped unless --//bazel:features enables its required features.
            config = required(name, t)
            if config:
                test_configs_of[t["name"]] = config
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
    if test_configs_of:
        spec["features"] = dict(sorted(test_configs_of.items()))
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
            entry.setdefault("bins", {})[t["name"]] = (
                Path(t["src_path"]).relative_to(root).as_posix()
            )
            config = required(name, t)
            if config:
                entry.setdefault("bin_features", {})[t["name"]] = config
        elif set(t["kind"]) & {"lib", "rlib", "cdylib", "staticlib"}:
            entry["lib"] = t["name"]
            entry["types"] = t["kind"]
            entry["src"] = Path(t["src_path"]).relative_to(root).as_posix()
    result[name] = entry
if result.keys() != edges.keys():
    raise ValueError(
        "Cargo metadata and cargo tree disagree on workspace membership. Check the workspace manifests."
    )
def bin_target(binary):
    """Mirror bazel/rust.bzl bin_label: suffix a binary named after a library target."""
    spec = result.get(binary, {})
    types = spec.get("types", [])
    library = "lib" in spec and ("lib" in types or "rlib" in types or types == ["cdylib"])
    return binary + "-bin" if library and binary not in ["nxrt", "nxrt-router"] else binary


labels = set()
for name, entry in result.items():
    labels.update([name, name + "-lib", name + "-shared", name + "-static", name + "-test", name + "-tests", name + "-cdylib"])
    labels.update(bin_target(b) for b in entry.get("bins", {}))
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
for name, config in feature_configs.items():
    if name in test_configs:
        raise ValueError(f"Test configuration {name} is ambiguous. Rename the Cargo feature.")
    test_configs[name] = config
test_configs = dict(sorted(test_configs.items()))
output = root / "bazel/packages.bzl"
inventory = (
    '"""Generated by bazel/generate.py from Cargo manifests."""\n\nPACKAGES = {\n'
    + "".join(
        "    " + json.dumps(n) + ": " + json.dumps(e) + ",\n" for n, e in result.items()
    )
    + "}\n\n"
    + "# Features that dev-dependencies, or the `--//bazel:features` that a target\n"
    + "# requires, add under `cargo test -p <name>`, the dependencies they enable and\n"
    + "# the workspace libraries rebuilt with them for that package's tests.\n"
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
