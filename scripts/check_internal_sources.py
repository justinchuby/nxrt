"""Check nxrt workspace manifests and lockfile without running Cargo or project code.

Run python3 -I scripts/check_internal_sources.py from the repository root.
This covers the root workspace, including renamed and target-specific edges.
"""
import argparse
import sys
import tomllib
from pathlib import Path


def key(name):
    return name.lower().replace("_", "-")


def check(root):
    root = root.resolve(strict=True)

    def inside(path):
        path = path.resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"{path} escapes the checkout. Use a local package directory.")
        return path

    def read(path):
        with inside(path).open("rb") as file:
            return tomllib.load(file)

    workspace = read(root / "Cargo.toml")
    ws = workspace["workspace"]
    if "package" in workspace or ws.get("exclude") or not ws["members"]:
        raise ValueError("Expected the nxrt virtual workspace with explicit members.")
    packages = {}
    names = {}
    for member in ws["members"]:
        if any(ch in member for ch in "*?["):
            raise ValueError(f"Expand workspace member {member!r} into explicit paths before checking.")
        base = inside(root / member)
        doc = read(base / "Cargo.toml")
        name = doc["package"]["name"]
        if key(name) in names or base in packages:
            raise ValueError(f"Duplicate workspace name or path for {name!r}.")
        names[key(name)] = (name, base)
        packages[base] = doc

    def internal(name):
        k = key(name)
        return (k in names or k in {"nxrt", "onnx-genai", "onnx-std", "onnx-model-package",
                                     "onnx-std-python", "onnx-diffusers-importer", "onnx-gguf-importer", "onnx-transformers-importer",
                                     "onnx-torch-importer"}
                or k.startswith(("nxrt-", "onnx-runtime-", "onnx-genai-")))

    errors = []
    for table in workspace.get("patch", {}).values():
        for alias, dep in table.items():
            name = dep.get("package", alias) if isinstance(dep, dict) else alias
            if internal(alias) or internal(name):
                errors.append(f"Remove the [patch] override for internal package {name}.")
    for spec in workspace.get("replace", {}):
        name = spec.split("#")[-1].split(":")[0]
        if internal(name):
            errors.append(f"Remove the [replace] override for internal package {name}.")

    edges = 0
    for base, doc in [(root, ws), *packages.items()]:
        for section in [doc, *doc.get("target", {}).values()]:
            for kind in ("dependencies", "dev-dependencies", "build-dependencies"):
                for alias, raw in section.get(kind, {}).items():
                    parent = base
                    dep = {"version": raw} if isinstance(raw, str) else raw
                    if dep.get("workspace"):
                        if base == root or any(k in dep for k in ("path", "package", "git", "registry", "version")):
                            raise ValueError(f"Invalid inherited dependency {alias} in {base}.")
                        parent = root
                        raw = ws["dependencies"][alias]
                        dep = {"version": raw} if isinstance(raw, str) else raw
                    name = dep.get("package", alias)
                    if not internal(name) and not internal(alias):
                        continue
                    label = f"{base.relative_to(root)}/Cargo.toml [{kind}] {alias} ({name})"
                    if "path" not in dep or any(k in dep for k in ("git", "registry", "registry-index")):
                        errors.append(f"{label} must use a workspace path without a remote source.")
                        continue
                    target = inside(parent / dep["path"])
                    if names.get(key(name)) != (name, target):
                        errors.append(f"{label} must point to its declared workspace member.")
                        continue
                    if (version := dep.get("version")) is not None:
                        local = packages[target]["package"]["version"]
                        if isinstance(local, dict) and local.get("workspace"):
                            local = ws["package"]["version"]
                        if version != "=" + local:
                            errors.append(f"{label} must pin ={local} when specifying a version.")
                    edges += int(base != root)

    lock = read(root / "Cargo.lock")
    local = set()
    for row in [*lock["package"], *lock.get("patch", {}).get("unused", [])]:
        name = row["name"]
        if not internal(name):
            continue
        if "source" in row or "replace" in row:
            errors.append(f"Cargo.lock contains an external or replaced internal package {name}. "
                          "Inspect the dependency chain and restore the trusted path and lockfile.")
        else:
            local.add(name)
    if local != {name for name, _ in names.values()}:
        errors.append("Internal lockfile names differ from workspace members. Review both before building.")
    if errors:
        raise ValueError("\n".join(errors))
    return len(packages), edges


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path.cwd())
    try:
        count, edges = check(parser.parse_args().root)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        sys.exit(f"STOP before running Cargo. {exc}")
    print(f"PASS: {count} workspace packages, {edges} internal path dependencies, "
          "no external copies of internal crates in Cargo.lock.")
