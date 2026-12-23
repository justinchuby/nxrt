#!/usr/bin/env python3
"""Verify independent Mobius consumers against exact Cargo release archives.

Run under the shared workload queue. This script never publishes packages.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import tomllib
import urllib.parse
import zipfile
from pathlib import Path

from check_publish_order import ROOT, published_order
from verify_llguidance_registry import QuietHandler, digest, registry_dependencies

SUITES = {
    "author": ("public", {
        "custom_module_and_host_factory_write_portable_onnx",
        "kv_component_emits_portable_and_explicit_variants",
        "custom_pt2_lowering_writes_standard_onnx",
        "registration_and_admission_reject_invalid_contracts",
        "rejected_assemblies_release_provisional_owners",
        "selection_preserves_claims_and_original_errors",
    }),
    "checkpoint": ("public", {
        "independent_checkpoint_convention_keeps_original_weight_owner",
        "compose_audio_conditioned_decoder_with_typed_feedback",
        "resolver_refuses_wrong_revision_and_releases_bad_bindings",
    }),
    "native": ("portable", {
        "native_cpu_reopens_checkpoint_with_only_packaged_external_weights",
        "reopen_audio_conditioned_decoder_and_replay_cache",
        "hand_off_standard_feedback_to_a_guarded_session",
        "native_cpu_reopens_portable_onnx_without_author_or_importers",
    }),
}
CONSTRUCTION_FORBIDDEN = ("nxrt-ep-", "nxrt-session", "nxrt-ort", "ort", "ort-sys")
NATIVE_FORBIDDEN = ("nxrt-ort", "ort", "ort-sys", "nxrt-mobius", "onnx-torch-importer",
                    "onnx-transformers-importer", "onnx-gguf-importer")


def cargo_archive_manifest(archive: Path, name: str, version: str) -> dict:
    with tarfile.open(archive, "r:gz") as source:
        manifest = source.getmember(f"{name}-{version}/Cargo.toml")
        if not manifest.isfile() or manifest.size > 1024 * 1024:
            raise ValueError(f"{archive.name} has an invalid normalized Cargo.toml")
        with source.extractfile(manifest) as stream:
            return tomllib.loads(stream.read().decode("utf-8"))


def populate_index(registry: Path, base: str, packages: Path, version: str) -> dict:
    index = registry / "index"
    index.mkdir()
    (index / "config.json").write_text(json.dumps({"dl": f"{base}/crates/{{crate}}/{{version}}/download"}))
    workspace = set(published_order())
    receipts = {}
    for name in sorted(workspace):
        archive = packages / f"{name}-{version}.crate"
        if not archive.is_file():
            continue
        manifest = cargo_archive_manifest(archive, name, version)
        package = manifest["package"]
        if (package["name"], package["version"]) != (name, version):
            raise ValueError(f"{archive.name} does not contain {name} {version}")
        deps = registry_dependencies(manifest)
        for dep in deps:
            if (dep["package"] or dep["name"]) in workspace:
                # A null index in an alternate registry entry means this same
                # registry. Never silently fetch a workspace crate from crates.io.
                dep["registry"] = None
        record = {
            "name": name, "vers": version, "deps": deps, "cksum": digest(archive),
            "features": {}, "features2": manifest.get("features", {}), "v": 2,
            "yanked": False, "links": package.get("links"), "rust_version": package.get("rust-version"),
        }
        entry = index / name[:2] / name[2:4] / name
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text(json.dumps(record) + "\n")
        download = registry / "crates" / name / version / "download"
        download.parent.mkdir(parents=True)
        shutil.copyfile(archive, download)
        receipts[name] = record["cksum"]
    return receipts


def write_pt2(path: Path) -> None:
    gate, up, result = [{"as_tensor": {"name": name}} for name in ("gate", "up", "out")]
    meta = {
        "dtype": 7, "sizes": [{"as_int": 2}], "strides": [{"as_int": 1}],
        "device": {"type": "cpu"}, "layout": 7,
    }
    entry = {
        "schema_version": {"major": 8, "minor": 20},
        "opset_version": {"aten": 10},
        "torch_version": "2.15.0+cpu",
        "graph_module": {
            "graph": {
                "inputs": [gate, up], "outputs": [result],
                "tensor_values": {name: meta for name in ("gate", "up", "out")},
                "nodes": [{
                    "name": "external_gate", "target": "torch.ops.external.gate.default",
                    "inputs": [{"name": "gate", "arg": gate, "kind": 1},
                               {"name": "up", "arg": up, "kind": 1}],
                    "outputs": [result],
                }],
            },
            "signature": {
                "input_specs": [{"user_input": {"arg": x}} for x in (gate, up)],
                "output_specs": [{"user_output": {"arg": result}}],
            },
        },
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, body in {
            "archive_format": "pt2", "archive_version": "0", ".data/version": "6",
            "byteorder": "little", "models/model.json": json.dumps(entry),
            "data/weights/model_weights_config.json": '{"config": {}}',
            "data/constants/model_constants_config.json": '{"config": {}}',
        }.items():
            archive.writestr(name, body)


def verify_resolution(metadata: dict, directory: Path, cargo_home: Path, index: str,
                      version: str, archives: dict, forbidden: tuple[str, ...]) -> None:
    root = metadata["resolve"]["root"]
    resolved = {node["id"] for node in metadata["resolve"]["nodes"]} - {root}
    workspace = set(published_order())
    cache = (cargo_home / "registry" / "src").resolve()
    locked = {
        (row["name"], row["version"], row.get("source")): row.get("checksum")
        for row in tomllib.loads((directory / "Cargo.lock").read_text(encoding="utf-8"))["package"]
    }
    for package in metadata["packages"]:
        if package["id"] not in resolved:
            continue
        name, source = package["name"], package["source"]
        if any(name == prefix or name.startswith(prefix + "-") or
               (prefix.endswith("-") and name.startswith(prefix)) for prefix in forbidden):
            raise ValueError(f"{directory.name} unexpectedly depends on {name}")
        if not (source or "").startswith(("registry+", "sparse+")):
            raise ValueError(f"{name} resolved through non-registry source {source!r}")
        if not Path(package["manifest_path"]).resolve().is_relative_to(cache):
            raise ValueError(f"{name} is not in this run's fresh Cargo registry cache")
        if name in workspace and (
            source != index or package["version"] != version or name not in archives
            or locked.get((name, version, source)) != archives[name]
        ):
            raise ValueError(f"{name} did not resolve from the exact checksummed conformance archive")


def registry_config(local_index: str, external_index: str | None) -> str:
    config = f"[registries.mobius-conformance]\nindex = {json.dumps(local_index)}\n"
    if external_index is not None:
        config += (
            '[source.crates-io]\nreplace-with = "mobius-external"\n'
            f"[source.mobius-external]\nregistry = {json.dumps('sparse+' + external_index)}\n"
        )
    return config


def external_index_url(value: str) -> str:
    url = urllib.parse.urlsplit(value)
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment or not url.path.endswith("/")
            or any(ch.isspace() or ord(ch) < 32 for ch in value)):
        raise argparse.ArgumentTypeError("use an approved HTTPS sparse index URL ending in /, without credentials, query, or fragment")
    return value


def run(args: argparse.Namespace) -> None:
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("use a new output directory outside the repository")
    output.mkdir(parents=True, exist_ok=False)
    registry = output / "registry"
    registry.mkdir()
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(registry)),
    )
    base = f"http://127.0.0.1:{server.server_port}"
    index = f"sparse+{base}/index/"
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    report = {
        "version": version, "status": "failed", "archives": {}, "tests": {},
        "workspace_index": index, "external_index": args.external_index or "crates.io",
        "rust_toolchain": tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))["toolchain"]["channel"],
        "platform": sys.platform,
    }
    try:
        report["archives"] = receipts = populate_index(registry, base, args.packages.resolve(), version)
        artifacts = output / "artifacts"
        artifacts.mkdir()
        write_pt2(artifacts / "tensor-gate.pt2")
        environment = {
            key: value for key, value in os.environ.items()
            if not key.upper().startswith(("CARGO_SOURCE_", "CARGO_REGISTRIES_CRATES_IO_", "CARGO_REGISTRIES_MOBIUS_CONFORMANCE_"))
        }
        environment.update(CARGO_HOME=str(output / "cargo-home"), CARGO_TARGET_DIR=str(output / "target"),
                           MOBIUS_CONFORMANCE_ARTIFACTS=str(artifacts))
        cargo_home = Path(environment["CARGO_HOME"])
        shutil.copyfile(ROOT / "rust-toolchain.toml", output / "rust-toolchain.toml")
        for name, (target, expected) in SUITES.items():
            if name == "native" and args.construction_only:
                continue
            directory = output / name
            shutil.copytree(ROOT / "examples" / "mobius-authoring" / name, directory)
            (directory / ".cargo").mkdir()
            (directory / ".cargo" / "config.toml").write_text(
                registry_config(index, args.external_index),
            )

            def cargo(phase: str, *argv: str) -> str:
                log = directory / f"{phase}.log"
                with log.open("w", encoding="utf-8") as stderr:
                    result = subprocess.run(
                        ["cargo", *argv], cwd=directory, env=environment,
                        stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8",
                    )
                (directory / f"{phase}.stdout").write_text(result.stdout, encoding="utf-8")
                if result.returncode:
                    raise ValueError(f"{name}/{phase} exited {result.returncode}; inspect {log}")
                return result.stdout

            cargo("lock", "generate-lockfile")
            lock = digest(directory / "Cargo.lock")
            metadata = json.loads(cargo("metadata", "metadata", "--locked", "--format-version", "1"))
            verify_resolution(metadata, directory, cargo_home, index, version, receipts,
                              NATIVE_FORBIDDEN if name == "native" else CONSTRUCTION_FORBIDDEN)
            tests = cargo("test", "test", "--offline", "--locked", "-j", str(args.jobs),
                          "--test", target, "--", "--test-threads=1")
            passed = set(re.findall(r"^test (\S+) \.\.\. ok$", tests, flags=re.MULTILINE))
            counts = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;", tests)
            if passed != expected or counts != [(str(len(expected)), "0", "0")]:
                raise ValueError(f"{name} must pass exactly {sorted(expected)}; inspect {directory / 'test.stdout'}")
            if digest(directory / "Cargo.lock") != lock:
                raise ValueError(f"{name} lockfile changed after resolution")
            report["tests"][name] = sorted(passed)
        report["status"] = "passed"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        (output / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"receipt": str(output / "receipt.json"), "tests": {
        name: len(tests) for name, tests in report["tests"].items()
    }}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, required=True, help="directory of reviewed cargo package archives")
    parser.add_argument("--output", type=Path, required=True, help="new directory outside the checkout")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--external-index", type=external_index_url,
                        help="approved HTTPS sparse mirror for third-party crates.io dependencies only")
    parser.add_argument("--construction-only", action="store_true")
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("jobs must be positive")
    try:
        run(args)
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
