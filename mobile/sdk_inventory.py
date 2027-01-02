"""Inspect staged NXRT SDKs offline. No compiler, network or archive extraction."""

import argparse
import hashlib
import io
import json
import plistlib
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

VARIANTS = {
    "core": ["core"],
    "hub": ["core", "hub"],
    "text": ["core", "text"],
    "hub-text": ["core", "hub", "text"],
    "workflow": ["core", "workflow"],
    "hub-text-workflow": ["core", "hub", "text", "workflow"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_info(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def member_hash(archive, name):
    with archive.open(name) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def android(root, version):
    demo = f"nxrt-playground-{version}.zip"
    files = {"LICENSE": file_info(root / "LICENSE"), demo: file_info(root / demo)}
    with zipfile.ZipFile(root / demo) as sample:
        app = "sample/android/playground/"
        sample.getinfo(app + "settings.gradle.kts")
        sample.getinfo(app + "src/main/kotlin/ai/nxrt/playground/PlaygroundActivity.kt")
        properties = sample.read(app + "gradle.properties").decode().splitlines()
        require(
            f"nxrtVersion={version}" in properties, f"{demo} targets a different SDK"
        )
    packages = {}
    for variant, features in VARIANTS.items():
        name = f"nxrt-{variant}"
        base = f"ai/nxrt/{name}/{version}/{name}-{version}"
        for suffix in (".aar", ".pom", ".module", "-sources.jar"):
            key = base + suffix
            info = file_info(root / key)
            checksum = (root / (key + ".sha256")).read_text().strip()
            require(
                info["sha256"] == checksum, f"{key} differs from its Maven checksum"
            )
            files[key] = info

        module = json.loads((root / (base + ".module")).read_bytes())
        component = module["component"]
        pom = ElementTree.parse(root / (base + ".pom"))
        for field, tag, value in (
            ("group", "groupId", "ai.nxrt"),
            ("module", "artifactId", name),
            ("version", "version", version),
        ):
            require(
                component[field] == value and pom.findtext("{*}" + tag) == value,
                f"{name} has inconsistent {field} in Gradle metadata or POM",
            )
        dependencies = {
            node.findtext("{*}artifactId") for node in pom.findall(".//{*}dependency")
        }
        require(
            ("kotlinx-coroutines-core" in dependencies)
            == ("hub" in features or "workflow" in features),
            f"{name} has inconsistent coroutine dependencies",
        )
        referenced = set()
        for entry in module["variants"]:
            for item in entry["files"]:
                key = f"ai/nxrt/{name}/{version}/" + item["url"]
                referenced.add(key)
                require(
                    key in files and item["sha256"] == files[key]["sha256"],
                    f"{name} Gradle metadata references a missing or stale {key}",
                )

        require(
            referenced == {base + ".aar", base + "-sources.jar"},
            f"{name} has incomplete Gradle publications",
        )
        with zipfile.ZipFile(root / (base + ".aar")) as aar:
            libs = [p for p in aar.namelist() if p.endswith(".so")]
            require(
                libs == ["jni/arm64-v8a/libnxrt_jni.so"],
                f"{name} has unexpected libraries {libs}",
            )
            with zipfile.ZipFile(io.BytesIO(aar.read("classes.jar"))) as jar:
                wrappers = {
                    "ModelSource",
                    "LocalFileSource",
                    "StagingPolicy",
                    "ModelStore",
                    "ValidationScope",
                }
                if "hub" in features:
                    wrappers.update({"HubSelection", "HubInstaller"})
                if "workflow" in features:
                    wrappers.update(
                        {"Workflow", "Model", "GenerationEvent", "Utterances", "ClassificationModel", "ForegroundModel", "Synthesizer", "PublicationModel"}
                    )
                with zipfile.ZipFile(root / (base + "-sources.jar")) as sources:
                    for wrapper in wrappers:
                        jar.getinfo(f"ai/nxrt/{wrapper}.class")
                        source = {
                            "ClassificationModel": "Model",
                            "ForegroundModel": "Model",
                            "Synthesizer": "Model",
                            "PublicationModel": "Model",
                            "LocalFileSource": "ModelSource",
                            "StagingPolicy": "ModelSource",
                        }.get(wrapper, wrapper)
                        sources.getinfo(f"ai/nxrt/{source}.kt")
                for wrapper in ("HubSelection", "HubInstaller"):
                    require(
                        (f"ai/nxrt/{wrapper}.class" in jar.namelist())
                        == ("hub" in features),
                        f"{name} has the wrong {wrapper} capability",
                    )
                bindings = sorted(
                    p for p in jar.namelist() if p.endswith("Native.class")
                )
            expected = ["Native", "ConcurrencyLimiterNative", "StateNative"]
            for feature, binding in (
                ("hub", "HubNative"),
                ("text", "TextNative"),
                ("workflow", "WorkflowNative"),
                ("workflow", "ModelNative"),
                ("workflow", "StreamNative"),
                ("workflow", "UtteranceNative"),
            ):
                if feature in features:
                    expected.append(binding)
            require(
                bindings == sorted(f"ai/nxrt/{b}.class" for b in expected),
                f"{name} has inconsistent native bindings {bindings}",
            )
            manifest = ElementTree.fromstring(aar.read("AndroidManifest.xml"))
            sdk = manifest.find("uses-sdk")
            require(sdk is not None, f"{name} manifest lacks uses-sdk")
            minimum = sdk.attrib[
                "{http://schemas.android.com/apk/res/android}minSdkVersion"
            ]
            require(minimum == "26", f"{name} has unexpected minSdk {minimum}")
            packages[f"ai.nxrt:{name}:{version}"] = {
                "features": features,
                "minSdk": int(minimum),
                "abi": libs[0].split("/")[1],
                "jniSha256": member_hash(aar, libs[0]),
            }
    return {"packages": packages, "files": files}


def symbol_pairs(packages, version, symbols, tools=None):
    """Only staging uses NDK tools. Recheck both sides offline by content."""
    pairs = {}
    for variant in VARIANTS:
        coordinate = f"ai.nxrt:nxrt-{variant}:{version}"
        package = packages[coordinate]
        flavor = variant.replace("hub-text", "hubText").replace("-workflow", "Workflow")
        path = f"{version}/{flavor}/{package['abi']}/libnxrt_jni.so"
        source = symbols / path
        pair = {"path": path, "jniSha256": package["jniSha256"], **file_info(source)}
        if tools is not None:
            details = subprocess.check_output(
                [tools / "llvm-readelf", "-n", "-S", source], text=True
            )
            ids = re.findall(r"Build ID: ([0-9a-f]+)", details)
            require(
                len(ids) == 1 and re.search(r"\.symtab\s+SYMTAB\b", details),
                f"{source} must contain one build ID and an unstripped symbol table",
            )
            with tempfile.TemporaryDirectory() as scratch:
                stripped = Path(scratch) / "libnxrt_jni.so"
                subprocess.run(
                    [tools / "llvm-strip", "--strip-unneeded", "-o", stripped, source],
                    check=True,
                )
                require(
                    file_info(stripped)["sha256"] == pair["jniSha256"],
                    f"Stripping {source} did not reproduce the JNI library in {coordinate}",
                )
            pair["buildId"] = ids[0]
        pairs[coordinate] = pair
    return pairs


def verify_pairs(expected, actual):
    require(
        isinstance(expected, dict) and expected.keys() == actual.keys(),
        "Symbol inventory does not cover the selected Maven coordinates",
    )
    for coordinate, pair in actual.items():
        saved = expected[coordinate]
        require(
            isinstance(saved, dict)
            and isinstance(saved.get("buildId"), str)
            and re.fullmatch(r"[0-9a-f]+", saved["buildId"])
            and saved == {**pair, "buildId": saved["buildId"]},
            f"{coordinate} and {pair['path']} do not match the staged pair",
        )
        print(f"{coordinate} Build ID {saved['buildId']} {pair['path']}")


def snapshot_checksums(symbols, pairs):
    """Publish only the exact symbol tree verified against this Maven snapshot."""
    expected = {pair["path"]: pair["sha256"] for pair in pairs.values()}
    require(
        expected and len(expected) == len(pairs),
        "Each SDK coordinate needs a distinct symbol file",
    )
    actual = set()
    for path in symbols.rglob("*"):
        require(not path.is_symlink(), f"Unexpected symbol symlink {path}")
        if not path.is_dir() and path != symbols / "SHA256SUMS":
            actual.add(path.relative_to(symbols).as_posix())
    require(
        actual == expected.keys(),
        f"Unexpected or missing symbol files: {sorted(actual ^ expected.keys())}",
    )
    (symbols / "SHA256SUMS").write_text(
        "".join(f"{expected[path]}  {path}\n" for path in sorted(expected))
    )


def apple(root, version, suffix):
    workflow = suffix == "-workflow"
    names = [f"{name}{suffix}-{version}.zip" for name in ("CNXRT", "nxrt-swift")]
    prefix = "CNXRT.xcframework/"
    embedded = "sdk/apple/Artifacts/"
    headers = {"nxrt.h", "nxrt_hub.h", "nxrt_text.h", "module.modulemap"}
    if workflow:
        headers.add("nxrt_workflow.h")
    slices = {}
    shared_headers = {}
    with (
        zipfile.ZipFile(root / names[0]) as native,
        zipfile.ZipFile(root / names[1]) as swift,
    ):
        swift.getinfo("sdk/LICENSE")
        swift.getinfo("sdk/native/external.pin.json")
        if workflow:
            swift.getinfo("sdk/native/tests/classifier.json")
            swift.getinfo("sdk/native/tests/projection.yaml")
            for fixture in ("chat", "generation", "completion", "dual"):
                swift.getinfo(f"sdk/native/{fixture}.nxrtpackage")
                swift.getinfo(f"sdk/native/{fixture}.pin.json")
            for member in ("inference_metadata.yaml", "dialog.jinja", "text.json", "head.onnx.textproto"):
                swift.getinfo(f"sdk/native/tests/generation/{member}")
            for module in ("Model", "Speech", "Utterances"):
                swift.getinfo(f"sdk/apple/Sources/NXRTWorkflow/{module}.swift")
            swift.getinfo("sdk/apple/Sources/NXRTWorkflow/Generation.swift")
            swift.getinfo("sdk/native/chat.nxrtpackage")
            swift.getinfo("sdk/native/tests/workflow/inference_metadata.json")
            project = "sdk/apple/Playground/Playground.xcodeproj/"
            swift.getinfo(project + "project.pbxproj")
            script = swift.getinfo("sdk/apple/embed-metal.sh")
            require(
                (script.external_attr >> 16) & 0o100,
                "embed-metal.sh must be executable",
            )
            lock = project + "project.xcworkspace/xcshareddata/swiftpm/Package.resolved"
            require(
                json.loads(swift.read(lock))["pins"]
                == json.loads(swift.read("sdk/apple/HuggingFace/Package.resolved"))[
                    "pins"
                ],
                "Playground and NXRTHuggingFace SwiftPM pins differ",
            )
        for path in (
            "Package.swift",
            "Sources/NXRT/ValidationScope.swift",
            "Sources/NXRTModelSource/ModelSource.swift",
            "Sources/NXRTModelSource/ModelStore.swift",
            "Sources/NXRTHub/HubSelection.swift",
            "Sources/NXRTHub/HubInstaller.swift",
            "HuggingFace/Package.swift",
            "HuggingFace/Package.resolved",
            "HuggingFace/Sources/NXRTHuggingFace/HuggingFaceSource.swift",
        ):
            swift.getinfo("sdk/apple/" + path)
        for archive in (native, swift):
            paths = archive.namelist()
            require(
                len(paths) == len(set(paths)),
                f"{archive.filename} contains duplicate entries",
            )
        entries = {
            p for p in native.namelist() if p.startswith(prefix) and not p.endswith("/")
        }
        packaged = {
            p.removeprefix(embedded)
            for p in swift.namelist()
            if p.startswith(embedded + prefix) and not p.endswith("/")
        }
        require(
            entries == packaged, "SwiftPM and standalone XCFramework contents differ"
        )
        digests = {}
        for path in sorted(entries):
            digests[path] = member_hash(native, path)
            require(
                digests[path] == member_hash(swift, embedded + path),
                f"SwiftPM differs for {path}",
            )
        info = plistlib.loads(native.read(prefix + "Info.plist"))
        for lib in info["AvailableLibraries"]:
            key = lib["LibraryIdentifier"]
            platform = lib["SupportedPlatform"]
            variant = lib.get("SupportedPlatformVariant")
            expected = f"{platform}-arm64" + (f"-{variant}" if variant else "")
            require(
                key == expected
                and key not in slices
                and lib["SupportedArchitectures"] == ["arm64"],
                f"Unexpected architecture or duplicate slice {key}",
            )
            directory = prefix + key + "/"
            folder = directory + lib["HeadersPath"] + "/"
            actual = {p.removeprefix(folder) for p in entries if p.startswith(folder)}
            require(
                actual == headers,
                f"{key} header inventory differs from {sorted(headers)}",
            )
            for header in headers:
                digest = digests[folder + header]
                require(
                    shared_headers.setdefault(header, digest) == digest,
                    f"{key} has a different {header} from the other slices",
                )
            slices[key] = digests[directory + lib["LibraryPath"]]
        require(
            set(slices) == {"ios-arm64", "ios-arm64-simulator", "macos-arm64"},
            f"Unexpected XCFramework slices {sorted(slices)}",
        )
    return {
        "features": VARIANTS["hub-text"] + (["workflow"] if workflow else []),
        "sliceSha256": slices,
        "files": {name: file_info(root / name) for name in names},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("android", "apple", "apple-workflow"))
    parser.add_argument("root", type=Path)
    parser.add_argument("version")
    parser.add_argument(
        "--write", action="store_true", help="Stage a new inventory instead of checking"
    )
    parser.add_argument(
        "--symbols", type=Path, help="Root of the separate Android native symbols"
    )
    parser.add_argument(
        "--ndk-bin", type=Path, help="NDK LLVM bin directory for Android staging only"
    )
    parser.add_argument(
        "--snapshot-checksums",
        action="store_true",
        help="Write SHA256SUMS for an exact, verified Android symbol snapshot",
    )
    args = parser.parse_args()
    if args.snapshot_checksums and (args.write or not args.symbols):
        parser.error("Use --snapshot-checksums with --symbols when verifying a snapshot.")
    if args.kind == "android" and args.write:
        if not args.symbols or not args.ndk_bin:
            parser.error(
                "Android staging requires --symbols and --ndk-bin. Use mobile/android/stage-maven.sh."
            )
    elif args.ndk_bin or (args.kind != "android" and args.symbols):
        parser.error(
            "--symbols is for Android only. Use --ndk-bin only while staging Android."
        )
    require(
        re.fullmatch(r"[0-9][A-Za-z0-9.+-]*", args.version),
        "Specify the exact release version",
    )
    root, version = args.root, args.version
    data = (
        android(root, version)
        if args.kind == "android"
        else apple(root, version, args.kind.removeprefix("apple"))
    )
    data.update(schemaVersion=1, version=version, distribution=args.kind)
    output = root / f"nxrt-{args.kind}-{version}.json"
    index = root / f"nxrt-android-symbols-{version}.json"
    if args.kind == "android":
        if args.write:
            pairs = symbol_pairs(data["packages"], version, args.symbols, args.ndk_bin)
            index.write_text(json.dumps(pairs, indent=2, sort_keys=True) + "\n")
        data["files"][index.name] = file_info(index)
    if args.write:
        output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    else:
        require(
            json.loads(output.read_bytes()) == data,
            f"{output} differs from the SDK files",
        )
        if args.symbols:
            pairs = symbol_pairs(data["packages"], version, args.symbols)
            verify_pairs(json.loads(index.read_bytes()), pairs)
            if args.snapshot_checksums:
                snapshot_checksums(args.symbols, pairs)
    print(f"{args.kind} {version}: {len(data['files'])} files in {output}")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        subprocess.CalledProcessError,
        ValueError,
        KeyError,
        TypeError,
        zipfile.BadZipFile,
        ElementTree.ParseError,
        plistlib.InvalidFileException,
    ) as error:
        sys.exit(
            f"SDK inventory failed ({error}). Restore the complete matching distribution or rerun staging."
        )
