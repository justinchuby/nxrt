"""Stage native Release products, retaining the matching originals in Cargo's output."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def stage(source: Path, destination: Path) -> None:
    """Only strip a staged copy. MSVC already keeps its symbols in a separate PDB."""
    if source.resolve() == destination.resolve():
        raise ValueError(f"Choose a staging directory separate from {source} to retain symbols")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        binary = Path(scratch) / destination.name
        shutil.copy2(source, binary)
        if sys.platform == "darwin":
            flags = ["-x"] if source.suffix in (".dylib", ".so") else []
            subprocess.run(["strip", *flags, binary], check=True)
            subprocess.run(["codesign", "--force", "--sign", "-", binary], check=True)
            subprocess.run(["codesign", "--verify", binary], check=True)
        elif sys.platform.startswith("linux"):
            subprocess.run([os.environ.get("STRIP", "strip"), "--strip-unneeded", binary], check=True)
        elif sys.platform != "win32":
            raise RuntimeError(f"Unsupported native packaging host {sys.platform} for {source}")
        binary.replace(destination)


def build(variant: str) -> Path:
    """Select one Cargo root so other packages cannot enable its optional features."""
    if variant == "cli":
        package, binary = "nxrt-cli", "nxrt"
    else:
        package = binary = "nxrt-server"
    command = [
        "cargo", "build", "--locked", "--release", "--message-format=json-render-diagnostics",
        "-p", package, "--bin", binary,
    ]
    if variant == "api":
        command.extend(["--no-default-features", "--features", "metrics"])
    result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE,
        check=True,
    )
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if (
            event["reason"] == "compiler-artifact"
            and event["target"]["name"] == binary
            and event["executable"]
        ):
            return Path(event["executable"])
    raise RuntimeError(f"Cargo did not report an executable for {package} --bin {binary}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products", nargs="*", type=Path)
    parser.add_argument("--build", choices=("cli", "server", "api"))
    parser.add_argument("--out", type=Path, default=Path("dist"))
    parser.add_argument(
        "--symbols",
        type=Path,
        default=Path("target/native-symbols"),
        help="retain unstripped binaries separately for symbolication",
    )
    args = parser.parse_args()
    if args.build:
        if args.products:
            parser.error("use --build or explicit binary paths in separate invocations")
        args.products.append(build(args.build))
    if not args.products:
        parser.error("pass --build cli/server/api or paths to native binaries")
    archive = args.symbols / (args.build or "plugins")
    if archive.resolve().is_relative_to(args.out.resolve()):
        parser.error("choose --symbols outside the distribution directory")
    if len({source.name for source in args.products}) != len(args.products):
        parser.error("multiple products have the same filename. Stage them in distinct releases")
    archive.mkdir(parents=True, exist_ok=True)
    for source in args.products:
        dest = args.out / source.name
        if source.resolve() == dest.resolve():
            parser.error(f"choose an output directory separate from {source}")
        # Freeze the input before invoking strip. A failed strip or signing step
        # must leave the previous binary and its matching symbols intact.
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            staged = Path(scratch) / source.name
            with tempfile.TemporaryDirectory(dir=archive) as snapshot:
                original = Path(snapshot) / source.name
                shutil.copy2(source, original)
                stage(original, staged)
                digest = hashlib.sha256()
                with original.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                symbols = archive / digest.hexdigest()
                symbols.mkdir(exist_ok=True)
                if sys.platform == "win32":
                    pdb = source.with_name(source.stem.replace("-", "_") + ".pdb")
                    if pdb.exists():
                        shutil.copy2(pdb, symbols)
                original.replace(symbols / source.name)
            staged.replace(dest)
        print(f"{source} -> {dest} ({dest.stat().st_size} bytes), symbols in {symbols}")


if __name__ == "__main__":
    main()
