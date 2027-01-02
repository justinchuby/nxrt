"""Copy one native demo with only tracked sources, fixtures and catalog assets."""

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

MOBILE = Path(__file__).resolve().parent


def stage(platform, root):
    paths = [
        "catalog",
        "native/tests",
        "native/external.nxrtpackage",
        "native/chat.nxrtpackage",
        "native/relu.onnx.textproto",
        "native/accumulator.onnx.textproto",
        "native/history.onnx.textproto",
    ]
    if platform == "apple":
        paths += ["apple/Playground", "apple/embed-metal.sh"]
    else:
        paths += ["android/playground", "android/android_elf.py"]
    # Never recursively copy IDE state, local SDK paths, caches or downloaded models.
    files = subprocess.check_output(["git", "ls-files", "-z", "--", *paths], cwd=MOBILE)
    for item in files.decode().split("\0"):
        if not item or item.endswith(".py") and item.startswith("catalog/"):
            continue
        target = root / item
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(MOBILE / item, target)


def android(repo, version):
    with tempfile.TemporaryDirectory() as temp:
        sample = Path(temp) / "sample"
        stage("android", sample)
        shutil.copy2(MOBILE.parent / "LICENSE", sample)
        app = sample / "android/playground"
        shutil.copy2(MOBILE / "android/standalone/settings.gradle.kts", app)
        (app / "gradle.properties").write_text(
            "android.useAndroidX=true\n"
            "org.gradle.jvmargs=-Xmx2g -Dfile.encoding=UTF-8\n"
            f"nxrtVersion={version}\n"
        )
        with zipfile.ZipFile(
            repo / f"nxrt-playground-{version}.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted(sample.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(temp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=["android", "apple"])
    parser.add_argument("root", type=Path)
    parser.add_argument("version")
    args = parser.parse_args()
    if args.platform == "apple":
        stage("apple", args.root)
    else:
        android(args.root, args.version)
