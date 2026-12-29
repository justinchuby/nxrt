"""Stage separate iOS frameworks for the Rust EP and its native backend."""

import plistlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

out, plugin, backend = map(Path, sys.argv[1:])
platform, bundle = {
    "iphoneos": ("IOS", "iPhoneOS"),
    "iphonesimulator": ("IOSSIMULATOR", "iPhoneSimulator"),
}[out.name]

for name, source in [("NXRTDrift", plugin), ("NXRTMetal", backend)]:
    build = subprocess.check_output(["xcrun", "vtool", "-show-build", source], text=True)
    if not re.search(rf"platform\s+{platform}\s", build) or not re.search(
        r"minos\s+16\.0\s", build
    ):
        raise SystemExit(f"Unexpected platform or deployment target for {source}\n{build}")
    subprocess.run([sys.executable, "scripts/verify_apple_mobile.py", source], check=True)
    framework = out / f"{name}.framework"
    framework.mkdir(parents=True, exist_ok=True)
    binary = framework / name
    shutil.copyfile(source, binary)
    binary.chmod(0o755)
    install_id = f"@rpath/{framework.name}/{name}"
    subprocess.run(["install_name_tool", "-id", install_id, binary], check=True)
    info = {
        "CFBundlePackageType": "FMWK",
        "CFBundleExecutable": name,
        "CFBundleName": name,
        "CFBundleIdentifier": f"ai.nxrt.{name}",
        "CFBundleVersion": "1",
        "CFBundleShortVersionString": "1.0",
        "CFBundleSupportedPlatforms": [bundle],
        "MinimumOSVersion": "16.0",
    }
    (framework / "Info.plist").write_bytes(plistlib.dumps(info))
    subprocess.run(["codesign", "--force", "--sign", "-", framework], check=True)
