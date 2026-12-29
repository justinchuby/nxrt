#!/usr/bin/env python3
"""Interrupt a live Hub download on an empty iOS Simulator, then test recovery."""

import json
import os
import subprocess
import time
from pathlib import Path
from uuid import UUID

app = "ai.nxrt.playground"
device = str(UUID(os.environ["IOS_SIMULATOR_ID"])).upper()
apple = Path(__file__).resolve().parent
pin = json.loads((apple.parent / "catalog/nemo.json").read_text())


def container():
    path = subprocess.check_output(
        ["xcrun", "simctl", "get_app_container", device, app, "data"], text=True
    )
    return Path(path.strip()) / "Library/Application Support"


root = container()
if any(root.glob("ModelLab*")) or any(root.glob("HubDownload-*")):
    raise SystemExit("Use a clean simulator. Preserve existing models and downloads.")

command = [
    "xcodebuild",
    "-project", "Playground/Playground.xcodeproj",
    "-scheme", "PlaygroundDeviceTests",
    "-destination", f"platform=iOS Simulator,id={device}",
    "-derivedDataPath", "DerivedData",
    "-parallel-testing-enabled", "NO",
    "OTHER_SWIFT_FLAGS=$(inherited) -DTEST_HUB_RECOVERY",
    "-only-testing:PlaygroundUITests/PlaygroundUITests/testSpeech",
    "test",
]
pattern = f"HubDownload-*/.transfers/{pin['sha256']}.onnx.{pin['bytes']}.part"
with subprocess.Popen(command, cwd=apple) as tests:
    deadline = time.monotonic() + 240
    refresh = time.monotonic() + 2
    # Xcode can move the data container to a new UUID during installation.
    while tests.poll() is None and time.monotonic() < deadline:
        if time.monotonic() >= refresh or not root.parent.exists():
            try:
                root = container()
                refresh = time.monotonic() + 2
            except subprocess.CalledProcessError:
                time.sleep(0.25)
                continue
        part = next(root.glob(pattern), None)
        if part and part.stat().st_size >= 1024 * 1024:
            subprocess.run(["xcrun", "simctl", "terminate", device, app], check=True)
            retained = part.stat().st_size
            if not 0 < retained < pin["bytes"] or any(root.glob("ModelLab*")):
                raise SystemExit("Expected an incomplete unpublished transfer")
            print(f"Retained {retained} of {pin['bytes']} bytes after termination", flush=True)
            break
        if any(root.glob("ModelLab*")):
            raise SystemExit("Transfer finished before the interrupt")
        time.sleep(0.02)
    else:
        raise SystemExit("Did not interrupt a live NeMo transfer")
    if tests.wait(timeout=180):
        raise SystemExit("Recovery test failed")
if any(root.glob("ModelLab*")) or any(root.glob("HubDownload-*")):
    raise SystemExit("Expected test installation and staging to be removed")
