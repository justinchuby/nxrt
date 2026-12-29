#!/bin/bash
# Force real ENOSPC only inside a disposable, size-limited macOS volume.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d "$TMPDIR/nxrt-storage.XXXXXXXX")
volume="$work/volume"
mkdir "$volume"
mounted=false
cleanup() {
    if $mounted; then
        hdiutil detach "$volume" || return 1
    fi
    rmdir "$volume"
    rm -f "$work/test.dmg"
    rmdir "$work"
}
trap cleanup EXIT
hdiutil create -size 32m -fs HFS+ -volname NXRTStorage "$work/test.dmg"
hdiutil attach -nobrowse -noautoopen -mountpoint "$volume" "$work/test.dmg"
mounted=true
touch "$volume/.nxrt-mounted"
NXRT_TEST_STORAGE_VOLUME="$volume" swift test --filter hubStoragePressure
