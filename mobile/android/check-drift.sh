#!/usr/bin/env bash
# Run a trusted cross-build on an explicitly selected development target.
set -euo pipefail
: "${ANDROID_SERIAL:?Set ANDROID_SERIAL to an arm64 development target}"
dir=${1:?Pass the directory of trusted drift-android-arm64 artifacts}
backend=${2:-opengl_es}
case "$backend" in
    opengl_es|opencl) ;;
    *) echo "Choose opengl_es or opencl" >&2; exit 2 ;;
esac
files=("$dir/strict_session" "$dir/libnxrt_ep_drift.so" "$dir/libnxrt_drift_$backend.so" "$dir/libc++_shared.so")
python3 "$(dirname "$0")/android_elf.py" "${files[@]}"
device=(adb -s "$ANDROID_SERIAL")
"${device[@]}" shell getprop ro.product.cpu.abilist | grep -q arm64-v8a || {
    echo "Select an Android device with arm64-v8a support." >&2; exit 1
}
echo "Target page size: $("${device[@]}" shell getconf PAGE_SIZE)"
remote=$("${device[@]}" shell mktemp -d /data/local/tmp/nxrt-drift.XXXXXXXX | tr -d '\r')
[[ "$remote" =~ ^/data/local/tmp/nxrt-drift\.[[:alnum:]]{8}$ ]] || {
    echo "Could not create the test directory in /data/local/tmp" >&2; exit 1
}
trap '"${device[@]}" shell rm -rf "$remote"' EXIT
"${device[@]}" push "${files[@]}" "$remote/"
"${device[@]}" shell chmod 755 "$remote/strict_session"
for test in strict_bias_add strict_tensor_scatter; do
    log=$("${device[@]}" shell "cd $remote && LD_LIBRARY_PATH=$remote \
        NXRT_ML_DRIFT_TEST_PLUGIN=$remote/libnxrt_ep_drift.so \
        NXRT_ML_DRIFT_TEST_DEVICE=$backend \
        NXRT_ML_DRIFT_BACKEND_LIBRARY=$remote/libnxrt_drift_$backend.so \
        timeout 120 ./strict_session --ignored --exact $test --nocapture") || {
        echo "$log" >&2; exit 1
    }
    echo "$log"
    grep -Fq 'test result: ok. 1 passed; 0 failed;' <<<"$log"
done
