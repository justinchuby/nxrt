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
tests=(
    strict_bias_add strict_tensor_scatter strict_gather strict_rotary_position_lowering
    strict_recurrent_admission strict_dynamic_channel_normalization
    strict_padded_convolution_preserves_border_and_runtime_weights
)
case "${3:-baseline}" in
    baseline) ;;
    extended)
        tests+=(attention_precision::multi_row_append_fp32
                attention_precision::multi_row_append_fp16 attention_precision::multi_row_append_bf16
                attention_precision::dynamic_fp16 attention_precision::dynamic_bf16
                strict_packed_spatial_convolutions strict_causal_conv_with_state strict_session)
        ;;
    *) echo "Choose baseline or extended coverage." >&2; exit 2 ;;
esac
files=("$dir/strict_session" "$dir/libnxrt_ep_drift.so" "$dir/libnxrt_drift_$backend.so" "$dir/libc++_shared.so")
python3 "$(dirname "$0")/android_elf.py" "${files[@]}"
python3 - "${files[@]}" <<'PYTHON'
import hashlib, pathlib, sys
for name in sys.argv[1:]:
    path = pathlib.Path(name)
    with path.open("rb") as artifact:
        print(f"{path.name} sha256={hashlib.file_digest(artifact, 'sha256').hexdigest()}")
PYTHON
device=(adb -s "$ANDROID_SERIAL")
"${device[@]}" shell getprop ro.product.cpu.abilist | grep -q arm64-v8a || {
    echo "Select an Android device with arm64-v8a support." >&2; exit 1
}
echo "Backend: $backend"
for key in ro.product.model ro.build.version.sdk ro.hardware ro.kernel.qemu; do
    echo "$key=$("${device[@]}" shell getprop "$key")"
done
echo "Target page size: $("${device[@]}" shell getconf PAGE_SIZE)"
remote=$("${device[@]}" shell mktemp -d /data/local/tmp/nxrt-drift.XXXXXXXX | tr -d '\r')
[[ "$remote" =~ ^/data/local/tmp/nxrt-drift\.[[:alnum:]]{8}$ ]] || {
    echo "Could not create the test directory in /data/local/tmp" >&2; exit 1
}
trap '"${device[@]}" shell rm -rf "$remote"' EXIT
"${device[@]}" push "${files[@]}" "$remote/"
"${device[@]}" shell chmod 755 "$remote/strict_session"
# A stale test artifact should fail before reporting any backend coverage.
inventory=$("${device[@]}" shell "cd $remote && LD_LIBRARY_PATH=$remote timeout 30 ./strict_session --ignored --list" | tr -d '\r')
for test in "${tests[@]}"; do
    if ! grep -Fxq "$test: test" <<<"$inventory"; then
        echo "Missing strict test $test. Rebuild the Android test binary from this revision." >&2
        exit 1
    fi
done
failed=()
for test in "${tests[@]}"; do
    echo "Running $backend $test"
    if log=$("${device[@]}" shell "cd $remote && LD_LIBRARY_PATH=$remote \
        NXRT_ML_DRIFT_TEST_PLUGIN=$remote/libnxrt_ep_drift.so \
        NXRT_ML_DRIFT_TEST_DEVICE=$backend \
        NXRT_ML_DRIFT_BACKEND_LIBRARY=$remote/libnxrt_drift_$backend.so \
        timeout 120 ./strict_session --ignored --exact $test --nocapture" 2>&1) &&
        grep -Fq "test $test ... ok" <<<"$log" &&
        grep -Fq 'test result: ok. 1 passed; 0 failed;' <<<"$log"; then
        echo "$log"
    else
        echo "$log" >&2
        failed+=("$test")
    fi
done
if (( ${#failed[@]} )); then
    echo "$backend failed ${#failed[@]}/${#tests[@]}: ${failed[*]}" >&2
    exit 1
fi
echo "$backend passed ${#tests[@]} strict checks"
