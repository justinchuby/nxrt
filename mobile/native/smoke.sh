#!/usr/bin/env bash
# Build the host archive as a packaging test, then run a real C consumer.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CARGO_PROFILE_DEV_DEBUG="${CARGO_PROFILE_DEV_DEBUG:-0}"
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"
out="${CARGO_TARGET_DIR:-target}/debug"
cargo rustc --locked -p nxrt-capi --features hub --lib --crate-type staticlib
case "$(uname -s)" in
    Darwin) libs=(-framework Accelerate -lc++ -liconv) ;;
    Linux) libs=(-lpthread -ldl -lm -lstdc++) ;;
    *) echo "Run this host smoke on macOS or Linux" >&2; exit 2 ;;
esac
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -Icrates/nxrt-capi/include \
    mobile/native/smoke.c "$out/libnxrt_capi.a" "${libs[@]}" -o "$out/nxrt-smoke"
"$out/nxrt-smoke" mobile/native/relu.onnx.textproto
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -Icrates/nxrt-capi/include \
    mobile/native/history.c "$out/libnxrt_capi.a" "${libs[@]}" -o "$out/nxrt-history"
"$out/nxrt-history" mobile/native/history.onnx.textproto
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -Icrates/nxrt-capi/include \
    mobile/native/resume.c "$out/libnxrt_capi.a" "${libs[@]}" -o "$out/nxrt-resume"
cache="$(mktemp -d)"
trap 'rm -rf "$cache"' EXIT
"$out/nxrt-resume" "$cache" pause
"$out/nxrt-resume" "$cache" resume
