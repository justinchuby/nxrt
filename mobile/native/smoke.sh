#!/usr/bin/env bash
# Build the host archive as a packaging test, then run a real C consumer.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CARGO_PROFILE_DEV_DEBUG="${CARGO_PROFILE_DEV_DEBUG:-0}"
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"
out="${CARGO_TARGET_DIR:-target}/debug"
cargo rustc --locked -p nxrt-capi --features package,hub --lib --crate-type staticlib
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
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -Icrates/nxrt-capi/include \
    mobile/native/external.c "$out/libnxrt_capi.a" "${libs[@]}" -o "$out/nxrt-external"
python3 - "$out/nxrt-external" "$cache" <<'PY'
import hashlib, json, struct, subprocess, sys
from pathlib import Path

binary, root = sys.argv[1:]
graph = Path("mobile/native/external.onnx.textproto")
weight = Path(root, "transfer")
weight.write_bytes(struct.pack("<ff", 100, 2))
listing = dict(id="org/demo", sha="a"*40, siblings=[])
pins = []
for name, path in [("sub/model.onnx.textproto", graph), ("sub/weights/w.bin", weight)]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    listing["siblings"].append(dict(rfilename=name, size=len(data), lfs=dict(size=len(data), sha256=digest)))
    pins.append(json.dumps(dict(repository=listing["id"], revision=listing["sha"], filename=name,
                                bytes=len(data), sha256=digest)))
subprocess.run([binary, root, json.dumps(listing), *pins, graph, weight], check=True)
PY
python3 mobile/native/package_fixture.py "$cache"
"$out/nxrt-smoke" "$cache/relu.nxrtpackage"
"$out/nxrt-history" "$cache/history.nxrtpackage"
"$out/nxrt-external" "$cache/external.nxrtpackage" "$cache/corrupt.nxrtpackage"
for fixture in external history; do
    cmp "$cache/$fixture.nxrtpackage" "mobile/native/$fixture.nxrtpackage"
done
