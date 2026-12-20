#!/usr/bin/env bash
# Compare in a temporary directory so a failed generation cannot truncate the ABI.
set -euo pipefail
cd "$(dirname "$0")/.."
scratch=$(mktemp -d)
trap 'rm -f "$scratch/wire.rs"; rmdir "$scratch"' EXIT
cargo run --locked -p nxrt-ort-sys --example compare_abi > "$scratch/wire.rs"
rustfmt --edition 2024 "$scratch/wire.rs"
diff -u crates/nxrt-api/src/wire.rs "$scratch/wire.rs"
