#!/usr/bin/env bash
set -euo pipefail
# A runfiles symlink for each artifact would escape the package root.
# Keep the runtime containment checks enabled and stage real files.
test_bin="$PWD/$1"
fixture="$2"
mkdir -p "$TEST_TMPDIR"/crates/{nxrt-engine,nxrt-cli} "$TEST_TMPDIR/tests/fixtures"
cp -RL "tests/fixtures/$fixture" "$TEST_TMPDIR/tests/fixtures/"
if [[ -n "${3:-}" ]]; then
    ln -s "$PWD/$3" "$TEST_TMPDIR/nxrt"
fi
cd "$TEST_TMPDIR"
exec "$test_bin"
