# Bazel for nxrt

Install [Bazelisk](https://github.com/bazelbuild/bazelisk) and the host C/C++ build tools.
Run from the repository root. Bazelisk reads `.bazelversion` and rules_rust reads
`rust-toolchain.toml`. The first build needs network access for toolchains and dependencies.

```sh
bazelisk build //:nxrt-router
bazelisk run //:nxrt-router -- --help
bazelisk test //:nxrt-kv-test //:nxrt-kv-page_contracts
bazelisk test //...
```

The root [BUILD.bazel](../../BUILD.bazel) lists the supported crates. These include
ONNX IR and shape inference, activation planning, quantization, the cost model,
memory contracts and governor, paged KV, scheduling, protocol tracing, the router
and several leaf libraries. The IR target runs the original Rust build script on
the checked-in ONNX schema. The scheduler links the replay checker only in tests.
Use Cargo for the full workspace, including the inference CLI, engine, EPs,
Python packages, feature matrices, doctests and release builds. The ML Drift
`native/BUILD` overlay runs in its own upstream workspace.

## Disk use across worktrees

Each checkout gets its own Bazel output base and build server. The project
[.bazelrc](../../.bazelrc) shares the disk cache at `~/.cache/nxrt/bazel` across
checkouts of the same user. Only share a cache between trusted builds.
Matching actions can reuse outputs across directories. Separate SDKs, toolchains,
flags and inputs can cause misses. To check reuse, run the same build from a
fresh checkout and look for `disk cache hit` in the summary. To execute tests
even when their results are cached, use `bazelisk test --nocache_test_results //...`.

The 16 GiB and seven-day limits apply to that disk cache. Bazel starts garbage
collection after a minute of server idle time, so usage can temporarily exceed
the target. Output bases, downloaded dependencies, the Bazelisk installation,
models and Cargo targets are outside that limit. Keep separate output bases for
concurrent worktrees. Inspect both locations with

```sh
du -sh ~/.cache/nxrt/bazel "$(bazelisk info output_base)"
```

Before removing a worktree, finish its builds and run `bazelisk clean --expunge`
from that checkout to reclaim its private output base. The shared disk cache
survives. This command also stops that checkout's server. Avoid deleting Cargo's
entire `target` directory, which may contain nested working trees.

## Maintaining the build

- Add an `nxrt_crate` call for each supported library. Declare workspace edges
  explicitly. The macro reads external dependencies, proc macros and editions
  from crate_universe. It discovers both `tests/*.rs` and `tests/*/main.rs`.
  Declare non-Rust inputs and build scripts explicitly.
- Cargo owns `Cargo.lock`. When manifests or the Rust toolchain change, update
  Cargo first, then run `bazelisk test //...` to refresh `MODULE.bazel.lock`
  and review the lockfile diff. Check a clean resolution with
  `bazelisk test --lockfile_mode=error //...`. Run the Bazel workflow manually
  for source-only changes. Changes to Bazel configuration trigger it on PRs.
