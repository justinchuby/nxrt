# Bazel for nxrt

Install [Bazelisk](https://github.com/bazelbuild/bazelisk), the pinned Rust
toolchain, a host C/C++ toolchain, CMake and libclang. Run from the repository
root. Bazelisk reads `.bazelversion` and rules_rust reads `rust-toolchain.toml`.
The first build needs network access for toolchains and dependencies.

```sh
git submodule update --init --recursive
bazelisk build //:nxrt //:nxrt-server-bin //:nxrt-router
bazelisk run //:nxrt -- --help
bazelisk test //:nxrt-cli-prompt //:nxrt-engine-speculative
bazelisk test //...
```

The [workspace inventory](packages.bzl) covers default libraries and binaries
of all Cargo members. Use the package name for a library, e.g. `//:nxrt-engine`,
and the executable name for a binary. The facade and router libraries use
`//:nxrt-lib` and `//:nxrt-router-lib`. The standalone server executable uses
`//:nxrt-server-bin`. Shared and static variants of a Rust library add
`-shared` and `-static`. A cdylib-only package keeps its package name.
Invoke `bazel-bin/xtask` from the checkout root for tasks that launch Cargo.

```sh
bazelisk build //:nxrt-ep-cpu //:nxrt-ep-cuda //:nxrt-ep-qnn
bazelisk build //:nxrt-ep-cpu-plugin-shared //:nxrt-ep-cuda-plugin-shared
bazelisk build //:nxrt-ep-drift-shared //:nxrt-ep-ane-shared
bazelisk query 'filter("nxrt-ep-", //:*)'
```

Cargo platform guards still apply. For instance, the AMD GPU plugin has
its implementation on Linux. Building a plugin does not supply its runtime
drivers. The ML Drift native overlay belongs in the upstream Drift workspace.
The Apple Silicon MLX plugin requires a local patched SDK and Xcode Metal
tools. Follow the [SDK instructions](../../crates/nxrt-ep-mlx/README.md),
then build this manual target explicitly with the exported absolute prefix.

```sh
bazelisk build --repo_env=MLX_PREFIX //:nxrt-ep-mlx
```

Bazel tracks the SDK prefix, headers and dylibs. Keep the SDK installed at
that prefix for runtime loading. The IR, server assets, CPUInfo and MLX use
the same code generators as Cargo. Use Cargo for all feature combinations,
the full test matrix, doctests, wheel and release packaging, including
vendored notice staging. Bazel builds Python extension libraries against the
workspace stable ABI. The CLI and engine tests use checked-in tiny models.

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

Run `python3 scripts/bazel/generate.py` after workspace or manifest changes.
It reads locked Cargo metadata and the normal workspace dependency tree with
all target platforms to record default features, target kinds and internal
edges. Review new platform predicates and build scripts. The Bazel rules
resolve registry dependencies from the root manifests and Cargo.lock via
crate_universe. Add sandbox-safe suites in [rust.bzl](rust.bzl) or declare
their runtime inputs in [BUILD.bazel](../../BUILD.bazel).

Cargo owns `Cargo.lock`. After updating it or the toolchain, run
`bazelisk test //...`, review `MODULE.bazel.lock`, then verify with
`bazelisk test --lockfile_mode=error //...`. The Bazel workflow checks
inventory drift on build changes and can be dispatched for source changes.
