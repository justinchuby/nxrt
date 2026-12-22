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
bazelisk build //:nxrt-ep-cpu-plugin-shared //:nxrt-ep-cuda-shared //:nxrt-ep-amdgpu-shared
bazelisk build //:nxrt-ep-drift-shared //:nxrt-ep-ane-shared
bazelisk query 'filter("nxrt-ep-", //:*)'
```

Cargo platform guards still apply. For instance, the AMD GPU plugin has
its implementation on Linux. Building a plugin does not supply its runtime
drivers. The ML Drift native overlay belongs in the upstream Drift workspace.
The Apple Silicon MLX plugin requires a local patched SDK and Xcode Metal
tools. Follow the [SDK instructions](../crates/nxrt-ep-mlx/README.md),
then build this manual target explicitly with the exported absolute prefix.

```sh
bazelisk build --repo_env=MLX_PREFIX //:nxrt-ep-mlx
```

On macOS the Bazel deployment target is 14.0, matching the MLX SDK and
Metal build scripts. Check the linked plugin with
`xcrun vtool -show-build bazel-bin/libnxrt_ep_mlx.dylib`. The `minos` field
should be 14.0 even when the build uses a newer SDK.

Bazel tracks the SDK prefix, headers and dylibs. Keep the SDK installed at
that prefix for runtime loading. The IR, server assets, CPUInfo and MLX use
the same code generators as Cargo. Use Cargo for all feature combinations,
the full test matrix, doctests, wheel and release packaging, including
vendored notice staging. Bazel builds Python extension libraries against the
workspace stable ABI. The CLI and engine tests use checked-in tiny models.

The modern GGUF architecture fixtures generate their own tiny models and run
prefill and decode on the native CPU backend. The target is opt-in and excluded
from `bazelisk test //...`. To run just the DeepSeek MLA fixture:

```sh
bazelisk test //:onnx-gguf-importer-modern-architectures --test_arg=--exact --test_arg=deepseek2_mla_direct_and_lowrank_split_kv_b_execute
```

## Windows

Use a short checkout path such as `C:\src\nxrt`. Enable Developer Mode for
runfiles symlinks. Install Visual Studio 2022 Build Tools with Desktop
development with C++ and the Windows SDK, Rustup with the x64 MSVC host,
Bazelisk, Git for Windows, LLVM with libclang, CMake, and Python 3.10+.
Use PowerShell. For [Windows path limits](https://bazel.build/configure/windows),
choose a short user-private output root and use it for every invocation.

```powershell
git submodule update --init --recursive
$env:LIBCLANG_PATH = Join-Path $env:ProgramFiles 'LLVM\bin'
$root = "--output_user_root=C:/bz/$env:USERNAME"
bazelisk $root build //:nxrt
.\bazel-bin\nxrt.exe version
bazelisk $root test --lockfile_mode=error //...
```

The Windows CI job exercises the x64 MSVC host. OS-specific providers
still require their supported hosts. The Rust test launcher copies the CLI
and model fixtures into each test directory without invoking a shell.
The [rules_rust patch](rules_rust_msvc_ldflags.patch) preserves MSVC library
paths with spaces when passing `LDFLAGS` to build scripts such as cpuinfo's
CMake build. Remove it once the pinned rules_rust release handles that quoting.

## Disk use across worktrees

Each checkout gets its own Bazel output base and build server. The project
[.bazelrc](../.bazelrc) shares the disk cache at `~/.cache/nxrt/bazel` across
checkouts of the same user. Only share a cache between trusted builds.
Matching actions can reuse outputs across directories. Separate SDKs, toolchains,
flags and inputs can cause misses. To check reuse, run the same build from a
fresh checkout and look for `disk cache hit` in the summary. To execute tests
even when their results are cached, use `bazelisk test --nocache_test_results //...`.

The 100 GiB and seven-day limits apply to that disk cache. Bazel starts garbage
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

## Keeping Bazel in sync

| Change | What to commit |
| --- | --- |
| Rust source or a new module under an existing src tree | The source files. Bazel discovers them via globs. |
| Member, dependency, default feature, version or binary | Cargo manifests, Cargo.lock if changed, generated `bazel/packages.bzl` and any updated `MODULE.bazel.lock`. |
| Bazel dependency, compiler or Bazel version | `MODULE.bazel`, `rust-toolchain.toml` or `.bazelversion` as applicable, plus any updated `MODULE.bazel.lock`. |
| Build script, platform condition, test data, new test suite or non-Rust input | Review `BUILD.bazel`, [workspace.bzl](workspace.bzl), [rust.bzl](rust.bzl) and [local.bzl](local.bzl). Declare sandbox inputs and SDK requirements explicitly. |
| Cache defaults, ignored packages or CI | `.bazelrc`, `.bazelignore` or `.github/workflows/bazel.yml` as applicable. |

Update Cargo first. From the root run the following after manifest changes.

```sh
python bazel/generate.py
bazelisk test //...
python bazel/generate.py --check
bazelisk test --lockfile_mode=error //...
git diff -- Cargo.lock MODULE.bazel.lock bazel/packages.bzl
```

The generator reads locked Cargo metadata and the normal dependency tree for
all platforms. Cargo owns Cargo.lock. The rules resolve external dependencies
through crate_universe. CI checks the generated inventory and both locks.
Keep `bazel-*` output links, Cargo's target directory, SDK directories, user
configuration and all local caches out of version control.
