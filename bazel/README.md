# Bazel for nxrt

Install [Bazelisk](https://github.com/bazelbuild/bazelisk), the pinned Rust
toolchain and a host C/C++ toolchain. Run from the repository
root. Bazelisk reads `.bazelversion` and rules_rust reads `rust-toolchain.toml`.
The first build needs network access for toolchains and dependencies. Only the
manual MLX targets run bindgen and need libclang.

```sh
bazelisk build //:nxrt //:nxrt-server-bin //:nxrt-router
bazelisk run //:nxrt -- --help
bazelisk test //:nxrt-cli-prompt //:nxrt-engine-speculative
bazelisk test //...
```

The [workspace inventory](packages.bzl) covers the libraries, binaries
and tests of all Cargo members. Use the package name for a library, e.g. `//:nxrt-engine`,
and the executable name for a binary. The facade and router libraries use
`//:nxrt-lib` and `//:nxrt-router-lib`. A binary named after a library adds
`-bin`, as in `//:nxrt-server-bin`. Shared and static variants of a Rust library add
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
that prefix for runtime loading. The MLX build scripts run bindgen, which needs
libclang. The IR, server assets and MLX use the same code generators as Cargo.
Bazel builds Python extension libraries against the workspace stable ABI. The
CLI and engine tests use checked-in tiny models.

Bazel covers the default features of every package and the targets that
`--//bazel:features` enables. Use Cargo for other feature combinations, such
as `--no-default-features`, for clippy and rustfmt, doctests, examples, benches,
Miri, and wheel and release packaging, including vendored notice staging.

## Cargo to Bazel

| Cargo | Bazel |
| --- | --- |
| `cargo build -p nxrt-cli --bin nxrt` | `bazelisk build //:nxrt` |
| `cargo build --release -p nxrt-cli --bin nxrt` | `bazelisk build -c opt //:nxrt` |
| `cargo run -p nxrt-cli --bin nxrt -- --help` | `bazelisk run //:nxrt -- --help` |
| `cargo test -p nxrt-model-io` | `bazelisk test //:nxrt-model-io-tests` |
| `cargo test -p nxrt-model-io --test tokenizer` | `bazelisk test //:nxrt-model-io-test-tokenizer` |
| `cargo test -p nxrt-model-io --test tokenizer -- --exact <name>` | `bazelisk test //:nxrt-model-io-test-tokenizer --test_arg=--exact --test_arg=<name>` |
| `cargo test -p nxrt-cli --features pt2` | `bazelisk test --//bazel:features=nxrt-cli/pt2 //:nxrt-cli-tests` |

## Tests

On macOS and Linux, Python binding tests embed the shared CPython library
reported by `python3` on `PATH`. Install the matching Python development
package if the library is missing. This applies only to the test executables.

Run ONNX Runtime (ORT) tests with Cargo, e.g. `cargo test -p nxrt-ort`.
Bazel omits the ORT packages' tests, ORT-only integration suites and
`bench-ort` binary tests. Mixed suites keep their native cases and skip
individual ORT cases via `_SKIPPED` in [rust.bzl](rust.bzl). The inventory
still includes ORT libraries for shared fixtures and reference code.
A few suites that stage real models or run long are tagged `manual`.

| Cargo | Bazel |
| --- | --- |
| Library unit tests | `//:<package>-test` |
| Integration test `tests/<name>.rs` | `//:<package>-test-<name>` |
| Binary unit tests | `//:<package>-test-bin-<binary>` |
| `cargo test -p <package>` | `//:<package>-tests` |

```sh
bazelisk test //:nxrt-ep-cpu-tests
bazelisk test //:nxrt-session-test-epcontext --test_arg=--exact --test_arg=<test name>
```

Pass libtest filters with `--test_arg`. The pinned rules_rust ignores
`--test_filter`, so a filtered run still executes the whole binary.
`bazelisk run` on a test target passes the arguments after `--` to the test
binary, as in `bazelisk run //:nxrt-model-io-test-tokenizer -- --list`.

| To | Use |
| --- | --- |
| See test output | `--test_output=streamed` for one test, `--test_output=all` for several |
| Read a past run | `bazel-testlogs/<target>/test.log` |
| Find the test binary | `bazel-bin/_<target>`, wrapped by the `<target>` launcher |
| Set environment | `--test_env=RUST_BACKTRACE=1` |
| Rerun cached passes | `--nocache_test_results` |
| Repeat a test | `--runs_per_test=10`, logged under `run_<n>_of_10` |
| Get line numbers in backtraces | `-c dbg`, which adds full debug info |
| List opt-in tests | `bazelisk query 'attr(tags, manual, kind(cargo_test, //...))'` |
| List feature-gated targets | `bazelisk query 'attr(target_compatible_with, incompatible, kind("cargo_test\|rust_binary", //...))'` |

As under Cargo, each test runs from its package directory, here inside the
runfiles tree, `CARGO_MANIFEST_DIR` is the absolute package directory in the
checkout, `CARGO_BIN_EXE_<name>` names the package binaries and
`CARGO_TARGET_TMPDIR` is the working directory. The generator declares the
package files and the checked-in paths outside the package that its Rust
sources name, so edits rebuild and rerun the affected tests. Paths built from
`CARGO_MANIFEST_DIR` read the checkout, so the tests do not support remote
execution. Tests that locate a plugin cdylib through its variable, such as
`NXRT_CPU_PLUGIN_PATH` or `NXMEM_TESTPLUGIN_PATH`, get the Bazel-built library.
Tests that start other programs inherit `PATH`, and tests that run Cargo are
not sandboxed.

When a dev-dependency enables extra features of a workspace crate, the
package's tests link variants of that crate and of the workspace crates that
depend on it, named `<crate>.<config>-tests` and listed in `TEST_CONFIGS`.
Tests that link the MLX SDK and the opt-in targets below are tagged `manual`.

Tests and binaries whose `required-features` are off by default build in
their own configuration, `<package>+<feature>`, and are skipped unless
`--//bazel:features=<package>/<feature>` enables it, the analog of
`cargo test --features`. The flag repeats. The configuration adds the features
and optional dependencies that Cargo resolves for them. Bazel reports the
targets as skipped under `//...` and suites, and refuses to build them when
named directly without the flag.

```sh
bazelisk test --//bazel:features=nxrt-cli/pt2 //:nxrt-cli-tests
bazelisk test --//bazel:features=nxrt-engine/native-cuda //:nxrt-engine-test-marlin_m_gt_1_e2e
```

The default `fastbuild` mode matches `cargo test`: no optimization, debug
assertions and overflow checks. `-c opt` matches `--release` and turns both
checks off. Unlike Cargo CI, which sets `CARGO_PROFILE_TEST_DEBUG=1`, test
binaries carry no debug info, which keeps their disk use and link time down.
`bazel build -c opt` builds nxrt-ep-cpu as one codegen unit, as Cargo's
release override does. Tests, and everything they link, skip that setting even
under `-c opt`. In `fastbuild` the tests share the configuration and outputs of
`bazel build`.

Each integration test is a separately linked binary, as with Cargo. On Windows
the debug test binaries and PDBs of `bazelisk test //...` take about 60 GB in
the output base, and the disk cache keeps another copy.

The modern GGUF architecture fixtures generate their own tiny models and run
prefill and decode on the native CPU backend. The target is opt-in and excluded
from `bazelisk test //...`. To run just the DeepSeek MLA fixture:

```sh
bazelisk test //:onnx-gguf-importer-test-modern_gguf_architectures --test_arg=--exact --test_arg=deepseek2_mla_direct_and_lowrank_split_kv_b_execute
```

## Windows

Use a short checkout path such as `C:\src\nxrt`. Enable Developer Mode for
runfiles and Git symlinks. Install Visual Studio 2022 Build Tools with Desktop
development with C++ and the Windows SDK, Rustup with the x64 MSVC host,
Bazelisk, Git for Windows, and Python 3.10+.
Use PowerShell. For [Windows path limits](https://bazel.build/configure/windows),
choose a short user-private output root and use it for every invocation.

Clone with LF line endings and real symlinks. With `core.autocrlf=true`, tests
that parse checked-in text by line, such as `//:nxrt-metadata-test-canonical_speculation`
and the nxrt-ep-cuda source checks, fail. With `core.symlinks=false`, the
symlinked fixtures in `tests/fixtures/tiny-llm-cursor-fallback` check out as
text files and `//:onnx-std-test-fixture_ir_opset_guard` fails.

```powershell
git clone -c core.autocrlf=false -c core.symlinks=true --recurse-submodules https://github.com/justinchuby/nxrt.git C:\src\nxrt
$root = "--output_user_root=C:/bz/$env:USERNAME"
bazelisk $root build //:nxrt
.\bazel-bin\nxrt.exe version
bazelisk $root test --lockfile_mode=error //...
```

The Windows CI job exercises the x64 MSVC host. OS-specific providers
still require their supported hosts. The Rust test launcher copies the CLI
and model fixtures into each test directory without invoking a shell.
The [rules_rust patch](rules_rust_msvc_ldflags.patch) preserves MSVC library
paths with spaces when passing `LDFLAGS` to C build scripts. Remove it once the pinned rules_rust release handles that quoting.

CI doesn't cover Windows ARM64 hosts. On them, also install the Visual Studio
*C++ Clang Compiler for Windows* component, because ring compiles its C code
with Clang on that target. Build scripts receive the MSVC toolchain's
cl.exe-style `CFLAGS`, which ring 0.17's GNU-style `clang` rejects
([briansmith/ring#2215](https://github.com/briansmith/ring/issues/2215)). The
[ring patch](ring_windows_aarch64_clang_cl.patch) makes ring use clang-cl in
place of cl.exe. Remove it once the locked ring release no longer needs it.

## CI

The [Bazel workflow](../.github/workflows/bazel.yml) checks the inventory and
runs `bazelisk test --lockfile_mode=error //...` on Ubuntu and Windows. It runs
daily at 07:17 UTC on main and on demand. On a pull request that touches Bazel
files, Cargo manifests, Rust sources, tests or fixtures, it runs only when the
pull request is ready for review and carries the `ci:full` label. Adding the
label alone starts nothing; push again or reopen the pull request.

```sh
gh workflow run bazel.yml --ref <branch>
```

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
| New test, dev-dependency or test fixture named by a relative path | Generated `bazel/packages.bzl`. |
| Build script, platform condition, test data reached another way or non-Rust input | Review `BUILD.bazel`, [workspace.bzl](workspace.bzl), [rust.bzl](rust.bzl) and [local.bzl](local.bzl). Declare sandbox inputs and SDK requirements explicitly. |
| Cache defaults, ignored packages or CI | `.bazelrc`, `.bazelignore` or `.github/workflows/bazel.yml` as applicable. |

Update Cargo first. From the root run the following after manifest changes.

```sh
python bazel/generate.py
bazelisk test //...
python bazel/generate.py --check
bazelisk test --lockfile_mode=error //...
git diff -- Cargo.lock MODULE.bazel.lock bazel/packages.bzl
```

crate_universe's lock check covers the root manifest, Cargo.lock and the
`MODULE.bazel` settings, but not member manifests. If a member manifest change
leaves Cargo.lock unchanged, such as moving a dependency between target tables,
`--lockfile_mode=error` still passes against stale dependency records. Force a
repin and commit the updated `MODULE.bazel.lock`:

```sh
CARGO_BAZEL_REPIN=true CARGO_BAZEL_REPIN_ONLY=crates bazelisk build --nobuild //...
```

The generator reads locked Cargo metadata, the normal dependency tree for
all platforms and, for packages whose dev-dependencies enable features, the
`cargo test -p` feature resolution. Cargo owns Cargo.lock. The rules resolve external dependencies
through crate_universe. CI checks the generated inventory and both locks.
Keep `bazel-*` output links, Cargo's target directory, SDK directories, user
configuration and all local caches out of version control.
