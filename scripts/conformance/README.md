# Runtime conformance

Run from the workspace root with Cargo, Bash, Clang and Python 3. CI uses
Linux x86-64 and ARM64, Apple Silicon macOS and Windows x64. On Windows
use Git Bash, the MSVC Rust toolchain, Visual Studio C++ tools and LLVM
on PATH. The C11 and C++20 drivers use the Windows CRT and Win32 handles
on Windows and pthreads elsewhere. The CPU suites use the checked-in tiny
model and explicitly disable the ORT reference backend.

```sh
bash scripts/conformance/run.sh all
bash scripts/conformance/run.sh lifecycle
bash scripts/conformance/run.sh ep
```

The lifecycle suite loads Workflow from C, C++ and Python and compares its
collected text with the token stream. It checks cross-thread cancellation while holding a step,
retry, sampler transfer, release on another thread, explicit close, garbage
collection and results outliving the decoder. Engine tests cancel at prefill and decode boundaries. Sampler tests inject an invalid
token on the second step, check destruction and retry on the same owner.
The C and C++ consumers also prepare a v3 logits program, reject missing
interfaces and invalid rendering modes, and check IDs, generated text and
prompt-inclusive snapshots on the same owner.
Public Rust serving tests cover dropped streams, cancellation,
worker initialization and shutdown. The memory tests exercise concurrent
release, queue rejection, quarantine and device loss.

The EP suite runs trait versus C ABI capability and copy tests, then runs
Add, Mul and MatMul against independent FP32 oracles. It checks missing-input
recovery, A/B/A input freshness, concurrent independent sessions, and retained
outputs after session destruction. Both built-in CPU and a dynamically loaded
Native host factory must pass. The example uses CPU kernels via the public
factory macro. It does not require ORT kernel registration. The shipping ORT
CPU plugin requires ORT's kernel registry and cannot substitute for this
Native fixture.

To select a trusted Native host EP, provide an absolute library path and
provider name. All three operations must be claimed exclusively and each
optimized graph must consist of a plugin partition. A missing plugin or
fallback fails the selected test.

```sh
NXRT_CONFORMANCE_EP_LIB=/path/to/libprovider.so NXRT_CONFORMANCE_EP_NAME=provider \
  bash scripts/conformance/run.sh ep
```

For Metal on macOS supply the same variables and use `run.sh metal` to set
`MTL_DEBUG_LAYER=1`. For Linux x86-64 with a CUDA device, toolkit and
Compute Sanitizer, `bash scripts/conformance/run.sh cuda` runs the physical
CUDA integration target under memcheck. Neither hardware lane is part of
CPU acceptance. Coordinate with other users of shared devices before running.

## Sanitizers

The [workflow](../../.github/workflows/runtime-conformance.yml) runs both CPU
contracts on all four runners and Clang UBSan on Linux and macOS for relevant PRs. The scheduled and
manual jobs separate address plus leak checking from thread checking. Rust
nightly instruments the target and standard library. For the foreign drivers,
Clang supplies one sanitizer runtime to the process. See the
[Rust sanitizer guide](https://doc.rust-lang.org/unstable-book/compiler-flags/sanitizer.html)
and [Clang UBSan guide](https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html).

To check only the consumers after building the ordinary debug library, run
`SANITIZER=undefined bash scripts/conformance/foreign.sh`. Use `address` or
`thread` separately. For Rust instrumentation reproduce the workflow on
Linux. Existing Miri jobs remain independent.

## Native package exchange

The manual [Native package exchange](../../.github/workflows/package-exchange.yml)
workflow produces on Linux x86-64 and receives on Linux ARM64 at the same
revision. Only the four synthetic files below travel through the artifact
service. The digest travels separately as a job output. Each job checks its
architecture, builds the runtime and compiles its own test plugin.

|Producer output|Receiver check|
|---|---|
|`aot/warmed.nxrtpackage`, `aot/wrapper.sha256`|Restore the whole compiled stage with fresh state. Reject the first target on a second compiler, replan from packaged source, append the new profile and restore both. Check atomic two-slot publication throughout.|
|`mixed/moved.nxrtpackage`, `mixed/committed`|Open an opaque KV and recurrent workflow on a fresh page pool. Reject corrupt and incompatible checkpoints, restore turn one, verify the next output and both state values, and refuse an undersized destination.|

The compiled-stage fixture uses a portable test payload. This checks
cross-architecture interchange of the runtime contracts. Vendor binaries
require separate hardware tests, including the
[Metal pipeline probe](../../docs/validation/state-kv/README.md#independent-producers-and-receivers).

To reproduce on Linux or macOS, build each checkout independently. Use a
new directory for the producer. Transfer the directory and pass its printed
`exchange_sha256` through a trusted channel. Use only synthetic output from
a trusted test build. The receiver checks a bounded private copy before
loading either model.

```sh
# Both hosts, from the repository root
bazelisk build //:_nxrt-engine-test //:_nxrt-engine-test-state_kv_pages

# Producer
python3 scripts/conformance/package_exchange.py produce ./target/exchange

# Receiver, after transfer
python3 scripts/conformance/package_exchange.py receive ./target/exchange --sha256 "$exchange_sha256"
```

Pass `--cargo` to each Python invocation to use locked Cargo tests instead
of the Bazel build. No ORT installation is required.
