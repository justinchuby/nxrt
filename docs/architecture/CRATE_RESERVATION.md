# Publishing nxrt crates

The release set and dependency order live in
[`scripts/crates-io-order.txt`](../../scripts/crates-io-order.txt).
The workspace version and exact internal pins must agree. Path-only
dev-dependencies are omitted from the published manifest. Check a trusted
checkout before invoking Cargo, including after dependency changes.

```sh
python3 -I scripts/check_internal_sources.py
python3 -B scripts/check_publish_order.py
python3 -B scripts/publish_crates.py verify
```

The first command needs Python 3.11 or later. It reads the workspace
manifests and root lockfile without resolving dependencies. It checks
aliases, inherited dependencies and target-specific entries against actual
member paths, and rejects external copies of internal packages. CI runs it
before workspace builds. Review changes to the checker, the workspace
membership, Cargo configuration and workflows themselves. Use `--locked`
for local builds. This check does not audit third-party code or independent
workspaces.

The verification command checks crates.io ownership and builds the packaged
crates together using Cargo's temporary local registry. Run it without a
registry token. To release only Rust crates, push a tag named
`v<workspace-version>-crates-only` on the reviewed release commit.
The ordinary `v<workspace-version>` tag also triggers Python publishing.

The release workflow verifies the complete set on a separate runner before
the upload job can access the crates environment. Each existing name must
have the sole trusted crates.io owner recorded in `scripts/publish_crates.py`.
An existing version must also match the expected crate, version and
publisher and must be unyanked. Stop and investigate any ownership mismatch.
For a transient failure, rerun the workflow on the same tag. It rechecks
the release and skips verified versions. Published versions are immutable.
After a successful release, update the workspace version, exact pins and
lockfiles together.

## `nxrt-ep-cuda` — publish & build considerations

`nxrt-ep-cuda` (the CUDA execution provider, `docs/archive/architecture/ORT2.md` §15) only
depends on `nxrt-ir` and `nxrt-ep-api` among the internal
crates, so it publishes any time after `nxrt-ep-api` (it is placed right
after `nxrt-ep-cpu` above, mirroring the CPU EP). Its one notable
external dependency is **`cudarc`** (pinned to the `0.19` line), used with
`default-features = false` and the features
`["std", "driver", "cublaslt", "f16", "dynamic-loading"]` plus exactly one
crate feature selecting the CUDA binding version:

- **`dynamic-loading`** means the crate **builds with no CUDA toolkit present** —
  the CUDA driver and cuBLASLt are `dlopen`'d at *runtime*, not linked at build
  time. `cargo publish`/`cargo build` therefore work on a plain host (e.g.
  docs.rs, CI without a GPU). Consumers only need the CUDA runtime libraries
  (`libcuda`, `libcublasLt`) on the loader path (`LD_LIBRARY_PATH`) to actually
  execute on a GPU; without them the crate still compiles and its GPU tests
  self-skip.
- **CUDA version selector:** `cuda-13000` is the default, matching CUDA 13.0
  target hosts, but consumers can compile against `cuda-12060`, `cuda-12080`, or
  `cuda-12090` by disabling default features and enabling exactly one selector.
  Do **not** switch to `cuda-version-from-build-system`, which would reintroduce
  a build-time CUDA dependency.
- There is **no `build.rs` and no `nvcc` step** in this crate. Custom CUDA
  kernels are compiled at runtime with NVRTC, so the build host does not need
  a CUDA toolkit.

## `nxrt-ep-cpu` — publish considerations

`nxrt-ep-cpu` publishes as a **pure-Rust, offline** crate by default: its
default GEMM backend is the Generic blocked/register-tiled, rayon-parallelized
kernel (`docs/archive/architecture/ORT2.md` §25.2), so `cargo publish`/`cargo build` need no external
library, C++ toolchain, or network beyond crates.io.

The former oneDNN feature, its submodule, and its CMake/bindgen build path were
removed. The built-in `SimdX86` backend is the x86 fast path, while Generic
remains the portable fallback; both keep published builds offline.

## Maintained GenAI compiler dependency

`nxrt-llguidance` is a workspace-owned maintained compiler package derived
from the audited MIT-licensed llguidance archive. It uses the workspace version
and is published before `nxrt-engine`; the engine exact-pins that package.
Its canonical Rust import is `nxrt_llguidance`, with no legacy import alias
or registry/path fallback. The source remains one tree in `vendor/llguidance`.
See [compiler provenance and registry artifact verification](../genai/GRAMMAR_COMPILER.md).

## Maintained GenAI Matroska reader

`nxrt-symphonia-mkv` is the workspace-owned MPL-2.0 format-only reader
maintained from the exact Symphonia 0.6.1 archive. Publish it before
`nxrt-preprocess`, which exact-pins the normal package identity; there is no
legacy import alias or registry/path fallback. It retains unchanged published
`symphonia-core` and `symphonia-common` types. The package includes the upstream
archive, copied-file hashes, notices and modified source. Registry-only package
and consumer verification are required before a release; no crate publication is
part of adding this source to the repository.

`nxrt-symphonia-ogg` is the separate workspace-owned MPL-2.0 Ogg reader
maintained from Symphonia 0.6.1, with declared Opus initial-granule semantics
and six-bit packet timing. Publish it before `nxrt-preprocess`. Like the
Matroska reader it keeps exact published core/common types and distributes
corresponding source, original archive, notices and provenance in crates and
GenAI wheels. There is no registry/path fallback or legacy alias.

## Maintained canonical decoder matcher packages

The contextual decoder foundation uses three workspace-owned packages, pinned to
the workspace version, in this publication order:

1. `nxrt-regex-automata` (maintained regex-automata 0.4.16).
2. `nxrt-fancy-regex` (maintained fancy-regex 0.17.0).
3. `nxrt-toktrie-hf-tokenizers` (maintained adapter 1.9.1).

Publish `nxrt-model-io` after `nxrt-fancy-regex` and before the adapter, then
publish `nxrt-llguidance` and `nxrt-engine`. The adapter consumes the loaded
model program and its occupied ID inventory.

The runtime uses `tokenizers` 1.0 directly from crates.io for inference.
`nxrt-model-io` owns GGUF models, legacy layout adapters and the decoder
that shares bounded regex programs with streaming and grammar consumers.
The pinned Hugging Face corpus retains 0.23.2 reference digests without building a second Rust tokenizer.
Each maintained tree includes its original archive, exact provenance, licenses,
modified-source ledger and artifact verifier. Both GenAI wheels/sdists carry
the corresponding source; original Unicode permission notices remain intact.
No crate/wheel publication is authorized by adding these packages. Scoped
verification and outstanding compiler/runtime boundaries are recorded in
[the foundation evidence](../validation/2026-11-29-contextual-regex-foundation/README.md).

## Serving library

`nxrt-serving` contains the transport-independent runtime. Its release follows
`nxrt-engine` and precedes the HTTP adapter `nxrt-server`. This Rust library
uses the workspace version and has no separate CLI or Python wheel.

## Canonical Python surface

`nxrt-python` owns the single `nxrt` distribution: inference sessions,
eager operations and generation under `nxrt.genai`. The high-level binding uses
the same Rust engine and retains its dedicated owner-thread boundary. There is
no second Python Engine distribution or legacy import alias.
`nxrt-cli` separately owns the `nxrt-server` wheel and command-line
entry point; it is not a second binding for the Python generation API.
