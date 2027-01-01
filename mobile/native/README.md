# Native SDK bridge

Swift and JNI consume the same [C header](../../crates/nxrt-capi/include/nxrt.h).
The Rust implementation lives in [nxrt-capi](../../crates/nxrt-capi/src/lib.rs).
This layer accepts local ONNX paths and named tensor inputs. It does not
download models or implement a generation loop.

Run the host packaging check from the repository root with Cargo, Python 3 and a C11 compiler.

```sh
mobile/native/smoke.sh
```

The check builds the static archive, links a C executable and runs a tiny
opset 29 ReLU fixture through Native CPU. It checks option validation,
recovery after a rejected output name, copied input bytes and output lifetime
after session teardown. Swift and Android tests can use the same
[model](relu.onnx.textproto) with FLOAT input `X` of shape `[1, 4]` containing
`[-1, 0, 2, 3]`. Output `Y` has the same type and shape and contains
`[0, 0, 2, 3]`.

## Packaged graphs

Build `nxrt-capi` with `--features package` to enable the archive reader.
The mobile build scripts include it. This adds no new ABI symbols or Hub,
template or tokenizer dependencies. A path ending in `.nxrtpackage`
selects a ZIP archive with a root `manifest.json`. The package selector
uses the `model` component, or the sole component, with the default variant
request in manifest order. Device placement applies to the selected graph.
Use a portable default. This path does not execute workflow metadata or
load prepared programs.

Keep files immutable through the last session or state use. Declaration
inspection reads the manifest and selected graph without mapping external
weights. Source limits apply to selected JSON documents and the graph,
not total runtime memory. Store external ONNX data in uncompressed members
for verified range mapping. ZIP CRC detects corruption. Obtain packages
from trusted sources and authenticate downloads separately.

The smoke test regenerates [external](external.nxrtpackage) and
[history](history.nxrtpackage) with [the fixture writer](package_fixture.py)
and compares them byte for byte. It also exercises a deflated graph and
rejects an archive with corrupted weights during session creation.

## Hub groups for ONNX external data

The optional Hub API in [nxrt_hub.h](../../crates/nxrt-capi/include/nxrt_hub.h)
uses an application-private directory for each installation. Keep it on a
volume that supports atomic directory renames. If private storage denies
hard links, publication copies and verifies each payload instead.

1. Install the verified graph blob first. Supply its descriptor, directory,
   pinned repository listing, total payload byte limit and repository file
   limit to `nxrt_hub_plan_external`. Inspection decodes the model but opens
   no sidecars. It checks relative paths and minimum byte ranges in all
   tensor scopes. The plan excludes operator-specific files such as EPContext
   resources. This scan cannot establish execution support.
2. Review the returned JSON. It contains the original `entry` descriptor
   and an array of `files` descriptors, one per distinct relative dependency.
   `downloadBytes` covers the sidecars. `additionalPeakBytes` covers those
   downloads plus a complete assembled copy, beyond the existing graph.
   Allow extra space for filesystem overhead and concurrent transfers.
   Obtain consent and recheck free space for the transfers. Use the ordinary
   transfer API to install each blob into the same directory. Persist the
   plan in trusted app storage. Never accept a downloaded group as proof of
   its own hashes.
3. Pass the plan to `nxrt_hub_group_path` with publish set to 1 and exclusive
   access to the root. All files must verify before the private `assembly`
   directory appears. Use a fresh root for updates. Publish the application's
   library record only after success and keep the previous installation until
   its readers finish.
4. On restart pass publish set to 0 to verify the actual assembled files
   offline. Use the returned graph path to create a session. Release returned
   strings with `nxrt_hub_release_string` and keep the files immutable while
   any session uses them.

The [host test](external.c) rejects publication with an absent sidecar,
installs it, reopens the group and runs an Add with a nonzero weight offset.

## Packaging

Build only the archive required by the platform wrapper. With the platform
toolchain and Rust target installed, run the following from the repository
root, setting `TARGET` to the Rust triple.

```sh
cargo rustc --locked -p nxrt-capi --lib --crate-type staticlib --release --target "$TARGET"
```

Link `target/$TARGET/release/libnxrt_capi.a` once per app image or JNI library.
Cargo's `--crate-type` override keeps normal Rust consumers on the workspace
library target. A host smoke pass checks C linkage and numerical behavior.
Run the corresponding SDK tests on device to verify platform packaging,
runtime availability and actual execution.

## Regenerate and verify the C ABI

The Rust exports, `repr(C)` types and their safety documentation in
`crates/nxrt-capi/src` define the standalone C API. The Workflow module
includes decoder streams and foreign sampler ownership. Edit its Rust sources
before regenerating the headers.
The generator uses the cbindgen version in Cargo.lock and the public names in
[the binding configuration](../../crates/nxrt-capi/cbindgen.toml). All four
headers stay in Git so app builds need no generator.

From the repository root with Python 3.11 or later, run

```sh
cargo install --locked --version "=$(python3 scripts/generate_capi.py --tool-version)" cbindgen
python3 scripts/generate_capi.py
python3 scripts/generate_capi.py --check --verify-exports
```

Commit all headers with any ABI changes. `--check` compares bytes without
writing. `--verify-exports` additionally builds host shared libraries on
Linux or macOS and uses `nm` to compare the exported `nxrt_*` names to the
Core, Hub, Text and combined declarations with and without archive support.
The Workflow variant includes [decoder operations](../../crates/nxrt-capi/include/nxrt_workflow.h).
The export check rejects stale generation symbols in every variant.
CI also compiles the headers as C11 and C++17.
These checks enforce agreement at one revision. Review compatibility with
older client binaries separately.

For Hub support build with `--features hub` and include
[`nxrt_hub.h`](../../crates/nxrt-capi/include/nxrt_hub.h), which includes
the core declarations. The core header alone exposes no Hub calls.

## Local tokenizers

Enable `--features text` independently of Hub and include
[`nxrt_text.h`](../../crates/nxrt-capi/include/nxrt_text.h). Pass trusted, size-limited
Hugging Face tokenizer.json bytes to `nxrt_tokenizer_create`. Encode one UTF-8
string to rank-one INT64 IDs or decode IDs to rank-one UINT8 UTF-8 bytes.
Use `nxrt_get_tensor_data` with its returned byte count, including embedded NULs.
Release every result with `nxrt_release_value` and the handle with
`nxrt_tokenizer_release`. Model input shapes, special tokens and stopping rules
belong to the caller.

## Explicit state

The same smoke command runs [history.c](history.c) with a two-row
[metadata-free graph](history.onnx.textproto). Pass one owner per opaque
input when opening an invocation. Two sessions need the same authority and
compatible graph constraints to exchange values. Equal type and capacity
alone grant no access. Creating a new owner isolates a new request.

```text
owner ──┬── session A   (x, empty)  → prefix
        └── session B   (0, prefix) → y, next
                        (x, prefix) → y′, sibling
```

Each call returns a group of candidates. Take named tensors and state pins
once and release the group to drop the remaining outputs. The app chooses
which pin to retain. Release a discarded candidate to abort, or keep the
parent to retry or branch. Keep the model files immutable and serialize
invocation and result access on their owner thread. Owners and pins are
immutable. A caller must retain them through every borrow. Use the matching
release function for each handle.

The first bridge uses Native CPU, opaque KV with graph-proven empty geometry
and named Host fields for [tensor bundles](accumulator.onnx.textproto).
It exposes ordinary dense tensor outputs and opaque successors. It does
not manage slots, choose a feedback mapping, export checkpoints or execute
a package workflow. See [state semantics](../../docs/state/STATEFUL_INFERENCE.md).

## Optional host admission

Use `nxrt_create_concurrency_limiter` to share a concurrent call limit across any
chosen set of sessions. Attach it with `nxrt_set_session_concurrency_limiter` before
load or pass it to `nxrt_create_invocation`. The latter now takes a nullable
grant immediately before the output slot. Rebuild pre-release consumers and
native libraries together. Pass NULL for ordinary unrestricted invocation.

A permit spans one synchronous native load, state initialization or inference
call, including failure paths. Saturated calls return an error immediately.
A limit of zero prevents new calls. Calls already admitted keep their inputs
until they return. Observe the active count with `nxrt_concurrency_snapshot`.
Keep the limit at zero while waiting for drain. The count excludes queued
work, copies in the caller, device activity outside the call and idle sessions.
Close sessions separately to release resources. Coordinate cancellation of
queued work in the host before reopening admission.

Options and sessions retain the grant. The host can update it from other
threads without locking a session. Release the caller's reference after the
last API call using that handle. Releasing a reference leaves the limit intact.

## Mobile link configurations

`nxrt-mobile-capi` links the selected nxrt-capi features into one static library.
The `sdk` feature selects package reading, Hub and Text. The `workflow` feature
adds the engine and the [Workflow ABI](../../crates/nxrt-capi/include/nxrt_workflow.h). Build systems check
the selected headers against the per-architecture archive before packaging.
Archive byte counts include unused object code. Measure installed app size
after linking and dead stripping.

Rebuild both text packages with `python3 mobile/native/chat_fixture.py`.
Each V3 archive contains a symbolic ONNX graph, a word-level tokenizer and
a chat template. The `step` program accepts token IDs and the previous
embedding history. It emits logits and a history extended by the consumed
rows. The `reply` interface selects greedily and stops on token 5.

`generation.nxrtpackage` admits six consumed rows. The formatted prompt
`user hello assistant` can request four tokens because the last selection
is never fed back. A longer request fails before inference. The single turn
emits token 4 (`reply`) and then token 5 (EOS).

The Playgrounds use [chat.nxrtpackage](chat.nxrtpackage), with a 4096-row
budget for longer histories. The graph sums embeddings. The user
role contributes −5, `hello` contributes 8 and `reply` contributes −8.
A positive sum selects another reply and a negative sum selects EOS.
After `hello` and its reply, the previous turn contributes −5. The next
`hello hello` therefore starts at 6 with history and 11 in isolation.
The resulting one versus two replies test full-history rendering and reset
without relying on a network, device speed or a particular sampling seed.
