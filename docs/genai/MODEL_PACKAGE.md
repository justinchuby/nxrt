# Model Package Support — Design Proposal

> **Status:** Section 3.1 records the implemented storage API. Managed graph workflows support both layouts. General CLI and distribution workflows remain proposals.
>
> **Scope:** A package format and loading/tooling design for the pure-Rust ONNX
> runtime (`nxrt`) and the generation engine. The compatibility target is the
> ONNX Runtime (ORT) model-package schema as it exists on 2026-07-16.

## 1. Motivation and goals

Today a deployable generative model is a loose set of files: one or more ONNX
graphs, external weights, tokenizer assets, native inference metadata,
optional adapters, and potentially compiled execution
provider (EP) contexts. The files have implicit relative-path relationships but
no common identity, compatibility declaration, integrity inventory, or
deterministic variant-selection rule.

A model package should provide:

1. **Portable distribution.** Move, cache, mirror, and install one logical
   artifact without reconstructing an undocumented directory convention.
2. **Reproducible deployment.** Record package, graph, weight, tokenizer,
   compiler, EP, and device identities so the runtime can explain exactly what
   it selected.
3. **Compiled-EP startup.** Reuse `EPContext` models and external context
   binaries instead of repeating convert-and-compile work at deployment time.
4. **Variant selection.** Publish CPU, CUDA, OpenVINO, QNN, Metal, or other
   hardware-specific builds together and select the best compatible variant.
5. **Zero-copy weights.** Preserve the current external-weight `mmap` path after
   package resolution; packaging must not force weights through an archive
   decompressor on every load.
6. **GenAI completeness.** Carry native `inference_metadata.{yaml,json}`, tokenizer/processor files, adapters, draft
   models, and pipeline components.
7. **Offline operation.** Loading and generation must not require a network,
   model hub, compiler SDK, or mutable global state.
8. **Minimal-build composition.** A package must be analyzable into the
   deterministic operator-selection manifest proposed in
   [MINIMAL_BUILD.md](../architecture/MINIMAL_BUILD.md), including every runnable fallback
   variant.
9. **Inspectable tooling.** Users must be able to pack, unpack, validate, hash,
   and explain variant selection before creating a session.

This supports the project's north star: llama.cpp-like ease of model
distribution with a runtime architecture capable of vLLM-class serving. A
package is the deployment boundary joining model semantics, optimized runtime
artifacts, and generation assets without hardcoding a model family.

### Non-goals

- Define a new graph IR or replace ONNX.
- Interpret vendor EPContext payload bytes.
- Make raw CUDA graph handles portable.
- Fetch missing files at load time.
- Silently run a package whose declared hashes or compatibility constraints do
  not match.
- Require packages for ordinary `.onnx` files or existing flat model
  directories.

## 2. Background and source study

### 2.1 ORT standalone `model_package` library

The package format is owned by ORT's standalone
[`model_package/`](https://github.com/microsoft/onnxruntime/tree/main/model_package)
C library, not by the session integration itself. Its source contains
`include/model_package.h`, `include/model_package_api.h`, and implementations
such as `manifest_parser.cc`, `path_resolver.cc`, `asset_hasher.cc`,
`authoring.cc`, and `commit_prune_validate.cc` [ORT-LIB].

The library defines a **directory**, not a single archive:

```text
package_root/
├── manifest.json
├── decoder/
│   ├── component.json
│   └── cuda/
│       ├── model.onnx
│       └── ort_info.json
└── shared_assets/
    └── sha256-<64-lowercase-hex>/
        ├── tokenizer.json
        └── chat_template.jinja
```

Its schema has:

- top-level `schema_version`, optional `package_name`, `package_version`,
  `description`, `layout`, `additional_metadata`, required `components`, and
  optional `shared_assets`;
- inline component objects or external component paths; external directory
  components use a fixed `component.json`;
- a `variants` map whose entries have `variant_directory`, `ep`, `device`,
  `compatibility_string`, `executor_info`, and `additional_metadata`;
- consumer-owned `executor_info` namespaces. The standalone library deliberately
  knows nothing about ONNX, sessions, EPs, or the JSON under
  `executor_info["ort"]`;
- `portable` layout confinement by default; the `installed` layout may use
  absolute paths and `..` **only** when the embedding application explicitly
  opts in via the caller-supplied `HostTrust::AllowInstalledLayout` policy. The
  manifest declaring `"layout": "installed"` never, on its own, escapes the
  package root — untrusted packages are always confined;
- content-addressed shared-asset directories referenced as
  `sha256:<digest>[/confined/tail]`.

The canonical directory hash includes both names and bytes: hash every file,
sort lines of `<file-sha256>  <relative-posix-path>\n`, then SHA-256 that
manifest. Symlinks are rejected. The default location is
`shared_assets/sha256-<digest>/`; `manifest.shared_assets` only overrides that
location.

The concrete C surface includes `ModelPackage_Open`, `ModelPackage_New`,
`ModelPackage_Info`, component/variant lookup and JSON getters,
`ModelPackage_ResolveStringRef`, `ModelPackage_ComputeDirectoryHash`,
`ModelPackage_SetComponent*`, `ModelPackage_SetVariant*`,
`ModelPackage_SetVariantExecutorInfo*`, `ModelPackage_AddSharedAsset`,
`ModelPackage_Commit`, `ModelPackage_Prune`, and `ModelPackage_Validate`.
`Commit` writes a directory in preserve or dense-manifest mode; it is not an
archive packer [ORT-LIB].

`schema_version` is `"<major>.<minor>"`. Major gates the data contract and an
unsupported major is rejected. Minor changes are additive; a reader accepts a
newer minor and relaxes unknown-field strictness so fields can be preserved.

### 2.2 ORT session integration

The requested ORT directory
[`onnxruntime/core/session/model_package/`](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/core/session/model_package)
currently contains:

- `README.md`
- `model_package_context.h/.cc`
- `model_package_options.h/.cc`
- `model_package_variant_selector.h/.cc`

The C entry points live separately in
`onnxruntime/core/session/model_package_api.cc` [ORT-CORE].

ORT adds three policies over the standalone library:

1. It owns the `executor_info["ort"]` payload:

   ```json
   {
     "model_file": "model.onnx",
     "session_options": {
       "session.model_external_initializers_file_folder_path": "weights",
       "ep.context_file_path": "contexts/model.ctx"
     },
     "provider_options": { "device_id": "0" }
   }
   ```

   The payload may be inline or an external JSON file such as `ort_info.json`.
   `model_file` is required to create a session. ORT resolves the model file and
   the two currently recognized path-valued session options through
   `ModelPackage_ResolveStringRef`.

2. `ModelPackageOptions` snapshots EP intent from session options.
   `VariantSelector` currently considers only the first configured EP, filters
   variants by exact EP name and optional `cpu`/`gpu`/`npu` device, then passes
   the opaque `compatibility_string` to
   `OrtEpFactory::ValidateCompiledModelCompatibilityInfo`. Scores are:
   `EP_SUPPORTED_OPTIMAL=100`,
   `EP_SUPPORTED_PREFER_RECOMPILATION=50`,
   `EP_NOT_APPLICABLE=0`, and `EP_UNSUPPORTED` rejects the candidate.
   Manifest order breaks ties. Ranking across the full EP list is still a TODO.

3. The experimental, version-28 API creates package/options/component contexts,
   enumerates components and variants, selects a component, resolves paths, and
   creates a session. With no caller session options, ORT applies the package's
   session/provider options. With caller options, package options are generally
   not merged, except missing path-valued session entries are retained so
   external weights and EP context files remain loadable.

At the ORT core level a package is therefore a **variant-selection and path
resolution container**. Compiled models are represented by a selected model
file—typically an ONNX graph containing `com.microsoft::EPContext` nodes—plus
any external context binaries and external initializers it references. nxrt
chooses to preserve this existing EPContext mechanism rather than introduce a
second compiled-graph format.

### 2.3 onnxruntime-genai package documentation

This section records the external producer's convention, not nxrt loading
support. nxrt does not parse or import `genai_config.json`; publish native
inference metadata when exporting a package for nxrt.

[`docs/model_package.md`](https://github.com/microsoft/onnxruntime-genai/blob/main/docs/model_package.md)
describes loading and consuming model packages using a GenAI convention over
the ORT schema [GENAI-DOC]:

- one inline component conventionally named `model`;
- each variant directory contains a complete `genai_config.json`, ONNX graph
  files, external weights, and any variant-specific custom-op libraries,
  adapters, or other assets;
- tokenizer assets may be shared through a
  `shared_assets/sha256-<digest>/` directory and referenced by
  `model.tokenizer_dir: "sha256:<digest>"`;
- processor-specific
  `model.vision.config_filename`/`model.speech.config_filename` remain
  per-variant in the documented convention;
- `OgaCreateModel(path)` / `og.Model(path)` auto-detect an EP only when the
  package is unambiguous; multi-EP packages use
  `OgaCreateConfigFromPackageEp` / `og.Config.from_package_ep`;
- a `sha256:` reference outside a package is invalid;
- flat model directories continue to load unchanged;
- model packages cannot currently be combined with `OgaRuntimeSettings`.

The current example uses `schema_version: "1.0"` and variant directories
directly below the package root. Despite the common `.ortpackage` suffix, it is
still a directory.

### 2.4 onnxruntime-genai PR #2255

Merged PR
[`microsoft/onnxruntime-genai#2255`](https://github.com/microsoft/onnxruntime-genai/pull/2255),
**“Resolve model package paths and path-valued session options through ONNX
Runtime”**, is the most current reference [GENAI-2255]. It changed:

- `docs/model_package.md`
- `src/config.cpp`, `src/config.h`
- `src/models/model.cpp`
- `src/models/model_package.cpp`, `src/models/model_package.h`
- `src/models/onnxruntime_api.h`, `src/models/onnxruntime_inline.h`
- `test/model_package_test.cpp`

The important decisions are concrete:

1. It replaced the earlier `package:<relative-path>` convention with ORT-owned
   `sha256:<digest>[/tail]` resolution and changed authoring examples to inline
   components with schema `"1.0"`.
2. `Config` now stores a `package_resolver` closure that captures the
   `OrtModelPackageContext`, keeping it alive for later `genai_config.json` path
   resolution.
3. `Config::ResolvePath` delegates package paths to ORT's
   `ModelPackage_ResolveStringRef`; flat directories explicitly reject
   `sha256:` references.
4. `session.model_external_initializers_file_folder_path` and
   `ep.context_file_path` are resolved before being applied to ORT session
   options.
5. For memory-loaded models, the external-initializer folder defaults to the
   config directory only if the config did not already set it.
6. GenAI resolves the experimental API functions locally instead of vendoring
   ORT's experimental C++ header.
PR #2255 adds no package archive, `pack` CLI, or new user-facing pack API. It
strengthens path ownership and lifetime semantics on top of the package-loading
surface added earlier.

### 2.5 Adopt versus diverge

| Topic | Decision |
|---|---|
| Manifest/component/variant schema | **Adopt ORT schema 1.x**, rather than inventing an incompatible manifest. |
| Canonical installed form | **Adopt ORT directory layout** for interoperability and `mmap`. |
| Shared assets | **Adopt `sha256:` URIs and canonical directory hashing.** |
| Consumer extension | Add `executor_info["nxrt"]`; also read compatible fields from `"ort"` where safe. |
| GenAI convention | Native per-variant `inference_metadata` and shared tokenizer assets; no foreign configuration fallback. |
| Single-file distribution | **Diverge additively:** use the same package tree in a seekable ZIP archive with optional ZIP64 extensions. |
| Variant policy | Start ORT-compatible, but rank across the user's full ordered EP preference list rather than only its first entry. |
| Compiled artifacts | **nxrt decision:** Preserve `EPContext` as the executable interchange, motivated by the existing ORT ecosystem and our existing EPContext support; package metadata inventories and validates it but does not invent a second compiled-graph format. |

## 3. Proposed package format

### 3.1 Two representations

1. **Directory** with ordinary files, suitable for ORT-compatible packages.
2. **Single file** with the same relative paths at the root of a ZIP archive.
   Use ZIP64 for large sizes, offsets or entry counts. The suffix is `.nxrtpackage`.

**Implemented storage API** in [onnx-model-package](../../crates/onnx-model-package/src/archive.rs).
`PackageArchive::open` indexes a stable seekable source. It checks central and
local records and rejects overlapping payloads. The initial profile accepts
regular files with portable ASCII paths, STORE and DEFLATE. It excludes
directory records, encryption, data descriptors, split disks, ZIP64 extensible
sectors and ambiguous comments. Default limits allow 131,072 entries, 64 MiB
of central directory, 128 MiB of local headers and 64 MiB of declared DEFLATE
output in total. These budgets are independent of stored weight size.

`PackageWriter` streams files in strictly increasing path order to an empty
seekable sink. It uses STORE, fixed ZIP timestamps, 0644 permissions and
4 KiB payload alignment. Publish only after successful finalization. Consumers
must handle other alignments, including OS pages larger than 4 KiB.

**Integrity and access cost.** Opening checks structure. A bounded `read`
decodes one complete member and checks its size and CRC. `verify` streams a
member and `verify_all` checks every member. CRC cannot establish publisher
trust. Both `stored_range_unverified` and `read_range_unverified` bypass CRC.
For untrusted content verify the referenced artifact against a trusted digest
or authenticate the requested chunks first. Keep the verified source immutable
and pinned throughout use. Executable artifacts still require host approval.

The [Rust counting test](../../crates/onnx-model-package/src/archive/tests.rs)
uses the existing directory manifest compressed with DEFLATE, two 8 MiB
weights and a forced ZIP64 local header. For a 64-byte request at offset
4,000,001, the directory equivalent is a seek and 64 bytes of file data.
With zip 9.8.2 the archive reader read 1,068 bytes in tail reads (including
read-ahead), 354 in directory reads and 144 in local headers. The subsequent
request read exactly 64 bytes and invalid spans read zero. The unrelated
weight was untouched. Full extraction would write 16 MiB of weights plus
the manifest. These are logical I/O counts for this fixture. OS paging,
verification and device transfers have separate costs. A separate 65,536-entry
test exercises ZIP64 counts. To run the large-file interoperability test
with Python 3 and over 4 GiB free, use
`cargo test -p onnx-model-package zip64_large_payload -- --ignored`.

**Implemented loader scope.** [Managed graph workflows](../architecture/STATE_OPERATORS.md#opening-a-managed-package)
read bounded declarations and binary ONNX graphs from either layout. They
verify selected external STORE members once before mapping from the same open
file. The loader checks initializer windows against the logical member length.
GGUF and SafeTensors keyed containers still require directories. Selective
materialization for path-only backends remains a proposal.

A selected workflow may declare `package.prompt_template` as a relative
path to a Jinja asset. The loader validates its source under the text size
limit and resolves declared special token spellings. The application owns
message rendering. The [generation API](../architecture/STATE_OPERATORS.md#generating-with-opaque-state)
accepts the resulting prompt just like any other text or token request.

#### Tensor input assets

An input with source `artifact` supplies a tensor from the selected package.
For example, a stream processor can start each session with a learned
accumulator and advance it using the usual workflow carry.

```yaml
inputs:
  seed:
    contract: {dtype: float32, shape: [1, 1, 1, 2]}
    role: {kind: opaque}
    source: {kind: artifact, path: initial.f32}
    required: true
```

Store exactly the little-endian, row-major bytes of ONNX `TensorProto.raw_data`
in this member. Here, eight bytes encode two float32 values. No header,
padding or dimensions are embedded in the file. The contract must supply
a fixed shape and a supported fixed-width workflow dtype. Booleans use
one byte per element, either zero or one.

The loader admits required inputs without a second default or a presence
predicate. It checks the selected package paths, byte lengths and ZIP CRC
before execution. Each input must fit `binary_bytes` and the inputs together
must fit `inline_tensor_bytes`. Inputs sharing a member share the immutable
bytes but each counts toward the total because it can become writable.
Each turn receives a private tensor. Existing state reuse and publication
rules decide when a carry consumes its initializer.

By default the caller cannot replace this tensor. To allow substitutions,
add `externally_suppliable: true` alongside `required: true` under `seed`.
The package must still include a valid asset. The application interface
then lists `seed` as **optional** because the package supplies its value
when omitted. Pass a tensor with the declared dtype and shape under the
workflow input key. See the [Python example](../../crates/nxrt-python/README.md#replace-a-packaged-tensor-for-one-call).

An `ApplicationModel::run` replacement lasts one call. In Rust,
`WorkflowExecutionPlan::set_input` replaces the input on that prepared
plan until the next update or plan drop. A rejected update leaves the
previous value usable. The [prepared plan test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
exercises both permissions with a tensor carry and two opaque histories.

An artifact supplies tensor data only. A required opaque slot still takes
a live value from the caller. Use `ManagedWorkflow::open_package` to resolve
assets. The in-memory API has no implicit filesystem access.

Use [`ManagedWorkflow::open_package_group`](../architecture/STATE_OPERATORS.md#handing-a-committed-bundle-to-another-workflow)
to load related stages from one directory or archive. Only requested programs
resolve their dependencies. They share external weight mappings, a single
budget for package input tensors, and one owner for each common slot ID.
Callers can choose different provider orders, weight groups and prepared
context resolvers per entry or invoked ONNX component with `ManagedEntrypoint`.
These choices stay outside the package.
Each program still needs its own initial state or an explicit handoff.
Open unrelated programs separately when the same slot name has different
meanings.

#### Binding a managed engine in Rust

For a managed Native engine, set `EngineConfig::host_placement` before
discovery to route individual ONNX components. For example, a deployment
can place the output projection on an accelerator and keep the KV readers
on the CPU. The model stays portable. The server accepts the same policy
through `--component-plugins routes.json` without other device flags.
Keep this trusted file and its plugin libraries outside the model package.

```json
{
  "components": {
    "project": {
      "provider": "ml_drift",
      "registration": "ml_drift:metal",
      "library": "./libnxrt_ep_drift.dylib",
      "dimensions": [["features", 3, 2]]
    }
  }
}
```

Use IDs from the selected workflow. Optional dimension bindings apply to
that component's named ports only. Unmatched components keep the funded
CPU owner unless the policy supplies a default. A route must preserve the
owner's Host allocation authority and admit a complete optimized tensor
graph. Leave store-only updates and direct row kernels unrouted. A failed
route rejects the load before the first request. Placements retain their
reservations until the last execution on the engine has finished.

To save a turn, close the engine and restore on another KV store,
follow the [workflow checkpoint tutorial](WORKFLOW_CHECKPOINTS.md).
It includes the group permissions and a runnable example.

Set `EngineConfig::managed_kv` before discovery or use `--managed-kv` on
`nxrt generate` and `nxrt-server`. This selects Host storage for managed
generation KV slots. The graph defines the logical dimensions, including
independent key and value widths. The deployment chooses physical storage.

| CLI | `nxrt_engine::managed::ManagedKvStorage` | Lifetime |
| --- | --- | --- |
| `dense` (default) | `Dense` | Ordinary Host tensor pairs |
| `paged` | `Paged` | Each independent history starts its own page pool. Forks share pages until a write needs a private tail. The last branch or snapshot releases the pool. |
| `contiguous` | `Contiguous` | Reserve capacity-sized banks on demand and copy the live prefix on divergence. |

Paged and contiguous require a single lane and store exact FP32 rows.
The engine validates the shared slot geometry before serving. It charges
allocation and growth to the Host budget on use. A failed reservation
leaves committed state intact. Pages use `EngineConfig::page_size` rows.
This setting is independent of the decoder mirror dtype and leaves
non-KV state unchanged.

Use `PreparedWorkflowPackage::into_engine_with` to share immutable weights,
override individual KV slots or admit a prepared component at load.
An explicit store wins over the engine policy.

```rust,ignore
let capacity = package.generation_capacity()?;
let engine = package.into_engine_with(capacity, authority, |bindings| {
    bindings.weights = Some(&weight_group);
    let pool = bindings.paged_kv(geometry, rows_per_page, initial_pages)?;
    bindings.bind_kv_store(slot_id, std::sync::Arc::new(pool));
    bindings.prepared.insert(component_id, preparation);
    Ok(())
})?;
```

All choices are optional. Use the [component policy](#managed-workflow-components)
for an invoked ONNX component. Bind a store once per logical KV slot.
Prefill and decode sessions using that slot receive the same owner. Two
calls to `bind_kv_store` for different slots create distinct authorities
even with the same pool. For [direct session moves](../state/NATIVE_SESSION_STATE.md#moving-a-committed-session-between-engines),
clone `bindings.kv_owners[slot_id]` after the first binding and insert
that owner into the second engine's `kv_owners` for the same slot.
Only do this within a trusted sharing domain. The owner's capacity must
equal `bindings.capacity()` after applying the configured context limit.

`paged_kv` takes a host-selected `nxrt_kv::LayerTensorConfig` for one
FP32 lane and positive sizes in rows and pages. The pool charges its
initial allocation and any growth to the engine's Host budget. Allow room
for live branches and private writes. Dropping the engine releases its
histories. A retained pool still holds its backing grant. Alternatively,
`bindings.contiguous_kv()` allocates fixed FP32 banks on demand and
charges a second bank on divergence. An external `KvRowStore` keeps its
own allocation policy and grants. For example, give it a dedicated
budget to limit KV independently from other Host users.

These options keep Native CPU placement, the original package source and
the engine's normal allocation and mapping policies. They require no
changes to the workflow or CLI defaults.

#### Configure a worker factory

For several workers, pass the same configuration closure to
`package.into_worker_factory_with(capacity, authority, configure)?`.
It runs once. Call `factory.build_worker()?` on each execution thread.
Each worker applies its own placement policy before resolving prepared
components against the selected providers. The factory shares the
artifact selection and access to the bytes. An existing context resolver
on that component conflicts with `bindings.prepared`. Choose one.

If you supply `bindings.weights`, `factory.weight_stats()` covers the
entire group, including other factories. Every worker still has private
sessions. See [reuse KV across a worker reload](WORKFLOW_CHECKPOINTS.md#reuse-kv-across-a-worker-reload)
for a Rust example with two slots and a bounded restore.

#### Writing a single-file workflow

Choose one of these paths. Direct import streams external files into the archive
without staging a second copy of the workflow directory.

```sh
nxrt import ./checkpoint --package assistant.nxrtpackage
nxrt import ./checkpoint --package-dir ./expanded
nxrt pack ./expanded -o repacked.nxrtpackage
```

Use a dedicated input directory. `pack` includes **every regular file** under
the workflow root in sorted order, including nested assets. Remove unrelated
files and secrets first. Links and special files are rejected. For the
single portable model wrapper from `--package-dir`, the workflow root is
`portable/`. Its contents go at the ZIP root alongside inference metadata.
For multiple variants select one self-contained workflow directory explicitly.
Packing checks storage structure. It does not execute graphs or resolve missing
external dependencies. Both commands require a fresh destination and publish
only after checking the finished archive index.

The writer uses ZIP STORE, ZIP64 when needed, and the local Data Stream
Alignment extra field (`0xA11E`). Each member's **payload** starts at a
multiple of 4096 bytes. Individual tensors inside a member retain their own
offsets. A copy renamed to `.zip` can be extracted with standard ZIP tools.
Use `nxrt pack` to rebuild it so compression or lost alignment cannot break
direct access.

The loader can borrow external weight bytes from a read-only file mapping.
On a 16 KiB host a member at 12 KiB maps from offset zero with a 12 KiB
view offset. The mapping stays alive with the weights. Keep the underlying
file immutable while in use. CRC verification can still read the entire
member. Graph decoding, provider-specific packing and device uploads can
allocate or copy separately.

#### Inspecting, running and serving the root workflow

For managed text generation, point the CLI or server at the self-contained
archive or its expanded directory. Use `.nxrtpackage` for archives.

```sh
nxrt show assistant.nxrtpackage
nxrt generate assistant.nxrtpackage --prompt "Hello" --stream
nxrt-server assistant.nxrtpackage --model-id assistant --managed-kv paged --parallel 2
```

`show` reports declared components, ports, state groups and prompt assets.
It does not start graph sessions. Use `generate --raw` to supply an already
formatted prompt. If the model omits a sequence bound, pass `--max-context`
to `generate`. A larger CLI limit cannot increase the model's declared bound.

The root workflow declares `slot_groups`, the generation loop and the
token output. Include a tokenizer and `model.max_sequence_length`, or set
a deployment context limit for the latter. Include `package.prompt_template`
for message rendering. Both `/v1/completions` and `/v1/chat/completions`
use the ordinary driver. An optional `generation` contract controls the
sampling defaults and permitted sampling overrides. Preset defaults cannot
replace it. The model declares its tool protocol in `package.tool_protocol`.

Keep the package immutable while serving it. Managed generation uses one
Native owner by default (including `--parallel -1`). Set `--parallel N` to
run up to N independent requests at once. Each owner runs one sequence per
turn and reserves its own placement resources. Size the shared memory budget
for all active sessions. Increasing the owner count does not enable batching.

For multiple owners, the loader admits the selected graphs and external
mappings once. Owners share immutable assets, Host weights, a memory
authority and the storage authority for each logical slot. Executable
sessions and mutable history heads stay private to each worker.
In Rust, call `PreparedWorkflowPackage::into_worker_factory` once and call
`build_worker` on each execution thread. Drop the factory after startup if
no further workers are needed. For a single owner, `into_engine` avoids
retaining the full set of source graphs.

For an idle session on a live owner, a serving host can use
`EngineDriver::migrate_session` to move the session and its routing
entry to another worker. Enable [managed workflow files](../state/NATIVE_SESSION_STATE.md#managed-packages-with-opaque-slots)
in the deployment and authorize every slot group in the package. Migration
uses a bounded Host buffer by default. Explicit Disk storage requires
a spill budget. Select `SessionTransferStorage::SharedSlots` to retain the
immutable slot frame across sibling workers without copying KV payloads.
`SessionTransferStorage::MigratableSlots` also permits exact import after
an in-process reload under the same memory authority. The pin keeps the
original allocations live even while parked.
Save a
[workflow recovery point](../state/NATIVE_SESSION_STATE.md#serving-worker-recovery)
after each committed turn you need to protect. With a current point,
`migrate_checkpoint` skips the export and keeps the destination protected.
To keep the parent and start a child on a peer, Rust hosts can call
`fork_checkpoint` with a fresh session ID. The child can use the existing
HTTP routes. The point stays with the parent.
After a worker fails and exits, call `recover_session` with that point on
a healthy peer in the same process. For a planned unload, use
`park_checkpoint` with a Host or Disk point. Shared slots cannot cross
a model reload in `SharedSlots` mode. Use `MigratableSlots` to keep
a pin across a compatible reload. After loading the package under the same
key and server budgets, use [`resume_checkpoint`](../state/NATIVE_SESSION_STATE.md#unload-and-reload-between-turns)
on the new handle. An incompatible workflow leaves the point parked.

Send `X-Session-Id` to reuse a committed history. For plain workflow chat
with prompt continuation, send the additional content in the last message.
For a Native decoder, send the full message list on every turn, including
system instructions and earlier replies. See the [session input guide](../server/RUST_SERVING.md#open-and-resume-a-named-session).
The response reports
`session_token_count`, the logical position used for branching. This
can differ from the number of rows in the underlying KV store.
If every participating group allows branching, POST
`{"position": N}` to `/v1/sessions/{id}/fork` with that current position.
Use the returned `id` as the child session header. Each branch owns its
subsequent turns independently.

The [loopback tests](../../crates/nxrt-server/src/tests/managed_package.rs)
cover restart, session forks, request isolation, SSE, disconnect during selection, tool
calls and failure before publication when a declared member is missing.

### 3.2 Example directory

```text
phi4-mini.ortpackage/
├── manifest.json
├── generic-cpu/
│   ├── nxrt_info.json
│   ├── inference_metadata.yaml
│   └── decoder.onnx
├── cuda-sm90/
│   ├── nxrt_info.json
│   ├── inference_metadata.yaml
│   ├── decoder_ctx.onnx
│   └── artifacts/
│       └── epcontext/
│           └── CUDAExecutionProvider/
│               └── sha256-8b6e….bin
├── openvino-npu/
│   ├── nxrt_info.json
│   ├── inference_metadata.yaml
│   ├── decoder_ctx.onnx
│   └── model.onnx.data
└── shared_assets/
    ├── sha256-a14d…/
    │   ├── tokenizer.json
    │   ├── tokenizer_config.json
    │   └── chat_template.jinja
    └── sha256-f39c…/
        └── adapters/
            └── support.lora
```

Each variant is independently runnable. A compiled variant's
`decoder_ctx.onnx` contains ordinary `com.microsoft::EPContext` nodes. For
`embed_mode=0`, `ep_cache_context` names a relative file under
`artifacts/epcontext/...`; for `embed_mode=1`, the bytes remain in the ONNX
attribute. External ONNX weights remain relative to the selected model file or
use a resolved shared-asset folder.

### 3.3 Example `manifest.json`

```json
{
  "schema_version": "1.0",
  "package_name": "phi4-mini",
  "package_version": "4.0.0+nxrt.1",
  "description": "Portable CPU plus compiled CUDA/OpenVINO variants",
  "layout": "portable",
  "components": {
    "model": {
      "component_name": "model",
      "variants": {
        "cuda-sm90": {
          "variant_directory": "cuda-sm90",
          "ep": "CUDAExecutionProvider",
          "device": "gpu",
          "compatibility_string": "nxrt-cuda:v1;sm=90;cuda=13",
          "executor_info": {
            "nxrt": "nxrt_info.json"
          }
        },
        "openvino-npu": {
          "variant_directory": "openvino-npu",
          "ep": "OpenVINOExecutionProvider",
          "device": "npu",
          "compatibility_string": "<opaque-OpenVINO-token>",
          "executor_info": {
            "nxrt": "nxrt_info.json"
          }
        },
        "generic-cpu": {
          "variant_directory": "generic-cpu",
          "ep": "CPUExecutionProvider",
          "device": "cpu",
          "executor_info": {
            "nxrt": "nxrt_info.json"
          }
        }
      }
    }
  },
  "additional_metadata": {
    "publisher": "example",
    "license": "see LICENSE",
    "package_content_sha256": "<canonical-content-digest>"
  }
}
```

`compatibility_string` remains EP-owned and opaque to the package layer. The
illustrative CUDA syntax is not imposed on third-party EPs.

### 3.4 Example `nxrt_info.json`

```json
{
  "schema_version": "1.0",
  "model_file": "decoder_ctx.onnx",
  "inference_metadata": "inference_metadata.yaml",
  "tokenizer": "sha256:a14d…",
  "session_options": {
    "optimization": "none",
    "ep.context_file_path": "artifacts/epcontext/CUDAExecutionProvider/sha256-8b6e….bin"
  },
  "artifacts": [
    {
      "kind": "ep_context",
      "source": "CUDAExecutionProvider",
      "path": "artifacts/epcontext/CUDAExecutionProvider/sha256-8b6e….bin",
      "sha256": "8b6e…",
      "model_graph_sha256": "2f14…",
      "ep_version": "nxrt-cuda-0.3",
      "runtime_abi": "nxrt-ep-context-v1",
      "device_fingerprint": "cuda:sm90",
      "compiler_options_sha256": "11ca…",
      "shape_profile_sha256": "6d91…"
    }
  ],
  "minimal_build_profile": "operator-selection.json",
  "additional_metadata": {}
}
```

Rules:

- `model_file` is required for an executable nxrt variant.
- All path-shaped values are resolved by the package resolver against the
  variant directory. They may be confined relative paths or `sha256:` URIs.
- Native `inference_metadata` is the execution contract. Foreign GenAI
  configuration is not detected, parsed, converted, or used as a fallback.
- `artifacts` is an integrity/diagnostic inventory. The ONNX EPContext nodes
  remain the executable source of partition boundaries, source keys, and
  payload references.
- A generic fallback is a separate variant, not a hidden alternate graph inside
  a compiled variant. This keeps selection and inspection deterministic.
- The `nxrt` payload schema versions independently from the ORT package schema.
  Unknown additive fields are ignored and preserved where possible.

### 3.5 Multi-component and GenAI packages

ORT's component map naturally represents pipeline models:

```text
components:
  decoder: variants [...]
  vision_encoder: variants [...]
  audio_encoder: variants [...]
  draft_model: variants [...]
  embedding: variants [...]
```

The simple onnxruntime-genai convention remains one component named `model`.
Our engine accepts both:

- a single `model` component declaring native inference metadata; or
- multiple named components connected by native `inference_metadata.pipeline`.

Tokenizer and processor assets may be component-local or shared by digest.
Adapters are ordinary variant files or shared assets; a config must name them
explicitly. No loader scans arbitrary files and guesses their purpose.

### 3.6 Versioning and compatibility

There are three separate contracts:

1. **ORT package schema** — `manifest.schema_version`; adopt ORT major/minor
   semantics.
2. **nxrt executor payload** — `executor_info["nxrt"].schema_version`.
3. **Compiled artifact ABI** — `runtime_abi`, EP version, device fingerprint,
   graph hash, compiler options hash, and shape profile.

Readers:

- reject unsupported major versions;
- accept newer minor versions and ignore unknown optional fields;
- reject malformed known fields and path escapes;
- never treat `package_version` as a compatibility key;
- may read `executor_info["ort"]` when it contains the common
  `model_file`/`session_options`/`provider_options` shape;
- must not claim that an `"ort"` compiled artifact is nxrt-loadable until its
  `EPContext.source` is owned by a registered EP.

## 4. Integration with this repository

### 4.1 Current-state constraints

The repository already has important pieces:

- `nxrt-loader` parses ONNX, resolves external initializer files with a
  path-confinement guard, memory-maps them into `WeightStore`, and exposes typed
  EPContext views/resolution.
- `nxrt-ep-api` has runtime `EpContext`, `context_source_keys()`,
  `save_context()`, `load_context()`, and a reject-duplicate
  `EpContextRegistry`.
- `nxrt-session` consumes EPContext nodes before executor construction
  and can dump `*_ctx.onnx` from `ep.context_*` session options. The current
  concrete executor auto-detects only the CPU EP, so real compiled-EP reuse
  awaits a compiled EP.
- `onnx-std::load_model`/`save_model` share the runtime IR and retain the live
  `WeightStore`.
- `nxrt-model-io` resolves model/package paths, native inference metadata,
  and tokenizer assets. `Engine::from_dir` selects the requested execution
  backend; ORT remains an explicit reference adapter. No foreign configuration
  importer participates in model loading.

One design/code mismatch must be explicit: `docs/architecture/ONNX_RS.md` specifies
`ModelFormat` and `FormatRegistry`, but the current `onnx-std` crate does not yet
implement or export them. Package work should land the generic registry seam
before registering `ModelPackageFormat`; it must not create a package-only
parallel dispatcher.

### 4.2 Package crates and ownership

Proposed ownership:

| Crate | Responsibility |
|---|---|
| `onnx-model-package` (new, leaf) | Pure-Rust ORT 1.x manifest parsing/authoring, path resolver, hashing, validation, archive envelope, typed package/component/variant views. No session dependency. |
| `onnx-std` | Register `ModelPackageFormat`; graph-only inspection; save/pack entry points built on shared IR. |
| `nxrt-loader` | Load the selected model path, external weights, and EPContext blobs through already-resolved package paths; preserve `mmap`. |
| `nxrt-ep-api` | EP compatibility validation contract and compiled-context save/load. |
| `nxrt-session` | Device intent, variant ranking, EPContext validation/reuse, generic fallback selection, and session lifetime ownership of the package handle/cache lease. |
| `nxrt-model-io` | Resolve native model metadata, declared ports, workflow assets, and tokenizer sources without a backend dependency. |
| `nxrt-engine` | Resolve package component(s), native metadata, tokenizer, adapters, and draft/pipeline models before constructing sessions. |
| Python/CLI (`nxrt`) | `pack`, `unpack`, `inspect`, `validate`, and package-aware `load`. |

The package crate should mirror ORT's semantics, not bind ORT's C library. That
keeps the runtime pure Rust and avoids a second C ABI. Conformance fixtures
should be authored/read by both implementations.

### 4.3 `ModelFormat` and `FormatRegistry`

`ModelPackageFormat` is a natural built-in format, but a package can contain
multiple components/variants while the proposed `ModelFormat::load` returns one
`Model`. The registry therefore needs a selection-aware load context rather
than silently choosing.

API sketch:

```rust,ignore
pub struct LoadOptions {
    pub component: Option<String>,
    pub variant: VariantPreference,
    pub graph_only: bool,
    pub verify_hashes: VerifyMode,
}

pub enum VariantPreference {
    Auto { devices: Vec<DevicePreference> },
    Named(String),
    Ep(String),
}

pub trait ModelFormat: Send + Sync {
    fn id(&self) -> &str;
    fn extensions(&self) -> &[&str];
    fn can_load(&self, path: &Path) -> bool;
    fn load(&self, path: &Path, opts: &LoadOptions)
        -> Result<Model, LoadError>;
    fn save(&self, model: &Model, path: &Path, opts: &SaveOptions)
        -> Result<(), SaveError>;
    fn load_graph_only(&self, path: &Path, opts: &LoadOptions)
        -> Result<Model, LoadError>;
}

pub struct ModelPackageFormat;

impl ModelFormat for ModelPackageFormat {
    fn id(&self) -> &str { "ort-model-package" }
    fn extensions(&self) -> &[&str] { &["nxrtpackage"] }
    // A directory probes by manifest.json; .nxrtpackage probes by archive magic
    // plus a root manifest.json entry.
}
```

For full package inspection and multi-component loading, expose a separate
typed handle instead of overloading `Model`:

```rust,ignore
pub struct ModelPackage {
    root: PackageRoot,
    manifest: Manifest,
}

impl ModelPackage {
    pub fn open(path: impl AsRef<Path>, opts: &PackageOpenOptions)
        -> Result<Self, PackageError>;
    pub fn components(&self) -> impl Iterator<Item = ComponentRef<'_>>;
    pub fn select(&self, component: &str, request: &SelectionRequest)
        -> Result<SelectedVariant<'_>, SelectionError>;
    pub fn resolve(&self, base: &Path, reference: &str, must_exist: bool)
        -> Result<PathBuf, ResolveError>;
}
```

`FormatRegistry::with_builtins()` registers `ModelPackageFormat` after
protobuf. Directory probing must be explicit (`manifest.json`), not based only
on a suffix.

### 4.4 Session loading

For direct tensor calls, select a manifest graph in a directory or ZIP and pass
the returned IR and weight store to a Native session.

```rust,ignore
let (graph, weights) = nxrt_model_io::open_package_graph(
    path,
    None,
    &onnx_model_package::SelectionRequest::named("cpu"),
    &nxrt_loader::OnnxLoadLimits::default(),
    None,
)?;
let session = InferenceSession::builder()
    .model_graph(graph, weights)
    .device(DevicePreference::Cpu)
    .build()?;
```

The second argument selects a component. The default picks `model` or the sole
component. The final argument accepts a mapping admission policy. Each selected
JSON document is bounded by both the text budget and the 4 MiB package limit.
Only graph dependencies are opened. The caller supplies tensor bindings and
session options. Workflow metadata and tokenizers are optional and unused on
this path. Keep the directory or ZIP immutable while mapped views are live.
ZIP weights must use STORE and pass CRC verification before mapping.

For optional [prepared artifacts](../architecture/MOBIUS_MODELING.md),
retain the index alongside the source graph. Build the target from trusted
configuration and the bound graph. Approve the exact bytes for that
target before passing them to the relevant provider.

```rust,ignore
let (graph, weights, artifacts) = nxrt_model_io::open_package_graph_with_artifacts(
    path, None, &request, &limits, admission,
)?;
```

At warmup and on each receiver, derive the graph and weight identities
from the same stage of preparation. The host supplies the remaining
fields in `PreparedProfile` independently from trusted policy and live resources.
The serialized `prepared_v1` target keeps all eleven fields at the same level.

```rust,ignore
let live = nxrt_session::compute_stage_fingerprint(&graph, &weights)?;
let target = onnx_model_package::PreparedTarget {
    graph: live.graph,
    weights: live.weights,
    profile: host.execution_profile()?,
};
```

Compare both versioned strings. The graph identity covers the effective
IR, including nested bodies, shape constraints and replay axes. The weight
identity binds initializer contents to their slots in that traversal.
A different ZIP offset or mapping address alone cannot change the result.
A change to the IR numbering or projection can cause a conservative miss.
Compute before introducing live provider handles. Bind external weights
first and materialize external sparse initializers. The first lookup can
read the full weight payload. The weight store caches verified digests.

These fields establish neither trust nor device compatibility. Keep the
semantic contract, provider, compiler, runtime, device, precision, shape,
capacity and options in the complete target. The local EPContext disk
cache also includes plugin file metadata and options. It uses a new v6
key and will rebuild entries stored under earlier keys.

Keep directory contents immutable while the index is live. ZIPs use the same open
archive for the selected graph, external weights and matched member. The reader
checks size and CRC before releasing the read lock and calling the host.
The variant may use a relative member or a shared asset. A missing index
or incompatible target leaves runtime planning available without reading
any prepared member. Propagate a selected member's read or approval error.
The application owns authorization and the provider owns executable loading.

For providers that consume a file, `stage_prepared` streams a directory or
ZIP member into private storage. It checks the length and ZIP CRC before
calling the host verifier on the staged bytes. A target miss skips file
creation. A matched file that fails verification is an error.

```rust,ignore
let selection = artifacts.stage_prepared(
    &target, max_bytes,
    || tempfile::tempfile_in(&private_cache),
    |profile, reader| host.verify_stream(profile, reader),
)?;
match selection {
    PreparedSelection::Absent | PreparedSelection::Incompatible => host.plan_from_source()?,
    PreparedSelection::Admitted(file) => host.consume_verified_file(file)?,
}
```

Supply a new empty read/write file. The returned handle is rewound. Keep it
private and immutable once staged. If a provider requires a pathname, keep a
named temporary file in a private directory, supply a handle to that file,
and publish it under a host-chosen name only after admission. Discard the
temporary file on failure. Budget for one file on disk and a verification
read. Neither host callback holds the archive lock.

#### Binding embedded EPContext wrappers

Opt in with `nxrt_engine::StagePreparation::embedded` when the prepared member is
an ONNX wrapper containing its own EPContext data. Include the artifact kind
and version in the host profile. The resolver owns the pinned source and
can outlive the loading call.

```rust,ignore
let resolve = nxrt_engine::StagePreparation::embedded(
    host.execution_profile()?, max_bytes,
    move |target, bytes| {
        host.verify_native_wrapper(target, bytes)?;
        Ok(nxrt_engine::EpContextApproval::Native)
    },
).resolver(artifacts);
let resources = SessionResources::from(providers)
    .weight_sharing_group(&group)
    .ep_context_resolver(resolve);

// For a tensor graph
let session = resources.builder().model_graph(graph, weights).build()?;

// Alternatively, for opaque state inputs
let session = InvocationSession::new(graph, weights, resources, &owners)?;
```

The host must authorize the exact bytes together with the full target.
Authenticate the full wrapper and its exact target before returning
`EpContextApproval::Native`. When capture received a plugin compatibility
string, the wrapper already contains it under
`ModelProto.metadata_props["pkg.nxrt.ep_context.compatibility.v1"]`.
Embedded restore requires the primary plugin to accept that exact string
before creating the execution provider. Host approval cannot skip this check.
For a separately authenticated claim, return `EpContextApproval::Plugin(claim)`.
If both claims exist, their bytes must match. Duplicate keys fail restore.
Return an error to deny execution. A matching interface alone cannot prove
equivalence. The session rejects external tensor data, external context
blobs and incompatible ports. Keep direct wrappers, disk caching, file
export and compiled Host covers disabled when using this resolver.

An exact deployment profile can still be rejected by the plugin on this
machine. By default the build fails. A host that trusts both the source
and the selected wrappers can authorize trying the remaining profiles and
compiling the source if none work.

```rust,ignore
let resources = resources.replan_incompatible_ep_context(move |rejected_claim| {
    host.authorize_replan(rejected_claim)?;
    Ok(())
});
```

| Result | Action |
|---|---|
| No profile, graph or weight match | Plan the original source. Skip the callback. |
| Optimal or supported with a preference to recompile | Restore the selected wrapper. |
| Explicit unsupported verdict on a resolver hit | Check the wrapper's state and ports. Require host approval for that exact claim. Continue in host order, then plan the source if exhausted. |
| Unknown verdict, validator unavailable for a required claim, callback error, bad wrapper, failed authorization or compilation | Fail preparation. No fallback to another artifact. |

The callback receives an opaque string and can veto the build. It does
not authorize loading code. Direct `build_with_embedded_ep_context` stays
strict. On an approved replan the same resource and placement policies
apply. Capture can collect the new result. Give a different compiler or
target its own profile and artifact path before repacking. Keep the old
profile for compatible receivers.

Each tensor stage uses its actual graph and bound weights. A native row can
complete before the first lookup. An absent index or a different deployment
profile skips lookup fingerprinting. Directory and ZIP selections lazily index
`prepared_v1` once. A borrowed `prepared_candidates` view checks graph
and weight identities without opening payloads. The resolver checks the live graph before
hashing its initializer contents. Tensor attributes remain part of the
graph identity. A graph miss skips weight digests and a weight miss skips
the wrapper. Both cases keep ordinary runtime planning. Multiple weight
sets can share one graph. Authorization still requires the full target.
A malformed index, failed read, denial or failed restore surfaces an error.
No lookup grants access to mutable state.

Bind fresh resources when capacity, options or other profile facts change.
For multiple authorized profiles, bind them in host preference order.

```rust,ignore
let candidates = StagePreparation::ordered_candidates(
    vec![preferred, alternate], artifacts,
)?;
let resources = SessionResources::from(providers)
    .ep_context_candidates(candidates)
    .replan_incompatible_ep_context(move |claim| {
        host.authorize_replan(claim)?;
        Ok(())
    });
```

Each stage fingerprints its graph and weights once for lookup. Only exact
matches can deliver a payload. The session requests one at a time and
stops at the first accepted wrapper. For example, a new plugin can reject
the old compiler's authenticated target and restore a second compatible
wrapper from the same package. An older plugin can accept the first wrapper
without opening the second. Manifest order has no effect.

Omit the replan callback to fail on the first plugin incompatibility.
A read error, failed authorization or failed restore always aborts the build.
Installing a file cache explicitly selects source planning and ends the
search. For one profile, use `SessionResources::ep_context_resolver`.
A direct `build_with_embedded_ep_context` call always requires a compatible
wrapper.

#### Seeding a provider file cache

A pipeline archive can accelerate compilation while the session still plans
the source graph. Use the same live stage matching as embedded wrappers.
Choose a distinct format in the profile and a private directory on a trusted
volume. Configure the provider to see that cache before its first compile.

```rust,ignore
let stage = nxrt_engine::StagePreparation::immutable_file(
    host.pipeline_profile()?, max_bytes, host.absolute_cache_path()?,
    move |target, stream| verifier.authenticate_entire_stream(target, stream),
)?;
let resources = SessionResources::from(providers)
    .ep_context_resolver(stage.resolver(artifacts));
```

A miss touches no cache files. On a match, the engine streams the member
into a fresh file and requires the verifier to consume it through EOF.
Read errors, refusal, incomplete verification or failed installation abort
the build. Select the absolute destination from trusted host configuration.
Give different artifacts distinct names. Keep the directory private and
the files immutable. Never use a sender path for installation.

Workers can prepare the same entry concurrently. The first complete
file wins. A later worker still verifies its own package member and
compares the existing regular file to those verified bytes in bounded
chunks. A symbolic link, different length or different content fails the build
without overwriting the destination. Allow disk space for a staging file
per concurrent verifier. Reuse avoids replacement and retains the
verification reads.

For a provider that modifies its cache, merges artifacts or consumes an
open handle, use `StagePreparation::file` with a custom installer. It takes
ownership of a rewound `NamedTempFile` and must handle concurrent installs.
Unpublished temporary files are removed on drop. A successful install
returns `Ok(None)` to the session so normal source planning continues.
The cache may survive a later compile failure. Never store live state in it.

#### Managed workflow components

A workflow may ship both `inference_metadata.json` (or YAML) and
`manifest.json`. The workflow declares which graphs run. A host can opt
individual components into manifest lookup without opening the package a
second time. For example, an invoked component named `step` can use a
variant whose `model_file` resolves to the same `step.onnx` that the
workflow invokes. Put its wrappers in that variant's `prepared_v1` index.

```rust,ignore
use nxrt_engine::{StagePreparation, managed::{ManagedEntrypoint, ManagedPreparation, ManagedWorkflow}};
use onnx_model_package::SelectionRequest;

let mut entry = ManagedEntrypoint::new(Some("next"));
entry.prepared.insert("step", ManagedPreparation {
    selection: SelectionRequest::named("source"),
    stages: vec![StagePreparation::embedded(
        host.execution_profile()?, max_bytes,
        move |target, bytes| host.authenticate(target, bytes),
    )],
});
let programs = ManagedWorkflow::open_package_group(root, &[entry], options)?;
```

List [embedded approvals](#binding-embedded-epcontext-wrappers)
and [file policies](#seeding-a-provider-file-cache) in `stages` in preference
order. Empty lists and duplicate profiles are errors. Omit the component
from `prepared` to disable lookup.
The policy applies only to that entry and component. Provider
order and weight sharing come from the effective session resources. Remove
any existing resolver on those resources before adding a package policy.

Selection validates the component ID, variant and graph path before mapping
weights. An explicit request requires that manifest selection to exist.
A missing `prepared_v1` or incompatible target still permits ordinary planning.
Tensor stages, including deferred projections of opaque graphs, authorize
only an exact match. The source graph retains all state ownership rules.

Without an explicit policy the managed loader skips the manifest. CLI and
server discovery do not grant permission to execute packaged wrappers.
Low-level callers of `PipelineAssets::load_entrypoints` receive a
`PackageSource`. Use its `graph_root()` for `PackageGraphs` and
`component_artifacts` for selected indexes from the same immutable source.

#### Repacking after warmup

A host can collect an embedded wrapper directly from a whole primary
Device plugin. Configure the resources for the component being warmed.
Exercise the intended paths, including deferred tensor projections.
A native row alone produces no tensor artifact.

```rust,ignore
let profile = host.execution_profile()?;
let resources = resources.capture_ep_context(move |stage, context| {
    let target = onnx_model_package::PreparedTarget {
        graph: stage.graph, weights: stage.weights, profile: profile.clone(),
    };
    host.stage_privately(target, context.wrapper)?;
    Ok(())
});
```

The callback receives the same graph and weight identities used for lookup.
A restore hit skips capture. Source preparation requests embedded compilation
without a file target and checks the encoded wrapper under the session load
limits. Missing output, invalid wrappers, failed warmup and callback errors
fail the stage. Use separate resources for components that cannot export.
Keep disk caching, file export, parameter overlays and compiled Host covers
disabled for capture.

Callbacks can run concurrently and a later component can fail. Publish only
after validating the workload. Store the original wrapper bytes as the
prepared member. Sign or otherwise authenticate them with the full target.
The optional `context.compatibility` mirrors the embedded value for inspection.
No sidecar is needed. The source must leave the reserved compatibility key
unused. A disk cache entry with an external blob or compatibility sidecar
has a different contract. The callback carries no mutable slots, device
handles or permission to run on another machine.

When a host chooses to distribute a warmed artifact, keep the source graph
available for other targets. Give the host's export a variant-relative
path and an exact target derived from the live configuration. Include the
artifact kind and revision in that contract. A Metal pipeline archive and
an embedded EPContext require different consumers.

```rust,ignore
use onnx_model_package::{PreparedExport, archive::{Limits, PackageArchive}};
use std::fs::File;

let mut exports = Vec::new();
for (artifact, path) in &profiles {
    let source = File::open(path)?;
    exports.push(PreparedExport {
        component: "model", variant: "portable",
        artifact, length: source.metadata()?.len(), source,
    });
}
let mut source = PackageArchive::open(File::open(input)?, Limits::default())?;
let output = source.repack_with_prepared(File::create_new(staging_path)?, exports)?;
output.sync_all()?;
```

Each entry in `profiles` pairs a `PreparedArtifact` with its local file path.
Submit all profiles together, including profiles for other variants or
components. Use a unique target per variant. The writer checks the batch
before reading new payloads and inlines only selected documents. The combined
external JSON input to inline and the resulting manifest each have a 4 MiB limit.

To share identical bytes across targets in one variant, give each profile
the same exact prepared member path, for example a path derived from the
payload digest. Supply a reader for every export, even when extending an
existing package. The writer compares the streams byte for byte as it writes
one member. A mismatch fails the repack. Different variants must use distinct
paths. Each target still requires independent host approval when loaded.

Write to a fresh staging file. The writer orders new profiles by file name,
checks each reader against its declared length and streams the original
weights once through CRC verification. Discard an incomplete output. Verify and authenticate
the new package before publishing it. Only export immutable, redistributable
bytes. Exclude live KV, request data, device addresses and handles.

The following higher-level session builder integration remains a proposal.

```rust,ignore
let session = InferenceSession::builder()
    .model("phi4-mini.ortpackage")
    .component("model")
    .device(DevicePreference::Auto)
    .package_verify(VerifyMode::ManifestAndSelectedVariant)
    .build()?;
```

Proposed pipeline:

```text
probe input
  → open directory or index archive
  → parse + validate schema/paths
  → enumerate local EP/device capabilities
  → rank compatible variants
  → resolve nxrt/ort executor payload
  → verify selected graph/weight/context hashes
  → load graph + mmap external weights
  → dispatch EPContext nodes to source-keyed EP registry
  → if valid, skip convert/compile
  → otherwise try next compatible variant (normally generic)
  → optimize/compile/allocate
```

The session retains an `Arc<ModelPackage>` (and archive-cache lease, if any) for
at least as long as `WeightStore` and all external EPContext mappings. This is
the Rust equivalent of PR #2255 capturing `OrtModelPackageContext` in a resolver
closure.

Resolve external references within the selected package before handing the
loader a bounded file region or an owned small asset. The weight store retains
the source lease and maps the selected region.

### 4.5 Generation-engine loading

Add package-aware entry points without breaking `Engine::from_dir`:

```rust,ignore
impl Engine {
    pub fn from_model(
        source: impl AsRef<Path>,
        config: EngineConfig,
    ) -> anyhow::Result<Self>;

    pub fn from_package(
        source: impl AsRef<Path>,
        selection: PackageSelection,
        config: EngineConfig,
    ) -> anyhow::Result<Self>;
}
```

`from_model` auto-detects a flat directory, ONNX file, package directory, or
`.nxrtpackage`. After selection it builds a resolved `ModelAssets`:

```rust,ignore
pub struct ModelAssets {
    pub model: PathBuf,
    pub inference_metadata: Option<PathBuf>,
    pub tokenizer_dir: PathBuf,
    pub adapters: Vec<PathBuf>,
    pub component_models: BTreeMap<String, PathBuf>,
}
```

Only resolved native `inference_metadata` supplies authored execution facts.
Missing required workflow contracts fail clearly; a loader must not manufacture
contracts from a foreign configuration or replace missing semantic facts with
guessed defaults. Optional graph-derived port facts come from the actual graph.

Tokenizer discovery must use the resolved tokenizer directory, including
`sha256:` shared assets, rather than requiring
`variant_dir/tokenizer.json`. Draft, vision, audio, and embedding components
are selected with the same device request, but each component may choose a
different best variant if the manifest permits it. The selected component set
is recorded in engine diagnostics.

### 4.6 Minimal-build composition

The minimal-build analyzer accepts package inputs:

```console
cargo xtask minimal-build \
  --package phi4-mini.ortpackage \
  --variant-policy deploy-fallbacks \
  --ep cpu,cuda
```

Policies:

- `selected`: analyze only explicitly named variants;
- `deploy-fallbacks` (recommended): analyze every variant the deployed binary
  may select for the requested EP/device set;
- `all`: union every component and variant.

For ordinary ONNX variants, recursively collect `(domain, op_type, opset)` as
specified in [MINIMAL_BUILD.md](../architecture/MINIMAL_BUILD.md). For EPContext nodes:

- include the loader/session support for `com.microsoft::EPContext`;
- do not pretend the opaque compiled partition requires native kernels;
- include all operators from any generic fallback variant;
- record package digest, component/variant names, selected graph hashes,
  optimizer profile, EP plugin requirements, and `source` keys in the generated
  operator-selection manifest.

At runtime, the binary compares its embedded profile to the selected variant.
A package must not select a generic fallback requiring kernels stripped from
the binary; fail before session compilation with the existing actionable
minimal-build diagnostic.

## 5. Compiled EP / EPContext design

### 5.1 One executable representation

The package does not create a parallel compiled-model abstraction. nxrt chooses
`com.microsoft::EPContext` as its executable interchange, leveraging the
existing ORT ecosystem and our existing EPContext support:

- variadic graph boundary inputs/outputs;
- `source` dispatch key;
- `main_context`;
- `ep_cache_context`;
- `embed_mode`;
- `ep_sdk_version`;
- `hardware_architecture`;
- `partition_name`;
- optional notes/size metadata.

Our existing loader/session/EP API already models this flow. The package adds
selection, identity, integrity, and lifetime around it.

### 5.2 Artifact identity

A compiled candidate is keyed by:

```text
(
  component,
  source_graph_sha256,
  ep_source_key,
  ep_implementation_version,
  runtime_ep_context_abi,
  device_fingerprint,
  compiler_options_sha256,
  shape_profile_sha256
)
```

The content blob has its own SHA-256. `compatibility_string` remains the EP's
opaque fast-selection token; the structured tuple is for nxrt validation,
cache keys, inspection, and reproducibility. An EP may strengthen validation
but may not weaken hash or graph-identity checks.

### 5.3 Selection and validation

For each component:

1. Walk the user's ordered device/EP preferences.
2. Require exact declared EP name when present.
3. Require the declared coarse device class when present.
4. Ask the EP to validate its opaque `compatibility_string`.
5. Rank `Optimal` above `PreferRecompilation` above `NotApplicable`; reject
   `Unsupported`.
6. Prefer a hash-verified precompiled variant over recompilation only when the
   EP says it is safe. `PreferRecompilation` may be selected under an explicit
   startup-latency policy; otherwise continue to a generic variant.
7. Break ties by manifest order for ORT compatibility and report the reason.

After graph load, every EPContext node is dispatched only by its `source`
through `EpContextRegistry`; package `ep` is not a substitute for the node's
source key. Duplicate source registrations remain fatal.

When the selected **source graph** contains an external primary
(`embed_mode=0`), `PackageGraphs` resolves the sidecar relative to that
graph. It charges the existing mapping budget and pins the file or verified
stored ZIP region. Keep the package immutable while any mapping is live.
Pass the graph and its store together. Native providers borrow those bytes
at bind time. Stage and managed checkpoint identity include the contents
of every referenced sidecar, so replacing a binary under the same name
invalidates reuse even when the graph and file length are unchanged.

Plugin passes that consume filenames cannot borrow a pinned region. Use
`embed_mode=1` for those packaged graphs. Standalone ONNX sessions still
resolve external contexts relative to the model directory. Separately
authorized `prepared_v1` wrappers must remain self-contained.

Validation before `load_context()`:

- graph and external blob exist and remain inside the resolved package/asset;
- declared content hashes match;
- graph hash, EP ABI, EP version policy, compiler options, device fingerprint,
  and shape profile are compatible;
- `main_context=0` references resolve to a loaded matching primary context;
- the owning EP accepts the node's `source`.

### 5.4 Fallback behavior

Fallback is explicit and observable:

| Condition | Behavior |
|---|---|
| No compiled artifact for the device | Select the next compatible variant, normally generic ONNX. |
| Hash/path/schema failure | Reject that variant; do not compile from tampered content. |
| EP says `Unsupported` | Reject candidate and continue. |
| EP says `PreferRecompilation` | Apply policy: prefer generic source variant by default; allow compiled candidate only with an explicit latency-first policy. |
| `EPContext.source` has no registered EP | Reject candidate and continue; error if no fallback exists. |
| Generic fallback selected | Run the ordinary optimize/compile path and optionally emit a new package variant only through explicit tooling. |

The runtime never mutates a signed/read-only package during fallback. Locally
compiled contexts go to a separate content-addressed runtime cache. A later
`nxrt package add-variant` command may deliberately promote a cache entry into
a new package.

### 5.5 Packaging generated contexts

The existing session options:

- `ep.context_enable`
- `ep.context_file_path`
- `ep.context_embed_mode`

continue to produce an EPContext ONNX model and optional external blobs.
`nxrt package pack --compile-for ...` orchestrates that existing writer, then:

1. hashes source graph, generated graph, and blobs;
2. moves/copies them into the variant;
3. rewrites only confined relative references where necessary;
4. records executor metadata and compatibility data;
5. validates by reopening the package and loading with compilation disabled.

Default package authoring should use external blobs for large contexts to keep
the graph inspectable and mmap-friendly. Embedded contexts remain supported for
small artifacts and maximum portability.

### 5.6 CUDA graph capture

A CUDA graph capture is not equivalent to an EP compiled context: it depends on
stable device addresses, allocation plans, stream state, shapes, driver/runtime
versions, and process-local handles. Phase 1 therefore packages **capture
recipes**, not raw captures:

```json
{
  "kind": "cuda_graph_recipe",
  "shape_profile_sha256": "…",
  "buffer_plan_sha256": "…",
  "required_stable_inputs": ["input_ids", "position_ids"],
  "warmup_runs": 3
}
```

The runtime may build a local captured graph after load and cache it outside the
package under a key including package/variant digest, device UUID, driver,
runtime, shape profile, and buffer plan. A future relocatable serialization is
allowed only if CUDA exposes a documented, safe representation and the same
fail-closed validation rules can be met.

## 6. CLI and Python tooling

### 6.1 CLI

```console
# Create an ORT-compatible package directory.
nxrt package pack model-dir/ --output phi4.ortpackage/

# Add/compile variants.
nxrt package pack model-dir/ \
  --variant generic-cpu --ep cpu \
  --variant cuda-sm90 --ep cuda --device gpu \
  --compile-context \
  --output phi4.ortpackage/

# Create deterministic single-file transport.
nxrt package archive phi4.ortpackage/ --output phi4.nxrtpackage

# Extract without loading.
nxrt package unpack phi4.nxrtpackage --output phi4.ortpackage/

# Inspect structure and explain local selection.
nxrt package inspect phi4.ortpackage/
nxrt package inspect phi4.nxrtpackage --device gpu:0 --json

# Structural, path, hash, and optional load validation.
nxrt package validate phi4.ortpackage/ --rehash-assets --load-selected

# Promote a locally compiled cache artifact deliberately.
nxrt package add-variant phi4.ortpackage/ \
  --from-cache <cache-key> --name cuda-sm90
```

`pack` preserves a directory output; `archive` is intentionally named
separately so users do not confuse ORT's package directory with our transport
envelope. `inspect` reports:

- package and executor schema versions;
- components, variants, EP/device/compatibility strings;
- resolved model/config/tokenizer/weight/context paths;
- hashes and verification status;
- local EP compatibility score and selection reason;
- fallback chain;
- minimal-build profile compatibility.

### 6.2 Rust

```rust,ignore
let package = ModelPackage::open("phi4.nxrtpackage", &PackageOpenOptions::default())?;
let report = package.inspect(&LocalCapabilities::detect()?)?;
let selected = package.select("model", &SelectionRequest::auto())?;
let session = InferenceSession::builder()
    .selected_variant(selected)
    .build()?;
```

### 6.3 Python (`nxrt`)

```python
import nxrt

# Same zero-config entry point for .onnx, package directories, and .nxrtpackage.
session = nxrt.load("phi4.ortpackage")

# Explicit component/device/variant.
session = nxrt.load(
    "phi4.nxrtpackage",
    component="model",
    device="gpu:0",
    variant="cuda-sm90",
)

pkg = nxrt.ModelPackage.open("phi4.nxrtpackage")
print(pkg.inspect(device="gpu:0"))
pkg.validate(rehash_assets=True)

nxrt.package.pack("model-dir", output="phi4.ortpackage")
nxrt.package.archive("phi4.ortpackage", output="phi4.nxrtpackage")
nxrt.package.unpack("phi4.nxrtpackage", output="phi4.ortpackage")
```

For GenAI, the high-level engine should also accept the package directly:

```python
engine = nxrt.genai.Engine.from_model("phi4.nxrtpackage", device="auto")
```

## 7. Security and reliability requirements

Packages are untrusted input. Before session creation:

- enforce path confinement and reject traversal by canonicalizing every
  manifest-derived path (including implicit files such as an external
  component's `component.json`) and verifying the real path stays under the
  canonicalized package root, so an in-package symlink cannot escape it. The
  `installed` layout may relax confinement only under an explicit
  caller-supplied `HostTrust::AllowInstalledLayout` policy; the manifest alone
  can never grant itself escape;
- reject archive path collisions after normalization, symlinks, hardlinks,
  devices, FIFOs, and extraction outside the cache root;
- cap manifest/config size, archive entry count, expanded bytes, and compression
  ratio;
- validate JSON types and duplicate names;
- verify selected executable artifacts before mapping/executing them;
- never auto-load a custom-op or EP dynamic library merely because it exists in
  a variant; plugin loading requires explicit policy/signature trust;
- keep extracted archive directories immutable and content-addressed;
- use atomic extraction/rename and a lease while sessions hold mmaps;
- do not garbage-collect a cache directory with live leases;
- make `inspect` and structural validation possible without loading plugins or
  executing model code.

Package signatures are deferred, but the manifest must leave room for a
detached signature over the canonical content digest. Hashes provide integrity,
not publisher authenticity.

## 8. Decisions

| ID | Decision | Rationale |
|---|---|---|
| MP-1 | ORT package schema 1.x is the base format. | Maximum interoperability; avoids a competing manifest. |
| MP-2 | Canonical executable form is a directory. | ORT compatibility, stable relative paths, and weight/context `mmap`. |
| MP-3 | `.nxrtpackage` is an optional seekable ZIP archive with ZIP64 as needed. | Meets single-file distribution without sacrificing mmap or pretending ORT accepts archives. |
| MP-4 | Use `executor_info["nxrt"]`, with safe `"ort"` compatibility reads. | The ORT schema explicitly delegates consumer payloads by namespace. |
| MP-5 | nxrt uses EPContext as its only compiled-graph interchange. | Existing ORT ecosystem and existing repository implementation; no duplicate compiled format. |
| MP-6 | Generic fallback is a separate variant. | Deterministic selection, inspection, minimal-build analysis, and no hidden graph switch. |
| MP-7 | `sha256:` resolution is owned by one package resolver kept alive with the session. | Follows ORT and PR #2255; prevents inconsistent ad hoc joins/lifetime bugs. |
| MP-8 | Native inference metadata is the authored execution contract. | Foreign GenAI configuration has no loading or conversion path. |
| MP-9 | Raw CUDA graph captures are not portable package artifacts in MVP. | Their handles/addresses are process/device specific; package recipes and local cache instead. |
| MP-10 | Package support lands through `ModelFormat`/`FormatRegistry`, after that planned seam is implemented. | Avoids a package-only format dispatcher and follows ONNX_RS §3. |

## 9. Phased rollout

### Phase 0 — conformance design

- Finalize `executor_info["nxrt"]` JSON schema and fixtures.
- Cross-read fixtures with ORT's standalone library.
- Decide `.nxrtpackage` archive limits and canonicalization.
- Resolve the open questions below.

### Phase 1 — directory MVP

- Pure-Rust parse/inspect/validate for ORT package directories.
- Portable path resolver and `sha256:` shared assets.
- Implement the planned `ModelFormat`/`FormatRegistry` seam and register
  `ModelPackageFormat`.
- Select one component/variant for CPU and explicit named variants.
- Load external weights with existing `WeightStore` mmap.
- Package-aware native metadata and tokenizer resolution.
- `nxrt package inspect|validate|pack|unpack-directory`.
- Consume existing EPContext packages; generic fallback variant.

### Phase 2 — compiled variants and authoring

- Full ordered EP/device ranking and compatibility callback.
- Package the output of the existing EPContext dump path.
- Artifact hash inventory and local compiled-context cache.
- Minimal-build package analyzer.
- Multi-component pipeline selection.
- GenAI adapters/draft/component assets.

### Phase 3 — transport and distribution

- Integrate the deterministic `.nxrtpackage` writer and reader with distribution tools.
- Atomic materialization and leases for selected path-only assets.
- Python authoring/inspection APIs.
- Optional detached signatures and registry integration.

### Phase 4 — performance artifacts

- Capture recipes and local CUDA graph cache.
- Evaluate whether any future CUDA/Metal graph representation is safely
  relocatable.
- Shared-asset installation/cache deduplication across packages.

## 10. Open questions for review

1. **Archive scope:** Which path-only integrations require materialization?
2. **Schema ownership:** Should `executor_info["nxrt"]` be published as a
   standalone JSON Schema immediately, or remain experimental until one real
   CUDA/Metal compiled package exists?
3. **ORT payload:** Should nxrt prefer `"nxrt"` and only fall back to `"ort"`, or
   should authoring write both payloads when their common fields are identical?
4. **Selection policy:** Should `PreferRecompilation` default to the stale
   compiled artifact for lowest startup latency, or to a generic variant for
   best steady-state performance? This proposal chooses generic/recompile.
5. **Fallback closure:** Must every published compiled variant have a generic
   fallback, or may appliance packages intentionally be hardware-exclusive?
6. **Shared weights:** Upstream path-valued session options can point an
   external-initializer folder at a `sha256:` asset. Should our MVP support that
   immediately, or first require weights inside each variant?
7. **Package signatures:** Which trust model is needed before package-contained
   custom-op/EP libraries can ever be enabled?
8. **GenAI components:** Should the first engine MVP support only the upstream
   single `model` component convention, deferring native multi-component
   pipelines?
9. **Portable names:** When should the initial profile support Unicode paths?
10. **`ModelFormat` return type:** Extend `LoadOptions` as proposed, or introduce
    a general `ModelArtifact` enum so multi-component formats are first-class?

## 11. References

- **[ORT-LIB]** Microsoft, ONNX Runtime,
  [`model_package/README.md`](https://github.com/microsoft/onnxruntime/blob/main/model_package/README.md),
  [`include/model_package.h`](https://github.com/microsoft/onnxruntime/blob/main/model_package/include/model_package.h),
  and
  [`model_package/` sources](https://github.com/microsoft/onnxruntime/tree/main/model_package),
  accessed 2026-07-16.
- **[ORT-CORE]** Microsoft, ONNX Runtime,
  [`onnxruntime/core/session/model_package/README.md`](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/session/model_package/README.md),
  [`model_package_context.h/.cc`](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/core/session/model_package),
  and
  [`model_package_variant_selector.cc`](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/session/model_package/model_package_variant_selector.cc),
  accessed 2026-07-16.
- **[GENAI-DOC]** Microsoft, onnxruntime-genai,
  [`docs/model_package.md`](https://github.com/microsoft/onnxruntime-genai/blob/main/docs/model_package.md),
  accessed 2026-07-16.
- **[GENAI-2255]** Microsoft, onnxruntime-genai,
  [PR #2255](https://github.com/microsoft/onnxruntime-genai/pull/2255),
  merged 2026-07-13; files and diff reviewed 2026-07-16.
- Repository-local context:
  [ONNX_RS.md](../architecture/ONNX_RS.md), [ORT2.md](../archive/architecture/ORT2.md),
  [DESIGN.md](../architecture/DESIGN.md), and [MINIMAL_BUILD.md](../architecture/MINIMAL_BUILD.md).
