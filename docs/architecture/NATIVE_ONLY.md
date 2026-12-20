# Native production execution

## Decision and scope

Every production entry point runs models through NXRT Native. The engine owns
generation policy and workflow orchestration. Sessions and EPs own execution.
A missing capability must identify the unsupported operation, device or input
and suggest a supported configuration. Never silently load ONNX Runtime (ORT).

Keep two independent compatibility checks. Run identical supported models
against a real ORT installation as a numerical reference. Separately load EPs
through the supported ORT plugin ABI and verify claims, execution, ownership,
failure reporting and teardown. The ABI declarations in `nxrt-ort-sys` can
remain in Native plugin bridges. The safe ORT execution wrapper and testkit
belong in explicit reference tools and test dependencies only.

## Starting point

At 519c98f99 Native is the default decoder, but the engine still links
`nxrt-ort`. Explicit Auto can choose ORT. Generic workflow values, package
selection, profiling, sampling, device policy and speculative state cross the
boundary. Removing the decoder selector alone cannot remove the dependency.
The server manifest already uses the wrapper only for tests.

## Landing order

Each step must build independently. Update local AGENTS.md ownership and
exercise affected consumers with each move. Keep a reviewed checkpoint for
each independently testable change.

1. **Extract shared contracts.** Move stage profiling, package selection,
   sampling inputs, execution limits, device policy and common state into
   the lowest suitable shared crates. Keep one source of truth. Make the
   reference adapter consume them without depending on the engine.
2. **Complete Native workflows.** Inventory session construction and every
   value crossing the workflow boundary. Use Native tensors and explicit
   transfers. Cover text, multimodal producers, control flow, adapters,
   optional inputs, cancellation, memory limits and errors. Preserve device
   residency and owner lifetimes. Compare with the reference before retiring
   each remaining ORT-only execution route.
3. **Unify decode.** Verify prefill, sampling, streaming, batching, cache
   growth, prefix reuse, rollback and speculative verification including
   MTP and Eagle3. Remove ORT decode, workflow execution, implicit fallback,
   allocator and binding plumbing from production. Preserve independent
   reference runs with identical feeds and deterministic settings.
4. **Simplify public surfaces.** Remove the pre-release Ort and Auto engine
   choices, ORT environment selection, redundant backend switches and
   `nxrt::advanced::ort`. Document migration to Native and separate reference
   tools. Update CLI help, examples, scripts, Python and C callers. Keep
   supported NXRT ABI signatures, error and lifetime contracts. Keep EP
   selection independent of engine selection.
5. **Simplify builds.** Make Native unconditional. Remove `native-backend`,
   ORT-only feature forwarding and obsolete packaging paths. Keep CPU-only
   builds portable and accelerator features explicit. Remove stale
   dependencies, branches, fixtures and documentation once equivalent tests
   are running on the new path.
6. **Enforce the boundary.** Check normal and build dependency edges for
   nxrt, engine, serving, server, CLI, Python and both C surfaces under
   default, minimal and supported accelerator features. Reject production
   paths to nxrt-ort or nxrt-ort-testkit and dynamic ORT runtime loading.
   Keep reference tests and plugin conformance in dedicated CI jobs that
   require a real runtime and report nonzero executed test counts.

## Acceptance and evidence

Run Native acceptance tests with ORT unavailable. Compare output types,
shapes, numerics with explicit tolerances, decode state transitions, failures
and retry behavior. Check C and Python lifetimes and plugin ABI versions.
Build and test minimal and default Rust consumers with warnings denied.
Check packaging and dependency trees independently of dev dependencies.
Compare cold startup, steady decode, state traffic, binary size and peak
memory on the same fixtures and hardware. Serialize local timing runs with
the default tq queue. Record unavailable platforms and pending checks
separately. Completion requires removal of the production paths and review
of the merged result, including the reference and ABI jobs.

## Progress

- Plan recorded against 519c98f99. Shared package, profiling and proposal contracts landed in #4069.
- Native CPU now builds unconditionally. Drop `native-backend` from Cargo
  invocations. This removes the alternate compile-time path before migrating
  execution. Accelerator selection remains explicit.

## Shared contracts and migration

Mobius recognizes MTP and EAGLE-3 head signatures, resolves port names and
cache axes, and maps model-specific proposals to structural contracts.
`nxrt-metadata` describes a recurrent head, conditioning, state lifetime and
cache recurrence. Regenerate older proposal packages with Mobius.
The engine owns orchestration, rollback and device lifetimes. Mobius never constructs an execution session.

| Former Rust import | Owner |
| --- | --- |
| `nxrt_ort::profile`, `prof_span!` | `nxrt_tracer::profile`, `nxrt_tracer::prof_span!` |
| `nxrt_ort::ModelPackageSelection` | `onnx_model_package::SelectionRequest` |
| `nxrt_ort::DeviceSampleParams` | `nxrt_ir::sample_logits::DeviceSampleParams` |
| Both draft KV mode enums | `nxrt_metadata::ProposalCacheMode` |
| MTP and EAGLE-3 head signatures | `nxrt_mobius::proposal::{mtp,eagle3}` |
| `SpeculativeProposalExecution::Mtp` | `SpeculativeProposalExecution::RecurrentHead` |

The decode profiler consumes the GenAI configuration snapshot and reads
the tracer clock. This keeps the general runtime tracer independent of
product configuration. Serving and Server have no direct ORT dependency.
The engine still has execution paths to migrate.

### Batch and proposal execution

Use `nxrt_decode::batch` for row snapshots, transfer accounting, device
sampling and packed or split host logits. A packed row read borrows its
host tensor and copies only the selected vocabulary. Native and reference
implementations use the same fallible row contract.

For MTP and EAGLE-3, use the signature and option types under
`nxrt_mobius::proposal::{mtp,eagle3}`. The signature's `detect` method
needs only graph I/O. A runner in `nxrt_decode::recurrent_head` or
`nxrt_decode::feature_draft` accepts a `ProposerGraphExecution` via
`from_executor`. It owns rollback state and validates outputs before
committing a step. A reference session supplies `proposal_executor()`
for a borrow or `owned_proposal_executor()` to retain a shared session.

### Model-independent proposal metadata

The metadata layer validates declared geometry, axes, state, ownership and
versioned semantics. It cannot infer an architecture from tensor names.
The Rust proposal variants `RecurrentHead` and `MaskedBlock` describe how
a proposal is produced. Model-specific exporters in Mobius supply the
bindings. Use `kind: recurrent_head` and `kind: masked_block`. The latter uses
`onnx-genai.masked-block` versions 1 and 2. Retired proposal names are rejected.
Consumers that index generated schema definitions by name should use `MaskedBlock*` in place of `DFlash*`
and `MaskedBlockLayout` in place of `DFlashBlockLayout`.

### Explicit execution during migration

The Engine no longer scans ONNX nodes to select a backend. Remove `--backend` from CLI commands and `backend` from server presets.
The CLI ignores `ONNX_GENAI_BACKEND`. Select hardware with `--device`.
The server wheel no longer ships ORT extras or discovers reference libraries.
Use `cargo test -p nxrt-engine --lib native_workflow_parity::` with an ORT
installation for explicit differential testing during migration.

### Parallel service workers

Use `Engine::native_worker_factory` for independent Native owners.
The primary verifies the loaded execution profile before spawning siblings.
All owners share the supplied memory authority and keep session state local.
The ORT shared-session factory has been removed. Reference session lifetime
tests run separately in nxrt-ort.

The facade and CLI no longer depend directly on nxrt-ort. Downstream
reference tests can import nxrt-ort as a dev dependency in place of
`nxrt::advanced::ort`. The facade's `cuda` feature builds the Native CUDA
provider and requires its toolchain. `nxrt version` lists built-in providers
without loading a reference library or probing hardware.

### Workflow package inspection

Use `nxrt_model_io::PipelineAssets::load_resolved(directory, limits)` for
session-free inspection. It takes the admitted directory by value. Its
graph ports and loaded tokenizers remain available to sibling programs.
Multimodal setup uses the same limits and directory throughout inspection.
Reference sessions can supply their own ports without re-parsing a graph.
During migration the workflow executor still holds its session resources
alongside these assets.

### Distribution boundary

The CLI, Python and C entry points delegate to Native. The Python packages
no longer offer `ort` or `ort-cuda` extras. Remove the matching Cargo feature
from CLI, Python and GenAI C builds. C signatures and Python call signatures
stay unchanged. The Python CUDA plugin path still shares CUDA transfer
and reduction code with the engine during migration.

### CUDA workflow tensors

The `cuda-workflow` feature enables transfers through `nxrt-cuda-memory`
and reductions through `nxrt-cuda-sampling`. Native CUDA and the Python CUDA
plugin build use this feature without enabling the ORT CUDA allocator.
The sampler accepts contiguous device logits and returns token IDs. The
producer retains the buffer until the synchronous read completes. Native
plugin decode can continue to dispatch SampleLogits to its selected EP.
The reference benchmark enables the captured ORT CUDA path separately.

### Priority scheduling

The Native priority driver uses the same committed token boundary as streaming.
It suspends the workflow cursor with its sampler and processors. Switching
conversations retains the physical decoder state under the Host memory
governor. Resumption requires the exact retained boundary. The paged ORT
reference counts hot-page evictions separately. A Native owner switch does
not increment those counters.

A speculative block, auxiliary workflow or request with bound adapters runs
as one admitted request. If a peer fails, scheduler reservations are cancelled
and already committed Native prefixes remain part of their conversations.

### Inspecting components and embedding outputs

`Engine::models()?` returns a borrowed `nxrt_model_io::PipelineAssets`.
Access `directory`, `graph_io_metadata` and `tokenizer_for` directly.
The previous `.assets` indirection and public session map are gone.
For execution diagnostics use `execution_provider_status` and
`native_component_run_count`. The engine retains its execution resources.

Use the declared embedding workflow where available. Decoder hidden-state
extraction uses Native CPU. The differential test constructs the reference
feeds directly and checks pooling against the full hidden-state output.

### Continuous batches

The loaded Native session reports the number of live sequences it can
support. Persistent device batches execute a fused forward. Interleaved
slots hold independent decoder state and share a worker. A single-sequence
session can still run a list of requests in isolation. No ORT model-shape
heuristic participates in this choice.

A retired batch row reports zero retained cache tokens because the slot is
free to accept another request. An isolated request may retain its processed
prefix. Differential tests check both cache contracts and compare generation
results independently of timing.

### Prompt evaluation and local KV exchange

Prompt-only requests use the same Native owner and turn transaction as
generation. A full prefill hit can skip all computation. Generation keeps
at least the final input token for logits. Cold starts skip connector reads.
Only committed, reusable prefixes are published.

The optional local connector stores uniform dynamic FP32 attention rows.
The loader checks every state port, rejects recurrent or conditional state
and keeps the default null connector independent of this restriction.
Persistent CPU bindings retain their physical head stride when moving
individual chunks. Connector isolation still partitions keys by session
or explicit shared domain. This exchange is separate from the tiered
full-state checkpoint codec.

### Speculative companions

Mobius resolves GGUF target and draft compatibility, graph inputs, hidden
width, layer order, vocabulary mapping and weight aliases. Engine admits
the source files and owns sessions, memory limits, verification, rollback
and token generation. The metadata crate only describes portable contracts.
Regenerate packages that used earlier proposal discriminators.

### Serving validation

Run HTTP contracts through Native. For package selection, the explicit
`ort_reference_package_lifecycle` test opens the CPU candidate through a
test-only ORT session, builds independent input tensors and checks the
two-token result against Native on both selected and unpruned packages.

The HTTP driver sends the full rendered prompt. A session hit saves prompt
work without appending the previous turn a second time. In continuous
batching, report each physical interleaved row forward separately. Busy
slots count all active requests when a forward runs. Two active CPU slots
can therefore yield two busy slots per forward with one row advancing.

### Reference benchmarks

Use `profile_native` for product measurements and `profile_decode` for
the direct ORT reference. The comparison tools open an independent ORT
session. They share sampling primitives with Native but omit product
scheduling and output transactions, so timings include different host
work. Both multi-turn arms render the whole conversation. Compare token
IDs before reusing a prefix and replay the last unprocessed token once.

### Fixed scatter decoder packages

The Native host executor binds both rank-one INT64 control inputs from the
declared static cache ABI. TensorScatter starts at the committed length.
Attention sees the length after the valid input rows. Limit the cursor by
the physical capacity and the package context. The graph returns complete
replacement buffers, so snapshots retain fixed state and no paged storage
is inferred. An indexed update alone grants no right to alias memory.

The independent ORT test arm checks cold greedy sequences, top-eight scores
and Native MTP against target-only generation. These comparisons use raw
sessions and do not share the production decoding loop.

### Decoder ownership

Each Native decoder retains one private default cache for unnamed calls.
Named sessions own separate logical cursors. A fork uses a complete committed
boundary. Save a checkpoint before advancing if a dormant session may need
to return to an earlier position. Checkpoint restore preserves sibling
sessions, and speculative participants travel with the target.

Run paged eviction, failed KV publication and missing-logits comparisons
against raw reference sessions in the Engine unit tests. Those tests own
their graph inputs and page tables. They cannot select a product decoder.

### Workflow components

The interpreter invokes the components declared by the package. Native
sessions own the executable graphs and provider memory. The workflow
governor reserves the source weights once. It no longer estimates duplicate
initializers for a linked ORT graph. CUDA transfers still complete through
the Native transfer layer.

The prerelease execution island diagnostics and the internal, unserialized
workflow node have been removed. Use component invocations, publication
timings and host staging counters from the running workflow. ORT reference
tests execute the same component boundaries with independent sessions.

### Production dependency boundary

Use `Engine::from_dir` with `EngineConfig`. Select a device or a plugin
through Native configuration. Existing Native configuration and reporting
types retain their public spelling. The prerelease ORT enum choices,
`Engine::from_dir_with_session_options`, the reference package wrapper
`nxrt_ort::PipelineModels` and the Engine feature `ort-cuda` are gone.
Use `nxrt_model_io::PipelineAssets` for inspection and independent
`nxrt_ort::Session` instances in reference tests. Keep their environment
alive until every session, including those shared by siblings, has dropped.

Run `python3 .github/scripts/verify_native_dependencies.py` to check
normal and build edges for the Rust facade, Engine, Serving, Server, CLI,
Python and both C surfaces. The check covers default, minimal and CUDA
feature resolution. Run the CPU plugin against stock ORT independently
to verify ABI compatibility. A dependency check cannot establish that
an accelerator executes a graph correctly.

### ABI-only builds

Workspace users of `nxrt-ort-sys` disable default features. The reference
adapter explicitly enables `reference-runtime`. Standalone tests of the
bindings crate also enable it. Build shipping artifacts from the product
packages without selecting the reference packages in the same Cargo
invocation, since Cargo unifies dependency features across selected roots.
The dependency check also rejects an enabled ORT loader in the raw bindings.
