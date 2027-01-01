# nxrt-engine

[Unified SDK target](../../docs/architecture/SDK_DESIGN.md#one-application-sdk) — Keep task coordination in the application layer. Use public program calls and shared selection policy. Never resample authored token IDs or duplicate a packaged loop. Keep function expansion inside the caller’s turn.

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- [V3 target](../../specs/inference/AUTHORING.md) — Coordinate direct import and consume the same checked programs used for export. Resolve host capabilities, admission and execution here. Delegate model-specific program synthesis to authoring code callable without an Engine.
- Bind each engine and its component loads to the caller's ResourceManager. Keep planning separate from memory grants and host scheduling.
- Project application interfaces from validated workflow declarations and resolve supported execution contracts before preparation.
- Coordinate bounded application workflow delivery and cancellation. Leave platform scheduling and presentation to bindings.
- Execute paired speech programs with read-only acoustic snapshots and independent text histories. Keep prompt selection, cancellation and timing projection in the speech driver.
- Share complete GGUF group admission, embedded tokenizer resolution and source-bound decoder construction with file export.
- Use the loader format classification for metadata and state identity so textual sources follow the same admitted model path.

- Bind admitted tensor assets through the ordinary workflow input path. Apply declared substitution rights at request binding and prepared-plan updates.
- Move an inspected managed workflow package into its execution thread with the original load limits and pinned archive source. Keep physical history capacity independent of sampling controls.
- Bind opaque graph invocations into the common generation workflow. Share the interpreter, token policy, output validation and commit boundary.
- Open a selected package program with caller-provided Native resources. Share immutable package assets across managed workers and validate tensor and opaque ports before dispatch.
- Execute mixed tensor and opaque workflows in the existing interpreter. Forward explicit idle pool release to bound components without changing committed state. Finish fallible slot transfers before committing the frame with tensor carries under exclusive access. Price Host copies and stage all committed carries before transferring workflow ownership.
- Expose bounded candidate selection and lineage-checked restoration and promotion of complete managed bundles. Only committed results may reach consumers.
- Bind declared opaque slots to graph sessions. Keep the direct component API separate from workflow scheduling and reject unsupported tensor-only execution.
- Select direct local branches across decoders and workflows. Keep workflow ancestry local, stage every participant and preserve the child after publication.
- Enforce branch authorization for both Native and workflow session forks. Validate the live turn or exact retained cut before publishing a child. A fork from a pin descends only from its captured version.
- Exercise cross-session slot handoff and rollback against the real page pool. Keep slot validation and publication in the session layer.
- Keep fixed contiguous KV banks behind the row-store contract. Charge Host capacity before allocation, protect every pinned extent and copy only the live prefix on divergence.
- Revalidate complete prefix coverage before sharing pages for an exact recovery cut. Adapt the shared page pool to raw invocation. Keep pool loans, import layout conversion, private forks, failure cleanup and explicit export here. The session owns graph bindings and provider dispatch.
- Offer opt-in operation recovery to serving owners. Pair a bounded result reference with the exact state reservation, and keep transport acknowledgements, durable journals and retry policy with the caller.
- Finalize caller-owned generation data at the exact accepted paged cut. Keep the sampling decision outside replay and publish it together with KV and recurrent state under the original ticket.
- Stage one private fork per independent KV chunk. Submit ready queries through a caller-placed tensor session with per-position visibility over the frozen replica. Return prefix publication rights only after all synchronous readers complete.
- Keep persistent replica bindings private to one selected reader. Bound the payload before allocation, invalidate partial uploads and complete the context download before returning publication rights.
- Project immutable histories into read-only token-major replicas. Keep physical indices local to the replica and borrow the completed tensors only for synchronous consumers.
- Share immutable pages across concurrent attention readers. Require exclusive pool access for writes and adapt one private fork per direct append to synchronous row dispatches. Validate ragged chunks before dispatch and isolate partial acceptance by version. Retire unpublished children on every failure and keep page identities out of provider kernels. Bind versioned page histories to their original cache and retain its governor grant through the last snapshot.
- Keep nxrt-ort exclusively in dev-dependencies. Load Native placement through nxrt-runtime-config. In differential fixtures keep the ORT environment alive through the final shared session drop.
- Invoke declared workflow components directly and reserve source weights once. Leave graph fusion to EPs and ahead-of-time tooling.
- Predict all tracks in one frame from a single pinned bank. Apply caller-owned mask policy, then encode propagated masks and initialize external masks before publishing a shared frame-bank version.
- Return prepared frame output only after publication; do not keep display tensors in pinned history.
- Run prepared frame detectors and validate query-axis alignment. Leave score interpretation, suppression, and track association with the caller.
- Own portable session transfers for both Native decoders and workflows. Check the observed owners, charge the chosen backing to the source and install a new local version before retirement. Leave named worker placement and failover authority to serving.
- Keep one Native decoder owner per engine. Use complete committed boundaries for named forks and checkpoint restore. Keep ORT page mirroring and reference state under cfg(test).
- Explicit trusted AMD aggregate replay is named buffered text only. Bare GGUF preparation pins the same trusted factory, original keyed sources, and operator byte ceiling, and proves FP16 append roles before loading. Keep the compiled allocation recipe Send and the authorized turn owner thread-affine; publish the logical cursor only when the owning buffered turn commits.
- Bind indexed static-cache writes to the committed cursor and pass the valid post-write length separately. Never count these complete replacement tensors as paged KV.
- Compare model outputs through tests/common/reference.rs with a real nxrt-ort reference session. Keep sampling and benchmark loops out of the ORT adapter.
- Suspend Native priority work only at committed token boundaries. Keep RNG, processors and the pending token with the cursor. Scheduler decisions belong in nxrt-scheduler.
- Derive continuous batch admission from the loaded Native session. Keep row ownership, rollback and publication independent of the EP.
- Enable cuda-workflow for dynamic CUDA transfers and logits reduction. Keep reference allocator selection separate from native-cuda.
- Pass admitted directories and caller limits to nxrt-model-io for workflow inspection. Keep execution resources separate from package data.
- Expose only borrowed PipelineAssets through Engine::models. Keep session maps and allocator ownership inside the workflow runtime.
- Engine configuration is explicit. Never reopen a graph or read an environment variable to infer a decoder backend.
- Every build provides Native CPU execution. Keep accelerator features independent of basic session availability.
- Core GenAI orchestration: unified turn transactions, decode/prefill loops, sampling, speculative decoding, pipeline execution, and backend selection.
- Text-level reasoning control resolution against the authored template and tokenizer; surfaces own wire aliases and request defaults.
- Shared device memory authority and batch limit changes; surfaces select policy without managing device pools.
- Explicit workflow value transfers across backend boundaries; device drivers and raw memory operations stay in the device memory layer.
- Decode hot-path buffer discipline: release `StepTransient` pooled outputs before acquiring the next step's buffers (checked by `.github/scripts/verify_hotpath_invariants.py`), mutate pooled UMA state in place, and preserve fixed-KV `Arc` exclusivity.

## Does not own
- Proposal head port defaults or batch storage contracts. Bind the chosen graph executor to nxrt-decode using the Mobius signature.
- Shared stage timing storage. Instrument generation directly through `nxrt-tracer` independently of the execution backend.
- Provider-specific fleet files, program sharing rules or backend composition. Client adapters supply placements through the execution interfaces.
- Source-container parsing, GGUF model topology translation, or GGUF role identity and header-scan defaults. Consume `nxrt-model-io` source roles and call `onnx-gguf-importer` on admitted mappings from Engine ingress, not execution pipelines.
- GGUF and PEFT LoRA source configuration, headers, and factor decoding: consume `nxrt-model-io` source facts and normalized factors. Keep target binding, admission, and cache ownership in the engine.
- HTTP/CLI transport concerns or EP-internal kernel implementations.

## Dependency boundary
- Load GPU providers through the plugin ABI. Keep `nxrt-ep-cuda` and `nxrt-ep-amdgpu` out of production and build dependencies. Direct Rust kernel tests belong in dev-dependencies.
- GenAI orchestration layer; coordinates GenAI policy crates (`metadata`, `model-io`, `kv`, `scheduler`, `preprocess`, `decode`) and `nxrt-session`. Keep `PreparedWorkflow` and execution pipelines format-free as legacy ingress is retired.

### Native KV exchange

Keep connector key policy in `connector_bridge` and physical row layout in
`native_decode::connector`. Admit only complete representable state. Publish
after turn commit and test restored rows as well as generated tokens across
separate sessions. Prompt-only evaluation uses Native turn admission.

## KV storage boundary

Resolve independent K/V storage from execution policy. Bind by semantic state roles, specialize a private execution graph and its derived contracts together, and include both types in execution identities. Use the actual per-port byte width for allocation, migration, rollback, connectors and speculative history. Preserve the reusable logical source.

## Module boundaries

Keep the public session and orchestration entry points in their parent modules. Group Native operations by the state they own. Snapshot and restore belong together. Keep verification, prefix transfer, batch rows and CPU or CUDA storage mechanics separate. In speculative decoding, share transaction semantics while keeping candidate-tree, DFlash and chained proposals in their own modules. Keep grammar parsing, sampling algorithms and ranking helpers under `logits` and response completion under `response_constraint`.

Use small shared fixtures and group tests by observable contract. Preserve qualified names used by subprocesses and workflow filters when splitting suites.
