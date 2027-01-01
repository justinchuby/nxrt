# nxrt-session

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Aggregate native cache counters across regions without mixing workspace preparation with dispatch or inferring provider-internal reuse.
- Run required Microsoft ingress conversion before placement, including sessions with optional fusions disabled. Compare converted models against independent numerical references. Do not route around ingress to invoke retired provider kernels.
- Test fusion performance on cloned graphs with tests/support/ablation.rs. Check final plans and parity before timing. Never insert graph barriers to defeat optimization.
- Use loader admission for named binary, TextFormat and ProtoJSON model sources. Keep unnamed buffers binary and execution format-independent.
- Retain reusable fixed-bundle code and schemas independently of live instances. Honor explicit pool lifetime and report retained residency. Scope transient pools to one private chain and release before switching components. Reauthorize checkpoint slots and validate capacity on each binding. Park idle fixed invocations only with a reusable EP factory and retain no private pool or replica while parked.
- Keep Host-visible fixed invocations under the outer workflow writer. Retain at most one movable bank per fixed invocation. Reuse a local or peer replica only for the exact complete tuple of immutable snapshots selected by the caller.
- Select fixed-bundle programs in provider order. Scope snapshots to one compiled program and validate the reported capacity before dispatch. Replicate complete, explicitly bound Host checkpoints matching slot, owner and schema. Keep retention, writer transfer, fallback and publication explicit. Allow moving a completion wait independently of the write ticket when the provider permits it.
- Import nonempty KV against the intersection of all graph consumers. Return independent Host copies only on explicit export.
- Keep borrowed Host inputs to guarded, feedback and opaque state calls scoped to synchronous execution. Return owned candidates before publication.
- Support caller-owned private slot frames. Defer fixed readback only within one complete replacement chain. Share across components only with matching logical slots, owners and schemas plus EP approval. Materialize before an incompatible consumer or frame completion. Check all graph successors before replacing any slot and leave workflow publication to the caller.
- Validate optional fork promotion against the exact parent epoch and direct child lineage. Share only complete immutable snapshots.
- Recover exact invocation boundaries under one writer. Use prefix forks only across proven direct appends with an explicit store guarantee. Pin displaced values across imports and never infer recoverability from tensor shape.
- Intersect shared input constraints and verify owner identity before initialization. Enforce each graph's read preconditions at invocation.
- Bind explicit slot transitions to source value lineages. Use one existing write ticket for the caller-selected bundle, and retain read-only access to pinned versions without advancing the epoch.
- Bind named tensor and opaque inputs to a validated graph without a workflow. Keep ordinary ONNX outputs typed through publication and separate from state successors. Return immutable values scoped to explicit owners. Keep source guards on tensor projections, select compatible row programs before lowering, and leave page allocation with the store.
- Link named ordinary outputs between fixed programs. Require complete inputs for direct links. Allow explicitly bounded staging on a capability decline, preserving the completed producer and accounting for simultaneous state and output storage. Retain the original write ticket and budget every named input, private output and required bridge.
- Keep fenced resident outputs private until publication. Pair named Host outputs with the exact committed pin, including chains that keep state on Device. Offer optional bounded Host inspection inside the decision and recheck the ticket and destination before handing out Device handles.
- Route completed Device values to ordinary feedback-plan inputs under explicit transfer limits. Admit a whole feed set against simultaneous Device inputs and one sequential Host bridge. Let callers select shared bindings, direct fixed-address copies or bounded Host staging. Keep the state owners independent. Queueing, deadlines and cross-model orchestration belong to the caller.
- Let any thread observe a passive write receipt or explicitly cancel a single attempt without retaining model state. Keep device loans on their owner thread and operation IDs, request digests and response storage outside the coordinator.
- Plan Host/Device switches and growth across static Device profiles under the original write ticket. Bound the explicit Host bridge and new Device inputs, retain destination bindings through completion and publish only the first successful successor.
- Validate explicit Host feedback growth against the shared spec and target ports. Copy live prefixes using the destination initializer, borrow unchanged inputs and leave the first successor private for the outer writer. Keep capacity choice and logical length policy with the caller.
- Represent bounded in-process feedback checkpoints as immutable version pins across Host and Device. Keep copy, fork, promotion, repair and transfer of write authority distinct. Revalidate physical ownership at installation.
- Plan explicit, lossless handoffs of completed resident feedback. Bound staging and destination bytes. Allow cancellation between readback and upload for handoff, growth and standby. Recheck the source or write ticket at each transfer. Check the exact spec, shape and physical source before changing a representation without advancing its version.
- Select fixed Device feedback by the ticket’s actual input bank. Preserve explicit publication after a synchronous replay and keep branch overflow policy with the caller.
- Bind invariant tensor feedback on strict Device partitions. Keep reservations separate from submitted stream loans. Fence before exposing candidates and preserve the plugin runtime's quarantine on ambiguous completion.
- Select an entire causal convolution chain or its separate stages in provider order, share immutable decoded parameters and stage all chronological feedback at a common caller-selected cut. Leave publication and stream policy to the caller.
- Select complete typed state regions in provider order. Check invocation provenance and synchronous completion before exposing a candidate.
- Coordinate opt-in in-process publication of versioned state bundles across executors. Bind explicit tensor feedback to compatible sibling sessions and preserve admission guards. Keep store-specific payloads, device events and application policy with their owners.
- Check state bindings before dispatch. Keep native state ports out of tensor-only sessions. Select a proven native region before requesting an exact tensor fallback.
- Enforce fixed-plan and export constraints. Run required ingress lowering before placement. Never convert on behalf of a provider. Keep basic folding and dead-node cleanup out of shared ingress so every provider sees the same source during placement. Plan heterogeneous placement in source IDs before preparing extracted partitions.
- Native ONNX session construction, provider ordering, mixed placement/execution, sibling funding, and `EpContext` caching and export. Selected graph building and dispatch live in `nxrt-executor`; tensor and binding ownership lives in `nxrt-tensor`.
- First-party plugin discovery and explicit provider configuration in `plugin_interop`. Keep provider options out of the shared ABI.
- Validate caller-declared varying boundary axes and retain them through graph preparation; their resolution and interpretation for replay use the final graph.

## Does not own
- GenAI product policies (tokenization, chat templates, sampling, HTTP serving) or source-container format heuristics (express capacity/aliasing via generic graph/state properties, not product-specific names).
- Upward dependencies on any `onnx-genai-*` crate.

## Dependency boundary
- Load GPU providers through the plugin ABI. Keep `nxrt-ep-cuda` and `nxrt-ep-amdgpu` out of production and build dependencies. Direct Rust kernel tests belong in dev-dependencies.
- Runtime orchestration layer; depends downward on `ir`, `loader`, `shape-inference`, `optimizer`, `onnx-std` (conversion and private graph preparation), `cost-model`, `memory*`, `ep-api`, and registered built-in EPs. Must never depend on `onnx-genai-*`.

## Graph preparation
- Follow the [EP graph preparation plan](../../docs/architecture/EP_GRAPH_PREPARATION.md). Keep provider-specific normalization, opset targets and fusion choices out of session policy. Preserve source identities for competing providers. Give each ordered probe a fresh candidate. Keep plugin claims independent of the fallback provider’s native optimizations.

## KV storage boundary

Apply KV storage conversions only on explicit execution copies with declared bindings. Keep standard ONNX boundaries visible to EPs. Leave ordinary ONNX model loading and unrelated state untouched. E4M3FN storage uses saturating conversion with unit scale. Packed Q4_1 storage keeps `uint8` rows of self-contained 32-element blocks; it encodes only appended rows and attends over their decoded values, so chunked and one-shot steps store identical bytes.

## [Fusion target](../../docs/architecture/FUSION.md)

Keep rule discovery and fusion ordering outside session orchestration. Preserve
the original graph for other providers and retain the last admitted candidate
on decline. Never require diagnostics for placement or execution.

Apply source-domain lowering before placement in the root graph and each
control-flow body. Preserve the parent's opset constraints and lexical captures.
Leave recognition and kernel recovery to the provider.

## [Prepared execution](../../docs/architecture/FUSION.md#execution-roadmap-after-lowering)

Price competing regions on original boundaries including conversions, transfers, synchronization and live storage. Revalidate changed offers. Keep placement and fallback outside a prepared region. Test independent invocations and cancellation with pending work.

For selected Host plugin regions reproduce the verified model-function
projection at compilation as well as discovery. A name or cached tag
alone cannot authorize exporter-specific arithmetic. When plugin and
fallback both decline a model function, give the expanded body its own
bounded preparation round before selecting kernels for its local opset.

For fixed feedback, route successful synchronous and deferred completions
through `ReadyFixedBundleStep::settled`. Check the write ticket after the
provider settles and before handing back the candidate. Preserve provider
errors during concurrent cancellation. Final publication must still
arbitrate a later cancellation. Use protected outputs when callers need
their original buffers on abort.

For application ablations, verify both executable plans and outputs before
reporting latency. Sample provider grants separately from timing. Distinguish
planned activation peaks, retained weights and trimmable workspace, and
check teardown returns provider grants to baseline.

When changing Host cover reuse, check both original graph ownership and
provider identity even if numeric IDs match. Exercise an escaping projection
sum, compiler failure and concurrent sibling replay in `projection_cover`.

## Module boundaries

Keep the session API in the crate root and place provider resolution, prepared builds, compiled builds, diagnostics and execution controls in focused child modules. Keep plugin offers and region proofs separate from provider execution and fusion. Preserve the order of admission checks.
