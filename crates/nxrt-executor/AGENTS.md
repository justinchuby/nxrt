# nxrt-executor

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Count workspace probes separately from dispatch prebind hits. Count successful rebinds within key misses and guard both paths by shape facts and live entries.
- Invoke the selected provider’s `optimize_graph` directly before capability checks, on its private candidate. Keep each transaction bound to one provider. Session retains the source before optimization or weight derivation and passes that source to a fresh transaction on fallback.
- Provider-facing graph preparation shared by selected and mixed native execution: operator coverage facts, bounded ONNX IR function legalization, and restoration of compiled EP contexts for caller-selected providers.
- The selected runtime's immutable graph and initializer backing. Graph-kernel preparation and rebind evidence use that exact source and its graph-owned node.
- Omit the state scope only for a flat executor with a complete empty inventory. Keep executor-managed containers out of provider state queries. Reject undeclared mutable kernel bindings and retain logical state across shape changes.
- Compiled-runtime state ownership and its typed failures: logical node-state inventories, semantic addresses shared by shape plans, and the private provider artifact transaction, readiness, and captured use leases.
- Concrete kernel compilation and exact graph-rebind evidence for the selected artifact owner. Precommit provider calls exclude rollback without transferring a held lock to the caller. Session decides placement. The selected executor owns per-node variant eviction, capture retirement and workspace loans. Finish admission before evicting. Retire the exact capture before releasing an old workspace or publishing its replacement. On retirement failure preserve cache membership, prior bindings, miss counts and readiness for retry.
- Transactional staging and failure cleanup of provider-owned or read-only Host initializer buffers.
- Synchronous Host graph kernel calls and tensor-backed output ownership, without a second graph interpreter.
- The selected provider executor: build transactions, live buffers and bindings, shape replay, dispatch, device graph lifetimes, and nested `If`/`Loop`/`Scan` execution. Ordinary child selection is injected; the Host graph compiler fixes its leaf and resource envelope.
- One attention state-port geometry contract shared by kernel binding and symbolic capture analysis. Physical-capacity admission remains conditional on how the operator obtains its logical length.
- Capture tracks variable extents from caller-declared boundary axes resolved on the final graph and from logical append edges. The legacy name scan is a conservative fallback for opaque boundaries; validated physical-capacity pins still take precedence.

## Does not own
- Session construction, provider ordering or fallback policy, sibling funding, mixed execution scheduling, model file parsing, or EP implementations.

## Dependency boundary
- Production depends downward on the IR, loader, shape inference, canonical tensor storage, memory, and EP contracts. Session and concrete providers are test-only.

## [Prepared execution](../../docs/architecture/FUSION.md#execution-roadmap-after-lowering)

Reuse guarded decisions in the existing NodePlan and bounded kernel cache. Bind fresh views and output leases each call. Check guards before effects, retain owners through completion and never retry submitted state transitions. Compare warmed dispatch against the same production kernels.

## Module boundaries

Keep shared selected-executor test fixtures in the test parent. Capture and capacity graph builders live in their fixture modules. Group cases around weight delivery, memo invalidation, binding lifetimes and workspace ownership. Maintain source-relative paths for the existing included test files and verify named test filters select cases after moving them.
