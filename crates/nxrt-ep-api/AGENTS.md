# nxrt-ep-api

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Share immutable runtime resources by weight identity. Leave verification and caching of source mapping digests to the loader.
- Let providers offer reusable fixed-bundle code with independent request bindings. Allow preparation without allocating private pools. Keep model caching and request ownership out of the contract layer.
- Define the optional in-process fixed-bundle compiler, storage report, snapshot and submission contracts. Separate completed output leases from state snapshots. Require explicit provider consent for bit-exact transfer, direct resident inputs and movable completion waits. Keep concrete buffers and synchronization inside the provider.
- Expose runtime quarantine separately from stream idleness. A health check on an already fenced Device result grants no new submission or transfer rights.
- Provide checked Host staging for a compiled Device input. Run caller fills outside the transaction lock and keep their owned bytes through synchronous upload or quarantine. Leave state shape and migration policy with the caller.
- Check completed Device inputs against the issuing runtime and the resolved consumer port before transfer. Keep transfer provenance, synchronous staging and quarantine with the owning runtime. Share read-only backing only within that exact runtime.
- Keep both fixed Device feedback directions private. Prove destination exclusivity before capture, dispatch, replay and fixed feed refills. Require exact runtime identity and provider consent for direct copies. Hold the exclusive cycle borrow through staged refills. Only expose fenced read-only tensors to the caller.
- Define opt-in Rust state region probe, compile and synchronous dispatch contracts, including ordered history exports at a common cut. Borrow store views for one invocation. Keep publication and concrete page ownership outside provider code.
- Consume shared Rust wire types from nxrt-api. Keep official header comparison and ORT runtime loading out of the provider interface.
- Define the no-op default of `ExecutionProvider::optimize_graph` and shared capability probes for converted nodes and placement. The host always calls the hook on the EP's private graph; the EP converts versions itself and runs its own rewrites within fixed-plan and export constraints. Expose bounded weight evaluation with provider-selected consumer scope and keep concrete optimizers and ONNX schema tooling out of the trait layer.
- Core Execution Provider contract: `ExecutionProvider`, `Kernel`, `KernelFactory`, `TensorView`/`TensorMut`, workspace/resource traits, and inbound ORT EP C ABI bridge.
- Shared Host tensor access through `TensorView` and `TensorMut`, including strided views, byte-backed storage, broadcast, tiling, permutation, slicing, concatenation, and shape-only copies.

## Does not own
- Concrete backend implementations (CPU/CUDA/QNN/Drift) or session executor orchestration.
- Plugin installation discovery, provider-specific factory options, and platform hardware probing. The shared ABI transports caller-supplied hardware facts and negotiates capabilities; preserve existing versioned wire slots.
- Duplicating operator schemas that already live in `nxrt-ir` (keep one canonical home per op contract).

## Dependency boundary
- EP contract layer; depends downward only on `nxrt-ir`, `nxrt-memory-api`, and foundation crates. Must never depend on `nxrt-session`, concrete EPs, or `onnx-genai-*`.

## [Fusion target](../../docs/architecture/FUSION.md)

Keep fusion diagnostics a separately discoverable, optional contract. Keep the
base `ExecutionProvider` trait usable without it. Third-party providers can
use their own compiler. Ordinary execution must work without optimizer
types, a fusion registry, observers or diagnostic callbacks.

## Typed lowering

Keep ordered implementation probes in `registry`. Use `KernelSpec` for
typed IR families. Decode once, in provider order probe capabilities without
side effects, then construct the winner. Propagate construction failures.
Resolve detached rewrite proposals with `select_typed_node`. The provisional
ID may still point to the old operator. Use `select_typed` for an installed
call. Keep the implementation that passed admission through preparation.

Preserve V1 diagnostic size probes and copy only a complete response into
caller storage. Leave catalog construction and session policy to the EP.

Keep accepts_owned_device_call disabled by default. A provider's ability
to decode a wire call is independent of its graph kernel claim and the
host's authority to place or retain initializer storage.

At typed selection, check all present value IDs and the family's
`KernelSpec::PORT_LAYOUT` before invoking decoders. Use the conjunction
only for requirements shared by every port and implementation. A family
with different per-slot needs can leave the list empty and apply its own
checks in `admits`. Keep device probes after layout and schema validation.
Provisional node IDs may name a source node. Decode the proposed node
itself and keep arena ownership checks for graph-owned attributes.

Use `select_contiguous_node` for a single dense implementation when
the owned schema already checks dtype and geometry. Keep competing
variants and device-specific probes in the provider's KernelSpec.

For detached leaf dispatch, bind exact private revisions to a
`CallSignature` and the original factory. Keep visibility independent of
slot checks. Use `lookup_node` for calls and `lookup` for catalog queries.
Preserve version ranges for standard schemas. Keep the concrete operator
contracts in the owning EP or shared operator crate.

## Module boundaries

Keep provider contracts in `provider` with buffers, capture, artifact ownership and regions in focused modules. Keep ABI partition geometry separate from transfers. The resident handoff test intentionally follows one owner through failure, rollback and teardown. Keep mock callbacks separate and preserve this transaction order.
