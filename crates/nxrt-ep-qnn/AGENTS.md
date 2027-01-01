# nxrt-ep-qnn

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Match mixed graphs before optional fallback rewrites. Forward mandatory
  fallback preparation with the original resource and artifact scope. Exclusive QNN can upgrade its private candidate. Preserve precision and require partition ownership of mixed weight consumers before and after folding.
- Native pure-Rust Qualcomm QAIRT/QNN Execution Provider (`QnnHtp` NPU and `QnnGpu`): graph lowering, `rpcmem` buffers, and `QnnSharedContext` weight sharing.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Does not own
- Other EPs' kernels, `nxrt-session` orchestration, or GenAI policies.

## Dependency boundary
- Concrete EP (reference boundary); production dependencies flow downward to `ep-api`, `ep-ops`, `ir`, `optimizer`, `cost-model`, `memory-api`, and `qnn-sys`. Must not add production dependencies on `nxrt-session`, other EPs, or `onnx-genai-*` (`[dev-dependencies]` may use them for integration tests).

## [Fusion target](../../docs/architecture/FUSION.md)

Declare private rules locally and expose them only in diagnostic builds.
Register both weight and activation QDQ paths, including matches anchored at
the trailing quantizer. Validate the candidate before claiming producers. Keep
vendor compiler internals opaque.

## Typed lowering

Use optimizer selection for private QDQ edges. Probe packed alternatives
through the EP API in provider order. Keep quantization and device capability
checks local to each implementation.

Submit every validated QDQ unit through the same Selection reservation.
Use the last consumed node in the partition schedule as the dispatch and
publish all ONNX results emitted by the unit. Preserve shared DQ producers
until all users are accounted for. Record proposals at admission and changes
only after successful kernel construction. Keep the source rule identity
independent of the vendor operation name.

Install compiled partition calls in one checked graph transaction.
Publish the private import only when the resulting graph validates.

Keep the serializable QDQ signatures in `lowering/qdq_fusion/wire` and
its parent module. Use `lowering::rewrite_qdq` on a provider-owned graph
for export. Pass live data, scales, optional zero points and immutable
recipes explicitly. Derive physical packing and widening on the target.
Never serialize a compiled kernel, provider identity or vendor handle.
Recheck every port and geometry on reload. An already lowered call must
not increment source discovery counters. For each new non-weight QDQ signature,
check independent expected codes after source compilation, exact and
applicable family disable, ONNX reload and mock context restore. Drop
the source before decoding. Prove the prior context and runtime have
expired before restoring with only the binary and owned I/O metadata.
Reject a mismatched backend and truncated binary before retry. Execute the captured vendor parameters and
check every output port. A mock fallback that fills zeros cannot establish
numerical correctness.
Keep QAIRT hardware evidence separate.

## Module boundaries

Keep the mock callback table and policy in `mock.rs`. Separate graph construction, execution, scalar operations and binary encoding so mock tests exercise the same entry points after a refactor. Keep the generated QNN bindings untouched.
