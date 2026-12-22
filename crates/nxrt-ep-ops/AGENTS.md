# nxrt-ep-ops

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- With the optional `onnx-passes` feature, provide reusable EP-side upgrades and standard optimizations. Check changed nodes against the invoking provider, retain source versions on decline and keep folding before and after fusion. For basic optimization run only constant folding and dead-node elimination on the selected candidate. When `required_only` holds, run neither.
- `require_current_opset` for a per-node EP, whose nodes the host plans individually, that implements only the current standard revision: it ignores caller limits, converts every scope atomically and reports `OptimizerError::RequiredRewrite`. `current_opset` for a provider that compiles claimed regions: convert a private copy inside claim and compile, and map claims back so a source node is claimed only when every node converted from it is.
- Shared private `pkg.nxrt._private` operator registrations and portable contracts for private and standard ONNX operators such as `Unique`, `Resize`/`Upsample`, and descriptor-only `Shape`/`Size`.
- Shared native claim-time guards for operator capabilities implemented by multiple EPs, including GroupNormalization accumulation precision.
- Checked `Gather` indexing and host lookups of rank-one integer metadata tables.
- Shared scalar compute-domain arithmetic and broadcast indexing, including Host signed INT64 pair evaluation.
- Scalar boolean/ordered comparisons and fixed-width Host selection over broadcast operands.
- Portable numeric `Constant` materialization over shared Host inline tensor storage.
- Portable NonMaxSuppression selection shared by kernel execution and runtime output sizing.
- Portable ONNX ML lookup and tree contracts, including shared numeric lookup and traversal source independent of device launch and allocation.
- Portable host implementations used by multiple EPs, including exact integer `Range` sequence generation, and the block-float codecs and planar bank validation for their private operators.

## Does not own
- Backend-specific kernels (NEON/AVX2/CUDA/Metal), session execution, or GenAI policies.

## Dependency boundary
- Only `onnx-passes` pulls in `onnx-std`, `nxrt-loader` and `nxrt-optimizer`. Keep the base operator contracts usable without this tooling.
- Shared EP-helper layer; peer providers reuse contracts and portable references here without depending on each other.
