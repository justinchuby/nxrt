# nxrt-ep-ops

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- With the optional `onnx-passes` feature, provide reusable EP-side upgrades and standard optimizations. Check changed nodes against the invoking provider, retain source versions on decline and keep folding before and after fusion. For basic optimization run only constant folding and dead-node elimination on the selected candidate.
- Opset 29 conversion helpers: `require_current_opset` for native CPU, `current_opset` for region-compiling EPs and `current_node` for per-node EPs.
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

## [Fusion target](../../docs/architecture/FUSION.md)

Compose caller-selected portable passes through `onnx-passes`. Keep the basic
folding path intact. Let the provider defer rewrites and validate its private
candidate. Put shared mathematical patterns in `nxrt-optimizer`.

First-party EPs use a common registration protocol for both graph passes
and direct compiler selections. Each provider declares its private rules
beside their implementation and chooses the order on its private graph.

## Typed lowering

Use IR layout constraints for shared logical admission. Leave device
alignment checks and the order of competing implementations to the provider.

Keep exact shared private port contracts on `PrivateOp`. Both registration
helpers must bind the same revision and signature. Preserve the provider's
choice of plugin visibility.

Use the IR layout constraint for declared dense device inputs. Preserve
separate index bounds, data type and feature width checks.

## Module boundaries

Separate compressed attention admission from state handling, compression and attention arithmetic. Group tests by geometry, state and numerical behavior. Preserve operation order and storage precision when moving an implementation.

Keep host image codecs behind `image-decoder`. Each EP owns its opt-in and must guard registration locally even when another root enables the shared code.
