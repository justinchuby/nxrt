# `com.microsoft` Domain Contract & Pre-EP Lowering

This document defines the durable repository contract for the `com.microsoft`
operator domain across importers, device-independent optimizers, sessions, and
Execution Providers (see [`RULES.md`](../../RULES.md) §2 and
[`CRATE_BOUNDARIES.md`](CRATE_BOUNDARIES.md)).

## 1. Policy

1. **Ingress-only legacy compatibility domain.**
   `com.microsoft` exists solely to accept existing ONNX Runtime contrib models
   at model ingress, with `com.microsoft::EPContext` retained as the ONNX
   Runtime precompiled-context interchange container (see
   [`ORT2.md`](ORT2.md) §55).
   - Never add new operators to `com.microsoft`.
   - Never extend existing `com.microsoft` operator schemas.
   - Never emit `com.microsoft` nodes from importers (`onnx-torch-importer`,
     `onnx-gguf-importer`) or device-independent optimization passes.

2. **Pre-EP lowering to standard ONNX.**
   Session ingress runs
   `nxrt_optimizer::MicrosoftDomainLowering` before provider selection to
   rewrite eligible `com.microsoft` operators into exact standard `ai.onnx`
   (opset 17–29) operators—or `pkg.torch.aten` (opset 1, with a portable
   model-local `FunctionProto` when exported) when no standard ONNX operator
   exists (such as linear algebra decompositions and matrix inversion).

   Ingress is required even when optional provider rewrites are disabled.
   A pinned interchange export can decline a rewrite that needs a newer
   standard opset.

3. **EP-side fusion of standard ONNX for zero performance regressions.**
   Execution Providers must not depend on `com.microsoft` operators being
   present in the graph to hit fast paths. Instead, each EP matches and fuses
   standard ONNX subgraphs inside its own claim/compile passes using
   `nxrt-ir::pattern` / `RecognitionRule` into standard fused ops or
   private `pkg.nxrt._private` kernels so throughput and latency match or
   exceed legacy `com.microsoft` paths.

   Standalone CUDA recovers biased GELU and GEMM epilogues in
   `pkg.nxrt._private.cuda`. The ORT plugin still uses the corresponding
   `com.microsoft` operators inside its compile rewrite, which requires an
   advertised descriptor and shape plan. The private operators require
   in-memory rewrite provenance, are not advertised by the plugin, and are not
   emitted for EPContext export. Recovered biased GELU uses the same FP32
   operations as standalone CUDA `Add` and `Gelu`; directly dispatched contrib
   GELU retains its existing arithmetic.

4. **Phased retirement of legacy EP-side `com.microsoft` kernels.**
   Existing EP kernels for non-trivial contrib ops (`MatMulNBits`,
   `GroupQueryAttention`, `PagedAttention`, `QMoE`, `SkipLayerNormalization`,
   etc.) remain supported while models still carry them and are phased out only
   once equivalent standard-ONNX lowering plus EP-side fusion achieves verified
   numerical parity with no performance regression. Lowerable ops are lowered
   immediately before EP handoff.

## 2. Pre-EP Lowering Table (`MicrosoftDomainLowering`)

Ingress runs the lowering pass alone. Providers using the
[shared native helper](EP_GRAPH_PREPARATION.md)
also run it on their private candidate in the following sequence.

```text
GroupedMatMulTransposeFusion
  → ConstantFolding
  → DeadNodeElimination
  → MicrosoftDomainLowering
  → StandardOpFusion
  → ConstantFolding
  → DeadNodeElimination
```

Every rewrite preserves closed semantics, output value identities, attributes,
optional outputs, and legacy opset pinning (reusing `StandardOpFusion`'s
opset-pinning discipline and respecting single-opset `EPContext` export guards
when `allow_opset_bump = false`):

| Ingress op (`com.microsoft` opset 1) | Lowered target | Required opset | Guards / exactness notes |
| --- | --- | --- | --- |
| `Gelu(X)` | `ai.onnx::Gelu(X, approximate="none")` | `""` @ 20 | 1-to-1 |
| `FastGelu(X[, bias])` | `[Add(X, bias) →] ai.onnx::Gelu(·, approximate="tanh")` | `""` @ 20 | 1-to-1 for all float dtypes when `bias` is absent; the biased form requires a last-axis vector. FP16 and BF16 add and activate in FP32 before the final cast. If the widths cannot be proven equal statically, `Shape(X, start=-1)` and `Reshape` enforce equality before `Add`. |
| `BiasGelu(X, bias)` | `Add(X, bias) → ai.onnx::Gelu(·, approximate="none")` | `""` @ 20 | Same bias geometry and dtype guard as `FastGelu`, preserving narrow FP32 intermediate precision and refusing wider ONNX broadcasting; CUDA recovers a single launch for FP32 via `CudaBiasGeluFusion` |
| `Silu(X)` | `ai.onnx::Swish(X, alpha=1.0)` | `""` @ 24 | 1-to-1 |
| `ScaledSiLU(X[, scale], alpha=1.0)` | `[Cast(f32) →] Mul(X, factor) [→ Cast] → Swish(·, alpha=1.0)` | `""` @ 24 | Preserves exact FP32 multiply precision before rounding `z` to `X`'s dtype for narrow FP16/BF16 inputs with FP32 scale or `alpha != 1.0`. Drift's narrow Swish executes the standard function's storage rounding at `CastLike`, `Mul`, and `Sigmoid` before the final multiply. |
| `BiasAdd(X, bias, skip)` | `Add(Add(X, bias), skip)` | `""` @ 13 | Requires exact `[N, S, C]` / `[C]` / `[N, S, C]` geometry (`bias[0] == X[2]`, `skip.shape == X.shape`) so invalid broadcasts are not silently accepted |
| `LayerNormalization(X, scale[, B])` | `ai.onnx::LayerNormalization` | `""` @ 17 | Requires absent or `FLOAT` (`1`) `stash_type` and matching `Float32` stats outputs |
| `SimplifiedLayerNormalization(X, scale)` | `ai.onnx::RMSNormalization` | `""` @ 23 | Only when `inv_std_var` output 1 is absent/unused (including recursive lexical captures) and `stash_type` is absent or `FLOAT` (`1`) |
| `SkipLayerNormalization(X, skip, gamma[, beta[, bias]])` | `sum = Add(Add(X, skip), bias)` (or `Add(X, skip)`) → `ai.onnx::LayerNormalization(sum, gamma[, beta])` | `""` @ 17 | Requires explicit `epsilon` (avoiding CPU `1e-12` vs CUDA `1e-5` default drift) and `Float32`/`Float64` (keeps narrow FP16/BF16 intact to preserve FP32 accumulation precision); preserves lexically captured outputs |
| `SkipSimplifiedLayerNormalization(X, skip, gamma[, bias])` | `sum = Add(Add(X, skip), bias)` (or `Add(X, skip)`) → `ai.onnx::RMSNormalization(sum, gamma)` | `""` @ 23 | Requires unused `mean`/`inv_std_var` (including recursive lexical captures) and `Float32`/`Float64` (keeps narrow FP16/BF16 intact); CUDA also re-fuses standard `Add → RMSNormalization` via `CudaSkipRmsNormFusion` (BF16, 1-D `[hidden]` scale) and `CudaSkipRmsNormMatMulFusion` (FP16, slot-0 activation consumers) |
| `RotaryEmbedding(X, pos, cos, sin)` | `ai.onnx::RotaryEmbedding(X, cos, sin, pos)` | `""` @ 23 | Reorders inputs and widens INT32 positions to INT64. Proves opset-23 geometry (rank-2 `[B, S]` positions with rank-2 caches, or absent positions with rank-3 caches, and `num_heads > 0` for 3-D `X`); declines 1-D scalar-start positions and non-standard `scale` / `is_packed_batching` |
| `LinearAttention(...)` | `ai.onnx::LinearAttention(...)` | `""` @ 29 | Strip ignored `v_num_heads` and repeat each query head over its contiguous group of state heads for inverse GQA. Require proven packed-key geometry. |
| `FusedMatMul(A, B)` | `[Transpose]` → `ai.onnx::MatMul` [→ `Mul(·, alpha)`] | `""` @ 13 | Uses `nxrt_ir::matmul::fused_operand_axes`; requires known operand ranks when transposing. For non-unit FP16/BF16 scaling, encode the scale as FP32 after rounding to the original dtype, widen operands, then narrow once after scaling the FP32 product |
| `FusedMatMulBias(A, B, bias)` | `Add(MatMul(A, B), bias)` | `""` @ 13 | CPU re-fuses via `OpFusion`; CUDA `bench-tuning` builds can recover FP32 single-launch cuBLASLt `FusedMatMulBias` with `NXRT_CUDA_ENABLE_FUSED_GEMM_FUSION=1` (off by default so capturable 2-D `MatMul` chains keep CUDA graph capture and FP16/BF16 rounding is preserved) |
| `FusedGemm(A, B, bias)` | `Relu(Add(MatMul(A, B), bias))` | `""` @ 13 | CPU re-fuses via `OpFusion`; CUDA has the same `bench-tuning` opt-in for FP32 cuBLASLt `FusedGemm` |
| `Inverse(X)` | `pkg.torch.aten::linalg_inv(X)` | `pkg.torch.aten` @ 1 | Only when `MatrixOp::from_node` succeeds and `allow_opset_bump = true` (skipped in single-opset `EPContext` export where no portable `FunctionProto` fallback is attached) |
| `QuickGelu(X)` | `Where(Equal(X, -inf), +0, Swish(X, alpha))` | `""` @ 24 | Preserve the negative infinity exception even for nonpositive alpha |
| `FusedAttention` | optional K transpose, MatMul, Mul, optional Add, Softmax, MatMul | `""` @ 13 | Scale before adding the mask. Widen narrow operands and narrow the final product. |
| `CausalConvWithState` | `CausalConvWithState` | `""` @ 27 | Keep activation before narrowing and preserve the state output. |
| `CDist` | two Unsqueeze operations, Sub, ReduceL2 or ReduceSumSquare | `""` @ 18 | Require identical feature extents. Subtract before squaring to avoid cancellation. |

### CPU recovery

The CPU provider passes its target domain to the same pattern constructors
in production and ablation builds. Exact Gelu and LayerNormalization use
standard ONNX. The matrix epilogues, scaled attention, channel activations,
guarded Swish and streaming FP64 distances use `pkg.nxrt._private` with
shared shape contracts. A failed proof leaves the standard expression intact.
The distance rule avoids materializing the broadcast difference when its
intermediates have no other readers. The FP64 LU implementation now serves
`pkg.torch.aten::linalg_inv`.

Verify with `cargo test -p nxrt-session --test microsoft_lowering_parity
--test host_matrix_fp64 --test graph_execution --test bert_toy_optimized_parity`.
The parity fixture records direct CPU outputs from `ca7e21eb2` before removal
of the corresponding registrations. These tests establish numerical behavior
and graph structure. They do not establish a speedup.

### Legacy CPU gate/up projection fusion

For imported graphs that still use `MatMulNBits`, the CPU EP has an
opt-in pass (`NXRT_PROJECTION_FUSION=1`) for compatible 4-bit gate/up
projections that share an activation and feed a SiLU gate followed by a
multiply. It combines constant packed weights and scales at graph build
time, runs one wider projection, then splits the result back into the gate
and up values. This saves a separate projection invocation but requires
memory for the combined initializers.

The pass skips projections with explicit zero points, group indices, or
biases. It does not merge sibling Q/K/V projections. The
[original proposal](../archive/quantization/PROJECTION_FUSION.md) discusses
those broader designs; portable exporters should follow the domain policy
above.
