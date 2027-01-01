use super::*;

/// Match a `MatMulNBits` with optional zero points and no group index or
/// existing bias. Its sole consumer must be a plain
/// two-input `Add` against a 1-D initializer bias of shape `[N]` and matching
/// element type. The separate Add observes an already rounded projection,
/// unlike a bias applied to the accumulator before storing the product.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CudaMatMulNBitsBiasFusion(pub(super) CudaRewriteTarget);

impl OptimizationPass for CudaMatMulNBitsBiasFusion {
    fn name(&self) -> &str {
        "CudaMatMulNBitsBiasFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        // These folds attach CUDA-only rounding or gamma metadata.
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        let native = matches!(self.0, CudaRewriteTarget::Standalone);
        for domain in [MICROSOFT_DOMAIN, nxrt_ir::RUNTIME_DOMAIN] {
            if graph.opset_import(domain).is_none() {
                continue;
            }
            // The shared batch accepts wire nodes only. Bind the ORT
            // checkpoint to committed replacements after conflict resolution.
            let pending = std::cell::RefCell::new(Vec::new());
            rewrite_matmul_nbits_bias(
                domain,
                native.then_some(CUDA_DOMAIN),
                graph,
                |g, op| {
                    // Group indices have no fused launch. Capture requires a persistent bank.
                    supported_projection_revision(g, op.projection)
                        // BF16 runs through FP16 staging. A separate Add observes
                        // the BF16 store that the fused FP16 epilogue cannot replay.
                        && g.value(op.bias).dtype() != DataType::BFloat16
                        && op.group_index.is_none()
                        && g.is_constant_initializer(op.bias)
                        && !StandaloneCudaRewrite::protects_uses_of(g, op.result)
                        && (!native || {
                            let mut call = g.node(op.projection).clone();
                            call.resize_inputs(6, None);
                            call.set_input(5, Some(op.bias));
                            call.set_outputs(vec![Some(op.result)]);
                            projection::stamp(&mut call, true, None);
                            StandaloneCudaRewrite::candidate(g, &call).is_some()
                        })
                },
                |n| {
                    if native {
                        projection::stamp(n, true, None);
                        return;
                    }
                    pending.borrow_mut().extend(n.output_values());
                },
            )?;
            for y in pending.into_inner() {
                if let Some(id) = graph.try_value(y).and_then(|v| v.producer()) {
                    let n = graph.node(id);
                    if n.domain() == domain && n.op_type == "MatMulNBits" {
                        graph
                            .node_mut(id)
                            .set_runtime_artifact(Arc::new(ProjectionArithmetic {
                                post: true,
                                ..Default::default()
                            }));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Block-quantization the fused RMS-norm GEMV kernels assume. The fused decode
/// GEMVs (and their prefill GEMM) implement both the packed int4 layout and the
/// one-byte-per-weight int8 layout, so either bit width fuses.
pub(super) const RMSNORM_FUSION_SUPPORTED_BITS: [i64; 2] = [4, 8];

/// Block-quantization block sizes for which a fused RMS-norm-prologue GEMV kernel
/// actually exists. This is a **kernel capability set**, not a model constant:
/// the fused-prologue dot (`matmul_nbits_gemv_f16_scales_f16_rmsnorm*`) and the
/// fused gate/up SwiGLU-RMSNorm kernel bake in the tuned four-lane/eight-block
/// warp walk that only covers `block_size == 32` (the block index is a hard
/// `depth >> 5`; the gate/up kernel explicitly rejects any other width). A larger
/// block size (e.g. GLM-4-9B's block-128, whose standalone GEMVs run the
/// `general_bs` `>> 7` layout) folds automatically here the moment a matching
/// fused-prologue kernel variant for that layout is added — extend this set in
/// lockstep with a kernel that reproduces the standalone norm bit-exactly (or
/// under an f64-parity opt-in when the reduction order differs). Gating on the
/// implemented set — never a magic scalar — keeps the fold capability-driven and
/// subsumes the "gate too narrowly hardcoded" concern (issue #1421) on this axis.
pub(super) const RMSNORM_FUSION_SUPPORTED_BLOCK_SIZES: [i64; 1] = [32];
