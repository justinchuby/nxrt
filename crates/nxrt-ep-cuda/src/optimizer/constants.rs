use super::*;

/// Fold a `Transpose` whose sole input is a constant initializer (weight) into
/// a pre-transposed constant initializer, deleting the per-step `Transpose`.
///
/// This is a classic generic rewrite driven purely by **topology + tensor
/// roles**, never by model identity: any `Transpose(const)` — a `Transpose`
/// node in the default/`ai.onnx` domain whose single input is a producer-less
/// graph initializer — is materialized once at EP claim/compile time into a new
/// inline initializer holding the permuted bytes, and its consumers are rewired
/// to that constant. The permutation is applied element-wise over the raw
/// little-endian bytes, so it is correct for every whole-byte element type and
/// any rank/`perm`.
///
/// The motivating case is a tied embedding / output head: an fp16 embedding
/// weight `[vocab, hidden]` is both `Gather`-ed for input embeddings and, for
/// the language-model head, `Transpose`-d to `[hidden, vocab]` and fed to a
/// dense `MatMul` every decode step. Re-transposing a multi-hundred-MB weight on
/// every token dominates native decode. Folding hoists that transpose out of the
/// step entirely. The original initializer is left intact for its other
/// consumers (e.g. the `Gather`), so tied weights stay correct.
///
/// Correctness guards (all shape/dtype-driven, no magic dimensions):
/// * single input, single output, default (`""`/`ai.onnx`) domain;
/// * input is a producer-less graph initializer with a fully static shape;
/// * element type is whole-byte (`byte_size > 0`, not sub-byte packed) so a
///   byte-wise permutation is exact — sub-byte packed weights are left untouched;
/// * `perm` (when present) is a valid permutation of the input axes; otherwise
///   the ONNX default (reversed axes) is used.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaFoldConstantTranspose;

pub(super) struct TransposeFoldPlan {
    pub(super) node: NodeId,
    pub(super) output: ValueId,
    pub(super) dtype: DataType,
    pub(super) out_dims: Vec<usize>,
    pub(super) bytes: Vec<u8>,
}

impl OptimizationPass for CudaFoldConstantTranspose {
    fn name(&self) -> &str {
        "CudaFoldConstantTranspose"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                (node.op_type == "Transpose"
                    && matches!(node.domain(), "" | "ai.onnx")
                    && node.inputs().len() == 1
                    && node.outputs().len() == 1)
                    .then_some(id)
            })
            .collect();

        let mut plans: Vec<TransposeFoldPlan> = Vec::new();
        for node_id in candidates {
            if let Some(plan) = self.plan_fold(graph, ctx, node_id) {
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        for plan in plans {
            // Delete the Transpose; its output value survives because a consumer
            // (or graph-output slot) still references it, mirroring the generic
            // ConstantFolding rewrite. Then retype the surviving value to the
            // transposed shape and back it with the materialized constant.
            graph.remove_node(plan.node);
            if graph.try_value(plan.output).is_none() {
                continue;
            }
            let mut value = graph.value_mut(plan.output);
            value.set_dtype(plan.dtype);
            value.set_shape(static_shape(plan.out_dims.clone()));
            let tensor = TensorData::from_raw(plan.dtype, plan.out_dims, plan.bytes);
            graph.set_initializer(plan.output, WeightRef::Inline(tensor.into()));
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaFoldConstantTranspose {
    pub(super) fn plan_fold(
        &self,
        graph: &Graph,
        ctx: &PassContext,
        node_id: NodeId,
    ) -> Option<TransposeFoldPlan> {
        let node = graph.try_node(node_id)?;
        let input = node.inputs()[0]?;
        let output = node.outputs()[0]?;

        // The input must be an immutable, producer-less constant initializer.
        if graph.try_value(input)?.producer().is_some() {
            return None;
        }
        let weight = graph.initializers().get(&input)?;
        let dtype = weight.dtype();

        // Byte-wise permutation is only exact for whole-byte element types.
        // Sub-byte packed weights (int4/uint4/…) and string/undefined tensors
        // are left for a dtype-aware path rather than risk a wrong constant.
        let elem = dtype.byte_size();
        if elem == 0 || dtype.is_sub_byte() {
            return None;
        }

        let dims = weight.dims().to_vec();
        let rank = dims.len();
        let perm = transpose_perm(node, rank)?;

        let src = ctx.initializer_bytes(weight)?;
        let expected = dims.iter().product::<usize>().checked_mul(elem)?;
        if src.len() != expected {
            return None;
        }

        let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
        let bytes = permute_bytes(src, &dims, &perm, elem);

        Some(TransposeFoldPlan {
            node: node_id,
            output,
            dtype,
            out_dims,
            bytes,
        })
    }
}

/// Resolve a `Transpose` node's permutation, defaulting to the ONNX reversed
/// axes when `perm` is absent. Returns `None` if `perm` is present but not a
/// valid permutation of `0..rank`.
pub(super) fn transpose_perm(node: &nxrt_ir::Node, rank: usize) -> Option<Vec<usize>> {
    match node.attr("perm").and_then(Attribute::as_ints) {
        None => Some((0..rank).rev().collect()),
        Some(perm) => {
            if perm.len() != rank {
                return None;
            }
            let mut axes: Vec<usize> = Vec::with_capacity(rank);
            let mut seen = vec![false; rank];
            for &p in perm {
                let p = usize::try_from(p).ok()?;
                if p >= rank || seen[p] {
                    return None;
                }
                seen[p] = true;
                axes.push(p);
            }
            Some(axes)
        }
    }
}

/// Materialize the transposed bytes for a row-major dense tensor.
///
/// Output axis `i` maps to input axis `perm[i]`; the element bytes are copied
/// verbatim, so this is correct for any whole-byte element type. An odometer
/// over the output coordinates advances the input offset incrementally, keeping
/// the cost a single linear pass with no per-element division.
pub(super) fn permute_bytes(src: &[u8], dims: &[usize], perm: &[usize], elem: usize) -> Vec<u8> {
    let rank = dims.len();
    let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
    let total: usize = out_dims.iter().product();
    let mut dst = vec![0u8; total * elem];
    if total == 0 {
        return dst;
    }

    // Row-major input strides (in elements), then the stride each *output* axis
    // walks through the input.
    let mut in_strides = vec![0usize; rank];
    let mut stride = 1usize;
    for axis in (0..rank).rev() {
        in_strides[axis] = stride;
        stride *= dims[axis];
    }
    let out_in_stride: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();

    let mut coord = vec![0usize; rank];
    let mut in_off = 0usize;
    for out_index in 0..total {
        let dst_off = out_index * elem;
        let src_off = in_off * elem;
        dst[dst_off..dst_off + elem].copy_from_slice(&src[src_off..src_off + elem]);

        // Advance the odometer (last output axis fastest).
        for axis in (0..rank).rev() {
            coord[axis] += 1;
            in_off += out_in_stride[axis];
            if coord[axis] == out_dims[axis] {
                coord[axis] = 0;
                in_off -= out_in_stride[axis] * out_dims[axis];
            } else {
                break;
            }
        }
    }
    dst
}

/// Fold a `Cast` whose input is a producer-less constant initializer into a
/// pre-converted constant, removing the per-decode-step cast launch.
///
/// WHY: bf16 decoders that compute their RMS/layer norms in fp32 export, around
/// every norm, a `Cast(bf16→f32)` of the *constant* norm weight (`gamma`). That
/// cast recomputes the identical fp32 weight on every single token — pure launch
/// overhead in the decode step, which at M=1 is dominated by per-op dispatch
/// (kernel launch), not GPU math. Muse-Glimmer-30B has 208 such constant-weight
/// casts per step (four norms × 52 layers); hoisting them out of the step
/// removes 208 launches per token. The generic [`ConstantFolding`] pass caps at
/// 1024 elements (shape math only) and has no `Cast` evaluator, so weight-sized
/// casts reach it unfolded; this CUDA-scoped pass materializes them exactly.
///
/// Correctness: the fold is byte-identical to the runtime `Cast` kernel.
/// Widening (e.g. bf16→f32) is exact; narrowing to f16/bf16 uses `half`'s
/// round-to-nearest-even, matching the kernel's `__float2half_rn` /
/// `__float2bfloat16`. Only producer-less, statically-shaped, whole-byte float
/// initializers among {f16, bf16, f32, f64} are folded; every other case is
/// skipped (a safe no-op), never risking a wrong constant. The original
/// initializer is left intact for any other consumers.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaFoldConstantCast;

/// Environment opt-out for [`CudaFoldConstantCast`], mirroring the other
/// CUDA-pass switches. Any value other than unset/empty/`0` restores the
/// exported per-step constant `Cast` launches (for A/B measurement or rollback).
pub(super) const CONST_CAST_FOLD_DISABLE_ENV: &str = "NXRT_CUDA_DISABLE_CONST_CAST_FOLD";

pub(super) fn const_cast_fold_disabled() -> bool {
    crate::bench_tuning::var_os(CONST_CAST_FOLD_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

pub(super) struct CastFoldPlan {
    pub(super) node: NodeId,
    pub(super) output: ValueId,
    pub(super) dtype: DataType,
    pub(super) dims: Vec<usize>,
    pub(super) bytes: Vec<u8>,
}

impl OptimizationPass for CudaFoldConstantCast {
    fn name(&self) -> &str {
        "CudaFoldConstantCast"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if const_cast_fold_disabled() {
            return Ok(());
        }
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                (node.op_type == "Cast"
                    && matches!(node.domain(), "" | "ai.onnx")
                    && node.inputs().len() == 1
                    && node.outputs().len() == 1)
                    .then_some(id)
            })
            .collect();

        let mut plans: Vec<CastFoldPlan> = Vec::new();
        for node_id in candidates {
            if let Some(plan) = self.plan_fold(graph, ctx, node_id) {
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        for plan in plans {
            // Delete the Cast; its output value survives because a consumer (or
            // graph-output slot) still references it, mirroring the transpose
            // fold. Then retype the surviving value and back it with the
            // materialized constant.
            graph.remove_node(plan.node);
            if graph.try_value(plan.output).is_none() {
                continue;
            }
            let mut value = graph.value_mut(plan.output);
            value.set_dtype(plan.dtype);
            value.set_shape(static_shape(plan.dims.clone()));
            let tensor = TensorData::from_raw(plan.dtype, plan.dims, plan.bytes);
            graph.set_initializer(plan.output, WeightRef::Inline(tensor.into()));
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaFoldConstantCast {
    pub(super) fn plan_fold(
        &self,
        graph: &Graph,
        ctx: &PassContext,
        node_id: NodeId,
    ) -> Option<CastFoldPlan> {
        let node = graph.try_node(node_id)?;
        let input = node.inputs()[0]?;
        let output = node.outputs()[0]?;

        // The input must be an immutable, producer-less constant initializer.
        if graph.try_value(input)?.producer().is_some() {
            return None;
        }
        let weight = graph.initializers().get(&input)?;
        let src_dtype = weight.dtype();
        let dst_dtype = DataType::from_onnx(node.attr("to").and_then(Attribute::as_int)? as i32)?;

        // Only whole-byte float element types are converted here; sub-byte and
        // non-float casts are left untouched rather than risk a wrong constant.
        if src_dtype.byte_size() == 0 || src_dtype.is_sub_byte() {
            return None;
        }
        let dims = weight.dims().to_vec();
        let src = ctx.initializer_bytes(weight)?;
        let expected = dims
            .iter()
            .product::<usize>()
            .checked_mul(src_dtype.byte_size())?;
        if src.len() != expected {
            return None;
        }
        // No-op cast (same dtype): let dead-node elimination handle it.
        if src_dtype == dst_dtype {
            return None;
        }
        let bytes = convert_float_bytes(src, src_dtype, dst_dtype)?;

        Some(CastFoldPlan {
            node: node_id,
            output,
            dtype: dst_dtype,
            dims,
            bytes,
        })
    }
}

/// Convert raw tensor bytes between float element types, matching the runtime
/// `Cast` kernel's rounding (round-to-nearest-even for narrowing, exact for
/// widening). Returns `None` for any element type outside {f16, bf16, f32, f64},
/// so an unsupported cast is skipped rather than mis-folded.
pub(super) fn convert_float_bytes(src: &[u8], from: DataType, to: DataType) -> Option<Vec<u8>> {
    // Decode source into an f32 working value per element. f64 is decoded via
    // f32 to keep the kernel's `double` intermediate exactness for the float
    // set we support (f16/bf16/f32 all fit exactly in f32 and f64).
    let values: Vec<f64> = match from {
        DataType::Float32 => src
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect(),
        DataType::Float64 => src
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect(),
        DataType::Float16 => src
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_ne_bytes([c[0], c[1]])).to_f32() as f64)
            .collect(),
        DataType::BFloat16 => src
            .chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_ne_bytes([c[0], c[1]])).to_f32() as f64)
            .collect(),
        _ => return None,
    };

    let mut out = Vec::with_capacity(values.len() * to.byte_size().max(1));
    match to {
        DataType::Float32 => {
            for v in values {
                out.extend_from_slice(&(v as f32).to_ne_bytes());
            }
        }
        DataType::Float64 => {
            for v in values {
                out.extend_from_slice(&v.to_ne_bytes());
            }
        }
        DataType::Float16 => {
            for v in values {
                out.extend_from_slice(&half::f16::from_f32(v as f32).to_bits().to_ne_bytes());
            }
        }
        DataType::BFloat16 => {
            for v in values {
                out.extend_from_slice(&half::bf16::from_f32(v as f32).to_bits().to_ne_bytes());
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Removes **identity** `Cast`/`CastLike` nodes whose output element type equals
/// their input element type (e.g. the ~90 `Float32 → Float32` casts per forward
/// this qwen3.5-hybrid export emits — pure launch overhead in an all-fp32
/// activation path).
///
/// Correctness: a same-dtype cast is a bitwise no-op (the runtime `cast_core`
/// kernel loads the source element and stores it back unchanged), so rewiring
/// every consumer of the cast output onto the pre-cast input and deleting the
/// node is **byte-identical**. The rewrite is shape/dtype-driven (no operator
/// pattern or model-specific constant): any `Cast` whose input and output share
/// a known element type qualifies, so it generalizes to every export.
///
/// Conservative guards:
/// * both the input and output element types must be *known* (never guess);
/// * the input slot must be present (a `CastLike`'s 2nd "like" input is ignored,
///   only slot 0 carries data);
/// * a cast whose output is a **graph output** is left intact, so the runtime's
///   output binding (by value id / name) is never disturbed.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaDropIdentityCast;

/// Environment opt-out for [`CudaDropIdentityCast`], mirroring the other
/// CUDA-pass switches. Any value other than unset/empty/`0` restores the
/// exported identity `Cast` launches (for A/B measurement or rollback).
pub(super) const IDENTITY_CAST_FOLD_DISABLE_ENV: &str = "NXRT_CUDA_DISABLE_IDENTITY_CAST_FOLD";

pub(super) fn identity_cast_fold_disabled() -> bool {
    crate::bench_tuning::var_os(IDENTITY_CAST_FOLD_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

impl OptimizationPass for CudaDropIdentityCast {
    fn name(&self) -> &str {
        "CudaDropIdentityCast"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        if identity_cast_fold_disabled() {
            return Ok(());
        }
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                ((node.op_type == "Cast" || node.op_type == "CastLike")
                    && matches!(node.domain(), "" | "ai.onnx")
                    && !node.inputs().is_empty()
                    && node.outputs().len() == 1)
                    .then_some(id)
            })
            .collect();

        let mut changed = false;
        for node_id in candidates {
            // Re-read against the live graph so chained identity casts (cast of a
            // cast) collapse correctly as earlier rewrites land.
            let Some(node) = graph.try_node(node_id) else {
                continue;
            };
            let Some(input) = node.inputs()[0] else {
                continue;
            };
            let Some(output) = node.outputs()[0] else {
                continue;
            };
            if input == output {
                continue;
            }
            // Both element types must be known and equal for a bitwise no-op.
            if !graph.value_type_is_known(input) || !graph.value_type_is_known(output) {
                continue;
            }
            if graph.value(input).dtype() != graph.value(output).dtype() {
                continue;
            }
            // Do not change a public output or a sealed private input binding.
            if graph.outputs().contains(&output)
                || StandaloneCudaRewrite::protects_uses_of(graph, output)
            {
                continue;
            }

            graph.replace_all_uses(output, input);
            graph.remove_node(node_id);
            graph.gc_value_if_orphan(output);
            changed = true;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}
