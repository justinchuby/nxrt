//! Source admission before private specialization.
use super::*;

pub(super) static L2_NORMALIZATION_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, axes, epsilon) => {
            sq = Mul(x, x)
            sum = ReduceSum(sq, axes)
            shifted = Add(sum, epsilon)
            norm = Sqrt(shifted)
            out = Div(x, norm)
            return out
        }",
    )
});

pub(super) static FLAT_STREAM_RMS_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(input, expand_shape, scale, target_shape) => {
            expanded = Reshape(input, expand_shape)
            normalized = RMSNormalization(expanded, scale)
            out = Reshape(normalized, target_shape)
            return out
        }",
    )
});

pub(super) static GATED_RMS_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(input, scale, gate) => {
            norm = RMSNormalization(input, scale)
            sig = Sigmoid(gate)
            out = Mul(norm, sig) | Mul(sig, norm)
            return out
        }",
    )
});

pub(super) static PACKED_NATIVE_SWIGLU_PAIR_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, gw, uw) => {
            gate_proj = pkg.nxrt._private::PackedMatMul(x, gw)
            up_proj = pkg.nxrt._private::PackedMatMul(x, uw)
            out = SwiGLU(gate_proj, up_proj)
            return out
        }",
    )
});

pub(super) static PACKED_SWIGLU_PAIR_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, gw, uw) => {
            gate_proj = pkg.nxrt._private::PackedMatMul(x, gw)
            swish = Swish(gate_proj)
            up_proj = pkg.nxrt._private::PackedMatMul(x, uw)
            out = Mul(swish, up_proj) | Mul(up_proj, swish)
            return out
        }",
    )
});

pub(super) static Q8_SCALAR_GATE_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, w, gate_scalar) => {
            proj = pkg.nxrt._private::PackedMatMul(x, w)
            out = Mul(proj, gate_scalar) | Mul(gate_scalar, proj)
            return out
        }",
    )
});

pub(super) static ROUTER_PROJECTION_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(scores, k, axes, minimum) => {
            soft = Softmax(scores)
            selected, indices = TopK(soft, k)
            sum = ReduceSum(selected, axes)
            clamped = Clip(sum, minimum)
            weights = Div(selected, clamped)
            return weights, indices
        }",
    )
});

// Consecutive Reshapes can be folded before the EP sees the graph.
pub(super) static DIRECT_SIGMOID_GATE_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(src, data, r2_shape) => {
            permuted = Transpose(src)
            view = Reshape(permuted, r2_shape)
            gate = Sigmoid(view)
            out = Mul(gate, data) | Mul(data, gate)
            return out
        }",
    )
});

pub(super) static PERMUTED_SIGMOID_GATE_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(src, data, r1_shape, r2_shape) => {
            permuted = Transpose(src)
            flat = Reshape(permuted, r1_shape)
            view = Reshape(flat, r2_shape)
            gate = Sigmoid(view)
            out = Mul(gate, data) | Mul(data, gate)
            return out
        }",
    )
});

pub(super) static SPARSE_INDEXED_ATTENTION_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(q, k, v, indices, axes:slots[0:*], rest:slots[0:*]) => {
            vis = pkg.nxrt._private.drift::IndexVisibility(indices)
            mask = Unsqueeze(vis, ...axes)
            out = Attention(q, k, v, mask, ...rest)
            return out
        }",
    )
});

#[cfg(test)]
pub(crate) fn compile(device: &Device, graph: &Graph) -> Result<Executable> {
    let (executable, index_status, _, _) = compile_graph(
        &|_| false,
        device,
        graph,
        crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
        &[],
        None,
    )?;
    if index_status.checked {
        return Err(invalid(
            "use the checked graph kernel for bounds-checked indexing",
        ));
    }
    Ok(executable)
}

/// Whether `id` is derivable purely from graph constants and tensor `Shape`
/// metadata (so whole-graph specialization + `ConstantFolding` can resolve it
/// to a static int64 vector without reading runtime tensor values).
fn is_shape_or_const_derived(
    graph: &Graph,
    id: ValueId,
    visited: &mut std::collections::HashSet<ValueId>,
) -> bool {
    if graph.is_constant_initializer(id) {
        return true;
    }
    if !visited.insert(id) {
        return true;
    }
    let Some(pid) = graph.value(id).producer() else {
        return false;
    };
    let p = graph.node(pid);
    if !p.is_default_domain() {
        return false;
    }
    if matches!(p.op_type.as_str(), "Constant" | "Shape") {
        return true;
    }
    // Only admit integer ops that `nxrt_optimizer::ConstantFolding`
    // can evaluate after symbolic specialization resolves `Shape`.
    if matches!(
        p.op_type.as_str(),
        "Concat"
            | "Add"
            | "Sub"
            | "Mul"
            | "Div"
            | "Mod"
            | "Neg"
            | "Min"
            | "Max"
            | "Slice"
            | "Gather"
            | "Unsqueeze"
            | "Squeeze"
            | "Reshape"
            | "Identity"
            | "Range"
            | "Greater"
            | "Less"
            | "And"
            | "Where"
    ) {
        return p
            .inputs()
            .iter()
            .flatten()
            .all(|&inp| is_shape_or_const_derived(graph, inp, visited));
    }
    false
}

/// Source operator families handled by this compiler or removed by its
/// mandatory Rust rewrites. Concrete shape and operand checks occur in lowering.
pub(super) fn has_static_int64_param(graph: &Graph, node: &Node, slot: usize) -> bool {
    let Some(id) = node.inputs().get(slot).copied().flatten() else {
        return true;
    };
    let mut visited = std::collections::HashSet::new();
    is_shape_or_const_derived(graph, id, &mut visited)
}

pub(super) fn runtime_parameter(graph: &Graph, node: &Node) -> Option<usize> {
    if !node.is_default_domain() {
        return None;
    }
    let end = match node.op_type.as_str() {
        "Slice" => node.inputs().len().min(5),
        "Reshape" | "Expand" | "Tile" | "Pad" | "Split" => 2,
        _ => return None,
    };
    (1..end).find(|&s| !has_static_int64_param(graph, node, s))
}

/// Non-strict default whole-partition gate: requires GPU compute and rejects
/// symbolic graphs whose `Slice`/`Reshape`/`Expand`/`Tile`/`Pad` parameters
/// depend on runtime inputs that whole-graph lowering cannot specialize.
pub(crate) fn diagnose_default_rejection(graph: &Graph) -> String {
    if !has_gpu_compute(graph) {
        return "no GPU compute op".into();
    }
    let mut bad = Vec::new();
    for node in graph.nodes().values() {
        if let Some(slot) = runtime_parameter(graph, node) {
            bad.push(format!("{} {} slot {slot}", node.op_type, node.name));
        }
        if bad.len() >= 8 {
            break;
        }
    }
    bad.join(", ")
}

pub(super) fn specialize_gguf_for_graph(node: &Node) -> Option<Node> {
    let specialized = nxrt_ep_ops::gguf::specialize_verified(node)?;
    if crate::packed_matmul::accepts_graph(&specialized)
        || crate::packed_grouped::accepts_graph(&specialized)
        || crate::packed_codecs::is_dequantize_gather(&specialized, 1)
        || crate::packed_codecs::is_dequantize(&specialized, 29)
    {
        Some(specialized)
    } else {
        None
    }
}

pub(super) enum CenteredNorm {
    Layer,
    Instance,
    Group,
}

pub(super) fn centered_statistics(
    builder: &mut Builder,
    x: &Value,
    mask: u32,
    eps: f32,
    kind: CenteredNorm,
) -> Result<(Value, Value, Value)> {
    let mean = builder.reduce(crate::drift::builder::Reduction::Mean, x, mask)?;
    let centered = builder.binary(Binary::Sub, x, &mean)?;
    // Match the channel kernel's residual-mean correction for large offsets.
    let centered = if matches!(kind, CenteredNorm::Instance) {
        let residual = builder.reduce(crate::drift::builder::Reduction::Mean, &centered, mask)?;
        builder.binary(Binary::Sub, &centered, &residual)?
    } else {
        centered
    };
    let sq = builder.unary(Unary::Square, &centered)?;
    let var = builder.reduce(crate::drift::builder::Reduction::Mean, &sq, mask)?;
    Ok((centered, standard_deviation(builder, &var, eps)?, mean))
}

pub(super) fn standard_deviation(
    builder: &mut Builder,
    variance: &Value,
    eps: f32,
) -> Result<Value> {
    let eps_c = builder.constant(Tensor::new([1; 4], Scalar::F32)?, &eps.to_le_bytes())?;
    let var_eps = builder.binary(Binary::Add, variance, &eps_c)?;
    builder.unary(Unary::Sqrt, &var_eps)
}

pub(super) fn normalize_centered(
    builder: &mut Builder,
    x: &Value,
    mask: u32,
    eps: f32,
    kind: CenteredNorm,
) -> Result<Value> {
    let (centered, std, _) = centered_statistics(builder, x, mask, eps, kind)?;
    builder.binary(Binary::Div, &centered, &std)
}

// Share the stable sigmoid and its FP32 operation order with fused epilogues.
pub(super) fn float_swish(alpha: f32) -> String {
    let scaled = if alpha == 1.0 {
        "result".to_owned()
    } else {
        format!(
            "result * ucl::Reinterpret<uint, float>({}u)",
            alpha.to_bits()
        )
    };
    format!(
        r#"float4 scaled = {scaled};
  float4 e = exp(-abs(scaled));
  float4 gate = select(e / (1.0f + e), 1.0f / (1.0f + e), scaled >= 0.0f);
  result *= gate;"#
    )
}

pub(super) fn graph_channel_norm(graph: &Graph, node: &Node, version: u64) -> Option<f32> {
    if node.op_type != "InstanceNormalization"
        && !(node.op_type == "GroupNormalization"
            && version >= 21
            && node
                .attr("stash_type")
                .is_none_or(|v| v.as_int() == Some(1)))
    {
        return None;
    }
    let spec = crate::layer_normalization::Spec::channel(node, graph, version)?;
    let x = graph.value(node.inputs()[0]?);
    let shape = x.tensor_shape()?;
    if x.dtype() != DataType::Float32 || !(3..=5).contains(&shape.len()) {
        return None;
    }
    if shape.len() == 5 {
        group::spatial_shape(&logical_shape(graph, node.inputs()[0]?).ok()?)?;
    }
    Some(spec.epsilon_value())
}

fn is_graph_layer_norm(node: &Node, version: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "LayerNormalization"
        && version >= 17
        && node.outputs().len() == 1
        && node
            .attr("stash_type")
            .and_then(|a| a.as_int())
            .unwrap_or(1)
            == 1
}

fn has_unspecialized_model_function_call(graph: &Graph) -> bool {
    !graph.model_functions.is_empty()
        && graph.nodes().values().any(|node| {
            let key = nxrt_ir::ModelFunctionKey::from_node(node);
            graph.model_functions.contains_key(&key)
                && (nxrt_ir::gguf_functions::verify_model_function_in_catalog(
                    &graph.model_functions,
                    &key,
                )
                .is_none()
                    || specialize_gguf_for_graph(node).is_none())
        })
}

fn admits_grouped_projection<'g>(
    graph: &'g Graph,
    node: &Node,
    matcher: &OnceCell<Option<MatchSession<'g>>>,
    supports_whole_graph: &impl Fn() -> bool,
) -> bool {
    if !crate::grouped_matmul::matches(node) {
        return false;
    }
    let Ok((mut folded, replacement)) = nxrt_ir::quantized_grouped::recognize_packed(graph, node)
    else {
        // A newly admitted retained pair needs the whole-graph device contract
        // even when the caller forces whole-partition compilation.
        return (retained_grouped_replacement(graph, node, matcher).is_some()
            || crate::grouped_matmul::supports_graph(graph, node))
            && supports_whole_graph();
    };
    if !crate::packed_grouped::accepts_graph(&replacement)
        || folded
            .iter()
            .any(|id| graph.node(*id).has_runtime_artifact())
    {
        return false;
    }
    folded.push(node.id());
    matcher
        .get_or_init(|| MatchSession::new(graph).ok())
        .as_ref()
        .is_some_and(|session| {
            let outputs: Vec<_> = node.output_values().collect();
            session.first_escaping_use(&folded, &outputs).is_none()
        })
}

pub(super) fn retained_grouped_replacement<'g>(
    graph: &'g Graph,
    node: &Node,
    matcher: &OnceCell<Option<MatchSession<'g>>>,
) -> Option<(NodeId, Node)> {
    // This proof owns the retained producer and its projection, not any
    // neighboring kernels. Mixed partitions use ordinary plugin dispatch.
    let [output] = graph.outputs() else {
        return None;
    };
    if graph.num_nodes() != 2 || node.outputs() != [Some(*output)] {
        return None;
    }
    let [_, Some(decoded), _] = node.inputs() else {
        return None;
    };
    let producer = graph.value(*decoded).producer()?;
    let specialized = nxrt_ep_ops::gguf::specialize_packed_dequantize(graph.node(producer))?;
    let session = matcher
        .get_or_init(|| MatchSession::new(graph).ok())
        .as_ref()?;
    let replacement = closed_packed_replacement(graph, session, node, |_| Some(specialized))?;
    if !crate::packed_grouped::accepts_graph(&replacement) {
        return None;
    }
    let [Some(activation), Some(bank), Some(routes)] = replacement.inputs() else {
        return None;
    };
    if graph.value(*routes).dtype() != DataType::Int64
        || graph
            .inputs()
            .iter()
            .any(|id| !replacement.inputs().contains(&Some(*id)))
        || [activation, bank, routes].into_iter().any(|id| {
            !graph.inputs().contains(id)
                && !(graph.is_constant_initializer(*id)
                    && matches!(graph.initializer(*id), Some(WeightRef::Inline(_))))
        })
    {
        return None;
    }
    for &id in [activation, bank, routes, output] {
        tensor(graph, id).ok()?;
    }
    let bank_bytes = graph.value(*bank).shape()[0].as_static()?;
    let [rows, selections]: [usize; 2] = logical_shape(graph, *routes).ok()?.try_into().ok()?;
    crate::packed_grouped::supports_graph_geometry(bank_bytes, rows.checked_mul(selections)?)
        .then_some((producer, replacement))
}

// ONNX feeds use one byte per BOOL. Drift's internal predicates are
// normalized I32 words for both constants and runtime input ports.
pub(super) fn bool_word(byte: u8) -> [u8; 4] {
    i32::from(byte != 0).to_le_bytes()
}

fn admits_source_port(graph: &Graph, id: ValueId) -> bool {
    let value = graph.value(id);
    // Only the terminal token/status pair has an Int32 whole-graph ABI.
    if value.dtype() == DataType::Int32 {
        return !graph.inputs().contains(&id)
            && value
                .producer()
                .is_some_and(|p| terminal_sampler(graph, graph.node(p)));
    }
    if value.dtype() == DataType::Bool {
        return value.tensor_shape().is_some() && !value.is_graph_output();
    }
    // Packed byte banks are bound as complete 32-bit words in a whole
    // graph. The standalone packed kernels can stage a partial final word.
    if value.dtype() == DataType::Uint8 {
        return matches!(value.tensor_shape().map(Vec::as_slice), Some([bytes]) if bytes.as_static().is_some_and(|n| n.is_multiple_of(4)));
    }
    value.tensor_shape().is_some()
        && matches!(
            value.dtype(),
            DataType::Float32
                | DataType::Float16
                | DataType::BFloat16
                | DataType::Float8E4M3FN
                | DataType::Int64
        )
}

fn all_outputs_statically_empty(graph: &Graph) -> bool {
    !graph.outputs().is_empty()
        && graph.outputs().iter().all(|&out| {
            graph
                .value(out)
                .tensor_shape()
                .is_some_and(|shape| shape.iter().any(|dim| dim.as_static() == Some(0)))
        })
}

pub(super) fn has_half_word_padding(dtype: DataType, bytes: usize) -> bool {
    matches!(dtype, DataType::Float16 | DataType::BFloat16) && bytes % 4 == 2
}

pub(super) fn widened_from(graph: &Graph, mut id: ValueId, dtype: DataType) -> bool {
    if !matches!(dtype, DataType::Float16 | DataType::BFloat16) {
        return false;
    }
    while let Some(producer) = graph.value(id).producer().map(|id| graph.node(id)) {
        if !producer.is_default_domain()
            || !producer.overload.is_empty()
            || producer.has_runtime_artifact()
        {
            return false;
        }
        let [Some(input)] = producer.inputs() else {
            return false;
        };
        if matches!(producer.op_type.as_str(), "Transpose" | "Identity") {
            id = *input;
            continue;
        }
        return graph.value(*input).dtype() == dtype
            && graph
                .effective_opset(producer)
                .and_then(|opset| crate::cast::cast_target(producer, opset))
                == Some(DataType::Float32);
    }
    false
}

// Only a private matrix RHS may opt into an alternate physical layout.
// A second consumer could use raw storage with a different slice stride.
pub(super) fn private_matrix_rhs(graph: &Graph, id: ValueId) -> bool {
    let [(consumer, 1)] = graph.uses(id)[..] else {
        return false;
    };
    let node = graph.node(consumer);
    node.is_default_domain()
        && node.op_type == "MatMul"
        && graph.value(id).tensor_shape().is_some_and(|s| s.len() == 2)
        && !graph.outputs().contains(&id)
        && graph_float_matmul_fits_primitive(graph, node)
}

pub(super) fn matrix_swap(node: &Node) -> bool {
    node.is_default_domain()
        && node.op_type == "Transpose"
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
        && (node.attributes.is_empty()
            || (node.attributes.len() == 1
                && node.attr("perm").and_then(|a| a.as_ints()) == Some(&[1, 0])))
}

// Gemm transB may have been normalized to Transpose -> MatMul. Fused
// projections that skip this view have their own physical weight layouts.
pub(super) fn transposed_weight_port(
    graph: &Graph,
    id: ValueId,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<Tensor> {
    let [(consumer, slot)] = graph.uses(id)[..] else {
        return None;
    };
    if graph.value(id).dtype() != DataType::Float32
        || skipped.contains(&consumer)
        || graph.outputs().contains(&id)
    {
        return None;
    }
    let node = graph.node(consumer);
    let direct = slot == 1 && nxrt_ir::gemm::linear_trans_b(graph, node) == Some(true);
    let normalized = slot == 0
        && matrix_swap(node)
        && matches!(node.outputs(), [Some(view)] if private_matrix_rhs(graph, *view));
    if !direct && !normalized {
        return None;
    }
    let [n, k] = logical_shape(graph, id).ok()?[..] else {
        return None;
    };
    if n == 0 || !n.is_multiple_of(4) || k < 4 {
        return None;
    }
    // Original safetensors offsets can be word aligned without being
    // float4 aligned. Read scalar words as part of the existing transpose.
    let words = i32::try_from(n.checked_mul(k)?).ok()?;
    Tensor::new([1, 1, 1, words], Scalar::I32).ok()
}

// A Gemm-29 projection stored as [K,N] already has the primitive's RHS layout.
pub(super) fn direct_gemm(graph: &Graph, node: &Node) -> bool {
    nxrt_ir::gemm::projection_trans_b(graph, node) == Some(false)
        && matches!(node.inputs(), [Some(_), Some(b)] if graph.value(*b).tensor_shape().is_some_and(|s| s.len() == 2))
        && float_product_fits(graph, node)
}

pub(super) fn graph_float_matmul_fits_primitive(graph: &Graph, node: &Node) -> bool {
    node.attributes.is_empty() && float_product_fits(graph, node)
}

fn float_product_fits(graph: &Graph, node: &Node) -> bool {
    let ([Some(a), Some(b)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return false;
    };
    let [a, b, y] = [a, b, y].map(|&id| graph.value(id));
    if [a, b, y]
        .iter()
        .any(|value| value.dtype() != DataType::Float32)
    {
        return false;
    }
    let (Some(a), Some(b)) = (a.tensor_shape(), b.tensor_shape()) else {
        return false;
    };
    if a.len() > 4 {
        return folded_product(graph, node).is_some();
    }
    if a.len() == 4 && b.len() == 2 && a[3].as_static().is_some_and(|k| k > 0) && a[3] == b[0] {
        return true;
    }
    // Matching batch axes can be folded together without broadcasting.
    if let ([n, h, _, k], [bn, bh, bk, _]) = (a.as_slice(), b.as_slice())
        && n == bn
        && h == bh
        // Symbolic reduction axes may have different IDs after shape inference.
        // MatMul requires equal K at execution. Specialization rechecks concrete
        // extents before lowering. Batch axes must already agree to rule out
        // broadcasting, which cannot be represented by folding the axes.
        && !matches!(k.as_static(), Some(0))
        && !matches!(bk.as_static(), Some(0))
        && k.as_static().zip(bk.as_static()).is_none_or(|(l,r)| l == r)
        && n.as_static().unwrap_or(1).checked_mul(h.as_static().unwrap_or(1))
                .is_some_and(|v| v > 0 && v <= i32::MAX as usize)
    {
        return true;
    }
    let wire_batch = |shape: &[nxrt_ir::Dim]| match shape {
        [_, _] => Some(nxrt_ir::Dim::Static(1)),
        [batch, _, _] | [nxrt_ir::Dim::Static(1), batch, _, _] => Some(*batch),
        _ => None,
    };
    matches!(
        (wire_batch(a), wire_batch(b)),
        (Some(left), Some(right))
            if (right == nxrt_ir::Dim::Static(1) || left == right)
                && a.last().and_then(|dim| dim.as_static()).is_some_and(|k| k > 0)
                && a.last() == b.get(b.len() - 2)
    )
}

// High-rank graph ports may omit singleton axes, including matrix
// dimensions. Recover the matrix boundaries from the logical operands.
pub(super) fn folded_product(graph: &Graph, node: &Node) -> Option<[[i32; 4]; 2]> {
    let ([Some(a), Some(b)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    let shape = crate::matmul_shape(&[
        logical_shape(graph, *a).ok()?,
        logical_shape(graph, *b).ok()?,
    ])?;
    if shape.output != logical_shape(graph, *y).ok()? {
        return None;
    }
    let (batch, rows) = if shape.right_batch == 1 {
        (1, shape.batch.checked_mul(shape.rows)?)
    } else {
        (shape.batch, shape.rows)
    };
    Some([
        [1, batch, rows, shape.inner],
        [1, shape.right_batch, shape.inner, shape.columns],
    ])
}

pub(super) fn is_flat_packed_float(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN
    )
}

fn matmul_result_is_shape_only(graph: &Graph, node: &Node) -> bool {
    let [Some(output)] = node.outputs() else {
        return false;
    };
    if graph.outputs().contains(output) || !graph.subgraphs().is_empty() {
        return false;
    }
    let uses = graph.uses(*output);
    !uses.is_empty()
        && uses.into_iter().all(|(consumer, slot)| {
            let consumer = graph.node(consumer);
            slot == 0
                && consumer.is_default_domain()
                && consumer.op_type == "Shape"
                && graph
                    .effective_opset(consumer)
                    .is_some_and(|version| version >= 1)
                && consumer.overload.is_empty()
                && !consumer.has_runtime_artifact()
        })
}

pub(super) fn recurrence_ports_have_dtype(
    graph: &Graph,
    node: &Node,
    admits: impl Fn(DataType) -> bool,
) -> bool {
    node.input_values()
        .chain(node.output_values())
        .all(|id| admits(graph.value(id).dtype()))
}

fn range_needs_value_sized_standalone(graph: &Graph, node: &Node) -> bool {
    graph.nodes().len() == 1
        && node
            .input_values()
            .any(|id| graph.inputs().contains(&id) && !graph.is_constant_initializer(id))
        && node.output_values().any(|id| {
            graph.value(id).tensor_shape().is_none_or(|shape| {
                shape.iter().any(|extent| {
                    !extent.is_static()
                        && !graph.inputs().iter().any(|&id| {
                            graph
                                .value(id)
                                .tensor_shape()
                                .is_some_and(|shape| shape.contains(extent))
                        })
                })
            })
        })
}

pub(super) fn packed_swish(
    graph: &Graph,
    node: &Node,
    version: u64,
) -> Option<(f32, &'static str)> {
    let alpha = crate::elementwise::swish_alpha(node, version)?;
    let x = node.input_values().next()?;
    let y = node.output_values().next()?;
    let input = graph.value(x);
    let output = graph.value(y);
    let ty = match input.dtype() {
        DataType::Float16 => "half",
        DataType::BFloat16 => "bfloat",
        _ => return None,
    };
    if !cfg!(target_endian = "little")
        || output.dtype() != input.dtype()
        || input.tensor_shape()? != output.tensor_shape()?
        || input
            .tensor_shape()?
            .iter()
            .any(|d| d.as_static() == Some(0))
    {
        return None;
    }
    Some((alpha, ty))
}

// Shape inference can assign unrelated symbols to temporary reshape
// results. Only defer dimensions that are private to specialization.
pub(crate) fn internal_extent(graph: &Graph, dim: nxrt_ir::Dim) -> bool {
    !dim.is_static()
        && graph.inputs().iter().chain(graph.outputs()).all(|&id| {
            graph
                .value(id)
                .tensor_shape()
                .is_none_or(|s| !s.contains(&dim))
        })
}

pub(super) fn admits_source_node<'g>(
    graph: &'g Graph,
    node: &Node,
    grouped_matcher: &OnceCell<Option<MatchSession<'g>>>,
    supports_whole_graph: &impl Fn() -> bool,
) -> bool {
    if crate::layer_normalization::Spec::packed_group(graph, node).is_some() {
        return true;
    }
    let specialized = specialize_gguf_for_graph(node);
    let effective = specialized.as_ref().unwrap_or(node);
    let version = if specialized.is_some() {
        if effective.is_default_domain() { 29 } else { 1 }
    } else {
        graph.effective_opset(node).unwrap_or(0)
    };
    if !effective.overload.is_empty()
        || effective.has_runtime_artifact()
        || effective.attributes.values().any(|attr| {
            matches!(
                attr,
                nxrt_ir::Attribute::Graph(_) | nxrt_ir::Attribute::Graphs(_)
            )
        })
    {
        return false;
    }
    if !effective.is_default_domain() {
        if fixed::select(graph, effective).is_some() {
            return supports_whole_graph();
        }
        return crate::packed_codecs::is_dequantize_gather(effective, version)
            || crate::packed_matmul::accepts_graph_at(effective, version)
            || crate::packed_grouped::accepts_graph_at(effective, version);
    }
    // Constant tuples are views. Batched row indices use the checked gather shader.
    if effective.op_type == "GatherND" {
        return graph_batched_rows(graph, effective, version)
            || (crate::gather::GatherNd::batch_dims(effective, version) == Some(0)
                && constant_i64(graph, effective, 1).is_ok_and(|tuple| !tuple.is_empty()));
    }
    if effective.op_type == "Pad" {
        return matches!(effective.outputs(), [Some(output)] if constant_pad_schema(graph,effective,*output,version) || indexed_pad_plan(graph,effective,*output,version).is_some());
    }
    if half_layout::packed_rotary(graph, effective) {
        return true;
    }
    if half_causal::matches(graph, effective) {
        return half_causal::admits(graph, effective);
    }
    if half_attention::is_half(graph, effective) {
        return half_attention::admits(graph, effective);
    }
    if half_projection::is_product(graph, effective) {
        return half_projection::Projection::parse(graph, effective).is_some()
            || (effective.op_type == "MatMul" && matmul_result_is_shape_only(graph, effective));
    }
    if effective.op_type == "MatMul" {
        return graph_float_matmul_fits_primitive(graph, effective)
            || matmul_result_is_shape_only(graph, effective);
    }
    if effective.op_type == "Transpose"
        && effective
            .input_values()
            .any(|id| is_flat_packed_float(graph.value(id).dtype()))
    {
        return half_layout::permutation(graph, effective).is_some();
    }
    if matches!(effective.op_type.as_str(), "ArgMax" | "ArgMin") {
        let ([Some(x)], [Some(y)]) = (effective.inputs(), effective.outputs()) else {
            return false;
        };
        let (x, y) = (graph.value(*x), graph.value(*y));
        return y.dtype() == DataType::Int64
            && x.tensor_shape().is_some_and(|shape| {
                crate::arg_reduce::supports(
                    effective,
                    version,
                    std::slice::from_ref(shape),
                    &[x.dtype()],
                )
            });
    }
    if effective.op_type == "LayerNormalization"
        && effective
            .input_values()
            .chain(effective.output_values())
            .any(|id| is_flat_packed_float(graph.value(id).dtype()))
    {
        return half_layer::epsilon(graph, effective).is_some();
    }
    if effective.op_type == "RMSNormalization" {
        return half_rms::epsilon(graph, effective).is_some()
            || crate::layer_normalization::admits_graph_rms_fp32(effective, graph, version);
    }
    if effective.op_type == "Range" && range_needs_value_sized_standalone(graph, effective) {
        // Unlike a shape-derived Range in a larger graph, an isolated Range
        // with an unbound extent needs the per-node runtime scalar sizing path.
        return false;
    }
    if math29::parse(graph, effective, version).is_some() {
        return true;
    }
    if matches!(effective.op_type.as_str(), "SwiGLU" | "GeGLU") {
        return nxrt_ir::standard_math::gated(effective, version).is_some()
            && effective
                .input_values()
                .chain(effective.output_values())
                .all(|id| {
                    matches!(
                        graph.value(id).dtype(),
                        DataType::Float32 | DataType::Undefined
                    )
                });
    }
    if effective.op_type == "Swish" {
        return packed_swish(graph, effective, version).is_some()
            || crate::elementwise::swish_alpha(effective, version).is_some()
                && effective
                    .input_values()
                    .chain(effective.output_values())
                    .all(|id| {
                        matches!(
                            graph.value(id).dtype(),
                            DataType::Float32 | DataType::Undefined
                        )
                    });
    }
    if matches!(effective.op_type.as_str(), "Add" | "Mul" | "Sub")
        && effective
            .input_values()
            .chain(effective.output_values())
            .any(|id| crate::elementwise::narrow_format(graph.value(id).dtype()).is_some())
    {
        let Some((_, ports)) = crate::elementwise::narrow_binary_ports(effective, graph, version)
        else {
            return false;
        };
        // Equal symbolic dimensions and literal singleton axes prove the
        // broadcast even when empty outputs skip concrete specialization.
        if let [Some(left), Some(right), Some(out)] = ports.map(|v| v.tensor_shape())
            && out.iter().any(|d| !d.is_static())
            && (out.len() <= 4 || left == right)
            && out.len() == left.len().max(right.len())
        {
            fn padded(shape: &[nxrt_ir::Dim]) -> impl Iterator<Item = nxrt_ir::Dim> + '_ {
                shape
                    .iter()
                    .rev()
                    .copied()
                    .chain(std::iter::repeat(nxrt_ir::Dim::Static(1)))
            }
            return out
                .iter()
                .rev()
                .zip(padded(left).zip(padded(right)))
                .all(|(&y, (a, b))| {
                    let extent = if a == b || b.as_static() == Some(1) {
                        a
                    } else if a.as_static() == Some(1) {
                        b
                    } else {
                        // A reshaped operand and the result can both be fresh.
                        // Concrete lowering checks both inputs and output.
                        return !a.is_static()
                            && !b.is_static()
                            && (internal_extent(graph, a) || internal_extent(graph, b))
                            && !y.is_static()
                            && effective
                                .output_values()
                                .all(|id| !graph.outputs().contains(&id))
                            && graph
                                .inputs()
                                .iter()
                                .all(|&id| !graph.value(id).shape().contains(&y));
                    };
                    extent == y || (!extent.is_static() && internal_extent(graph, y))
                });
        }
        let [Some(a), Some(b), Some(y)] = ports.map(|value| {
            value
                .tensor_shape()
                .and_then(|shape| as_static_shape(shape))
        }) else {
            return false;
        };
        return matches!(
            NarrowBinaryGeometry::checked(&a, &b),
            Ok(NarrowBinaryGeometry::Dense(geometry)) if geometry.output == y
        );
    }
    if crate::linear_attention::matches(effective, version) {
        // A standalone recurrence can handle an empty update without a GPU
        // graph, while still validating its inputs and copying the carry.
        let prefer_standalone = graph.nodes().len() == 1
            && !effective
                .input_values()
                .next()
                .and_then(|query| graph.value(query).tensor_shape())
                .is_some_and(|shape| {
                    matches!(shape.as_slice(), [batch, tokens, _]
                        if [batch, tokens].iter().all(|dim| dim.as_static().is_some_and(|n| n > 0)))
                });
        return !prefer_standalone
            && recurrence_ports_have_dtype(graph, effective, |dtype| {
                matches!(dtype, DataType::Float32 | DataType::Undefined)
            })
            && crate::linear_attention::Spec::parse(effective, version).is_ok();
    }
    admits_grouped_projection(graph, effective, grouped_matcher, supports_whole_graph)
        || is_static_view(effective)
        || crate::einsum::vector_outer_product(graph, effective, version)
        || graph_reduction(graph, effective).is_some()
        || crate::cast::cast_target(effective, version).is_some()
        || crate::cast::is_cast_like(effective, version)
        || crate::SelectOp::for_node(effective, version).is_some()
        || crate::attention::AttentionSpec::parse(effective, version).is_some()
        || ((crate::rotary::Rotary::accepts_graph_node(effective, version)
            || (crate::causal_conv::matches(effective, version)
                && crate::causal_conv::Spec::parse(effective, version).is_ok()))
            && recurrence_ports_have_dtype(graph, effective, |dt| {
                matches!(dt, DataType::Float32 | DataType::Undefined)
            }))
        || crate::gather_elements::is_gather_elements(effective, version)
        || graph_indexed_scatter(graph, effective, version)
        || crate::scatter::is_tensor_scatter(effective, version)
        || direct_gemm(graph, effective)
        || nxrt_ir::packed_matmul::is_transposed_gemm(graph, effective)
        || is_graph_conv_or_transpose(graph, effective)
        || packed_convolution(graph, effective)
        || graph_dft(graph, effective).is_some()
        || admits_float_operator(graph, effective, version)
        || is_graph_layer_norm(effective, version)
        || graph_channel_norm(graph, effective, version).is_some()
        || is_graph_resize(graph, effective)
        || (effective.op_type == "ConstantOfShape"
            && matches!(
                effective.outputs(),
                [Some(out)]
                    if matches!(
                        graph.value(*out).dtype(),
                        DataType::Float32 | DataType::Int64
                    )
            ))
        || matches!(
            effective.op_type.as_str(),
            "Shape"
                | "Constant"
                | "Range"
                | "Abs"
                | "Add"
                | "BitwiseXor"
                | "Clip"
                | "Concat"
                | "Cos"
                | "DequantizePacked"
                | "Div"
                | "Gelu"
                | "Max"
                | "Min"
                | "Mod"
                | "Mul"
                | "Neg"
                | "Reciprocal"
                | "Relu"
                | "Sigmoid"
                | "Sign"
                | "Sin"
                | "Softmax"
                | "Softplus"
                | "Split"
                | "Sqrt"
                | "Sub"
                | "TopK"
                | "Transpose"
        )
}

pub(crate) fn diagnose_source_rejection(graph: &Graph) -> String {
    if has_unspecialized_model_function_call(graph) {
        return "has unspecialized model_functions call".into();
    }
    if let Err(errs) = graph.validate() {
        return format!("invalid IR: {:?}", &errs[..errs.len().min(3)]);
    }
    if all_outputs_statically_empty(graph) {
        return "all output tensors are empty; use standalone shape-checked dispatch".into();
    }
    let affine = affine_projection::Plan::find(graph);
    let mut bad = Vec::new();
    for &id in graph.inputs().iter().chain(graph.outputs()) {
        if !admits_source_port(graph, id) && !affine.accepts_words(graph, id) {
            let v = graph.value(id);
            bad.push(format!(
                "port {:?} {:?} {:?}",
                v.name,
                v.dtype(),
                v.tensor_shape()
            ));
        }
    }
    let grouped_matcher = OnceCell::new();
    for node in graph.nodes().values() {
        if !affine.skip.contains(&node.id())
            && !affine.embeddings.contains_key(&node.id())
            && !admits_source_node(graph, node, &grouped_matcher, &|| true)
        {
            bad.push(format!(
                "node({}::{} v{} name={} ports={:?})",
                node.domain(),
                node.op_type,
                graph.effective_opset(node).unwrap_or(0),
                node.name,
                node.input_values()
                    .chain(node.output_values())
                    .map(|id| {
                        let value = graph.value(id);
                        (value.dtype(), value.tensor_shape())
                    })
                    .collect::<Vec<_>>()
            ));
            if bad.len() >= 10 {
                break;
            }
        }
    }
    bad.join(", ")
}

#[test]
fn packed_bank_admission_respects_transport_and_partition_boundaries() {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([1, 32]));
    let w = g.create_value(DataType::Uint8, static_shape([68]));
    let decoded = g.create_value(DataType::Float32, static_shape([2, 32]));
    let rhs = g.create_value(DataType::Float32, static_shape([32, 2]));
    let y = g.create_value(DataType::Float32, static_shape([1, 2]));
    g.set_inputs(vec![x, w]);
    g.set_outputs(vec![y]);
    let mut dq = Node::new(NodeId(0), "DequantizePacked", vec![Some(w)], vec![decoded]);
    dq.attributes
        .insert("shape".into(), Attribute::Ints(vec![2, 32]));
    dq.attributes
        .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
    g.insert_node(dq);
    g.insert_node(Node::new(
        NodeId(1),
        "Transpose",
        vec![Some(decoded)],
        vec![rhs],
    ));
    g.insert_node(Node::new(
        NodeId(2),
        "MatMul",
        vec![Some(x), Some(rhs)],
        vec![y],
    ));
    assert!(admits_source(&g));
    assert!(!admits_default_whole_partition(&g, true));
    let product = g.value(y).producer().unwrap();
    let mut gemm = g.node(product).clone();
    gemm.op_type = "Gemm".into();
    gemm.set_input(1, Some(decoded));
    gemm.attributes.insert("transB".into(), Attribute::Int(1));
    g.replace_node(product, gemm);
    g.remove_node(g.value(rhs).producer().unwrap());
    g.validate().unwrap();
    assert!(admits_source(&g));
    assert!(!admits_default_whole_partition(&g, true));
    let z = g.create_value(DataType::Float32, static_shape([1, 2]));
    g.insert_node(Node::new(NodeId(3), "Neg", vec![Some(y)], vec![z]));
    g.set_outputs(vec![z]);
    assert!(admits_source(&g) && admits_default_whole_partition(&g, true));
    let tail = g.create_value(DataType::Uint8, static_shape([34]));
    assert!(!admits_source_port(&g, tail));
}

pub(crate) fn admits_default_whole_partition(graph: &Graph, subgroup: bool) -> bool {
    // Keep policy independent of the disabled rule so both ablation arms
    // reach the same compiler and differ only in the selected dispatch.
    (has_gpu_compute(graph)
        || subgroup
            && graph
                .nodes()
                .values()
                .any(|node| group::spatial_candidate(graph, node).is_some()))
        && allows_graph_grouping(graph)
}

// Explicitly selected subregions have already established the compute anchor.
pub(super) fn allows_graph_grouping(graph: &Graph) -> bool {
    // Prefer a single dedicated packed kernel when it covers the entire
    // partition. Larger graphs retain whole-graph fusion and device residency.
    if graph.outputs().iter().all(|&id| {
        graph.value(id).producer().is_some_and(|p| {
            nxrt_optimizer::packed_matmul::is_projection_candidate(graph, graph.node(p))
        })
    }) && graph
        .nodes()
        .values()
        .any(|n| matches!(n.op_type.as_str(), "Cast" | "DequantizePacked"))
    {
        let covers = |pass: &dyn OptimizationPass| {
            pass.closed_replacements(graph).is_ok_and(|proposals| {
                proposals
                    .iter()
                    .any(|p| p.source_nodes.len() == graph.num_nodes())
            })
        };
        if covers(
            &nxrt_optimizer::packed_matmul::ParallelPackedMatMulFusion::selecting(
                crate::packed_matmul::parallel::accepts,
            ),
        ) || covers(&PackedMatMulFusion::selecting(
            crate::packed_matmul::accepts,
        )) {
            return false;
        }
    }
    graph
        .nodes()
        .values()
        .all(|n| runtime_parameter(graph, n).is_none())
}

pub(crate) fn has_gpu_compute(graph: &Graph) -> bool {
    graph.nodes().values().any(|node| {
        let Some(version) = graph.effective_opset(node) else {
            return false;
        };
        let specialized = specialize_gguf_for_graph(node);
        let effective = specialized.as_ref().unwrap_or(node);
        // A fully lowered graph may contain no standard compute anchor.
        // Validate the private call before using it to justify a partition.
        if effective.domain() == crate::drift::DRIFT_DOMAIN {
            return !matches!(
                fixed::select(graph, effective),
                None | Some(fixed::Kernel::Product(_))
            );
        }
        // A scan or selection with adjacent computation would otherwise
        // materialize the intermediate row at the Host boundary.
        (effective.is_default_domain()
            && matches!(effective.op_type.as_str(), "CumSum" | "ArgMax" | "ArgMin")
            && effective.output_values().any(|v| !graph.uses(v).is_empty()))
            || crate::attention::AttentionSpec::parse(effective, version).is_some()
            || crate::packed_matmul::accepts_graph_at(effective, version)
            || crate::packed_grouped::accepts_graph_at(effective, version)
            || graph_indexed_scatter(graph, effective, version)
            || crate::scatter::is_tensor_scatter(effective, version)
            || crate::causal_conv::matches(effective, version)
            || crate::linear_attention::matches(effective, version)
            || math29::parse(graph, effective, version).is_some()
            || nxrt_ir::standard_math::gated(effective, version).is_some()
            || half_layout::packed_rotary(graph, effective)
            || half_projection::Projection::parse(graph, effective).is_some()
            || (effective.op_type == "Gemm" && admits_float_operator(graph, effective, version))
            || is_graph_conv_or_transpose(graph, effective)
            || packed_convolution(graph, effective)
            || (effective.is_default_domain()
                && matches!(
                    effective.op_type.as_str(),
                    "MatMul" | "GroupedMatMul" | "DequantizePacked" | "RMSNormalization"
                ))
    })
}

pub(in crate::drift) fn whole_graph_capable(capabilities: u64) -> bool {
    let required =
        u64::from(ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER | ffi::NXRT_DRIFT_FFI_HOST_VISIBLE);
    capabilities & required == required
}

pub(crate) fn backend_supports_whole_graph(api: &Api) -> bool {
    Device::open_device(api.clone(), 0)
        .and_then(|device| device.info())
        .is_ok_and(|info| whole_graph_capable(info.capabilities))
}

#[cfg(test)]
pub(crate) fn admits_source(graph: &Graph) -> bool {
    admits_source_on_target(graph, || true, |_| true)
}

pub(crate) fn admits_source_on_backend(
    graph: &Graph,
    supports_whole_graph: impl Fn() -> bool,
) -> bool {
    // Subregion builders do not carry the concrete sampler target.
    admits_source_on_target(graph, supports_whole_graph, |_| false)
}

fn terminal_sampler(graph: &Graph, node: &Node) -> bool {
    node.domain() == nxrt_ir::RUNTIME_DOMAIN
        && crate::sample_logits::accepts_graph(graph, node)
        && node
            .output_values()
            .all(|id| graph.value(id).is_graph_output() && graph.consumers(id).is_empty())
}

pub(crate) fn admits_source_on_target(
    graph: &Graph,
    supports_whole_graph: impl Fn() -> bool,
    supports_sampler: impl Fn(&Node) -> bool,
) -> bool {
    if graph.validate().is_err() {
        return false;
    }
    let affine = affine_projection::Plan::find(graph);
    let grouped_matcher = OnceCell::new();
    !all_outputs_statically_empty(graph)
        && !has_unspecialized_model_function_call(graph)
        && graph
            .inputs()
            .iter()
            .chain(graph.outputs())
            .all(|&id| admits_source_port(graph, id) || affine.accepts_words(graph, id))
        && graph.nodes().values().all(|node| {
            affine.skip.contains(&node.id())
                || affine.embeddings.contains_key(&node.id())
                || (terminal_sampler(graph, node)
                    && supports_whole_graph()
                    && supports_sampler(node))
                || admits_source_node(graph, node, &grouped_matcher, &supports_whole_graph)
        })
}
