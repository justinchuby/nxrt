use std::{
    collections::HashSet,
    sync::{Arc, LazyLock},
};

use nxrt_ep_api::{Result, device_recording::OwnedI64Shape};
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, WeightRef,
    graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext},
    pattern::{BoundaryPolicy, Match, MatchBudgetScope, MatchOptions, MatchSession, Pattern},
};

use super::{F32, RMS_SCALE_INPUT, Spec, refuse};
use crate::rms_norm;

const DOMAIN: &str = "pkg.nxrt._private.amdgpu";
const CONV: &str = "RecurrentDepthwiseConv";
const READOUT: &str = "RecurrentGatedDeltaReadout";

static CUT: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        r"
    (x, filter, filter_shape, history, matrix, decay, beta, q_epsilon, k_epsilon,
     q_start, q_end, q_axis, k_start, k_end, k_axis, v_start, v_end, v_axis,
     v_tile_shape, v_group_shape, q_head_shape, k_head_shape,
     q_reduce_axes, k_reduce_axes, q_flat_shape, k_flat_shape, context_shape) => {
        w = Reshape(filter, filter_shape)
        filtered, next_history = CausalConvWithState(x, w, None, history)
        token = Transpose(filtered)
        q = Slice(token, q_start, q_end, q_axis)
        k = Slice(token, k_start, k_end, k_axis)
        v = Slice(token, v_start, v_end, v_axis)
        vt = Reshape(v, v_tile_shape)
        vg = Transpose(vt)
        value = Reshape(vg, v_group_shape)
        qh = Reshape(q, q_head_shape)
        qs = Mul(qh, qh)
        qr = ReduceSum(qs, q_reduce_axes)
        qre = Add(qr, q_epsilon)
        qn = Sqrt(qre)
        q_div = Div(qh, qn)
        query = Reshape(q_div, q_flat_shape)
        kh = Reshape(k, k_head_shape)
        ks = Mul(kh, kh)
        kr = ReduceSum(ks, k_reduce_axes)
        kre = Add(kr, k_epsilon)
        kn = Sqrt(kre)
        k_div = Div(kh, kn)
        key = Reshape(k_div, k_flat_shape)
        raw_context, next_matrix = LinearAttention(query, key, value, matrix, decay, beta)
        context = Reshape(raw_context, context_shape)
        return context, next_history, next_matrix
    }",
    )
    .expect("AMD recurrent writer pattern must compile")
});

#[derive(Clone)]
struct Proof {
    implementation: Spec,
    inputs: Vec<Option<ValueId>>,
    outputs: [ValueId; 2],
    shape_operands: Vec<OwnedI64Shape>,
    shapes: Vec<(ValueId, DataType, Vec<Dim>)>,
}

pub(crate) struct Fuse;

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-recurrent-region"
    }

    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        Ok(())
    }

    fn uses_owned_reshape_facts(&self) -> bool {
        true
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        if !graph.subgraphs().is_empty() {
            return Ok(Vec::new());
        }
        let session = MatchSession::new(graph)?;
        let mut claimed = HashSet::<NodeId>::new();
        let mut replacements = Vec::new();
        for matched in session.find_matches(
            &CUT,
            MatchOptions {
                boundary: BoundaryPolicy::OrtBoundary,
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )? {
            if matched.nodes().iter().any(|id| claimed.contains(id)) {
                continue;
            }
            if let Some(pair) = prove(graph, &matched, &session) {
                let source = pair
                    .iter()
                    .flat_map(|replacement| &replacement.source_nodes);
                if !source.clone().any(|id| claimed.contains(id)) {
                    claimed.extend(source.copied());
                    replacements.extend(pair);
                }
            }
        }
        Ok(replacements)
    }
}

fn producer(graph: &Graph, value: ValueId) -> Option<&Node> {
    Some(graph.node(graph.value(value).producer()?))
}

fn dense(graph: &Graph, id: ValueId, dtype: DataType, shape: &[Dim]) -> bool {
    let value = graph.value(id);
    value.tensor_dtype() == Some(dtype)
        && value.tensor_shape().map(Vec::as_slice) == Some(shape)
        && (value.layout.strides.is_none()
            || nxrt_ir::as_static_shape(shape).is_some_and(|s| value.layout.is_contiguous(&s)))
}

fn owns(graph: &Graph, value: ValueId) -> bool {
    graph.is_constant_initializer(value) && graph.value(value).producer().is_none()
}

fn matches_ints(graph: &Graph, value: ValueId, expected: &[i64], allow_opaque: bool) -> bool {
    if !owns(graph, value) || !dense(graph, value, DataType::Int64, &[expected.len().into()]) {
        return false;
    }
    let tensor = match graph.initializer(value) {
        Some(WeightRef::Inline(tensor)) => tensor,
        Some(WeightRef::Unresolved {
            dtype: DataType::Int64,
            dims,
        }) => {
            return allow_opaque && dims == &[expected.len()];
        }
        _ => return false,
    };
    tensor.dtype == DataType::Int64
        && tensor.dims == [expected.len()]
        && tensor.data.len() == std::mem::size_of_val(expected)
        && tensor
            .data
            .chunks_exact(8)
            .zip(expected)
            .all(|(bytes, &n)| bytes == n.to_le_bytes())
}

fn carry(graph: &Graph, node: &Node, before: ValueId, after: ValueId) -> bool {
    before != after
        && graph.inputs().contains(&before)
        && !graph.is_initializer(before)
        && !graph.outputs().contains(&before)
        && graph.uses(before) == [(node.id(), 3)]
        && graph.outputs().contains(&after)
        && graph.uses(after).is_empty()
}

fn static_i64(n: usize) -> Option<i64> {
    i64::try_from(n).ok()
}

fn prove(
    graph: &Graph,
    matched: &Match<'_>,
    session: &MatchSession<'_>,
) -> Option<[ClosedReplacement; 2]> {
    let get = |name| matched.value(name).ok().flatten().map(|value| value.id());
    let node = |name| producer(graph, get(name)?);
    let conv = node("filtered")?;
    let linear = node("raw_context")?;
    let w = node("w")?;
    let final_reshape = node("context")?;
    for &id in matched.nodes() {
        let n = graph.node(id);
        if !n.is_default_domain()
            || !n.overload.is_empty()
            || n.has_runtime_artifact()
            || graph
                .effective_opset(n)
                .is_none_or(|opset| opset > crate::ONNX_OPSET)
        {
            return None;
        }
        let attributes_ok = match n.op_type.as_str() {
            "Transpose" | "ReduceSum" => n.attributes.len() == 1,
            "Reshape" => {
                n.attributes.is_empty()
                    || n.attributes.len() == 1
                        && n.attr("allowzero").and_then(Attribute::as_int) == Some(0)
            }
            "CausalConvWithState" | "LinearAttention" => true,
            _ => n.attributes.is_empty(),
        };
        if !attributes_ok {
            return None;
        }
    }
    if graph.effective_opset(conv) != Some(29)
        || graph.effective_opset(linear) != Some(29)
        || conv
            .attributes
            .keys()
            .any(|k| k != "activation" && k != "dilation")
        || !matches!(conv.attr("activation"), Some(Attribute::String(s)) if s == b"silu")
        || nxrt_ir::causal_conv_with_state::Dilation::parse(conv, 29)
            .ok()?
            .value()
            != 1
        || linear.attributes.keys().any(|k| {
            !matches!(
                k.as_str(),
                "q_num_heads" | "kv_num_heads" | "v_num_heads" | "update_rule" | "scale"
            )
        })
        || !matches!(linear.attr("update_rule"), Some(Attribute::String(s)) if s == b"gated_delta")
    {
        return None;
    }
    let heads = nxrt_ir::linear_attention::Heads::from_node(linear, Some(29)).ok()?;
    if heads.query != heads.key || heads.state <= heads.key || heads.queries_per_state != 0 {
        return None;
    }
    let scale = linear
        .attr("scale")
        .and_then(Attribute::as_float)
        .filter(|x| x.is_finite() && *x > 0.0)?;
    let x = get("x")?;
    let filter = get("filter")?;
    let filtered = get("filtered")?;
    let history_in = get("history")?;
    let history_out = get("next_history")?;
    let matrix_in = get("matrix")?;
    let matrix_out = get("next_matrix")?;
    let context = get("context")?;
    let &[
        Dim::Static(1),
        Dim::Static(channels),
        seq @ Dim::Symbolic(_),
    ] = graph.value(x).tensor_shape()?.as_slice()
    else {
        return None;
    };
    let &[
        Dim::Static(1),
        Dim::Static(hv),
        Dim::Static(d_k),
        Dim::Static(d_v),
    ] = graph.value(matrix_in).tensor_shape()?.as_slice()
    else {
        return None;
    };
    let &[Dim::Static(c), Dim::Static(taps)] = graph.value(filter).tensor_shape()?.as_slice()
    else {
        return None;
    };
    let history = taps.checked_sub(1)?;
    let q_width = heads.key.checked_mul(d_k)?;
    let v_width = heads.state.checked_mul(d_v)?;
    if d_k == 0
        || d_v == 0
        || hv != heads.state
        || c != channels
        || q_width.checked_mul(2)?.checked_add(v_width)? != channels
        || !carry(graph, conv, history_in, history_out)
        || !carry(graph, linear, matrix_in, matrix_out)
        || !owns(graph, filter)
    {
        return None;
    }
    for (name, shape) in [
        ("x", vec![1.into(), channels.into(), seq]),
        ("filtered", vec![1.into(), channels.into(), seq]),
        ("token", vec![1.into(), seq, channels.into()]),
        ("filter", nxrt_ir::static_shape([channels, taps])),
        ("w", nxrt_ir::static_shape([channels, 1, taps])),
        ("history", nxrt_ir::static_shape([1, channels, history])),
        (
            "next_history",
            nxrt_ir::static_shape([1, channels, history]),
        ),
        ("matrix", nxrt_ir::static_shape([1, hv, d_k, d_v])),
        ("next_matrix", nxrt_ir::static_shape([1, hv, d_k, d_v])),
        ("decay", vec![1.into(), seq, hv.into()]),
        ("beta", vec![1.into(), seq, hv.into()]),
        ("query", vec![1.into(), seq, q_width.into()]),
        ("key", vec![1.into(), seq, q_width.into()]),
        ("value", vec![1.into(), seq, v_width.into()]),
        ("raw_context", vec![1.into(), seq, v_width.into()]),
        ("context", vec![1.into(), seq, hv.into(), d_v.into()]),
        ("q_epsilon", vec![]),
        ("k_epsilon", vec![]),
    ] {
        if !dense(graph, get(name)?, F32, &shape) {
            return None;
        }
    }
    let (qe, ke) = (get("q_epsilon")?, get("k_epsilon")?);
    if !owns(graph, qe)
        || !owns(graph, ke)
        || node("token")?.attr("perm").and_then(Attribute::as_ints) != Some(&[0, 2, 1])
        || node("vg")?.attr("perm").and_then(Attribute::as_ints) != Some(&[0, 1, 3, 2, 4])
        || ["qr", "kr"].into_iter().any(|id| {
            node(id)
                .and_then(|n| n.attr("keepdims"))
                .and_then(Attribute::as_int)
                != Some(1)
        })
    {
        return None;
    }
    let [ci, ti, hki, hvi, dki, dvi, qwi, vwi, repeat] = [
        channels,
        taps,
        heads.key,
        hv,
        d_k,
        d_v,
        q_width,
        v_width,
        hv / heads.key,
    ]
    .map(static_i64);
    let (ci, ti, hki, hvi, dki, dvi, qwi, vwi, repeat) =
        (ci?, ti?, hki?, hvi?, dki?, dvi?, qwi?, vwi?, repeat?);
    let conv_constants = vec![(get("filter_shape")?, vec![ci, 1, ti])];
    let mut readout_constants = Vec::new();
    for (name, bytes) in [
        ("q_start", vec![0]),
        ("q_end", vec![qwi]),
        ("q_axis", vec![-1]),
        ("k_start", vec![qwi]),
        ("k_end", vec![qwi.checked_mul(2)?]),
        ("k_axis", vec![-1]),
        ("v_start", vec![qwi.checked_mul(2)?]),
        ("v_end", vec![ci]),
        ("v_axis", vec![-1]),
        ("v_tile_shape", vec![0, 0, repeat, hki, dvi]),
        ("v_group_shape", vec![0, 0, vwi]),
        ("q_head_shape", vec![0, 0, hki, dki]),
        ("k_head_shape", vec![0, 0, hki, dki]),
        ("q_reduce_axes", vec![-1]),
        ("k_reduce_axes", vec![-1]),
        ("q_flat_shape", vec![0, 0, qwi]),
        ("k_flat_shape", vec![0, 0, qwi]),
        ("context_shape", vec![0, 0, hvi, dvi]),
    ] {
        readout_constants.push((get(name)?, bytes));
    }
    if !conv_constants
        .iter()
        .chain(&readout_constants)
        .all(|(id, v)| matches_ints(graph, *id, v, v.len() == 1))
    {
        return None;
    }
    let conv_nodes = vec![w.id(), conv.id()];
    let mut readout_nodes = matched
        .nodes()
        .iter()
        .copied()
        .filter(|id| !conv_nodes.contains(id))
        .collect::<Vec<_>>();
    let mut readout_inputs = [filtered, get("decay")?, get("beta")?, matrix_in, qe, ke]
        .map(Some)
        .to_vec();
    let mut readout_output = context;
    let mut readout_id = final_reshape.id();
    let epilogue = terminal_rms(
        graph,
        session,
        matched.nodes(),
        context,
        history_out,
        matrix_out,
    )
    .map(|(node, output, scale, spec)| {
        readout_nodes.push(node);
        readout_inputs.push(Some(scale));
        readout_output = output;
        readout_id = node;
        spec
    });
    Some([
        replacement(
            graph,
            conv.id(),
            CONV,
            conv_nodes,
            Spec::Conv {
                channels,
                taps,
                history,
            },
            vec![Some(x), Some(filter), None, Some(history_in)],
            [filtered, history_out],
            conv_constants,
        )?,
        replacement(
            graph,
            readout_id,
            READOUT,
            readout_nodes,
            Spec::Readout {
                key_heads: heads.key,
                value_heads: hv,
                d_k,
                d_v,
                scale,
                rms: epilogue,
            },
            readout_inputs,
            [readout_output, matrix_out],
            readout_constants,
        )?,
    ])
}

fn terminal_rms(
    graph: &Graph,
    session: &MatchSession<'_>,
    region: &[NodeId],
    context: ValueId,
    history: ValueId,
    matrix: ValueId,
) -> Option<(NodeId, ValueId, ValueId, rms_norm::Spec)> {
    let uses = graph.uses(context);
    let &[(consumer, 0)] = uses.as_slice() else {
        return None;
    };
    let rms = graph.node(consumer);
    let ([Some(_), Some(scale)], [Some(output)]) = (rms.inputs(), rms.outputs()) else {
        return None;
    };
    if graph.outputs().contains(&context)
        || !graph.outputs().contains(output)
        || !graph.uses(*output).is_empty()
        || !owns(graph, *scale)
    {
        return None;
    }
    let spec = rms_norm::replay_spec(graph, rms, graph.effective_opset(rms)?).ok()?;
    let mut combined = region.to_vec();
    combined.push(consumer);
    if session
        .first_escaping_use(&combined, &[*output, history, matrix])
        .is_some()
    {
        return None;
    }
    Some((consumer, *output, *scale, spec))
}

#[allow(clippy::too_many_arguments)]
fn replacement(
    graph: &Graph,
    id: NodeId,
    op: &str,
    source_nodes: Vec<NodeId>,
    implementation: Spec,
    mut inputs: Vec<Option<ValueId>>,
    outputs: [ValueId; 2],
    constants: Vec<(ValueId, Vec<i64>)>,
) -> Option<ClosedReplacement> {
    let mut shape_operands = Vec::<OwnedI64Shape>::new();
    // Reshape shapes were proved from the seeded compile graph. Slice and
    // reduction singletons stay named operands until the adapter verifies them.
    for (value, expected) in constants {
        let input = match inputs.iter().position(|&slot| slot == Some(value)) {
            Some(input) => input,
            None => {
                let input = inputs.len();
                inputs.push(Some(value));
                input
            }
        };
        if let Some(old) = shape_operands.iter().find(|old| old.input == input) {
            if old.expected != expected {
                return None;
            }
        } else {
            shape_operands.push(OwnedI64Shape {
                input,
                value,
                expected,
            });
        }
    }
    let shapes = inputs
        .iter()
        .flatten()
        .copied()
        .chain(outputs)
        .map(|id| {
            let value = graph.value(id);
            (id, value.dtype(), value.shape().to_vec())
        })
        .collect();
    let mut replacement = Node::new(id, op, inputs.clone(), outputs.to_vec());
    replacement.set_domain(DOMAIN);
    replacement.version = Some(1);
    replacement.set_required_runtime_artifact(Arc::new(Proof {
        implementation,
        inputs,
        outputs,
        shape_operands,
        shapes,
    }));
    Some(ClosedReplacement {
        source_nodes,
        replacement,
    })
}

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == DOMAIN && matches!(node.op_type.as_str(), CONV | READOUT)
}

pub(crate) fn spec(graph: &Graph, node: &Node, opset: u64) -> Result<(Spec, Vec<OwnedI64Shape>)> {
    let proof = node.runtime_artifact::<Proof>().filter(|proof| {
        matches(node) && opset == 1 && node.attributes.is_empty() && node.overload.is_empty()
            && graph.owns_required_runtime_artifact(node)
            && node.inputs() == proof.inputs
            && node.outputs() == proof.outputs.map(Some)
            && proof.shape_operands.iter().all(|operand| matches_ints(graph, operand.value, &operand.expected, true))
            && proof.shapes.iter().all(|(id, dtype, shape)| dense(graph, *id, *dtype, shape))
    }).ok_or_else(|| refuse("needs the exact closed graph-owned recurrent proof and its original immutable shape operands"))?;
    let prior = proof.inputs[3].expect("proved carry");
    if !carry(graph, node, prior, proof.outputs[1]) {
        return Err(refuse(
            "bind operand 3 and result 1 as the exact private FP32 replacement pair",
        ));
    }
    let links = graph.uses(proof.outputs[0]);
    if matches!(proof.implementation, Spec::Conv { .. })
        && (graph.outputs().contains(&proof.outputs[0])
            || !matches!(links.as_slice(), &[(user, 0)] if matches(graph.node(user)) && graph.node(user).op_type == READOUT))
    {
        return Err(refuse(
            "bind convolution scratch privately to the ordered gated delta readout",
        ));
    }
    let payloads = match proof.implementation {
        Spec::Conv { .. } => &[1][..],
        Spec::Readout { rms: Some(_), .. } => {
            if !graph.outputs().contains(&proof.outputs[0]) || !links.is_empty() {
                return Err(refuse(
                    "bind the certified normalized context as the terminal readout output",
                ));
            }
            &[4, 5, RMS_SCALE_INPUT]
        }
        Spec::Readout { .. } => &[4, 5][..],
    };
    if !payloads
        .iter()
        .all(|&slot| proof.inputs[slot].is_some_and(|v| owns(graph, v)))
    {
        return Err(refuse(
            "preserve the original immutable filter, normalization epsilons or RMS scale",
        ));
    }
    Ok((proof.implementation, proof.shape_operands.clone()))
}
