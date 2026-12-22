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

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueOrder {
    Identity,
    TiledToGrouped,
}

macro_rules! cut {
    ($parameters:literal, $reorder:literal, $value:literal) => {
        concat!(
            r"
    (x, filter, filter_shape, history, matrix, decay, beta, q_epsilon, k_epsilon,
     q_start, q_end, q_axis, k_start, k_end, k_axis, v_start, v_end, v_axis,
     ",
            $parameters,
            r"q_head_shape, k_head_shape,
     q_reduce_axes, k_reduce_axes, q_flat_shape, k_flat_shape, context_shape) => {
        w = Reshape(filter, filter_shape)
        filtered, next_history = CausalConvWithState(x, w, None, history)
        token = Transpose(filtered)
        q = Slice(token, q_start, q_end, q_axis)
        k = Slice(token, k_start, k_end, k_axis)
        v = Slice(token, v_start, v_end, v_axis)
        ",
            $reorder,
            r"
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
        raw_context, next_matrix = LinearAttention(query, key, ",
            $value,
            r", matrix, decay, beta)
        context = Reshape(raw_context, context_shape)
        return context, next_history, next_matrix
    }",
        )
    };
}

static CUTS: LazyLock<[(ValueOrder, Pattern); 2]> = LazyLock::new(|| {
    [
        (ValueOrder::Identity, cut!("", "", "v")),
        (
            ValueOrder::TiledToGrouped,
            cut!(
                "v_tile_shape, v_group_shape, ",
                r"
        vt = Reshape(v, v_tile_shape)
        vg = Transpose(vt)
        value = Reshape(vg, v_group_shape)
                ",
                "value"
            ),
        ),
    ]
    .map(|(order, pattern)| {
        (
            order,
            Pattern::parse_ort(pattern).expect("AMD recurrent writer pattern must compile"),
        )
    })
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
        for (order, pattern) in CUTS.iter() {
            for matched in session.find_matches(
                pattern,
                MatchOptions {
                    boundary: BoundaryPolicy::OrtBoundary,
                    budget_scope: MatchBudgetScope::Root,
                    ..Default::default()
                },
            )? {
                if matched.nodes().iter().any(|id| claimed.contains(id)) {
                    continue;
                }
                if let Some(pair) = prove(graph, &matched, &session, *order) {
                    let source = pair
                        .iter()
                        .flat_map(|replacement| &replacement.source_nodes);
                    if !source.clone().any(|id| claimed.contains(id)) {
                        claimed.extend(source.copied());
                        replacements.extend(pair);
                    }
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
    order: ValueOrder,
) -> Option<[ClosedReplacement; 2]> {
    Some(prove_with_details(graph, matched, session, order)?.map(|(replacement, _)| replacement))
}

fn prove_with_details(
    graph: &Graph,
    matched: &Match<'_>,
    session: &MatchSession<'_>,
    order: ValueOrder,
) -> Option<[(ClosedReplacement, Arc<Proof>); 2]> {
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
    let order_is_exact = match order {
        ValueOrder::Identity => heads.state == heads.key && heads.queries_per_state == 1,
        ValueOrder::TiledToGrouped => heads.state > heads.key && heads.queries_per_state == 0,
    };
    if heads.query != heads.key || !order_is_exact {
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
        (
            if order == ValueOrder::Identity {
                "v"
            } else {
                "value"
            },
            vec![1.into(), seq, v_width.into()],
        ),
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
        || order == ValueOrder::TiledToGrouped
            && node("vg")?.attr("perm").and_then(Attribute::as_ints) != Some(&[0, 1, 3, 2, 4])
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
    let mut readout_shapes = vec![
        ("q_start", vec![0]),
        ("q_end", vec![qwi]),
        ("q_axis", vec![-1]),
        ("k_start", vec![qwi]),
        ("k_end", vec![qwi.checked_mul(2)?]),
        ("k_axis", vec![-1]),
        ("v_start", vec![qwi.checked_mul(2)?]),
        ("v_end", vec![ci]),
        ("v_axis", vec![-1]),
    ];
    if order == ValueOrder::TiledToGrouped {
        readout_shapes.extend([
            ("v_tile_shape", vec![0, 0, repeat, hki, dvi]),
            ("v_group_shape", vec![0, 0, vwi]),
        ]);
    }
    readout_shapes.extend([
        ("q_head_shape", vec![0, 0, hki, dki]),
        ("k_head_shape", vec![0, 0, hki, dki]),
        ("q_reduce_axes", vec![-1]),
        ("k_reduce_axes", vec![-1]),
        ("q_flat_shape", vec![0, 0, qwi]),
        ("k_flat_shape", vec![0, 0, qwi]),
        ("context_shape", vec![0, 0, hvi, dvi]),
    ]);
    let readout_constants = readout_shapes
        .into_iter()
        .map(|(name, bytes)| Some((get(name)?, bytes)))
        .collect::<Option<Vec<_>>>()?;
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
) -> Option<(ClosedReplacement, Arc<Proof>)> {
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
    let proof = Arc::new(Proof {
        implementation,
        inputs,
        outputs,
        shape_operands,
        shapes,
    });
    replacement.set_required_runtime_artifact(Arc::clone(&proof));
    Some((
        ClosedReplacement {
            source_nodes,
            replacement,
        },
        proof,
    ))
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

// Scratch-only admission proof. No provider registration or Device execution.
mod paired_prologue {
    use nxrt_ir::{
        Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, WeightRef,
        dequantize_packed::Format,
        gguf_functions::{self, VerifiedGgufOp},
        pattern::MatchSession,
    };
    use std::collections::BTreeSet;

    type Result<T> = std::result::Result<T, &'static str>;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Storage {
        DenseF32,
        CanonicalQ8NeedsOwnedCompile,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Projection {
        pub node: NodeId,
        pub weight: ValueId,
        pub storage: Storage,
        pub depth: usize,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub struct Proof {
        pub activation: ValueId,
        pub projections: [Projection; 2],
        pub alpha_bias: ValueId,
        pub negative_a: ValueId,
        pub nodes: BTreeSet<NodeId>,
        pub literals: Vec<(ValueId, Vec<i64>)>,
    }

    #[derive(Clone, Copy)]
    pub struct Anchors {
        pub conv: NodeId,
        pub core: NodeId,
        pub gate: NodeId,
    }

    struct Walk<'a> {
        graph: &'a Graph,
        nodes: BTreeSet<NodeId>,
        seq: Dim,
        literals: Vec<(ValueId, Vec<i64>)>,
    }

    fn inputs<const N: usize>(node: &Node) -> Result<[ValueId; N]> {
        let slots: &[Option<ValueId>; N] = node
            .inputs()
            .try_into()
            .map_err(|_| "ordered operand arity")?;
        if slots.iter().any(Option::is_none) {
            return Err("required operand absent");
        }
        Ok(slots.map(Option::unwrap))
    }

    fn at(node: &Node, index: usize) -> Result<ValueId> {
        node.inputs()
            .get(index)
            .copied()
            .flatten()
            .ok_or("required role operand absent")
    }

    fn base(graph: &Graph, node: &Node, op: &str) -> bool {
        node.is_default_domain()
            && node.op_type == op
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && graph.effective_opset(node) == Some(29)
    }

    impl<'a> Walk<'a> {
        fn dense(&self, v: ValueId, dt: DataType, dims: &[Dim]) -> Result<()> {
            let value = self.graph.value(v);
            let dense = value.layout.strides.is_none()
                || nxrt_ir::as_static_shape(dims).is_some_and(|s| value.layout.is_contiguous(&s));
            if value.dtype() != dt || value.shape() != dims || !dense {
                return Err("wrong ordered role dtype, shape or stride");
            }
            Ok(())
        }

        fn raw_producer(&self, value: ValueId) -> Result<&'a Node> {
            let id = self
                .graph
                .value(value)
                .producer()
                .ok_or("missing private producer")?;
            let node = self.graph.node(id);
            if node.outputs() != [Some(value)] {
                return Err("producer output order");
            }
            Ok(node)
        }

        fn node(&mut self, value: ValueId, op: &str) -> Result<&'a Node> {
            let n = self.raw_producer(value)?;
            if !base(self.graph, n, op) {
                return Err("wrong ordered producer or opset");
            }
            self.nodes.insert(n.id());
            Ok(n)
        }

        fn constant(&self, id: ValueId, dt: DataType, shape: &[usize]) -> Result<&'a WeightRef> {
            if !self.graph.is_constant_initializer(id) || self.graph.value(id).producer().is_some()
            {
                return Err("original weight is missing, mutable or overridden");
            }
            self.dense(id, dt, &nxrt_ir::static_shape(shape.iter().copied()))?;
            let owner = self
                .graph
                .initializer(id)
                .ok_or("missing immutable owner")?;
            if owner.dtype() != dt || owner.dims() != shape {
                return Err("original backing contract");
            }
            Ok(owner)
        }

        fn ints(&mut self, id: ValueId, expected: &[i64]) -> Result<()> {
            let owner = self.constant(id, DataType::Int64, &[expected.len()])?;
            match owner {
                WeightRef::Inline(t)
                    if t.data.len() == expected.len() * 8
                        && t.data
                            .chunks_exact(8)
                            .zip(expected)
                            .all(|(s, n)| s == n.to_le_bytes()) => {}
                WeightRef::Unresolved { .. } if expected.len() == 1 => {}
                _ => return Err("wrong ordered Slice or Reshape values"),
            }
            self.literals.push((id, expected.to_vec()));
            Ok(())
        }

        fn reshape(&mut self, y: ValueId, shape: &[Dim], expected: &[i64]) -> Result<ValueId> {
            self.dense(y, DataType::Float32, shape)?;
            let n = self.node(y, "Reshape")?;
            if !n.attributes.is_empty() {
                return Err("unsupported Reshape attributes");
            }
            let [x, dims] = inputs(n)?;
            self.ints(dims, expected)?;
            Ok(x)
        }

        fn transpose(&mut self, y: ValueId, shape: &[Dim], perm: &[i64]) -> Result<ValueId> {
            self.dense(y, DataType::Float32, shape)?;
            let n = self.node(y, "Transpose")?;
            if n.attributes.len() != 1 || n.attr("perm").and_then(Attribute::as_ints) != Some(perm)
            {
                return Err("wrong authored transpose order");
            }
            let [x] = inputs(n)?;
            Ok(x)
        }

        fn rows(&self, width: usize) -> [Dim; 3] {
            [1.into(), self.seq, width.into()]
        }

        fn grouped(&mut self, y: ValueId, hk: usize, hv: usize, d: usize) -> Result<ValueId> {
            let width = hv.checked_mul(d).ok_or("grouped width overflow")?;
            let rows = self.rows(width);
            if hk == hv {
                self.dense(y, DataType::Float32, &rows)?;
                return Ok(y);
            }
            let moved = self.reshape(y, &rows, &[0, 0, as_i64(width)?])?;
            self.undo_head_order(moved, hk, hv, d)
        }

        fn undo_head_order(
            &mut self,
            moved: ValueId,
            hk: usize,
            hv: usize,
            d: usize,
        ) -> Result<ValueId> {
            let width = hv.checked_mul(d).ok_or("grouped width overflow")?;
            let repeat = hv / hk;
            let grouped = [1.into(), self.seq, hk.into(), repeat.into(), d.into()];
            let tiled = self.transpose(moved, &grouped, &[0, 1, 3, 2, 4])?;
            let x = self.reshape(
                tiled,
                &[1.into(), self.seq, repeat.into(), hk.into(), d.into()],
                &[0, 0, as_i64(repeat)?, as_i64(hk)?, as_i64(d)?],
            )?;
            self.dense(x, DataType::Float32, &self.rows(width))?;
            Ok(x)
        }

        fn slice(&mut self, y: ValueId, lo: usize, hi: usize) -> Result<ValueId> {
            self.dense(y, DataType::Float32, &self.rows(hi - lo))?;
            let n = self.node(y, "Slice")?;
            if !n.attributes.is_empty() {
                return Err("unsupported Slice attributes");
            }
            let [x, start, end, axis] = inputs(n)?;
            self.ints(start, &[as_i64(lo)?])?;
            self.ints(end, &[as_i64(hi)?])?;
            self.ints(axis, &[-1])?;
            Ok(x)
        }

        fn unary(&mut self, y: ValueId, op: &str, width: usize) -> Result<ValueId> {
            self.dense(y, DataType::Float32, &self.rows(width))?;
            let n = self.node(y, op)?;
            if !n.attributes.is_empty() {
                return Err("unsupported activation attributes");
            }
            let [x] = inputs(n)?;
            self.dense(x, DataType::Float32, &self.rows(width))?;
            Ok(x)
        }

        fn scalar_vec(&mut self, y: ValueId, op: &str, width: usize) -> Result<(ValueId, ValueId)> {
            self.dense(y, DataType::Float32, &self.rows(width))?;
            let n = self.node(y, op)?;
            if !n.attributes.is_empty() {
                return Err("unsupported FP32 epilogue attributes");
            }
            let [x, w] = inputs(n)?;
            self.dense(x, DataType::Float32, &self.rows(width))?;
            self.constant(w, DataType::Float32, &[width])?;
            Ok((x, w))
        }

        fn project(&mut self, y: ValueId, width: usize) -> Result<(ValueId, Projection)> {
            self.dense(y, DataType::Float32, &self.rows(width))?;
            let node = self.raw_producer(y)?;
            let [x, w] = inputs(node)?;
            let &[Dim::Static(1), seq, Dim::Static(depth)] = self.graph.value(x).shape() else {
                return Err("expected batched token-major activation");
            };
            if seq != self.seq || depth == 0 {
                return Err("activation extent mismatch");
            }
            self.dense(x, DataType::Float32, &self.rows(depth))?;
            if !node.attributes.is_empty() && !base(self.graph, node, "Gemm") {
                return Err("unsupported packed projection attributes");
            }
            let storage = if base(self.graph, node, "Gemm") {
                if node.attributes.len() != 1
                    || node.attr("transB").and_then(Attribute::as_int) != Some(1)
                {
                    return Err("not an unbiased original row-major Gemm");
                }
                let WeightRef::Inline(t) = self.constant(w, DataType::Float32, &[width, depth])?
                else {
                    return Err("FP32 software proof requires actual original weights");
                };
                if Some(t.data.len()) != width.checked_mul(depth).and_then(|n| n.checked_mul(4)) {
                    return Err("incorrect FP32 original payload size");
                }
                Storage::DenseF32
            } else {
                let Some(VerifiedGgufOp::PackedMulMat(spec)) = gguf_functions::parse_verified(node)
                else {
                    return Err("not a verified canonical packed affine");
                };
                if spec.format != Format::Q8_0
                    || spec.width != as_i64(width)?
                    || spec.depth != as_i64(depth)?
                    || spec.activation_dtype != DataType::Float32
                    || spec.output_dtype != DataType::Float32
                    || self.graph.effective_opset(node) != Some(gguf_functions::VERSION as u64)
                    || node.has_runtime_artifact()
                {
                    return Err("unsupported packed format, geometry or arithmetic");
                }
                let (block, bytes) = Format::Q8_0.block();
                if !depth.is_multiple_of(block) {
                    return Err("partial packed row blocks");
                }
                let storage = (depth / block)
                    .checked_mul(bytes)
                    .and_then(|n| n.checked_mul(width))
                    .ok_or("packed backing overflow")?;
                self.constant(w, DataType::Uint8, &[storage])?;
                Storage::CanonicalQ8NeedsOwnedCompile
            };
            self.nodes.insert(node.id());
            Ok((
                x,
                Projection {
                    node: node.id(),
                    weight: w,
                    storage,
                    depth,
                },
            ))
        }
    }

    fn as_i64(n: usize) -> Result<i64> {
        i64::try_from(n).map_err(|_| "width overflow")
    }

    pub fn prove(graph: &Graph, anchors: Anchors) -> Result<Proof> {
        let conv = graph.node(anchors.conv);
        let core = graph.node(anchors.core);
        let gate = graph.node(anchors.gate);
        if !base(graph, conv, "CausalConvWithState")
            || !base(graph, core, "LinearAttention")
            || !base(graph, gate, "SwiGLU")
            || !nxrt_ir::standard_math::is_unit_swiglu(graph, gate)
            || !matches!(core.attr("update_rule"), Some(Attribute::String(rule)) if rule == b"gated_delta")
        {
            return Err("not the exact authored recurrent consumer roles");
        }
        let hx = nxrt_ir::linear_attention::Heads::from_node(core, Some(29))
            .map_err(|_| "invalid core heads")?;
        let &[
            Dim::Static(1),
            Dim::Static(hv),
            Dim::Static(dk),
            Dim::Static(dv),
        ] = graph.value(at(core, 3)?).shape()
        else {
            return Err("wrong invariant state geometry");
        };
        let hk = hx.key;
        if hk == 0
            || hv == 0
            || dk == 0
            || dv == 0
            || hx.query != hk
            || hx.state != hv
            || !hv.is_multiple_of(hk)
            || graph.value(at(core, 3)?).dtype() != DataType::Float32
        {
            return Err("unsupported recurrent head geometry");
        }
        let out = [at(conv, 0)?, at(gate, 0)?, at(core, 5)?, at(core, 4)?];
        let &[
            Dim::Static(1),
            Dim::Static(channels),
            seq @ Dim::Symbolic(_),
        ] = graph.value(out[0]).shape()
        else {
            return Err("expected symbolic channel-major convolution input");
        };
        let value_width = hv.checked_mul(dv).ok_or("value width overflow")?;
        if hk
            .checked_mul(dk)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(value_width))
            != Some(channels)
        {
            return Err("convolution partition and grouped value width disagree");
        }
        let mut walk = Walk {
            graph,
            seq,
            nodes: BTreeSet::new(),
            literals: Vec::new(),
        };
        for (&value, uses) in out.iter().zip([
            [(anchors.conv, 0)],
            [(anchors.gate, 0)],
            [(anchors.core, 5)],
            [(anchors.core, 4)],
        ]) {
            if graph.outputs().contains(&value) || graph.uses(value) != uses {
                return Err("a private role has escaped or changed consumer");
            }
        }
        // Tie the claimed gate to this core's actual readout, not another same-shaped mixer.
        let norm = walk.raw_producer(at(gate, 1)?)?;
        if !base(graph, norm, "RMSNormalization") {
            return Err("gate multiplier is not the core RMS");
        }
        let shaped = walk.raw_producer(at(norm, 0)?)?;
        if !base(graph, shaped, "Reshape")
            || at(shaped, 0)? != core.outputs()[0].ok_or("missing core context")?
        {
            return Err("gate and core contexts do not share ownership");
        }
        let qkv = walk.transpose(out[0], &[1.into(), channels.into(), seq], &[0, 2, 1])?;
        let qkvz = walk.slice(qkv, 0, channels)?;
        let grouped_z = walk.reshape(
            out[1],
            &[1.into(), seq, hv.into(), dv.into()],
            &[0, 0, as_i64(hv)?, as_i64(dv)?],
        )?;
        // The authoring pass prunes the intermediate flatten before the final
        // grouped Z shape. Beta and decay consumers still need flat head rows.
        let tiled_z = if hk == hv {
            walk.grouped(grouped_z, hk, hv, dv)?
        } else {
            walk.undo_head_order(grouped_z, hk, hv, dv)?
        };
        if walk.slice(
            tiled_z,
            channels,
            channels.checked_add(value_width).ok_or("QKV+Z overflow")?,
        )? != qkvz
        {
            return Err("QKV and Z are not from the same original projection");
        }
        let tiled_beta = walk.grouped(out[2], hk, hv, 1)?;
        let beta = walk.unary(tiled_beta, "Sigmoid", hv)?;
        let ba = walk.slice(beta, 0, hv)?;
        let tiled_decay = walk.grouped(out[3], hk, hv, 1)?;
        let (step, negative_a) = walk.scalar_vec(tiled_decay, "Mul", hv)?;
        let biased = walk.unary(step, "Softplus", hv)?;
        let (alpha, alpha_bias) = walk.scalar_vec(biased, "Add", hv)?;
        let beta_alpha_width = hv.checked_mul(2).ok_or("beta+alpha overflow")?;
        if walk.slice(alpha, hv, beta_alpha_width)? != ba {
            return Err("beta and alpha are not from the same original projection");
        }
        let (activation, qkvz) = walk.project(
            qkvz,
            channels.checked_add(value_width).ok_or("QKV+Z overflow")?,
        )?;
        let (other, ba) = walk.project(ba, beta_alpha_width)?;
        if activation != other || qkvz.weight == ba.weight || alpha_bias == negative_a {
            return Err(
                "the immutable pair must share exactly one activation and distinct role bindings",
            );
        }
        let region = walk.nodes.iter().copied().collect::<Vec<_>>();
        let session = MatchSession::new(graph).map_err(|_| "invalid graph for closure proof")?;
        if session.first_escaping_use(&region, &out).is_some() {
            return Err("an internal projected or transformed value escapes");
        }
        Ok(Proof {
            activation,
            projections: [qkvz, ba],
            alpha_bias,
            negative_a,
            nodes: walk.nodes,
            literals: walk.literals,
        })
    }
}

// Scratch-only configured AMD proof. It must not be installed as a runtime route.
pub(crate) mod paired_q8 {
    use super::paired_prologue::{Anchors, Storage, prove as prove_prologue};
    use super::*;
    use crate::{packed_projection::Geometry, recurrent_region::paired_recording::Recorder};
    use nxrt_ep_api::{
        Kernel, TensorMetadata, TensorMut, TensorView,
        device_recording::{
            DeviceRecording, DeviceRecordingKernel, PairedRecurrentLoan, PairedRecurrentRouteV1,
            ReplaySubmission,
        },
    };
    use nxrt_ir::graph_rewrite::{DeviceClosedReplacement, PackedRewriteMember};
    use std::num::NonZeroUsize;

    const OP: &str = "Q8PairedRecurrentLayer";

    #[derive(Clone)]
    struct Plan {
        inputs: Vec<Option<ValueId>>,
        outputs: [ValueId; 3],
        dimensions: [usize; 5], // hidden, C, Hv, Dv, history
        shapes: Vec<(ValueId, DataType, Vec<Dim>)>,
        literals: Vec<OwnedI64Shape>,
        projections: [Geometry; 3],
        writers: [Spec; 2],
        conv_shape: usize,
        corridor: Option<crate::recurrent_region::corridor::Boundary>,
    }

    pub(crate) struct Fuse;

    impl OptimizationPass for Fuse {
        fn name(&self) -> &str {
            "amdgpu-fuse-paired-recurrent-q8"
        }
        fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
            Ok(())
        }
        fn uses_owned_reshape_facts(&self) -> bool {
            true
        }

        fn closed_device_replacements(
            &self,
            g: &Graph,
        ) -> graph_rewrite::Result<Vec<DeviceClosedReplacement>> {
            let corridor = crate::recurrent_region::corridor::prove(g);
            if !g.subgraphs().is_empty()
                || (corridor.is_none() && (g.inputs().len() != 3 || g.outputs().len() != 3))
            {
                return Ok(Vec::new());
            }
            let session = MatchSession::new(g)?;
            let identity = &CUTS[0].1;
            let candidates = session.find_matches(
                identity,
                MatchOptions {
                    boundary: BoundaryPolicy::OrtBoundary,
                    budget_scope: MatchBudgetScope::Root,
                    ..Default::default()
                },
            )?;
            for matched in candidates {
                if let Some(replacement) = nominate(g, &session, &matched, corridor.as_ref()) {
                    return Ok(vec![replacement]);
                }
            }
            Ok(Vec::new())
        }
    }

    fn sole(g: &Graph, value: ValueId, input: u32) -> Option<&Node> {
        let uses = g.uses(value);
        let &[(consumer, slot)] = uses.as_slice() else {
            return None;
        };
        (slot == input && !g.outputs().contains(&value)).then(|| g.node(consumer))
    }

    fn nominate(
        g: &Graph,
        session: &MatchSession<'_>,
        m: &Match<'_>,
        corridor: Option<&crate::recurrent_region::corridor::Boundary>,
    ) -> Option<DeviceClosedReplacement> {
        let get = |name| m.value(name).ok().flatten().map(|value| value.id());
        let conv = producer(g, get("filtered")?)?;
        let core = producer(g, get("raw_context")?)?;
        let [(conv_proof, cp), (core_proof, rp)] =
            super::prove_with_details(g, m, session, ValueOrder::Identity)?;
        let Spec::Conv {
            channels, history, ..
        } = cp.implementation
        else {
            return None;
        };
        let Spec::Readout {
            value_heads,
            d_k,
            d_v,
            key_heads,
            scale,
            rms: None,
        } = rp.implementation
        else {
            return None;
        };
        if d_k != d_v {
            return None;
        }
        let context = get("context")?;
        let rms = sole(g, context, 0)?;
        let rms_spec = rms_norm::replay_spec(g, rms, g.effective_opset(rms)?).ok()?;
        let normalized = rms.outputs()[0]?;
        let norm_weight = rms.inputs()[1]?;
        if !owns(g, norm_weight) {
            return None;
        }
        let gate = sole(g, normalized, 1)?;
        let matched_prologue = prove_prologue(
            g,
            Anchors {
                conv: conv.id(),
                core: core.id(),
                gate: gate.id(),
            },
        )
        .ok()?;
        if matched_prologue
            .projections
            .iter()
            .any(|p| p.storage != Storage::CanonicalQ8NeedsOwnedCompile)
        {
            return None;
        }
        let gated = gate.outputs().first().copied().flatten()?;
        let reshape = sole(g, gated, 0)?;
        let width = value_heads.checked_mul(d_v)?;
        let [Some(_), Some(flat_shape)] = reshape.inputs() else {
            return None;
        };
        if !reshape.is_default_domain()
            || reshape.op_type != "Reshape"
            || g.effective_opset(reshape) != Some(29)
            || !reshape.attributes.is_empty()
            || !matches_ints(g, *flat_shape, &[0, 0, static_i64(width)?], false)
        {
            return None;
        }
        let flat = reshape.outputs()[0]?;
        let out = sole(g, flat, 0)?;
        let Some(nxrt_ir::gguf_functions::VerifiedGgufOp::PackedMulMat(spec)) =
            nxrt_ir::gguf_functions::parse_verified(out)
        else {
            return None;
        };
        let hidden = matched_prologue.projections[0].depth;
        if spec.format != nxrt_ir::dequantize_packed::Format::Q8_0
            || g.effective_opset(out) != Some(nxrt_ir::gguf_functions::VERSION as u64)
            || spec.width != static_i64(hidden)?
            || spec.depth != static_i64(width)?
            || spec.activation_dtype != F32
            || spec.output_dtype != F32
            || !out.attributes.is_empty()
            || out.has_runtime_artifact()
        {
            return None;
        }
        let [Some(_), Some(wo)] = out.inputs() else {
            return None;
        };
        let [Some(y)] = out.outputs() else {
            return None;
        };
        let [b, t, k] = g.value(matched_prologue.activation).shape() else {
            return None;
        };
        if (*b, *k) != (Dim::Static(1), Dim::Static(hidden))
            || !matches!(t, Dim::Symbolic(_))
            || !dense(g, gated, F32, &[*b, *t, value_heads.into(), d_v.into()])
            || !dense(g, flat, F32, &[*b, *t, width.into()])
            || !dense(g, *y, F32, &[*b, *t, hidden.into()])
            || !owns(g, *wo)
        {
            return None;
        }
        let [qkvz, ba] = matched_prologue.projections;
        let [wq, wb] = [qkvz.weight, ba.weight];
        if wq == wb || *wo == wq || *wo == wb {
            return None;
        }
        let expected_out_bytes = width
            .checked_div(32)?
            .checked_mul(34)?
            .checked_mul(hidden)?;
        if !width.is_multiple_of(32)
            || !dense(g, *wo, DataType::Uint8, &[expected_out_bytes.into()])
        {
            return None;
        }
        let ext = [matched_prologue.activation, get("history")?, get("matrix")?];
        let outputs = [*y, get("next_history")?, get("next_matrix")?];
        if corridor.is_none() && (g.inputs() != ext || g.outputs() != outputs) {
            return None;
        }
        let mut ids = matched_prologue.nodes.into_iter().collect::<Vec<_>>();
        ids.extend(conv_proof.source_nodes);
        ids.extend(core_proof.source_nodes);
        ids.extend([rms.id(), gate.id(), reshape.id(), out.id()]);
        let unique: HashSet<_> = ids.iter().copied().collect();
        if unique.len() != ids.len()
            || (corridor.is_none() && ids.len() != g.num_nodes())
            || corridor.is_some_and(|c| !c.accepts(g, session, &ids, ext, outputs))
            || session.first_escaping_use(&ids, &outputs).is_some()
        {
            return None;
        }

        let mut operands = [
            ext[0],
            ext[1],
            ext[2],
            wq,
            wb,
            *wo,
            matched_prologue.alpha_bias,
            matched_prologue.negative_a,
            get("filter")?,
            get("q_epsilon")?,
            get("k_epsilon")?,
            norm_weight,
        ]
        .map(Some)
        .to_vec();
        let mut literals: Vec<OwnedI64Shape> = Vec::new();
        let checks = matched_prologue
            .literals
            .into_iter()
            .chain(
                cp.shape_operands
                    .iter()
                    .chain(&rp.shape_operands)
                    .map(|p| (p.value, p.expected.clone())),
            )
            .chain([(*flat_shape, vec![0, 0, static_i64(width)?])]);
        for (value, expected) in checks {
            if let Some(prior) = literals.iter().find(|p| p.value == value) {
                if prior.expected != expected {
                    return None;
                }
                continue;
            }
            let input = operands.len();
            operands.push(Some(value));
            literals.push(OwnedI64Shape {
                input,
                value,
                expected,
            });
        }
        if literals.len() > nxrt_ep_api::device_recording::OWNED_I64_SHAPE_OPERAND_LIMIT {
            return None;
        }
        let boundary = ids
            .iter()
            .flat_map(|&node| g.node(node).input_values())
            .filter(|&value| {
                g.value(value)
                    .producer()
                    .is_none_or(|id| !unique.contains(&id))
            })
            .collect::<HashSet<_>>();
        let ordered = operands.iter().flatten().copied().collect::<Vec<_>>();
        if boundary != ordered.iter().copied().collect()
            || g.nodes_between(&ordered, &outputs)
                .into_iter()
                .collect::<HashSet<_>>()
                != unique
            || g.nodes_between(g.inputs(), &ordered)
                .iter()
                .any(|id| unique.contains(id))
        {
            return None;
        }
        let shapes = operands
            .iter()
            .flatten()
            .copied()
            .chain(outputs)
            .map(|v| (v, g.value(v).dtype(), g.value(v).shape().to_vec()))
            .collect();
        let projection = |id| {
            let node = g.node(id);
            Geometry::from_spec(
                node,
                g.effective_opset(node)?,
                nxrt_ir::gguf_functions::parse_verified(node),
            )
            .ok()
        };
        let plan = Arc::new(Plan {
            inputs: operands.clone(),
            outputs,
            dimensions: [hidden, channels, value_heads, d_v, history],
            shapes,
            literals,
            corridor: corridor.cloned(),
            projections: [
                projection(qkvz.node)?,
                projection(ba.node)?,
                projection(out.id())?,
            ],
            writers: [
                cp.implementation,
                Spec::Readout {
                    key_heads,
                    value_heads,
                    d_k,
                    d_v,
                    scale,
                    rms: Some(rms_spec),
                },
            ],
            conv_shape: {
                let filter_shape = get("filter_shape")?;
                operands.iter().position(|&id| id == Some(filter_shape))?
            },
        });
        let mut replacement = Node::new(out.id(), OP, operands, outputs.to_vec());
        replacement.set_domain(DOMAIN);
        replacement.version = Some(1);
        replacement.set_required_runtime_artifact(plan);
        let packed_members = [
            (qkvz.node, matched_prologue.activation, wq),
            (ba.node, matched_prologue.activation, wb),
            (out.id(), flat, *wo),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (node, activation, weight))| {
            let source = g.node(node);
            Some(PackedRewriteMember {
                node,
                function: nxrt_ir::ModelFunctionKey::from_node(source),
                operands: [activation, weight],
                result: source.outputs().first().copied().flatten()?,
                replacement_weight_input: i + 3,
            })
        })
        .collect::<Option<Vec<_>>>()?;
        Some(DeviceClosedReplacement {
            region: ClosedReplacement {
                source_nodes: ids,
                replacement,
            },
            packed_members,
        })
    }

    pub(crate) fn matches(node: &Node) -> bool {
        node.domain() == DOMAIN && node.op_type == OP
    }

    pub(crate) fn corridor(g: &Graph) -> Option<&crate::recurrent_region::corridor::Boundary> {
        let mut proofs = g.nodes().values().filter_map(|n| {
            if !matches(n) || !g.owns_required_runtime_artifact(n) {
                return None;
            }
            n.runtime_artifact::<Plan>()?.corridor.as_ref()
        });
        let proof = proofs.next()?;
        proofs.next().is_none().then_some(proof)
    }

    pub(crate) struct Compiled(Arc<Plan>, Recorder);

    fn checked<'a>(g: &Graph, node: &'a Node, opset: u64) -> Result<&'a Plan> {
        node.runtime_artifact::<Plan>()
            .filter(|p| {
                matches(node)
                    && opset == 1
                    && g.owns_required_runtime_artifact(node)
                    && node.inputs() == p.inputs
                    && node.outputs() == p.outputs.map(Some)
                    && node.inputs()[3..]
                        .iter()
                        .all(|v| v.is_some_and(|v| owns(g, v)))
                    && p.shapes.iter().all(|(v, t, s)| dense(g, *v, *t, s))
                    && p.literals
                        .iter()
                        .all(|l| matches_ints(g, l.value, &l.expected, true))
            })
            .ok_or_else(|| {
                refuse(
                    "needs the exact graph-owned composed Q8 plan and ordered immutable bindings",
                )
            })
    }

    pub(crate) fn check(g: &Graph, node: &Node, opset: u64) -> Result<()> {
        checked(g, node, opset).map(|_| ())
    }

    impl Compiled {
        pub(crate) fn new(
            g: &Graph,
            node: &Node,
            opset: u64,
            build: impl FnOnce(
                [Geometry; 3],
                [Spec; 2],
                usize,
                PairedRecurrentRouteV1,
            ) -> Result<Recorder>,
        ) -> Result<Self> {
            let plan = Arc::new(checked(g, node, opset)?.clone());
            let [hidden, channels, heads, head_width, history] = plan.dimensions;
            let route = PairedRecurrentRouteV1 {
                hidden,
                channels,
                heads,
                head_width,
                history,
            };
            let recorder = build(plan.projections, plan.writers, plan.conv_shape, route)?;
            Ok(Self(plan, recorder))
        }
    }

    impl Kernel for Compiled {
        fn uses_workspace(&self) -> bool {
            false
        }
        fn supports_metadata_output_shapes(&self) -> bool {
            true
        }
        fn resolve_output_shapes(
            &self,
            inputs: &[TensorMetadata<'_>],
        ) -> Result<Option<Vec<Vec<usize>>>> {
            let [hidden, c, hv, d, history] = self.0.dimensions;
            if inputs.len() != self.0.inputs.len() {
                return Err(refuse("bind every compiled Q8 operand"));
            }
            let &[1, rows, width] = inputs[0].shape else {
                return Err(refuse("bind symbolic activation rows"));
            };
            if rows == 0
                || hidden != width
                || inputs[0].dtype != F32
                || !inputs[0].present
                || inputs[1].shape != [1, c, history]
                || inputs[2].shape != [1, hv, d, d]
                || [1, 2]
                    .into_iter()
                    .any(|i| inputs[i].dtype != F32 || !inputs[i].present)
            {
                return Err(refuse(
                    "bind exact FP32 activation and replacement geometries",
                ));
            }
            Ok(Some(vec![
                vec![1, rows, hidden],
                vec![1, c, history],
                vec![1, hv, d, d],
            ]))
        }
        fn execute(&self, _: &[TensorView<'_>], _: &mut [TensorMut<'_>]) -> Result<()> {
            Err(refuse(
                "paired Q8 recurrent layer is graph-recording only; prepare its private retained Device route",
            ))
        }
        fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
            Some(self)
        }
    }

    impl DeviceRecordingKernel for Compiled {
        fn owned_i64_shape_inputs(&self) -> &[OwnedI64Shape] {
            &self.0.literals
        }
        fn recurrent_ffn_route(
            &self,
        ) -> Option<nxrt_ep_api::device_recording::RecurrentFfnRouteV1> {
            Some(nxrt_ep_api::device_recording::RecurrentFfnRouteV1 {
                paired: self.paired_recurrent_route()?,
                ffn_width: self.0.corridor.as_ref()?.ffn_width,
            })
        }

        fn paired_recurrent_route(&self) -> Option<PairedRecurrentRouteV1> {
            self.1.supports_replay().then_some(self.1.route)
        }
        fn begin_recording(&self, stream: NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
            self.1.begin(stream)
        }
        unsafe fn record_paired_recurrent(
            &self,
            recording: &mut dyn DeviceRecording,
            submission: ReplaySubmission,
            inputs: &[TensorView<'_>],
            outputs: &mut [TensorMut<'_>],
            workspace: &mut [PairedRecurrentLoan<'_>; PairedRecurrentRouteV1::RANGES],
        ) -> Result<()> {
            if inputs.len() != self.0.inputs.len() {
                return Err(refuse(
                    "bind every compiled packed recurrent operand before recording",
                ));
            }
            // SAFETY: The adapter provides the active retained array validated by Recorder.
            unsafe {
                self.1
                    .record(recording, submission, inputs, outputs, workspace)
            }
        }
        unsafe fn record(
            &self,
            _: &mut dyn DeviceRecording,
            _: &[TensorView<'_>],
            _: &mut [TensorMut<'_>],
        ) -> Result<()> {
            Err(refuse(
                "Q8 region requires its separately authorized typed private workspace",
            ))
        }
    }
}
