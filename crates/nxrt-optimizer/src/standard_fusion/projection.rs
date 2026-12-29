//! Normalize a private linear product and channel Add before provider lowering.
use super::*;
use nxrt_ir::gemm::{GemmAxes, ND_GEMM_OPSET, unscaled_matrix_transposes};

static RULE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "ChannelBias",
        "(args:slots[2:3], bias) => {
            product = Gemm(...args) | MatMul(...args)
            out = Add(product, bias) | Add(bias, product)
            return out
        }",
        "out",
    )
    .expect("built-in channel bias pattern must compile")
});

struct Projection {
    a: ValueId,
    b: ValueId,
    trans_a: bool,
    trans_b: bool,
    required: u64,
}

fn projection(graph: &Graph, op: &Node, bias: ValueId, out: ValueId) -> Option<Projection> {
    let (a, b, ta, tb) = match (op.op_type.as_str(), op.inputs()) {
        ("MatMul", [Some(a), Some(b)]) if op.attributes.is_empty() => (*a, *b, false, false),
        ("Gemm", [Some(a), Some(b)] | [Some(a), Some(b), None]) => {
            let (ta, tb) = unscaled_matrix_transposes(graph, op)?;
            (*a, *b, ta, tb)
        }
        _ => return None,
    };
    let x = graph.value(a).tensor_shape()?;
    let w = graph.value(b).tensor_shape()?;
    let required = if x.len() == 2 { 13 } else { ND_GEMM_OPSET };
    if op.op_type == "Gemm" && x.len() != 2 && graph.effective_opset(op)? < ND_GEMM_OPSET {
        return None;
    }
    let axes = GemmAxes::new(x.len(), w.len(), ta, tb, true).ok()?;
    let n = w[1 - axes.b_k];
    let y = graph.value(out).tensor_shape()?;
    if x[axes.a_k] != w[axes.b_k]
        || n.as_static()? == 0
        || graph.value(bias).tensor_shape()?.as_slice() != [n]
        || graph.value(op.outputs()[0]?).tensor_shape()? != y
        || !axes.output_dims(x, w).eq(y)
    {
        return None;
    }
    Some(Projection {
        a,
        b,
        trans_a: ta,
        trans_b: tb,
        required,
    })
}

// A private matrix transpose can be represented by transB. Keep shared
// transposes intact and never remove a value also used as A or C.
fn transpose(
    graph: &Graph,
    session: &MatchSession<'_>,
    product: &Projection,
    c: ValueId,
    nodes: &[NodeId],
    out: ValueId,
) -> Option<(NodeId, ValueId)> {
    let b = product.b;
    let t = graph.node(graph.value(b).producer()?);
    let [Some(source)] = t.inputs() else {
        return None;
    };
    let [rows, cols] = graph.value(b).tensor_shape()?.as_slice() else {
        return None;
    };
    if !is_plain_default_node(t)
        || t.op_type != "Transpose"
        || t.outputs() != [Some(b)]
        || t.attributes.keys().any(|k| k != "perm")
        || t.attr("perm").is_some_and(|p| p.as_ints() != Some(&[1, 0]))
        || graph.value(*source).tensor_shape()?.as_slice() != [*cols, *rows]
        || graph.value(*source).dtype() != graph.value(b).dtype()
        || b == product.a
        || b == c
    {
        return None;
    }
    let mut group = nodes.to_vec();
    group.push(t.id());
    region_is_closed(session, &group, &[out]).then_some((t.id(), *source))
}

pub(super) fn fuse(
    graph: &mut Graph,
    defer_matmul_bias: bool,
    allow_nd: bool,
    emitted: &mut HashSet<NodeId>,
) -> Result<u64> {
    if !has_op(graph, "Add") || !(has_op(graph, "MatMul") || has_op(graph, "Gemm")) {
        return Ok(0);
    }
    let session = MatchSession::new(graph)?;
    let mut plans = Vec::new();
    let mut highest = 0;
    let mut claimed = HashSet::new();
    for (add, m) in RULE.candidates(&session)? {
        let product = capture_value(&m, "product")?;
        let op = graph.node(capture_node(&m, "product")?);
        let bias = capture_value(&m, "bias")?;
        let out = capture_value(&m, "out")?;
        // A narrow product has an observable rounding point before Add.
        // A fused Gemm can accumulate the bias before rounding to FP16/BF16.
        if defer_matmul_bias && op.op_type == "MatMul" {
            continue;
        }
        let dtype = graph.value(out).dtype();
        if product == bias
            || dtype != DataType::Float32
            || !all_nodes_same_dtype(graph, m.nodes(), dtype)
            || !all_plain_default(graph, m.nodes())
            || !graph.node(add).attributes.is_empty()
            || graph.effective_opset(graph.node(add)).unwrap_or(0) < 7
            || !region_is_closed(&session, m.nodes(), &[out])
        {
            continue;
        }
        let Some(mut proj) = projection(graph, op, bias, out) else {
            continue;
        };
        if proj.required == ND_GEMM_OPSET && !allow_nd {
            continue;
        }
        let mut nodes = vec![add, op.id()];
        if let Some((id, source)) = transpose(graph, &session, &proj, bias, &nodes, out) {
            nodes.push(id);
            proj.b = source;
            proj.trans_b = !proj.trans_b;
        }
        let Projection {
            a,
            b,
            trans_a: ta,
            trans_b: tb,
            required,
        } = proj;
        // A normal-orientation decoded RHS must stay visible to the
        // two-input quantized matchers, which only accept C with transB.
        if !tb
            && graph.value(b).producer().is_some_and(|p| {
                matches!(
                    graph.node(p).op_type.as_str(),
                    "DequantizeLinear" | "DequantizePacked" | "Cast"
                )
            })
        {
            continue;
        }
        if nodes.iter().any(|id| claimed.contains(id)) {
            continue;
        }
        let mut attrs = HashMap::new();
        if ta {
            attrs.insert("transA".into(), Attribute::Int(1));
        }
        if tb {
            attrs.insert("transB".into(), Attribute::Int(1));
        }
        let fused = make_standard_node(
            "Gemm",
            required,
            vec![Some(a), Some(b), Some(bias)],
            vec![Some(out)],
            attrs,
        );
        highest = highest.max(required);
        claimed.extend(nodes.iter().copied());
        plans.push((nodes, fused));
    }
    apply_batch_replacements(graph, plans, emitted);
    Ok(highest)
}

/// Run just the portable projection rule on a provider's private graph.
/// Never upgrade the provider's chosen opset.
pub struct ChannelBiasFusion;

impl OptimizationPass for ChannelBiasFusion {
    fn name(&self) -> &str {
        "ChannelBiasFusion"
    }
    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let Some(version @ 13..) = graph.opset_imports().get("").copied() else {
            return Ok(());
        };
        let mut emitted = HashSet::new();
        if fuse(graph, false, version >= ND_GEMM_OPSET, &mut emitted)? > 0 {
            for id in emitted {
                graph.node_mut(id).set_version(None);
            }
        }
        Ok(())
    }
}
