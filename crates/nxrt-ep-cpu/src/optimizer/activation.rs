//! Recover CPU vector kernels from portable expressions after larger packed
//! epilogues have had the first opportunity to consume them.
use super::*;

pub(super) struct Fusion;

fn scalar(g: &Graph, v: ValueId, expected: f32) -> bool {
    if !g.is_constant_initializer(v) || g.value(v).tensor_shape().is_none_or(|s| !s.is_empty()) {
        return false;
    }
    matches!(g.initializer(v),Some(WeightRef::Inline(t)) if t.dtype == DataType::Float32 && t.data.as_ref() == expected.to_le_bytes())
}

fn producer(g: &Graph, v: ValueId, op: &str) -> Option<NodeId> {
    let id = g.value(v).producer()?;
    let n = g.node(id);
    (n.is_default_domain()
        && n.op_type == op
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
        && n.outputs() == [Some(v)]
        && g.effective_opset(n) == Some(29))
    .then_some(id)
}

fn recognize(g: &Graph, n: &Node) -> Option<(Vec<NodeId>, Node)> {
    let [Some(y)] = n.outputs() else { return None };
    if !n.is_default_domain()
        || !n.overload.is_empty()
        || n.has_runtime_artifact()
        || g.effective_opset(n) != Some(29)
        || g.value(*y).dtype() != DataType::Float32
    {
        return None;
    }
    let mut fused = n.clone();
    fused.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    fused.version = Some(1);
    fused.attributes.clear();
    match (n.op_type.as_str(), n.inputs()) {
        // The vector kernel adds in f32. A reduced-precision Add would have
        // an observable narrowing point before Gelu.
        ("Gelu", [Some(a)]) if n.attributes.keys().all(|k| k == "approximate") => {
            let add = producer(g, *a, "Add")?;
            let [Some(x), Some(b)] = g.node(add).inputs() else {
                return None;
            };
            if !g.node(add).attributes.is_empty()
                || [*a, *x, *b]
                    .iter()
                    .any(|&v| g.value(v).dtype() != DataType::Float32)
            {
                return None;
            }
            let Dim::Static(width) = *g.value(*x).tensor_shape()?.last()? else {
                return None;
            };
            if width == 0 || g.value(*b).tensor_shape()?.as_slice() != [Dim::Static(width)] {
                return None;
            }
            fused.op_type = match n.attr("approximate") {
                None => "ChannelGelu",
                Some(a) => match a.as_str()? {
                    "none" => "ChannelGelu",
                    "tanh" => "ChannelTanhGelu",
                    _ => return None,
                },
            }
            .into();
            fused.set_inputs(vec![Some(*x), Some(*b)]);
            Some((vec![add], fused))
        }
        ("Where", [Some(m), Some(z), Some(s)]) if n.attributes.is_empty() && scalar(g, *z, 0.) => {
            let eq = producer(g, *m, "Equal")?;
            let sw = producer(g, *s, "Swish")?;
            let [Some(x), Some(inf)] = g.node(eq).inputs() else {
                return None;
            };
            let alpha = nxrt_optimizer::expression::swish_alpha(g.node(sw))?;
            if !g.node(eq).attributes.is_empty()
                || g.node(sw).inputs() != [Some(*x)]
                || !scalar(g, *inf, f32::NEG_INFINITY)
                || g.value(*x).dtype() != DataType::Float32
                || g.value(*s).dtype() != DataType::Float32
                || g.value(*m).dtype() != DataType::Bool
            {
                return None;
            }
            fused.op_type = "GuardedSwish".into();
            fused.set_inputs(vec![Some(*x)]);
            fused
                .attributes
                .insert("alpha".into(), Attribute::Float(alpha));
            Some((vec![eq, sw], fused))
        }
        _ => None,
    }
}
impl OptimizationPass for Fusion {
    fn name(&self) -> &str {
        "CpuChannelGeluAndGuardedSwishFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> OptimizerResult<()> {
        rewrite_closed(g, |g, id| recognize(g, g.node(id)))
    }
}
