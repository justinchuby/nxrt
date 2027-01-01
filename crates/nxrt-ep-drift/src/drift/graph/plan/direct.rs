//! Terminal calls keep their authored schema. Discovery and replay share a
//! typed decoder. Only replay must also prove we can skip source planning.
use super::*;
use nxrt_ep_api::registry::{KernelSpec, select_typed_node};
use nxrt_ir::operator::Operator;

pub(in crate::drift::graph) enum Direct {
    Sample,
    Conv(crate::causal_conv::Spec),
    Recurrence(Box<crate::linear_attention::Spec>),
    Attention(Box<crate::attention::AttentionSpec>),
}

struct Call<'g> {
    node: &'g Node,
    kernel: Direct,
}

impl<'g> Operator<'g> for Call<'g> {
    fn decode(g: &'g Graph, node: &'g Node) -> Option<Self> {
        if !node.overload.is_empty() || node.has_runtime_artifact() {
            return None;
        }
        let version = g.effective_opset(node)?;
        let kernel = if crate::sample_logits::accepts_graph(g, node) {
            Direct::Sample
        } else if crate::causal_conv::matches(node, version) {
            Direct::Conv(crate::causal_conv::Spec::parse(node, version).ok()?)
        } else if crate::linear_attention::matches(node, version) {
            Direct::Recurrence(Box::new(
                crate::linear_attention::Spec::parse(node, version).ok()?,
            ))
        } else {
            Direct::Attention(Box::new(crate::attention::AttentionSpec::parse(
                node, version,
            )?))
        };
        Some(Self { node, kernel })
    }
}

#[derive(Clone, Copy)]
pub(super) enum Route {
    Source,
    Replay,
}

struct Binding {
    route: Route,
    subgroup: bool,
}

impl KernelSpec for Binding {
    type Op<'g> = Call<'g>;
    type Context = Graph;
    fn admits(&self, call: &Call<'_>, g: &Graph) -> bool {
        if matches!(call.kernel, Direct::Sample) && !self.subgroup {
            return false;
        }
        if matches!(self.route, Route::Source) {
            return true;
        }
        let n = call.node;
        match &call.kernel {
            Direct::Sample => nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, n),
            Direct::Conv(spec) => spec.admits_standard(n, g),
            Direct::Attention(spec) => {
                n.input_values().count() == 3
                    && terminal_shapes(g, n).is_some_and(|(inputs, outputs)| {
                        spec.admits_graph_outputs(&inputs, &outputs)
                    })
            }
            Direct::Recurrence(spec) => terminal_shapes(g, n).is_some_and(|(inputs, outputs)| {
                spec.check_graph_outputs(&inputs, &outputs).is_ok()
            }),
        }
    }
}

type Shapes = Vec<Vec<usize>>;

// Do not suppress gate, mask or layout discovery across live edges. Require
// an independent FP32 boundary, including every declared state result.
fn terminal_shapes(g: &Graph, n: &Node) -> Option<(Shapes, Shapes)> {
    if !n.is_default_domain()
        || !n
            .output_values()
            .all(|id| g.outputs().contains(&id) && g.uses(id).is_empty())
        || !n.input_values().all(|id| g.inputs().contains(&id))
        || !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, n)
        || !recurrence_ports_have_dtype(g, n, |t| t == DataType::Float32)
    {
        return None;
    }
    let inputs = n
        .inputs()
        .iter()
        .map(|id| {
            id.map(|id| logical_shape(g, id))
                .transpose()
                .map(Option::unwrap_or_default)
        })
        .collect::<Result<_>>()
        .ok()?;
    let outputs = n
        .output_values()
        .map(|id| logical_shape(g, id))
        .collect::<Result<_>>()
        .ok()?;
    Some((inputs, outputs))
}

pub(super) fn select(g: &Graph, node: &Node, subgroup: bool, route: Route) -> Option<Operation> {
    if !(node.op_type == nxrt_ir::sample_logits::OP
        || node.op_type == nxrt_ir::linear_attention::READOUT_OP
        || matches!(
            node.op_type.as_str(),
            "Attention" | "LinearAttention" | "CausalConvWithState"
        ))
    {
        return None;
    }
    let selected = select_typed_node(&[Binding { route, subgroup }], g, node, g)?.op;
    Some(Operation::Direct(selected.kernel))
}
