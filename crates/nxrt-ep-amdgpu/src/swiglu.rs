use std::sync::LazyLock;

#[cfg(test)]
use nxrt_ir::Attribute;
use nxrt_ir::graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext};
use nxrt_ir::pattern::Pattern;
use nxrt_ir::{Graph, Node, ValueId};

use crate::fp32_pair;

use crate::closed::DOMAIN;
pub(crate) const OP: &str = "SwishMul";
#[cfg(target_os = "linux")]
pub(crate) const SOURCE: &str = concat!(include_str!("swiglu.hip"), "\0");

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(nxrt_optimizer::recognition::SWIGLU_EXPRESSION)
        .expect("AMD SwishMul region pattern must compile")
});

pub(crate) struct Fuse;

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-swish-mul"
    }

    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        // The strict Device adapter owns validation and binding of the proposal.
        Ok(())
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        crate::closed::select(graph, &PATTERN, |matched| {
            if matched.nodes().iter().any(|id| {
                let node = graph.node(*id);
                !node.overload.is_empty()
                    || graph.effective_opset(node) != Some(crate::ONNX_OPSET)
                    || match node.op_type.as_str() {
                        "Swish" => nxrt_optimizer::expression::swish_alpha(node) != Some(1.0),
                        _ => !node.attributes.is_empty(),
                    }
            }) {
                return Ok(None);
            }
            let capture = |name| {
                matched.value(name).map(|value| {
                    value
                        .expect("fixed SwishMul pattern captures every slot")
                        .id()
                })
            };
            let (gate, up, activated, y) = (
                capture("x")?,
                capture("up")?,
                capture("gate")?,
                capture("out")?,
            );
            if (!graph.value(y).is_graph_output() && graph.uses(y).is_empty())
                || !check_metadata(graph, [gate, up, activated, y])
            {
                return Ok(None);
            }
            let mut replacement = SwishCall { gate, up, y }.into_node();
            replacement.set_id(
                graph
                    .value(y)
                    .producer()
                    .expect("matched product has a producer"),
            );
            Ok(Some(replacement))
        })
    }
}

fn check_metadata<const N: usize>(graph: &Graph, operands: [ValueId; N]) -> bool {
    let Some((&gate, others)) = operands.split_first() else {
        return false;
    };
    others
        .iter()
        .all(|&id| fp32_pair::check_values(OP, graph.value(gate), graph.value(id)).is_ok())
}

nxrt_ir::define_operator!(pub(crate) SwishCall, DOMAIN, OP,1,
    inputs [gate,up],optional [],outputs [y],optional [],attributes []);

struct DenseSwish;
impl nxrt_ep_api::registry::KernelSpec for DenseSwish {
    type Op<'g> = SwishCall;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &SwishCall, g: &Graph) -> bool {
        op.y != op.gate && op.y != op.up && check_metadata(g, [op.gate, op.up, op.y])
    }
}

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == OP
}

pub(crate) fn replay_family(node: &Node) -> bool {
    matches(node) || (node.is_default_domain() && node.op_type == "SwiGLU")
}

pub(crate) fn check_node(graph: &Graph, node: &Node, opset: u64) -> Result<(), &'static str> {
    if opset != 1
        || graph.opset_import(DOMAIN) != Some(1)
        || !graph
            .try_node(node.id())
            .is_some_and(|live| std::ptr::eq(live, node))
        || nxrt_ep_api::registry::select_typed_node(&[DenseSwish], graph, node, graph).is_none()
    {
        return Err(
            "bind a graph-owned revision 1 SwishMul with equal dense FP32 gate, up and result tensors",
        );
    }
    Ok(())
}

// Compilation binds the actual request, which can outlive a graph rewrite.
// Ordered operands are execution facts and must be checked even if both
// graph revisions independently decode as valid SwishMul calls.
pub(crate) fn bind_replay(
    graph: &Graph,
    node: &Node,
    opset: u64,
    inputs: &[Option<ValueId>],
) -> Result<usize, &'static str> {
    if node.inputs() != inputs {
        return Err("SwishMul ordered slots changed after planning; rebuild the replay binding");
    }
    replay_width(graph, node, opset)
}

pub(crate) fn replay_width(graph: &Graph, node: &Node, opset: u64) -> Result<usize, &'static str> {
    let ([Some(gate), Some(up)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return Err("bind certified gate, multiplier and result");
    };
    if matches(node) {
        check_node(graph, node, opset)?;
    } else {
        if opset != crate::ONNX_OPSET || !nxrt_ir::standard_math::is_unit_swiglu(graph, node) {
            return Err("bind standard opset-29 SwiGLU with unit alpha and ordered gate/up inputs");
        }
        if !check_metadata(graph, [*gate, *up, *y]) {
            return Err("bind equally shaped dense FP32 gate, up and result tensors to SwiGLU");
        }
    }
    if gate == up
        || [gate, up].iter().any(|id| {
            graph.inputs().contains(id)
                || graph.outputs().contains(id)
                || graph.value(**id).producer().is_none()
        })
        || graph.outputs().contains(y)
        || graph.uses(*y).is_empty()
    {
        return Err(
            "retained SwishMul requires distinct ordered scratch operands and a live private result",
        );
    }
    graph
        .value(*gate)
        .shape()
        .last()
        .and_then(|dim| dim.as_static())
        .filter(|&width| width > 0)
        .ok_or("bind a positive compile-known retained SwishMul width")
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Dim, NodeId};

    fn fixture(reverse: bool, alpha: Option<f32>, bad_shape: bool, escape: bool) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let s = Dim::Symbolic(graph.intern_symbol("s"));
        let shape = vec![1.into(), s, 9.into()];
        let gate = graph.create_value(DataType::Float32, shape.clone());
        let up = graph.create_value(
            DataType::Float32,
            if bad_shape {
                vec![9.into()]
            } else {
                shape.clone()
            },
        );
        let act = graph.create_value(DataType::Float32, shape.clone());
        let y = graph.create_value(DataType::Float32, shape);
        graph.set_inputs(vec![gate, up]);
        graph.set_outputs(if escape { vec![y, act] } else { vec![y] });
        let mut swish = Node::new(NodeId(0), "Swish", vec![Some(gate)], vec![act]);
        if let Some(alpha) = alpha {
            swish
                .attributes
                .insert("alpha".into(), Attribute::Float(alpha));
        }
        graph.insert_node(swish);
        let inputs = if reverse { [up, act] } else { [act, up] };
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            inputs.map(Some).to_vec(),
            vec![y],
        ));
        graph
    }

    #[test]
    fn retained_swiglu_rejects_swapping_the_proved_operands() {
        let mut graph = fixture(true, None, false, false);
        let [gate, up] = [graph.inputs()[0], graph.inputs()[1]];
        let product = graph.outputs()[0];
        let shape = graph.value(gate).shape().to_vec();
        let [a, b, observed] =
            std::array::from_fn(|_| graph.create_value(DataType::Float32, shape.clone()));
        graph.set_inputs(vec![a, b]);
        graph.set_outputs(vec![observed]);
        for (src, dst) in [(a, gate), (b, up), (product, observed)] {
            graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(src)], vec![dst]));
        }
        let [proposal] = Fuse
            .closed_replacements(&graph)
            .unwrap()
            .try_into()
            .ok()
            .unwrap();
        let id = proposal.replacement.id();
        graph.ensure_opset_import(DOMAIN, 1);
        graph.replace_node(id, proposal.replacement);
        for source in proposal
            .source_nodes
            .into_iter()
            .filter(|source| *source != id)
        {
            graph.remove_node(source);
        }
        assert!(replay_family(graph.node(id)));
        assert_eq!(replay_width(&graph, graph.node(id), 1), Ok(9));
        let bindings = graph.node(id).inputs().to_vec();
        assert_eq!(bind_replay(&graph, graph.node(id), 1, &bindings), Ok(9));
        graph.set_node_inputs(id, vec![Some(up), Some(gate)]);
        assert!(
            bind_replay(&graph, graph.node(id), 1, &bindings)
                .unwrap_err()
                .contains("ordered slots")
        );
    }

    #[test]
    fn native_swiglu_is_not_a_multi_node_replacement() {
        // A single standard op is handled directly by replay_width. The
        // closed-region adapter requires at least two source nodes.
        let mut graph = fixture(false, None, false, false);
        let id = graph.value(graph.outputs()[0]).producer().unwrap();
        let activation = graph
            .value(graph.node(id).inputs()[0].unwrap())
            .producer()
            .unwrap();
        graph.set_node_inputs(id, graph.inputs().iter().copied().map(Some).collect());
        graph.remove_node(activation);
        graph.node_mut(id).set_op_type("SwiGLU");
        assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
    }

    #[test]
    fn retained_native_swiglu_admits_ordered_private_scratch_without_rewriting() {
        let mut graph = fixture(false, None, false, false);
        let id = graph.value(graph.outputs()[0]).producer().unwrap();
        let activation = graph
            .value(graph.node(id).inputs()[0].unwrap())
            .producer()
            .unwrap();
        let [gate_input, up_input] = <[ValueId; 2]>::try_from(graph.inputs()).unwrap();
        let [gate, up] = [gate_input, up_input].map(|input| {
            let value = graph.create_value(DataType::Float32, graph.value(input).shape().to_vec());
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(input)],
                vec![value],
            ));
            value
        });
        graph.set_node_inputs(id, vec![Some(gate), Some(up)]);
        graph.remove_node(activation);
        graph.node_mut(id).set_op_type("SwiGLU");
        let result = graph.outputs()[0];
        let consumer = graph.create_value(DataType::Float32, graph.value(result).shape().to_vec());
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(result)],
            vec![consumer],
        ));
        graph.set_outputs(vec![consumer]);
        assert_eq!(replay_width(&graph, graph.node(id), 29), Ok(9));
        assert!(replay_width(&graph, graph.node(id), 28).is_err());
        let mut scaled = graph.clone();
        scaled
            .node_mut(id)
            .attributes_mut()
            .insert("alpha".into(), Attribute::Float(0.5));
        assert!(
            replay_width(&scaled, scaled.node(id), 29)
                .unwrap_err()
                .contains("unit alpha")
        );
        let mut public = graph.clone();
        public.add_output(result);
        assert!(replay_width(&public, public.node(id), 29).is_err());
        graph.set_node_inputs(id, vec![Some(gate), Some(gate)]);
        assert!(replay_width(&graph, graph.node(id), 29).is_err());
    }

    #[test]
    fn both_operand_orders_require_closed_default_alpha_and_equal_shapes() {
        for (reverse, alpha) in [(false, None), (true, Some(1.0))] {
            let graph = fixture(reverse, alpha, false, false);
            #[cfg(feature = "fusion-ablation")]
            crate::closed::check_ablation(&graph, crate::fusion::Rules::AmdgpuFuseSwishMul, 1);
            let [proposal] = Fuse
                .closed_replacements(&graph)
                .unwrap()
                .try_into()
                .ok()
                .unwrap();
            assert_eq!(
                proposal.replacement.input_values().collect::<Vec<_>>(),
                graph.inputs()
            );
            assert_eq!(
                proposal.replacement.output_values().collect::<Vec<_>>(),
                graph.outputs()
            );
            assert_eq!(proposal.source_nodes.len(), 2);
            assert!(check_node(&graph, &proposal.replacement, 1).is_err());
            let mut graph = graph;
            let id = proposal.replacement.id();
            graph.ensure_opset_import(DOMAIN, 1);
            graph.replace_node(id, proposal.replacement);
            for source in proposal.source_nodes.into_iter().filter(|&v| v != id) {
                graph.remove_node(source);
            }
            graph.validate().unwrap();
            let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
            drop(graph);
            let mut loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            let id = loaded.value(loaded.outputs()[0]).producer().unwrap();
            let n = loaded.node(id);
            assert_eq!(n.input_values().collect::<Vec<_>>(), loaded.inputs());
            assert!(!n.has_runtime_artifact());
            check_node(&loaded, n, 1).unwrap();
            assert!(check_node(&loaded, n, 2).is_err());
            loaded
                .node_mut(id)
                .attributes_mut()
                .insert("alpha".into(), Attribute::Float(0.25));
            assert!(check_node(&loaded, loaded.node(id), 1).is_err());
        }
        for graph in [
            fixture(false, Some(2.0), false, false),
            fixture(false, Some(f32::NAN), false, false),
            fixture(false, None, true, false),
            fixture(false, None, false, true),
        ] {
            assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
        }
    }
}
