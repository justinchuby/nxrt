use std::{
    collections::HashSet,
    sync::{Arc, LazyLock},
};

use nxrt_ep_api::{EpError, Result};
use nxrt_ir::{
    DataType, Graph, Node, TensorLayout, ValueId,
    graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext},
    pattern::{BoundaryPolicy, MatchBudgetScope, MatchOptions, MatchSession, Pattern},
};

use crate::{attention, pointwise};

const DOMAIN: &str = "pkg.nxrt._private.amdgpu";
const OP: &str = "AttentionF16Cache";

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        r"
    (q, k, v, pk, pv) => {
        kh = Cast(k)
        vh = Cast(v)
        kf = Cast(kh)
        vf = Cast(vh)
        pkf = Cast(pk)
        pvf = Cast(pv)
        y, nkf, nvf = Attention(q, kf, vf, None, pkf, pvf)
        nk = Cast(nkf)
        nv = Cast(nvf)
        return y, nk, nv
    }",
    )
    .expect("AMD FP16 cache Attention pattern must compile")
});

#[derive(Clone, Copy, PartialEq, Eq)]
struct Slots {
    inputs: [Option<ValueId>; 6],
    outputs: [ValueId; 3],
}

struct Proof {
    slots: Slots,
    spec: attention::Spec,
}

fn unsupported(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU {OP}: {reason}"))
}

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == OP
}

fn check_slots(graph: &Graph, slots: Slots, spec: &attention::Spec) -> Result<()> {
    let shapes = slots.inputs.map(|id| {
        id.map(|id| graph.value(id).shape().to_vec())
            .unwrap_or_default()
    });
    let dtypes = slots.inputs.map(|id| {
        id.map(|id| graph.value(id).dtype())
            .unwrap_or(DataType::Undefined)
    });
    let layouts = slots.inputs.map(|id| {
        id.map(|id| graph.value(id).layout.clone())
            .unwrap_or_default()
    });
    spec.supports_storage(&shapes, &dtypes, &layouts, attention::Cache::Float16)?;
    spec.supports_known_outputs(&shapes, slots.outputs.map(|id| graph.value(id).shape()))?;
    for (id, (dtype, rank)) in slots.outputs.into_iter().zip([
        (DataType::Float32, 3),
        (DataType::Float16, 4),
        (DataType::Float16, 4),
    ]) {
        let out = graph.value(id);
        if out.dtype() != dtype || out.shape().len() != rank || !dense(out.shape(), &out.layout) {
            return Err(unsupported(format!(
                "bind dense {dtype:?} rank-{rank} output, got {:?} {:?} {:?}",
                out.dtype(),
                out.shape(),
                out.layout
            )));
        }
    }
    Ok(())
}

fn dense(shape: &[nxrt_ir::Dim], layout: &TensorLayout) -> bool {
    layout.strides.is_none()
        || nxrt_ir::as_static_shape(shape).is_some_and(|shape| layout.is_contiguous(&shape))
}

fn plain_cast(graph: &Graph, from: ValueId, to: ValueId, src: DataType, dst: DataType) -> bool {
    let input = graph.value(from);
    let output = graph.value(to);
    let Some(node) = output.producer().map(|id| graph.node(id)) else {
        return false;
    };
    input.dtype() == src
        && output.dtype() == dst
        && input.shape().len() == output.shape().len()
        // Cast preserves extents even if the ORT callback uses different
        // symbolic names for its private input and public output.
        && input.shape().iter().zip(output.shape()).all(|(a, b)| {
            a.as_static().zip(b.as_static()).is_none_or(|(a, b)| a == b)
        })
        && dense(input.shape(), &input.layout)
        && dense(output.shape(), &output.layout)
        && matches!(
            pointwise::Op::parse(node, graph.effective_opset(node).unwrap_or(0)),
            Ok(pointwise::Op::Cast(target)) if target == dst
        )
}

pub(crate) struct Fuse;
impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-f16-cache-attention"
    }

    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        // Only the strict adapter can bind and retain graph-owned proof.
        Ok(())
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        let session = MatchSession::new(graph)?;
        let mut claimed = HashSet::new();
        let mut replacements = Vec::new();
        for matched in session.find_matches(
            &PATTERN,
            MatchOptions {
                boundary: BoundaryPolicy::OrtBoundary,
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )? {
            if matched.nodes().iter().any(|id| {
                let node = graph.node(*id);
                claimed.contains(id) || node.has_runtime_artifact() || !node.overload.is_empty()
            }) {
                continue;
            }
            let capture = |name| {
                matched
                    .value(name)
                    .map(|v| v.expect("fixed Attention pattern slot").id())
            };
            let (q, k, v, pk, pv) = (
                capture("q")?,
                capture("k")?,
                capture("v")?,
                capture("pk")?,
                capture("pv")?,
            );
            let (kh, vh, kf, vf) = (
                capture("kh")?,
                capture("vh")?,
                capture("kf")?,
                capture("vf")?,
            );
            let (pkf, pvf, nkf, nvf) = (
                capture("pkf")?,
                capture("pvf")?,
                capture("nkf")?,
                capture("nvf")?,
            );
            let (y, nk, nv) = (capture("y")?, capture("nk")?, capture("nv")?);
            use DataType::{Float16 as Half, Float32 as Float};
            if ![
                (k, kh, Float, Half),
                (v, vh, Float, Half),
                (kh, kf, Half, Float),
                (vh, vf, Half, Float),
                (pk, pkf, Half, Float),
                (pv, pvf, Half, Float),
                (nkf, nk, Float, Half),
                (nvf, nv, Float, Half),
            ]
            .into_iter()
            .all(|(from, to, src, dst)| plain_cast(graph, from, to, src, dst))
            {
                continue;
            }
            let attention = graph.node(
                graph
                    .value(y)
                    .producer()
                    .expect("pattern Attention producer"),
            );
            let Ok(spec) =
                attention::Spec::parse(attention, graph.effective_opset(attention).unwrap_or(0))
            else {
                continue;
            };
            let slots = Slots {
                inputs: [Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
                outputs: [y, nk, nv],
            };
            if check_slots(graph, slots, &spec).is_err() {
                continue;
            }
            let mut replacement = Node::new(
                attention.id(),
                OP,
                slots.inputs.to_vec(),
                slots.outputs.to_vec(),
            );
            replacement.name = attention.name.clone();
            replacement.set_domain(DOMAIN);
            replacement.version = Some(1);
            replacement.set_required_runtime_artifact(Arc::new(Proof { slots, spec }));
            claimed.extend(matched.nodes().iter().copied());
            replacements.push(ClosedReplacement {
                source_nodes: matched.nodes().to_vec(),
                replacement,
            });
        }
        Ok(replacements)
    }
}

pub(crate) fn check_node(graph: &Graph, node: &Node, opset: u64) -> Result<attention::Spec> {
    let ([Some(q), Some(k), Some(v), None, Some(pk), Some(pv)], [Some(y), Some(nk), Some(nv)]) =
        (node.inputs(), node.outputs())
    else {
        return Err(unsupported(
            "compile the original causal Attention and closed cache Cast region",
        ));
    };
    let slots = Slots {
        inputs: [Some(*q), Some(*k), Some(*v), None, Some(*pk), Some(*pv)],
        outputs: [*y, *nk, *nv],
    };
    let Some(proof) = node
        .runtime_artifact::<Proof>()
        .filter(|proof| proof.slots == slots)
        .filter(|_| {
            matches(node)
                && opset == 1
                && node.overload.is_empty()
                && node.attributes.is_empty()
                && graph.owns_required_runtime_artifact(node)
        })
    else {
        return Err(unsupported(
            "missing graph-owned proof for the ordered cache region; compile the original ONNX graph",
        ));
    };
    check_slots(graph, slots, &proof.spec)?;
    Ok(proof.spec.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, Dim, NodeId};

    fn cast(graph: &mut Graph, input: ValueId, dtype: DataType) -> ValueId {
        let output = graph.create_value(dtype, graph.value(input).shape().to_vec());
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        node.attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        graph.insert_node(node);
        output
    }

    fn region() -> (Graph, NodeId, ValueId, ValueId) {
        use DataType::{Float16 as Half, Float32 as Float};
        let mut graph = Graph::new();
        graph.set_opset_import("", crate::ONNX_OPSET);
        let s = Dim::Symbolic(graph.intern_symbol("s"));
        let p = Dim::Symbolic(graph.intern_symbol("p"));
        let t = Dim::Symbolic(graph.intern_symbol("t"));
        let q = graph.create_value(Float, vec![2.into(), s, 9.into()]);
        let k = graph.create_value(Float, vec![2.into(), s, 3.into()]);
        let v = graph.create_value(Float, vec![2.into(), s, 5.into()]);
        let pk = graph.create_value(Half, vec![2.into(), 1.into(), p, 3.into()]);
        let pv = graph.create_value(Half, vec![2.into(), 1.into(), p, 5.into()]);
        graph.set_inputs(vec![q, k, v, pk, pv]);
        let kh = cast(&mut graph, k, Half);
        let kf = cast(&mut graph, kh, Float);
        let vh = cast(&mut graph, v, Half);
        let vf = cast(&mut graph, vh, Float);
        let pkf = cast(&mut graph, pk, Float);
        let pvf = cast(&mut graph, pv, Float);
        let y = graph.create_value(Float, vec![2.into(), s, 15.into()]);
        let nkf = graph.create_value(Float, vec![2.into(), 1.into(), t, 3.into()]);
        let nvf = graph.create_value(Float, vec![2.into(), 1.into(), t, 5.into()]);
        let mut n = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(kf), Some(vf), None, Some(pkf), Some(pvf)],
            vec![y, nkf, nvf],
        );
        n.attributes.extend([
            ("is_causal".into(), Attribute::Int(1)),
            ("q_num_heads".into(), Attribute::Int(3)),
            ("kv_num_heads".into(), Attribute::Int(1)),
        ]);
        let attention = graph.insert_node(n);
        let nk = cast(&mut graph, nkf, Half);
        let nv = cast(&mut graph, nvf, Half);
        graph.set_outputs(vec![y, nk, nv]);
        graph.validate().unwrap();
        (graph, attention, kh, nkf)
    }

    #[test]
    fn cache_attention_fold_preserves_existing_output_ids_and_proves_ordered_operands() {
        let (graph, _, _, _) = region();
        let replacements = Fuse.closed_replacements(&graph).unwrap();
        let [one] = replacements.as_slice() else {
            panic!("expected exactly one cache fold");
        };
        assert_eq!(one.source_nodes.len(), 9);
        assert_eq!(
            one.replacement.input_values().collect::<Vec<_>>(),
            graph.inputs()
        );
        assert_eq!(
            one.replacement.output_values().collect::<Vec<_>>(),
            graph.outputs()
        );
        assert!(
            check_node(&graph, &one.replacement, 1).is_err(),
            "proof must bind to the installed graph, not a detached replacement"
        );
    }

    #[test]
    fn cache_attention_declines_escape_wrong_cast_and_mask() {
        let (graph, attention, kh, nkf) = region();
        for id in [kh, nkf] {
            let mut observed = graph.clone();
            let shape = observed.create_value(
                DataType::Int64,
                vec![observed.value(id).shape().len().into()],
            );
            observed.insert_node(Node::new(NodeId(0), "Shape", vec![Some(id)], vec![shape]));
            observed.insert_output(observed.outputs().len(), shape);
            assert!(Fuse.closed_replacements(&observed).unwrap().is_empty());
        }
        let mut invalid = graph.clone();
        let producer = graph.value(kh).producer().unwrap();
        invalid
            .node_mut(producer)
            .attributes_mut()
            .insert("saturate".into(), Attribute::Int(0));
        assert!(Fuse.closed_replacements(&invalid).unwrap().is_empty());
        let mut masked = graph.clone();
        let mask = masked.create_value(DataType::Bool, vec![1.into()]);
        masked.insert_input(masked.inputs().len(), mask);
        let mut inputs = masked.node(attention).inputs().to_vec();
        inputs[3] = Some(mask);
        masked.set_node_inputs(attention, inputs);
        assert!(Fuse.closed_replacements(&masked).unwrap().is_empty());

        let mut bad_output = graph.clone();
        let y = bad_output.outputs()[0];
        let mut shape = bad_output.value(y).shape().to_vec();
        shape[2] = 14.into();
        bad_output.value_mut(y).set_shape(shape);
        assert!(Fuse.closed_replacements(&bad_output).unwrap().is_empty());
    }

    #[test]
    fn cache_attention_preserves_public_extent_when_callback_symbols_differ() {
        let (mut graph, _, _, nkf) = region();
        let public = graph.outputs()[1];
        let symbol = graph.intern_symbol("independently_named_present");
        let mut shape = graph.value(public).shape().to_vec();
        shape[2] = Dim::Symbolic(symbol);
        graph.value_mut(public).set_shape(shape);
        let replacements = Fuse.closed_replacements(&graph).unwrap();
        assert_eq!(replacements.len(), 1);
        assert_eq!(replacements[0].replacement.outputs()[1], Some(public));
        assert_eq!(graph.value(public).shape()[2], Dim::Symbolic(symbol));

        let mut bad = graph;
        let mut shape = bad.value(nkf).shape().to_vec();
        shape[3] = 4.into();
        bad.value_mut(nkf).set_shape(shape);
        assert!(Fuse.closed_replacements(&bad).unwrap().is_empty());
    }
}
