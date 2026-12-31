//! Two independent Q8_0 row projections. Each bias belongs to its output,
//! regardless of the order in which the source graph exposes its results.
use super::*;
use crate::packed_matmul::Matrix;
use nxrt_ir::dequantize_packed::Format;
use std::collections::HashSet;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Q8KvPair,crate::drift::DRIFT_DOMAIN,"Q8ProjectionPair",1,
    inputs [activation,weights_a,weights_b], optional [bias_a,bias_b], outputs [out_a,out_b], optional [], attributes []);

pub(super) fn absorb_pair_bias(
    g: &Graph,
    id: NodeId,
    selection: &mut selection::Selection<'_>,
    skipped: &mut HashSet<NodeId>,
    mut enabled: impl FnMut() -> bool,
    ports: [(&mut ValueId, &mut Option<ValueId>); 2],
) {
    for (output, slot) in ports {
        if !selection.private_edge(*output) {
            continue;
        }
        let [add] = *g.consumers(*output).as_slice() else {
            continue;
        };
        let node = g.node(add);
        if !node.is_default_domain()
            || node.op_type != "Add"
            || !node.attributes.is_empty()
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || g.effective_opset(node).unwrap_or(0) < 7
        {
            continue;
        }
        let ([Some(a), Some(b)], [Some(y)]) = (node.inputs(), node.outputs()) else {
            continue;
        };
        let bias = if *a == *output { *b } else { *a };
        // Selection checks when an external producer is ready. An
        // internal product cannot also be an input to this call.
        let Ok(shape) = logical_shape(g, *output) else {
            continue;
        };
        let Some(&width) = shape.last() else {
            continue;
        };
        if g.value(bias)
            .producer()
            .is_some_and(|p| selection.region(id).body.contains(&p))
            || (!selection.exposed(*y) && g.consumers(*y).is_empty())
            || g.value(bias).dtype() != DataType::Float32
            || g.value(*y).dtype() != DataType::Float32
            || !logical_shape(g, *y).is_ok_and(|target| target == shape)
            || !logical_shape(g, bias).is_ok_and(|dims| dims == [width])
            || nxrt_optimizer::layout::LayoutAnalysis::new(g)
                .select(bias, &[nxrt_ir::LayoutConstraint::Contiguous])
                .is_none()
        {
            continue;
        }
        if selection.upgrade(
            selection::Candidate::new(id, [add]).publish([*y]),
            skipped,
            &mut enabled,
        ) {
            *slot = Some(bias);
            *output = *y;
        }
    }
}
pub(super) fn plain_pair(g: &Graph, n: &Node) -> Option<nxrt_ir::packed_matmul::ParallelMetadata> {
    if n.domain() != nxrt_ir::RUNTIME_DOMAIN
        || n.op_type != nxrt_ir::packed_matmul::PARALLEL_OP
        || g.effective_opset(n) != Some(1)
        || !n.overload.is_empty()
        || n.has_runtime_artifact()
        || n.attributes
            .keys()
            .any(|key| !matches!(key.as_str(), "depth" | "widths" | "weight_dtypes"))
    {
        return None;
    }
    let meta = nxrt_ir::packed_matmul::parallel_metadata(n).ok()?;
    (meta.stage.is_none() && meta.banks.len() == 2).then_some(meta)
}
impl Q8KvPair {
    pub(in crate::drift::graph) fn call(self) -> Node {
        let mut call = self.into_node();
        let len = 3 + usize::from(self.bias_a.is_some()) + usize::from(self.bias_b.is_some());
        call.set_inputs(call.inputs()[..len].to_vec());
        call
    }

    pub(in crate::drift::graph) fn matrix(&self, g: &Graph) -> Option<Matrix> {
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for id in [
            Some(self.activation),
            Some(self.out_a),
            Some(self.out_b),
            self.bias_a,
            self.bias_b,
        ]
        .into_iter()
        .flatten()
        {
            if g.try_value(id)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, id).ok()?;
        }
        let x = logical_shape(g, self.activation).ok()?;
        let (&k, prefix) = x.split_last()?;
        let a = logical_shape(g, self.out_a).ok()?;
        let (&n, out_prefix) = a.split_last()?;
        if self.out_a == self.out_b
            || prefix != out_prefix
            || nxrt_ir::checked_numel(prefix) != Some(1)
            || logical_shape(g, self.out_b).ok()? != a
            || n > 1024
            || !n.is_multiple_of(4)
            || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        {
            return None;
        }
        for id in [self.bias_a, self.bias_b].into_iter().flatten() {
            if logical_shape(g, id).ok()? != [n] {
                return None;
            }
        }
        let bytes = |id| {
            let w = g.try_value(id)?;
            if w.dtype() != DataType::Uint8 {
                return None;
            }
            layout.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            let [nxrt_ir::Dim::Static(b)] = w.shape() else {
                return None;
            };
            Some(*b)
        };
        Matrix::packed_banks(
            n,
            k,
            Format::Q8_0,
            [bytes(self.weights_a)?, bytes(self.weights_b)?],
        )
    }

    pub(in crate::drift::graph) fn absorb_bias(
        &mut self,
        g: &Graph,
        id: NodeId,
        selection: &mut selection::Selection<'_>,
        skipped: &mut HashSet<NodeId>,
        enabled: impl FnMut() -> bool,
    ) {
        absorb_pair_bias(
            g,
            id,
            selection,
            skipped,
            enabled,
            [
                (&mut self.out_a, &mut self.bias_a),
                (&mut self.out_b, &mut self.bias_b),
            ],
        );
        // Keep the standalone ABI dense even for a single second-bank bias.
        if self.bias_a.is_none() && self.bias_b.is_some() {
            std::mem::swap(&mut self.weights_a, &mut self.weights_b);
            std::mem::swap(&mut self.bias_a, &mut self.bias_b);
            std::mem::swap(&mut self.out_a, &mut self.out_b);
        }
    }

    fn parallel(g: &Graph, n: &Node) -> Option<Self> {
        let meta = plain_pair(g, n)?;
        let [(a, DataType::Uint8), (b, DataType::Uint8)] = *meta.banks.as_slice() else {
            return None;
        };
        let ([Some(x), Some(wa), Some(wb)], [Some(oa), Some(ob)]) = (n.inputs(), n.outputs())
        else {
            return None;
        };
        if a != b
            || wa == wb
            || logical_shape(g, *x).ok()?.last() != Some(&meta.depth)
            || logical_shape(g, *oa).ok()?.last() != Some(&a)
        {
            return None;
        }
        let op = Self {
            activation: *x,
            weights_a: *wa,
            weights_b: *wb,
            bias_a: None,
            bias_b: None,
            out_a: *oa,
            out_b: *ob,
        };
        op.matrix(g)?;
        Some(op)
    }
}
pub(super) struct Pair;
impl nxrt_ep_api::registry::KernelSpec for Pair {
    type Op<'g> = Q8KvPair;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Q8KvPair, g: &Graph) -> bool {
        op.matrix(g).is_some()
    }
}

/// Specialize an existing parallel group after the generic pass has chosen
/// its banks. Never split a larger group or a retained dependent stage.
pub(crate) struct FuseQ8Pair;
impl OptimizationPass for FuseQ8Pair {
    fn name(&self) -> &str {
        "DriftQ8PairFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g
            .nodes()
            .values()
            .any(|n| n.op_type == nxrt_ir::packed_matmul::PARALLEL_OP)
        {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = HashSet::new();
        let mut calls = Vec::new();
        for &id in &order {
            let Some(mut pair) = Q8KvPair::parallel(g, g.node(id)) else {
                continue;
            };
            if selection.region(id).outputs.len() != 2 {
                continue;
            }
            pair.absorb_bias(g, id, &mut selection, &mut skipped, || true);
            let call = pair.call();
            if unique_inputs(&call) {
                calls.push((id, call));
            }
        }
        if !calls.is_empty() {
            *g = selection
                .rewrite_mixed::<emission::private::Kind, _>([], |_| calls.into_iter())?
                .finish()?
                .into_owned();
        }
        Ok(())
    }
}

#[test]
fn bias_selection_respects_producer_order_and_live_raw_results() {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([1, 512]));
    let [a, b] = [(); 2].map(|()| g.create_value(DataType::Uint8, static_shape([16 * 34 * 16])));
    let [k, v, y] = [(); 3].map(|()| g.create_value(DataType::Float32, static_shape([1, 16])));
    let [c, d, bias] = [(); 3].map(|()| g.create_value(DataType::Float32, static_shape([16])));
    for input in [x, a, b, c, d] {
        g.add_input(input);
    }
    let mut parallel = Node::new(
        NodeId(0),
        nxrt_ir::packed_matmul::PARALLEL_OP,
        vec![Some(x), Some(a), Some(b)],
        vec![k, v],
    );
    parallel.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    parallel
        .attributes
        .insert("depth".into(), Attribute::Int(512));
    parallel
        .attributes
        .insert("widths".into(), Attribute::Ints(vec![16, 16]));
    parallel.attributes.insert(
        "weight_dtypes".into(),
        Attribute::Ints(vec![DataType::Uint8 as i64; 2]),
    );
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(c), Some(d)],
        vec![bias],
    ));
    g.insert_node(parallel);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(bias), Some(v)],
        vec![y],
    ));
    g.add_output(y);
    g.add_output(k);
    let [before, id, after] = [bias, k, y].map(|v| g.value(v).producer().unwrap());
    let check = |g: &Graph, order: [NodeId; 3]| {
        let mut selection = selection::Selection::new(g, &order);
        let mut op = Q8KvPair::parallel(g, g.node(id)).unwrap();
        op.absorb_bias(g, id, &mut selection, &mut HashSet::new(), || true);
        (op.bias_a, op.out_a, op.out_b)
    };
    assert_eq!(check(&g, [before, id, after]), (Some(bias), y, k));
    assert_eq!(check(&g, [id, before, after]), (None, k, v));
    g.add_output(v);
    assert_eq!(check(&g, [before, id, after]), (None, k, v));
}
