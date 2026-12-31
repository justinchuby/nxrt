//! GDN projects one row through a wide Q8_0 bank and a narrow FP16 or
//! BF16 bank. The standalone ABI binds dense inputs. Move weights, bias
//! and result together when only the second bank has a bias. Restore
//! Q8-first shader order from the wire types at kernel selection.
use super::*;
use crate::packed_matmul::Matrix;
use nxrt_ir::dequantize_packed::{Format, Metadata};
use std::collections::HashSet;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Mixed,crate::drift::DRIFT_DOMAIN,"Q8HalfPair",1,
 inputs [activation,weights_a,weights_b], optional [bias_a,bias_b],
 outputs [out_a,out_b], optional [], attributes []);

impl Mixed {
    fn swap_banks(&mut self) {
        std::mem::swap(&mut self.weights_a, &mut self.weights_b);
        std::mem::swap(&mut self.bias_a, &mut self.bias_b);
        std::mem::swap(&mut self.out_a, &mut self.out_b);
    }
    pub(super) fn q8_first(mut self, g: &Graph) -> Self {
        if g.value(self.weights_b).dtype() == DataType::Uint8 {
            self.swap_banks();
        }
        self
    }
    pub(in crate::drift::graph) fn call(mut self) -> Node {
        if self.bias_a.is_none() && self.bias_b.is_some() {
            self.swap_banks();
        }
        let mut n = self.into_node();
        if self.bias_b.is_none() {
            n.set_inputs(n.inputs()[..3 + usize::from(self.bias_a.is_some())].to_vec());
        }
        n
    }
    pub(in crate::drift::graph) fn matrices(&self, g: &Graph) -> Option<[Matrix; 2]> {
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        let half = g.try_value(self.weights_b)?.dtype();
        if self.out_a == self.out_b
            || !matches!(half, DataType::Float16 | DataType::BFloat16)
            || g.try_value(self.weights_a)?.dtype() != DataType::Uint8
        {
            return None;
        }
        for v in [self.weights_a, self.weights_b] {
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
        }
        for v in [
            Some(self.activation),
            Some(self.out_a),
            Some(self.out_b),
            self.bias_a,
            self.bias_b,
        ]
        .into_iter()
        .flatten()
        {
            if g.try_value(v)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, v).ok()?;
        }
        let x = logical_shape(g, self.activation).ok()?;
        let (&k, prefix) = x.split_last()?;
        if nxrt_ir::checked_numel(prefix) != Some(1)
            || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        {
            return None;
        }
        let width = |v, bias: Option<ValueId>| {
            let shape = logical_shape(g, v).ok()?;
            let (&n, p) = shape.split_last()?;
            if p != prefix || !n.is_multiple_of(4) {
                return None;
            }
            if let Some(b) = bias
                && logical_shape(g, b).ok()? != [n]
            {
                return None;
            }
            Some(n)
        };
        let q = width(self.out_a, self.bias_a)?;
        let h = width(self.out_b, self.bias_b)?;
        let [bytes] = *logical_shape(g, self.weights_a).ok()?.as_slice() else {
            return None;
        };
        if q < 2048 || !(1..=512).contains(&h) || logical_shape(g, self.weights_b).ok()? != [h, k] {
            return None;
        }
        Some([
            Matrix::packed_banks(q, k, Format::Q8_0, [bytes])?,
            Matrix::new(h, k, half).ok()?,
        ])
    }
    pub(in crate::drift::graph) fn absorb_bias(
        &mut self,
        g: &Graph,
        id: NodeId,
        s: &mut selection::Selection<'_>,
        skipped: &mut HashSet<NodeId>,
        enabled: impl FnMut() -> bool,
    ) {
        q8_pair::absorb_pair_bias(
            g,
            id,
            s,
            skipped,
            enabled,
            [
                (&mut self.out_a, &mut self.bias_a),
                (&mut self.out_b, &mut self.bias_b),
            ],
        );
    }
}

pub(super) struct Pair;
impl nxrt_ep_api::registry::KernelSpec for Pair {
    type Op<'g> = Mixed;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Mixed, g: &Graph) -> bool {
        g.try_value(op.weights_b).is_some() && op.q8_first(g).matrices(g).is_some()
    }
}

// Keep the schedule deterministic and leave ambiguous groups to general
// projection planning. Check source metadata against the actual wires
// before dropping it from the private signature.
pub(in crate::drift::graph) fn mixed_pairs(
    g: &Graph,
    order: &[NodeId],
    eligible: impl Fn(NodeId) -> bool,
) -> Vec<(NodeId, NodeId, Mixed)> {
    let mut groups = HashMap::<ValueId, [Vec<_>; 2]>::new();
    for (pos, &id) in order.iter().enumerate() {
        let n = g.node(id);
        if !eligible(id)
            || n.domain() != nxrt_ir::RUNTIME_DOMAIN
            || g.effective_opset(n) != Some(1)
            || !n.overload.is_empty()
            || n.has_runtime_artifact()
            || !crate::packed_matmul::accepts_graph_at(n, g.effective_opset(n).unwrap_or_default())
        {
            continue;
        }
        let ([Some(x), Some(w)], [Some(y)]) = (n.inputs(), n.outputs()) else {
            continue;
        };
        if g.value(*w).producer().is_some()
            || (!selection::observable(g, *y) && g.consumers(*y).is_empty())
        {
            continue;
        }
        let (Ok(input), Ok(output)) = (logical_shape(g, *x), logical_shape(g, *y)) else {
            continue;
        };
        let (Some(&k), Some(&cols)) = (input.last(), output.last()) else {
            continue;
        };
        let index = match n.op_type.as_str() {
            nxrt_ir::packed_matmul::OP
                if cols >= 2048
                    && Metadata::from_node(n)
                        .is_ok_and(|m| m.format() == Format::Q8_0 && m.shape() == [cols, k]) =>
            {
                0
            }
            nxrt_ir::packed_matmul::HALF_OP
                if cols <= 512
                    && nxrt_ir::packed_matmul::half_metadata(n).ok()
                        == Some(([cols, k], g.value(*w).dtype())) =>
            {
                1
            }
            _ => continue,
        };
        groups.entry(*x).or_default()[index].push((pos, *w, *y));
    }
    let mut pairs = Vec::new();
    for (activation, [q, h]) in groups {
        let (&[(a, weights_a, out_a)], &[(b, weights_b, out_b)]) = (q.as_slice(), h.as_slice())
        else {
            continue;
        };
        let op = Mixed {
            activation,
            weights_a,
            weights_b,
            out_a,
            out_b,
            bias_a: None,
            bias_b: None,
        };
        if op.matrices(g).is_some() {
            pairs.push((a.min(b), a.max(b), op));
        }
    }
    pairs.sort_unstable_by_key(|p| p.0);
    pairs
        .into_iter()
        .map(|(a, b, op)| (order[a], order[b], op))
        .collect()
}

pub(crate) struct FuseMixed;
impl OptimizationPass for FuseMixed {
    fn name(&self) -> &str {
        "DriftQ8HalfFusion"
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
            let n = g.node(id);
            let Some(meta) = q8_pair::plain_pair(g, n) else {
                continue;
            };
            let ([Some(x), Some(a), Some(b)], [Some(y), Some(z)]) = (n.inputs(), n.outputs())
            else {
                continue;
            };
            let mut banks = [(*a, *y, meta.banks[0]), (*b, *z, meta.banks[1])];
            if meta.banks[1].1 == DataType::Uint8 {
                banks.swap(0, 1);
            }
            let [
                (weights_a, out_a, (q, DataType::Uint8)),
                (weights_b, out_b, (h, ty)),
            ] = banks
            else {
                continue;
            };
            if ty != g.value(weights_b).dtype()
                || !logical_shape(g, *x).is_ok_and(|s| s.last() == Some(&meta.depth))
                || !logical_shape(g, out_a).is_ok_and(|s| s.last() == Some(&q))
                || !logical_shape(g, out_b).is_ok_and(|s| s.last() == Some(&h))
                || selection.region(id).outputs.len() != 2
            {
                continue;
            }
            let mut op = Mixed {
                activation: *x,
                weights_a,
                weights_b,
                out_a,
                out_b,
                bias_a: None,
                bias_b: None,
            };
            if op.matrices(g).is_none() {
                continue;
            }
            op.absorb_bias(g, id, &mut selection, &mut skipped, || true);
            let call = op.call();
            if call.inputs().iter().all(Option::is_some) {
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
