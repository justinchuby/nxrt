//! Q rows are stored as [group, query-or-gate, channel]. Only the group
//! count and activation are semantic attributes. Derive channel width,
//! storage layout and shader bindings again for every decoded call.
use super::*;
use crate::packed_matmul::Matrix;
use nxrt_ir::dequantize_packed::Format;
use std::collections::HashSet;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Split,crate::drift::DRIFT_DOMAIN,"Q8SplitGate",1,
    inputs [activation,weights], optional [], outputs [out0,out1], optional [],
    attributes [groups:i64="groups"=>0,sigmoid:i64="sigmoid"=>0]);
nxrt_ir::define_operator!(pub(in crate::drift::graph) Qkv,crate::drift::DRIFT_DOMAIN,"Q8QKVGatedProjection",1,
    inputs [activation,weights,weights_a,weights_b], optional [bias_a,bias_b],
    outputs [out0,out1,out_a,out_b], optional [],
    attributes [groups:i64="groups"=>0,sigmoid:i64="sigmoid"=>0]);

pub(in crate::drift::graph) struct Geometry {
    pub matrix: Matrix,
    pub groups: usize,
    pub width: usize,
    pub flat: bool,
}
impl Split {
    pub(in crate::drift::graph) fn geometry(&self, g: &Graph) -> Option<Geometry> {
        let groups = usize::try_from(self.groups).ok()?;
        if groups < 2 || self.out0 == self.out1 || !matches!(self.sigmoid, 0 | 1) {
            return None;
        }
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for id in [self.activation, self.out0, self.out1] {
            if g.try_value(id)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, id).ok()?;
        }
        let w = g.try_value(self.weights)?;
        if w.dtype() != DataType::Uint8 {
            return None;
        }
        layout.select(self.weights, &[nxrt_ir::LayoutConstraint::Contiguous])?;
        let [nxrt_ir::Dim::Static(bytes)] = w.shape() else {
            return None;
        };
        let x = logical_shape(g, self.activation).ok()?;
        let (&k, prefix) = x.split_last()?;
        if nxrt_ir::checked_numel(prefix) != Some(1)
            || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        {
            return None;
        }
        let elements = nxrt_ir::checked_numel(&logical_shape(g, self.out0).ok()?)?;
        let width = elements.checked_div(groups)?;
        if width == 0 || !width.is_multiple_of(4) || !elements.is_multiple_of(groups) {
            return None;
        }
        let columns = elements.checked_mul(2)?;
        i32::try_from(columns).ok()?;
        let matrix = Matrix::packed_banks(columns, k, Format::Q8_0, [*bytes])?;
        let flat = |id| match tensor(g, id).ok()?.shape() {
            [1, 1, 1, c] if c as usize == elements => Some(true),
            [1, 1, h, c] if h as usize == groups && c as usize == width => Some(false),
            _ => None,
        };
        flat(self.out0)?;
        Some(Geometry {
            matrix,
            groups,
            width,
            flat: flat(self.out1)?,
        })
    }
}
impl Qkv {
    pub(in crate::drift::graph) fn compose(q: Split, kv: Q8KvPair) -> Self {
        Self {
            activation: q.activation,
            weights: q.weights,
            out0: q.out0,
            out1: q.out1,
            groups: q.groups,
            sigmoid: q.sigmoid,
            weights_a: kv.weights_a,
            weights_b: kv.weights_b,
            bias_a: kv.bias_a,
            bias_b: kv.bias_b,
            out_a: kv.out_a,
            out_b: kv.out_b,
        }
    }
    pub(in crate::drift::graph) fn parts(&self) -> (Split, Q8KvPair) {
        (
            Split {
                activation: self.activation,
                weights: self.weights,
                out0: self.out0,
                out1: self.out1,
                groups: self.groups,
                sigmoid: self.sigmoid,
            },
            Q8KvPair {
                activation: self.activation,
                weights_a: self.weights_a,
                weights_b: self.weights_b,
                bias_a: self.bias_a,
                bias_b: self.bias_b,
                out_a: self.out_a,
                out_b: self.out_b,
            },
        )
    }
    pub(in crate::drift::graph) fn call(self) -> Node {
        let mut call = self.into_node();
        if self.bias_b.is_none() {
            call.set_inputs(call.inputs()[..4 + usize::from(self.bias_a.is_some())].to_vec());
        }
        call
    }
}

pub(super) struct SplitKernel;
impl nxrt_ep_api::registry::KernelSpec for SplitKernel {
    type Op<'g> = Split;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Split, g: &Graph) -> bool {
        op.geometry(g).is_some()
    }
}
pub(super) struct JointKernel;
impl nxrt_ep_api::registry::KernelSpec for JointKernel {
    type Op<'g> = Qkv;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Qkv, g: &Graph) -> bool {
        let (q, kv) = op.parts();
        ![q.out0, q.out1]
            .iter()
            .any(|v| [kv.out_a, kv.out_b].contains(v))
            && q.geometry(g).is_some()
            && kv.matrix(g).is_some()
    }
}

/// Expose the grouped Q split before generic parallel grouping. Commit
/// only the winning closed projection and its private views.
pub(crate) struct FuseSplit;
impl OptimizationPass for FuseSplit {
    fn name(&self) -> &str {
        "DriftQ8SplitFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g
            .nodes()
            .values()
            .any(|n| n.is_default_domain() && n.op_type == "Slice")
            || !g
                .nodes()
                .values()
                .any(|n| matches!(n.op_type.as_str(), "DequantizePacked" | "PackedMatMul"))
        {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let ProjectionView { view, members } = projection_view(g)?;
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = HashSet::new();
        let mut calls = Vec::new();
        for &id in &order {
            let Some((q, body)) = match_q8_split_gate(&view, view.node(id), &skipped) else {
                continue;
            };
            let proposal = selection::Candidate::new(
                id,
                body.into_iter()
                    .chain(members.get(&id).into_iter().flatten().copied()),
            )
            .publish([q.out0, q.out1]);
            if selection.commit(proposal, &mut skipped, || true) {
                calls.push((id, q.into_node()));
            }
        }
        if !calls.is_empty() {
            *g = selection
                .rewrite_specialized::<emission::private::Kind, _>(
                    [],
                    |_| calls.into_iter(),
                    encoded_parameter,
                )?
                .finish()?
                .into_owned();
        }
        Ok(())
    }
}

/// Neither member can consume the other's output. Selection also checks
/// external readers, later bias producers and the composite schedule.
pub(crate) struct FuseJoint;
impl OptimizationPass for FuseJoint {
    fn name(&self) -> &str {
        "DriftQ8QkvFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g.nodes().values().any(|n| n.op_type == "Q8SplitGate") {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = HashSet::new();
        let mut calls = Vec::new();
        let mut queries = HashMap::new();
        for &id in &order {
            if let Some(Kernel::Split(q)) = select(g, g.node(id)) {
                queries.entry(q.activation).or_insert((id, q));
            }
        }
        let positions = selection.schedule();
        for &id in &order {
            let Some(Kernel::KvPair(kv)) = select(g, g.node(id)) else {
                continue;
            };
            let Some(&(qid, q)) = queries.get(&kv.activation) else {
                continue;
            };
            let (anchor, other) = if positions[&qid] < positions[&id] {
                (qid, id)
            } else {
                (id, qid)
            };
            let call = Qkv::compose(q, kv).call();
            if call.inputs().iter().any(Option::is_none)
                || [q.out0, q.out1, kv.out_a, kv.out_b]
                    .iter()
                    .any(|&v| !selection.exposed(v) && g.consumers(v).is_empty())
            {
                continue;
            }
            if selection.commit(
                selection::Candidate::new(anchor, [other]).publish(g.node(other).output_values()),
                &mut skipped,
                || true,
            ) {
                calls.push((anchor, call));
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
