//! The gate and up banks have the same GGUF encoding and logical [N,K]
//! shape. K is the final activation dimension and N is the output width.
//! Router scores and the sigmoid scalar use the ProjectionPair contract.
use super::*;
use crate::packed_matmul::Matrix;
use nxrt_ir::dequantize_packed::Format;
use std::collections::HashSet;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Packed,crate::drift::DRIFT_DOMAIN,"PackedSwiGLU",1,
    inputs [activation,gate_weights,up_weights], optional [], outputs [output], optional [],
    attributes [bits:i64="bits"=>0]);

nxrt_ir::define_operator!(pub(in crate::drift::graph) Routed,crate::drift::DRIFT_DOMAIN,"Q8SwiGLURouter",1,
    inputs [activation,gate_weights,up_weights,router,scalar_weights], optional [],
    outputs [output,scores,gate], optional [], attributes []);

impl Packed {
    pub(in crate::drift::graph) fn from_match(pair: &PackedSwiGluPair) -> Self {
        Self {
            activation: pair.activation,
            gate_weights: pair.gate_weights,
            up_weights: pair.up_weights,
            output: pair.output,
            bits: match pair.format {
                Format::Q4_0 => 4,
                Format::Q8_0 => 8,
                _ => 0,
            },
        }
    }

    pub(in crate::drift::graph) fn matrix(&self, g: &Graph) -> Option<Matrix> {
        let format = match self.bits {
            4 => Format::Q4_0,
            8 => Format::Q8_0,
            _ => return None,
        };
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for id in [self.activation, self.output] {
            if g.try_value(id)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, id).ok()?;
        }
        let bytes = |id| {
            if g.try_value(id)?.dtype() != DataType::Uint8 {
                return None;
            }
            layout.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            let [nxrt_ir::Dim::Static(n)] = g.value(id).shape() else {
                return None;
            };
            Some(*n)
        };
        let x = logical_shape(g, self.activation).ok()?;
        let y = logical_shape(g, self.output).ok()?;
        let (&k, prefix) = x.split_last()?;
        let (&n, out_prefix) = y.split_last()?;
        if prefix != out_prefix
            || !(1..=8).contains(&nxrt_ir::checked_numel(prefix)?)
            || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        {
            return None;
        }
        Matrix::swiglu(
            n,
            k,
            format,
            [bytes(self.gate_weights)?, bytes(self.up_weights)?],
        )
    }
}

impl Routed {
    pub(in crate::drift::graph) fn new(sw: &PackedSwiGluPair, ports: [ProjectionPort; 2]) -> Self {
        Self::compose(
            &Packed::from_match(sw),
            &ProjectionPair::from_ports(sw.activation, ports),
        )
    }
    fn compose(sw: &Packed, pair: &ProjectionPair) -> Self {
        Self {
            activation: sw.activation,
            gate_weights: sw.gate_weights,
            up_weights: sw.up_weights,
            output: sw.output,
            router: pair.router,
            scalar_weights: pair.gate_weights,
            scores: pair.scores,
            gate: pair.gate,
        }
    }

    pub(in crate::drift::graph) fn projection(&self) -> ProjectionPair {
        ProjectionPair {
            x: self.activation,
            router: self.router,
            gate_weights: self.scalar_weights,
            scores: self.scores,
            gate: self.gate,
        }
    }

    pub(in crate::drift::graph) fn packed(&self) -> Packed {
        Packed {
            activation: self.activation,
            gate_weights: self.gate_weights,
            up_weights: self.up_weights,
            output: self.output,
            bits: 8,
        }
    }
}

pub(super) struct Banks;
impl nxrt_ep_api::registry::KernelSpec for Banks {
    type Op<'g> = Packed;
    type Context = Graph;
    fn admits(&self, op: &Packed, g: &Graph) -> bool {
        op.matrix(g).is_some()
    }
}

pub(super) struct Router;
impl nxrt_ep_api::registry::KernelSpec for Router {
    type Op<'g> = Routed;
    type Context = Graph;
    fn admits(&self, op: &Routed, g: &Graph) -> bool {
        op.packed().matrix(g).is_some()
            && op.projection().admitted(g)
            && tensor(g, op.activation).is_ok_and(|t| matches!(t.shape(),[1,1,1,k] if k>=1024))
            && [op.output, op.scores]
                .into_iter()
                .all(|id| tensor(g, id).is_ok_and(|t| t.shape()[3] % 4 == 0))
    }
}

/// Match on a projection view, but commit only the winning closed regions
/// on the source. Other projections remain available for parallel dispatch.
pub(crate) struct FusePacked;
impl OptimizationPass for FusePacked {
    fn name(&self) -> &str {
        "DriftPackedSwiGluFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g
            .nodes()
            .values()
            .any(|n| n.is_default_domain() && matches!(n.op_type.as_str(), "Swish" | "SwiGLU"))
        {
            return Ok(());
        }
        if !g
            .nodes()
            .values()
            .any(|n| matches!(n.op_type.as_str(), "DequantizePacked" | "PackedMatMul"))
        {
            return Ok(());
        }
        let proposals = PackedMatMulFusion::selecting(crate::packed_matmul::accepts_graph)
            .closed_replacements(g)?;
        let mut view = std::borrow::Cow::Borrowed(&*g);
        let mut members = HashMap::new();
        for proposal in proposals {
            let id = proposal.replacement.id();
            members.insert(id, proposal.source_nodes);
            view.to_mut().replace_node(id, proposal.replacement);
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let matcher = MatchSession::new(&view)?;
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = HashSet::new();
        let mut calls = Vec::new();
        for &id in &order {
            let Some(pair) = match_packed_swiglu_pair(&view, &matcher, view.node(id), &skipped)
            else {
                continue;
            };
            let op = Packed::from_match(&pair);
            let node = op.into_node();
            if op.matrix(g).is_none() || !unique_inputs(&node) {
                continue;
            }
            // A closed replacement includes its own anchor. Already packed
            // calls have no replacement, so consume just that one node.
            let roots = [pair.gate_proj, pair.up_proj];
            let region = roots
                .iter()
                .flat_map(|id| {
                    members
                        .get(id)
                        .map_or(std::slice::from_ref(id), Vec::as_slice)
                })
                .copied()
                .chain(pair.swish);
            if selection.commit(selection::Candidate::new(id, region), &mut skipped, || true) {
                calls.push((id, node));
            }
        }
        if !calls.is_empty() {
            let next = selection
                .rewrite_mixed::<emission::private::Kind, _>([], |_| calls.into_iter())?
                .finish()?
                .into_owned();
            *g = next;
        }
        Ok(())
    }
}

fn unique_inputs(n: &Node) -> bool {
    n.inputs()
        .iter()
        .enumerate()
        .all(|(i, v)| v.is_some() && !n.inputs()[..i].contains(v))
}

/// Combine the two already typed calls only when every boundary port is
/// still available. Selection checks the new anchor and all three outputs.
pub(crate) struct FuseRouter;
impl OptimizationPass for FuseRouter {
    fn name(&self) -> &str {
        "DriftSwiGluRouterFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g.nodes().values().any(|n| n.op_type == "PackedSwiGLU") {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = HashSet::new();
        let mut calls = Vec::new();
        let mut banks = HashMap::new();
        for &id in &order {
            if let Some(Kernel::Packed(op)) = select(g, g.node(id))
                && op.bits == 8
            {
                banks.entry(op.activation).or_insert((id, op));
            }
        }
        for &id in &order {
            let Some(Kernel::Pair(pair)) = select(g, g.node(id)) else {
                continue;
            };
            let Some((sw_id, sw)) = banks.get(&pair.x) else {
                continue;
            };
            let op = Routed::compose(sw, &pair);
            let n = op.into_node();
            if !unique_inputs(&n) || !nxrt_ep_api::registry::KernelSpec::admits(&Router, &op, g) {
                continue;
            }
            let proposal = selection::Candidate::new(id, [*sw_id]).publish([sw.output]);
            if selection.commit(proposal, &mut skipped, || true) {
                calls.push((id, n));
            }
        }
        if !calls.is_empty() {
            let next = selection
                .rewrite_mixed::<emission::private::Kind, _>([], |_| calls.into_iter())?
                .finish()?
                .into_owned();
            *g = next;
        }
        Ok(())
    }
}
