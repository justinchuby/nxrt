//! Multiplication before and after projection are distinct operations.
//! A vector gate fixes the flattened row width even when the activation
//! comes from a dense head view. An output gate scales each row separately.
use super::*;
use crate::packed_matmul::Matrix;
use nxrt_ir::dequantize_packed::Format;

nxrt_ir::define_operator!(pub(in crate::drift::graph) GatedProjection,crate::drift::DRIFT_DOMAIN,"Q8GatedProjection",1,
    inputs [activation,weights,gate], optional [], outputs [output], optional [],
    attributes [input_gate:i64="input_gate"=>-1]);

impl GatedProjection {
    pub(in crate::drift::graph) fn scalar(m: &Q8ScalarGate) -> Self {
        Self {
            activation: m.activation,
            weights: m.weights,
            gate: m.gate_scalar,
            output: m.output,
            input_gate: 0,
        }
    }
    pub(in crate::drift::graph) fn vector(m: &Q8VectorInputGate) -> Self {
        Self {
            activation: m.activation,
            weights: m.weights,
            gate: m.gate,
            output: m.output,
            input_gate: 1,
        }
    }

    pub(in crate::drift::graph) fn geometry(&self, g: &Graph) -> Option<(Matrix, Vec<usize>)> {
        let layouts = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for id in [self.activation, self.gate, self.output] {
            layouts.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            if g.try_value(id)?.dtype() != DataType::Float32 || tensor(g, id).is_err() {
                return None;
            }
        }
        layouts.select(self.weights, &[nxrt_ir::LayoutConstraint::Contiguous])?;
        let weights = g.try_value(self.weights)?;
        if weights.dtype() != DataType::Uint8 {
            return None;
        }
        let [nxrt_ir::Dim::Static(bytes)] = weights.shape() else {
            return None;
        };
        let x = logical_shape(g, self.activation).ok()?;
        let gate = logical_shape(g, self.gate).ok()?;
        let y = logical_shape(g, self.output).ok()?;
        let (&n, prefix) = y.split_last()?;
        let rows = nxrt_ir::checked_numel(prefix)?;
        let logical = match self.input_gate {
            0 if (1..=8).contains(&rows) && gate.strip_suffix(&[1]) == Some(prefix) => x,
            1 if rows == 1
                && n.is_multiple_of(4)
                && nxrt_ir::checked_numel(&x)? == nxrt_ir::checked_numel(&gate)? =>
            {
                gate
            }
            _ => return None,
        };
        let (&k, input_prefix) = logical.split_last()?;
        if input_prefix != prefix || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL {
            return None;
        }
        Some((Matrix::packed_banks(n, k, Format::Q8_0, [*bytes])?, logical))
    }
}

pub(super) struct Project;
impl nxrt_ep_api::registry::KernelSpec for Project {
    type Op<'g> = GatedProjection;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &GatedProjection, g: &Graph) -> bool {
        op.geometry(g).is_some()
    }
}

/// Leave stream writeback inputs available for grouped shared-down fusion.
/// Resolve output gates first, just as the whole-graph compiler does.
pub(crate) struct FuseQ8Gate;
impl OptimizationPass for FuseQ8Gate {
    fn name(&self) -> &str {
        "DriftQ8GateFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g
            .nodes()
            .values()
            .any(|n| n.op_type == nxrt_ir::packed_matmul::OP)
        {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = std::collections::HashSet::new();
        let matcher = MatchSession::new(g)?;
        let mut calls = Vec::new();
        for &id in &order {
            let Some(m) = match_q8_scalar_gate(g, &matcher, g.node(id), &skipped) else {
                continue;
            };
            if g.consumers(m.output)
                .iter()
                .any(|&c| dense_call(g, g.node(c), crate::drift::stream_writeback::OP))
            {
                continue;
            }
            let call = GatedProjection::scalar(&m).into_node();
            if unique_inputs(&call)
                && selection.commit(
                    selection::Candidate::new(id, [m.proj]),
                    &mut skipped,
                    || true,
                )
            {
                calls.push((id, call));
            }
        }
        for &id in &order {
            let Some(m) = match_q8_vector_input_gate(g, g.node(id), &skipped) else {
                continue;
            };
            let call = GatedProjection::vector(&m).into_node();
            if unique_inputs(&call)
                && selection.commit(
                    selection::Candidate::new(id, m.skipped),
                    &mut skipped,
                    || true,
                )
            {
                calls.push((id, call));
            }
        }
        if !calls.is_empty() {
            let next = selection
                .rewrite_specialized::<emission::private::Kind, _>(
                    [],
                    |_| calls.into_iter(),
                    encoded_parameter,
                )?
                .finish()?
                .into_owned();
            *g = next;
        }
        Ok(())
    }
}
