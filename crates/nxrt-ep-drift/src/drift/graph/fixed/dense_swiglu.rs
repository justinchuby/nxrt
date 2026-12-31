//! y = Swish(x @ gate) * (x @ up). The wire contract uses logical
//! [K,N] weights. A flat binding is a local choice at compile time.
use super::*;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Dense, crate::drift::DRIFT_DOMAIN,"DenseSwiGLU",1,
 inputs [activation,gate,up],optional [],outputs [output],optional [],attributes []);

impl Dense {
    pub(in crate::drift::graph) fn bank(&self, g: &Graph) -> Option<Tensor> {
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for v in [self.activation, self.gate, self.up, self.output] {
            if g.try_value(v)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
        }
        let [1, 1, k, n] = tensor(g, self.gate).ok()?.shape() else {
            return None;
        };
        if k < 256
            || k % 64 != 0
            || n < 128
            || n % 128 != 0
            || tensor(g, self.up).ok()?.shape() != [1, 1, k, n]
            || tensor(g, self.activation).ok()?.shape() != [1, 1, 1, k]
            || tensor(g, self.output).ok()?.shape() != [1, 1, 1, n]
        {
            return None;
        }
        let a = logical_shape(g, self.activation).ok()?;
        let w = logical_shape(g, self.gate).ok()?;
        let y = logical_shape(g, self.output).ok()?;
        // Wire shapes erase singleton dimensions. Check the actual
        // MatMul batch axes and vector promotion before accepting replay.
        let (&inner, rows) = a.split_last()?;
        let (&cols, w_prefix) = w.split_last()?;
        let (&depth, batch) = w_prefix.split_last()?;
        let (&width, out_rows) = y.split_last()?;
        if logical_shape(g, self.up).ok()? != w
            || inner != depth
            || width != cols
            || rows.iter().chain(batch).chain(out_rows).any(|&d| d != 1)
            || out_rows.len()
                != if rows.is_empty() {
                    batch.len()
                } else {
                    rows.len().max(batch.len() + 1)
                }
        {
            return None;
        }
        Tensor::new([1, 1, 1, k.checked_mul(n)?], Scalar::F32).ok()
    }
}
pub(super) struct Kernel;
impl nxrt_ep_api::registry::KernelSpec for Kernel {
    type Op<'g> = Dense;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Dense, g: &Graph) -> bool {
        op.bank(g).is_some()
    }
}

pub(crate) struct FuseDense;
impl OptimizationPass for FuseDense {
    fn name(&self) -> &str {
        "DriftDenseSwiGluFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g
            .nodes()
            .values()
            .any(|n| n.is_default_domain() && matches!(n.op_type.as_str(), "SwiGLU" | "Swish"))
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
            let Some(pair) = flat_swiglu::recognize(g, &matcher, g.node(id), None, &skipped) else {
                continue;
            };
            let call = pair.op.into_node();
            if unique_inputs(&call)
                && selection.commit(
                    selection::Candidate::new(id, pair.private.into_iter().chain(pair.swish)),
                    &mut skipped,
                    || true,
                )
            {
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
