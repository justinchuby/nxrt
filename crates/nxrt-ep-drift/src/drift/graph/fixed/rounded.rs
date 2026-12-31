//! A transposed product followed by one or two explicit narrow Adds.
//! Separate rounding at each ONNX output is part of the operation.
use super::*;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Rounded,crate::drift::DRIFT_DOMAIN,"RoundedProjection",1,
 inputs [x,weights,bias],optional [residual],outputs [output],optional [],attributes []);

impl Rounded {
    pub(in crate::drift::graph) fn call(self) -> Node {
        let n = self.into_node();
        if self.residual.is_some() {
            n
        } else {
            n.with_inputs(vec![Some(self.x), Some(self.weights), Some(self.bias)])
        }
    }

    pub(in crate::drift::graph) fn geometry(
        &self,
        g: &Graph,
    ) -> Option<nxrt_ir::gemm::GemmGeometry> {
        let dtype = g.try_value(self.x)?.dtype();
        crate::elementwise::narrow_format(dtype)?;
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for v in [self.x, self.weights, self.bias, self.output]
            .into_iter()
            .chain(self.residual)
        {
            if g.try_value(v)?.dtype() != dtype {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            let count = nxrt_ir::checked_numel(&logical_shape(g, v).ok()?)?;
            if count == 0
                || count >= i32::MAX as usize
                || tensor(g, v).ok()?.shape() != [1, 1, 1, count.div_ceil(2) as i32]
            {
                return None;
            }
        }
        let a = logical_shape(g, self.x).ok()?;
        let b = logical_shape(g, self.weights).ok()?;
        let y = logical_shape(g, self.output).ok()?;
        let geo = nxrt_ir::gemm::GemmGeometry::new(&a, &b, false, true, true).ok()?;
        geo.validate_output(&a, &b, &y).ok()?;
        if !half_projection::channel_bias(g.value(self.bias), y.len(), geo.n)
            || self
                .residual
                .is_some_and(|r| logical_shape(g, r).ok().as_ref() != Some(&y))
        {
            return None;
        }
        // The unfused implementation must be able to issue both broadcasts.
        for v in [self.bias].into_iter().chain(self.residual) {
            let NarrowBinaryGeometry::Dense(_) =
                NarrowBinaryGeometry::checked(&y, &logical_shape(g, v).ok()?).ok()?
            else {
                return None;
            };
        }
        Some(geo)
    }
}

pub(super) struct Kernel;
impl nxrt_ep_api::registry::KernelSpec for Kernel {
    type Op<'g> = Rounded;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Rounded, g: &Graph) -> bool {
        op.geometry(g).is_some()
    }
}

pub(crate) struct FuseRounded;
impl OptimizationPass for FuseRounded {
    fn name(&self) -> &str {
        "DriftRoundedProjectionFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if has_symbolic_shapes(g)
            || !g
                .nodes()
                .values()
                .any(|n| n.op_type == "Gemm" && half_projection::is_product(g, n))
        {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = std::collections::HashSet::new();
        let calls = half_projection::biased_projections(
            g,
            &MatchSession::new(g)?,
            &mut skipped,
            &affine_projection::Plan::find(g),
            usize::MAX,
            &mut selection,
            |op| {
                // Interior projections can still join a projected GLU or
                // residual normalization in the partition compiler.
                g.outputs().contains(&op.output)
                    && g.consumers(op.output).is_empty()
                    && unique_inputs(&op.call())
            },
        );
        if !calls.is_empty() {
            *g = selection
                .rewrite_mixed::<emission::private::Kind, _>([], |_| {
                    order
                        .iter()
                        .filter_map(|id| calls.get(id).map(|op| (*id, op.call())))
                        .collect::<Vec<_>>()
                })?
                .finish()?
                .into_owned();
        }
        Ok(())
    }
}
