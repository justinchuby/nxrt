//! Group-major gate storage is transposed before the sigmoid. Reshape
//! targets remain operands so replay can check the original view semantics.
use super::*;

nxrt_ir::define_operator!(pub(in crate::drift::graph) PermutedGate,crate::drift::DRIFT_DOMAIN,"PermutedGate",1,
    inputs [source,data,target], optional [flat], outputs [output], optional [], attributes []);

impl PermutedGate {
    pub(in crate::drift::graph) fn geometry(&self, g: &Graph) -> Option<[i32; 3]> {
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for id in [self.source, self.data, self.output] {
            if g.try_value(id)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, id).ok()?;
        }
        let [1, 1, groups, channels, width] = *logical_shape(g, self.source).ok()?.as_slice()
        else {
            return None;
        };
        if groups < 2 || channels < 2 || width == 0 || width % 4 != 0 {
            return None;
        }
        let heads = groups.checked_mul(channels)?;
        let elements = heads.checked_mul(width)?;
        i32::try_from(elements).ok()?;
        let call = self.into_node();
        let reshape = |shape: &[usize], slot: usize| {
            let id = call.inputs()[slot]?;
            if g.try_value(id)?.dtype() != DataType::Int64 {
                return None;
            }
            let target = constant_i64(g, &call, slot).ok()?;
            if logical_shape(g, id).ok()? != [target.len()] {
                return None;
            }
            nxrt_ir::shape_transform::reshape(shape, &target, false).ok()
        };
        let permuted = [1, 1, channels, groups, width];
        let expected = if self.flat.is_some() {
            let flat = reshape(&permuted, 3)?;
            if flat != [1, 1, elements] {
                return None;
            }
            reshape(&flat, 2)?
        } else {
            let grouped = reshape(&permuted, 2)?;
            if grouped != [1, 1, heads, width] {
                return None;
            }
            grouped
        };
        if logical_shape(g, self.output).ok()? != expected
            || logical_shape(g, self.data).ok()? != expected
        {
            return None;
        }
        Some([groups as i32, channels as i32, width as i32])
    }
}

pub(super) struct Permuted;
impl nxrt_ep_api::registry::KernelSpec for Permuted {
    type Op<'g> = PermutedGate;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &PermutedGate, g: &Graph) -> bool {
        op.geometry(g).is_some()
    }
}
