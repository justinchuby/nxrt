//! Route an aligned Q8_0 projection directly to complementary row slices.
use super::*;
use crate::packed_matmul::Matrix;
use nxrt_ir::dequantize_packed::Format;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Partition,crate::drift::DRIFT_DOMAIN,"Q8Partition",1,
    inputs [activation,weights], optional [], outputs [left,right], optional [], attributes []);

impl Partition {
    pub(in crate::drift::graph) fn matrix(&self, g: &Graph) -> Option<Matrix> {
        if self.left == self.right || g.try_value(self.weights)?.dtype() != DataType::Uint8 {
            return None;
        }
        let [bytes] = *logical_shape(g, self.weights).ok()?.as_slice() else {
            return None;
        };
        let [1, rows, depth] = *logical_shape(g, self.activation).ok()?.as_slice() else {
            return None;
        };
        let width = |id| {
            if g.try_value(id)?.dtype() != DataType::Float32 {
                return None;
            }
            let [1, length, c] = *logical_shape(g, id).ok()?.as_slice() else {
                return None;
            };
            tensor(g, id).ok()?;
            (length == rows && c > 0 && c.is_multiple_of(4)).then_some(c)
        };
        width(self.activation)?;
        let columns = width(self.left)?.checked_add(width(self.right)?)?;
        if !(2..=4).contains(&rows)
            || columns / 4 <= 512
            || i32::try_from(rows.checked_mul(columns)?).is_err()
        {
            return None;
        }
        Matrix::packed_banks(columns, depth, Format::Q8_0, [bytes])
    }
}

pub(super) struct Kernel;
impl nxrt_ep_api::registry::KernelSpec for Kernel {
    type Op<'g> = Partition;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Partition, g: &Graph) -> bool {
        op.matrix(g).is_some()
    }
}

pub(in crate::drift::graph) fn recognize(g: &Graph, n: &Node) -> Option<(Partition, [NodeId; 2])> {
    if n.domain() != nxrt_ir::RUNTIME_DOMAIN || n.op_type != nxrt_ir::packed_matmul::OP {
        return None;
    }
    let ([Some(x), Some(w)], [Some(y)]) = (n.inputs(), n.outputs()) else {
        return None;
    };
    let [1, rows, depth] = *logical_shape(g, *x).ok()?.as_slice() else {
        return None;
    };
    if !(2..=4).contains(&rows) {
        return None;
    }
    let meta = fp32_bank(g, n)?;
    let &[columns, k] = meta.shape() else {
        return None;
    };
    if k != depth
        || meta.dtype() != DataType::Float32
        || meta.format() != Format::Q8_0
        || logical_shape(g, *y).ok()? != [1, rows, columns]
    {
        return None;
    }
    let parts = token_channel_parts::<2>(g, *y, rows, columns)?;
    let op = Partition {
        activation: *x,
        weights: *w,
        left: parts[0].1,
        right: parts[1].1,
    };
    op.matrix(g)?;
    if !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, &op.into_node()) {
        return None;
    }
    Some((op, parts.map(|p| p.0)))
}
