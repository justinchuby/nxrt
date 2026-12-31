//! Recognize block-packed projection operands without reading packed weights.
//! The same proof applies to authored standard graphs. Selection owns all
//! internal values, including the shape dependency of a default zero point.
use super::*;
use nxrt_ir::Dim;

pub struct BlockProjectionFusion {
    pub domain: &'static str,
}

use super::region::{Region, select};
impl Region<'_> {
    fn projection(mut self, id: NodeId, domain: &str) -> Option<(Vec<NodeId>, Node)> {
        let g = self.g;
        let last = g.node(id);
        let [Some(y)] = last.outputs() else {
            return None;
        };
        let ty = g.value(*y).dtype();
        let root = match ty {
            DataType::Float32 => *y,
            DataType::Float16 | DataType::BFloat16 => self.cast(*y, ty)?,
            _ => return None,
        };
        // A separate narrow Add follows the cast and has its own rounding.
        let (dot, bias) = if let Some(add) = self.op(root, "Add", 0) {
            let [Some(mm), Some(bias)] = add.inputs() else {
                return None;
            };
            (*mm, Some(self.wide(*bias, ty)?))
        } else {
            (root, None)
        };
        let [Some(lhs), Some(rhs)] = self.op(dot, "MatMul", 0)?.inputs() else {
            return None;
        };
        let a = self.wide(*lhs, ty)?;
        let [Some(dq)] = self.op(*rhs, "Transpose", 0)?.inputs() else {
            return None;
        };
        let dequant = self.op(*dq, "DequantizeLinear", 2)?;
        let [Some(codes), Some(s), Some(z)] = dequant.inputs() else {
            return None;
        };
        if dequant.attr("axis")?.as_int() != Some(1) {
            return None;
        }
        let (matrix, end) = self.prefix(*codes, 1)?;
        let [Dim::Static(n), Dim::Static(padded)] = g.value(matrix).shape() else {
            return None;
        };
        let (n, padded) = (*n, *padded);
        let k = end.unwrap_or(padded);
        let unpack = self.reshape(matrix, n, padded)?;
        let (weight, bits, block) = self.unpack(unpack)?;
        if k == 0
            || n == 0
            || k > padded
            || block < 16
            || !block.is_power_of_two()
            || k.div_ceil(block).checked_mul(block)? != padded
        {
            return None;
        }
        let groups = padded / block;
        if bits == 1 {
            return None;
        }
        let lanes = 8 / bits;
        if g.value(weight).shape()
            != [
                Dim::Static(n),
                Dim::Static(groups),
                Dim::Static(block / lanes),
            ]
            || bias.is_some_and(|b| g.value(b).shape() != [Dim::Static(n)])
        {
            return None;
        }
        let (mut s, mut z) = (*s, *z);
        let idx = match dequant.attr("block_size")?.as_int()? {
            1 => Some(self.indices(&mut s, &mut z, k)?),
            b if b == block as i64 => None,
            _ => return None,
        };
        let original = self.wide(s, ty)?;
        let scales = self.matrix(original, n, groups)?;
        let zp = if let Some(expand) = self.op(z, "Expand", 0) {
            let [Some(mid), Some(dims)] = expand.inputs() else {
                return None;
            };
            if self.constant(*mid, DataType::Uint8, &[])? != [1 << (bits - 1)] {
                return None;
            }
            if let Some(shape) = self.op(*dims, "Shape", 0) {
                if shape.inputs() != [Some(s)] {
                    return None;
                }
            } else {
                self.ints(*dims, &[n, groups])?
            }
            None
        } else {
            let (raw, b, count) = self.unpack(z)?;
            if b != bits || count != groups {
                return None;
            }
            Some(self.matrix(raw, n, groups.div_ceil(lanes))?)
        };
        let mut inputs = vec![Some(a), Some(weight), Some(scales), zp, idx, bias];
        while inputs.last() == Some(&None) {
            inputs.pop();
        }
        let mut fused = last.clone();
        fused.set_domain(domain);
        fused.version = Some(1);
        fused.op_type = "MatMulNBits".into();
        fused.set_inputs(inputs);
        fused.attributes.clear();
        let accuracy = g
            .value(*y)
            .name
            .as_deref()
            .and_then(|name| {
                let key = format!("nxrt.quantization.accuracy_level.{name}");
                g.model_metadata_props
                    .iter()
                    .find(|p| p.key == key)?
                    .value
                    .parse::<usize>()
                    .ok()
                    .filter(|&v| v <= 4)
            })
            .unwrap_or(0);
        for (key, value) in [
            ("N", n),
            ("K", k),
            ("bits", bits),
            ("block_size", block),
            ("accuracy_level", accuracy),
        ] {
            fused
                .attributes
                .insert(key.into(), Attribute::Int(i64::try_from(value).ok()?));
        }
        self.nodes.retain(|&node| node != id);
        Some((self.nodes, fused))
    }
}
impl OptimizationPass for BlockProjectionFusion {
    fn name(&self) -> &str {
        "BlockProjectionFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> Result<()> {
        select(g, self.domain, "Unpack", &["Cast", "MatMul"], |r, id| {
            r.projection(id, self.domain)
        })
    }
}
