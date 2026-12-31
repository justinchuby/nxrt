//! Recognize block-packed projection operands without reading packed weights.
//! The same proof applies to authored standard graphs. Selection owns all
//! internal values, including the shape dependency of a default zero point.
use super::*;
use crate::selection::{Candidate, Selection};
use nxrt_ir::Dim;
use std::collections::HashSet;

pub struct BlockProjectionFusion {
    pub domain: &'static str,
}

struct Region<'a> {
    g: &'a Graph,
    nodes: Vec<NodeId>,
}
impl<'a> Region<'a> {
    fn op(&mut self, v: ValueId, name: &str, attrs: usize) -> Option<&'a Node> {
        let id = self.g.value(v).producer()?;
        let p = self.g.node(id);
        if !p.is_default_domain()
            || self.g.effective_opset(p) != Some(29)
            || !p.overload.is_empty()
            || p.has_runtime_artifact()
            || p.outputs() != [Some(v)]
            || p.op_type != name
            || p.attributes.len() != attrs
        {
            return None;
        }
        if !self.nodes.contains(&id) {
            self.nodes.push(id)
        }
        Some(p)
    }
    fn constant(&self, v: ValueId, ty: DataType, shape: &[Dim]) -> Option<&'a [u8]> {
        let WeightRef::Inline(t) = self.g.initializer(v)? else {
            return None;
        };
        (self.g.is_constant_initializer(v)
            && t.dtype == ty
            && self.g.value(v).tensor_shape()?.as_slice() == shape)
            .then_some(t.data.as_ref())
    }
    fn ints(&self, v: ValueId, want: &[usize]) -> Option<()> {
        self.constant(v, DataType::Int64, &[Dim::Static(want.len())])?
            .iter()
            .copied()
            .eq(want.iter().flat_map(|&i| (i as i64).to_le_bytes()))
            .then_some(())
    }
    fn reshape(&mut self, v: ValueId, n: usize, k: usize) -> Option<ValueId> {
        let [Some(x), Some(shape)] = self.op(v, "Reshape", 0)?.inputs() else {
            return None;
        };
        self.ints(*shape, &[n, k])?;
        Some(*x)
    }
    fn matrix(&mut self, v: ValueId, n: usize, k: usize) -> Option<ValueId> {
        if self.g.value(v).shape() != [Dim::Static(n), Dim::Static(k)] {
            return None;
        }
        if self
            .g
            .value(v)
            .producer()
            .is_some_and(|id| self.g.node(id).op_type == "Reshape")
        {
            let raw = self.reshape(v, n, k)?;
            if self.g.value(raw).shape() != [Dim::Static(n.checked_mul(k)?)] {
                return None;
            }
            Some(raw)
        } else {
            Some(v)
        }
    }
    fn cast(&mut self, v: ValueId, to: DataType) -> Option<ValueId> {
        let n = self.op(v, "Cast", 1)?;
        let [Some(x)] = n.inputs() else { return None };
        (n.attr("to")?.as_int()? == i64::from(to.to_onnx())).then_some(*x)
    }
    fn wide(&mut self, v: ValueId, ty: DataType) -> Option<ValueId> {
        if self.g.value(v).dtype() != DataType::Float32 {
            return None;
        }
        let x = if ty == DataType::Float32 {
            v
        } else {
            self.cast(v, DataType::Float32)?
        };
        (self.g.value(x).dtype() == ty).then_some(x)
    }
    fn unpack(&mut self, v: ValueId) -> Option<(ValueId, usize, usize)> {
        let p = self.op(v, "Unpack", 1)?;
        let [Some(x), Some(count)] = p.inputs() else {
            return None;
        };
        let bits = usize::try_from(p.attr("bits")?.as_int()?).ok()?;
        let count = i64::from_le_bytes(
            self.constant(*count, DataType::Int64, &[])?
                .try_into()
                .ok()?,
        );
        (matches!(bits, 2 | 4 | 8) && self.g.value(*x).dtype() == DataType::Uint8).then_some((
            *x,
            bits,
            usize::try_from(count).ok()?,
        ))
    }
    fn prefix(&mut self, v: ValueId, axis: usize) -> Option<(ValueId, Option<usize>)> {
        if !self
            .g
            .value(v)
            .producer()
            .is_some_and(|id| self.g.node(id).op_type == "Slice")
        {
            return Some((v, None));
        }
        let [Some(x), Some(start), Some(end), Some(ax)] = self.op(v, "Slice", 0)?.inputs() else {
            return None;
        };
        self.ints(*start, &[0])?;
        self.ints(*ax, &[axis])?;
        let end = i64::from_le_bytes(
            self.constant(*end, DataType::Int64, &[Dim::Static(1)])?
                .try_into()
                .ok()?,
        );
        Some((*x, Some(usize::try_from(end).ok()?)))
    }
    fn indices(&mut self, scale: &mut ValueId, zp: &mut ValueId, k: usize) -> Option<ValueId> {
        let mut index = None;
        for v in [scale, zp] {
            let gather = self.op(*v, "Gather", 1)?;
            let [Some(x), Some(i)] = gather.inputs() else {
                return None;
            };
            if gather.attr("axis")?.as_int() != Some(1)
                || index.replace(*i).is_some_and(|old| old != *i)
            {
                return None;
            }
            *v = *x;
        }
        let [Some(cond), Some(invalid), Some(i)] = self.op(index?, "Where", 0)?.inputs() else {
            return None;
        };
        let [Some(arg), Some(zero)] = self.op(*cond, "Less", 0)?.inputs() else {
            return None;
        };
        if arg != i
            || self.constant(*invalid, DataType::Int32, &[])? != i32::MAX.to_le_bytes()
            || self.constant(*zero, DataType::Int32, &[])? != 0i32.to_le_bytes()
        {
            return None;
        }
        // Preserve the Slice that removes any padded K tail. Only the
        // logical K entries are valid indices for the packed dot kernel.
        (self.g.value(*i).dtype() == DataType::Int32
            && self.g.value(*i).shape() == [Dim::Static(k)])
        .then_some(*i)
    }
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
        if g.opset_import(self.domain).is_some_and(|v| v != 1)
            || !g.nodes().values().any(|n| n.op_type == "Unpack")
        {
            return Ok(());
        }
        let order = g.topological_order().map_err(|e| vec![e])?;
        let mut selection = Selection::new(g, &order);
        let mut skipped = HashSet::new();
        let mut groups = Vec::new();
        for &id in order.iter().rev() {
            if !matches!(g.node(id).op_type.as_str(), "Cast" | "MatMul") || skipped.contains(&id) {
                continue;
            }
            let Some((mut region, node)) =
                (Region { g, nodes: vec![] }).projection(id, self.domain)
            else {
                continue;
            };
            if selection.commit(
                Candidate::new(id, region.iter().copied()),
                &mut skipped,
                || true,
            ) {
                region.push(id);
                groups.push((region, node));
            }
        }
        if !groups.is_empty() {
            g.ensure_opset_import(self.domain, 1);
            g.replace_node_groups(groups, &g.outputs().iter().copied().collect());
            g.validate()?;
        }
        Ok(())
    }
}
