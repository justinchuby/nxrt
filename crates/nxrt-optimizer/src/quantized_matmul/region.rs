//! Closed, single-result standard node regions for provider-side recovery.
use super::*;
use crate::selection::{Candidate, Selection};
use nxrt_ir::Dim;
use std::collections::HashSet;
pub(super) struct Region<'a> {
    pub(super) g: &'a Graph,
    pub(super) nodes: Vec<NodeId>,
}
impl<'a> Region<'a> {
    pub(super) fn op(&mut self, v: ValueId, name: &str, attrs: usize) -> Option<&'a Node> {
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
    pub(super) fn constant(&self, v: ValueId, ty: DataType, shape: &[Dim]) -> Option<&'a [u8]> {
        let WeightRef::Inline(t) = self.g.initializer(v)? else {
            return None;
        };
        (self.g.is_constant_initializer(v)
            && t.dtype == ty
            && self.g.value(v).tensor_shape()?.as_slice() == shape)
            .then_some(t.data.as_ref())
    }
    pub(super) fn ints(&self, v: ValueId, want: &[usize]) -> Option<()> {
        self.constant(v, DataType::Int64, &[Dim::Static(want.len())])?
            .iter()
            .copied()
            .eq(want.iter().flat_map(|&i| (i as i64).to_le_bytes()))
            .then_some(())
    }
    pub(super) fn reshape(&mut self, v: ValueId, n: usize, k: usize) -> Option<ValueId> {
        let [Some(x), Some(shape)] = self.op(v, "Reshape", 0)?.inputs() else {
            return None;
        };
        self.ints(*shape, &[n, k])?;
        Some(*x)
    }
    pub(super) fn matrix(&mut self, v: ValueId, n: usize, k: usize) -> Option<ValueId> {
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
    pub(super) fn cast(&mut self, v: ValueId, to: DataType) -> Option<ValueId> {
        let n = self.op(v, "Cast", 1)?;
        let [Some(x)] = n.inputs() else { return None };
        (n.attr("to")?.as_int()? == i64::from(to.to_onnx())).then_some(*x)
    }
    pub(super) fn wide(&mut self, v: ValueId, ty: DataType) -> Option<ValueId> {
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
    pub(super) fn unpack(&mut self, v: ValueId) -> Option<(ValueId, usize, usize)> {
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
        (matches!(bits, 1 | 2 | 4 | 8) && self.g.value(*x).dtype() == DataType::Uint8).then_some((
            *x,
            bits,
            usize::try_from(count).ok()?,
        ))
    }
    pub(super) fn prefix(&mut self, v: ValueId, axis: usize) -> Option<(ValueId, Option<usize>)> {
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
    pub(super) fn indices(
        &mut self,
        scale: &mut ValueId,
        zp: &mut ValueId,
        k: usize,
    ) -> Option<ValueId> {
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
}
pub(super) fn select(
    g: &mut Graph,
    domain: &str,
    marker: &str,
    anchors: &[&str],
    recognize: impl Fn(Region<'_>, NodeId) -> Option<(Vec<NodeId>, Node)>,
) -> Result<()> {
    if g.opset_import(domain).is_some_and(|v| v != 1)
        || !g.nodes().values().any(|n| n.op_type == marker)
    {
        return Ok(());
    }
    let order = g.topological_order().map_err(|e| vec![e])?;
    let mut selection = Selection::new(g, &order);
    let mut skipped = HashSet::new();
    let mut groups = Vec::new();
    for &id in order.iter().rev() {
        if !anchors.contains(&g.node(id).op_type.as_str()) || skipped.contains(&id) {
            continue;
        }
        let Some((mut region, node)) = recognize(Region { g, nodes: vec![] }, id) else {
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
        g.ensure_opset_import(domain, 1);
        g.replace_node_groups(groups, &g.outputs().iter().copied().collect());
        g.validate()?;
    }
    Ok(())
}
