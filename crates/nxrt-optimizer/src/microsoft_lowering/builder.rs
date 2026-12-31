//! Small typed building blocks used only while expanding imported operators.
use super::*;
pub(super) struct Builder<'a> {
    pub(super) g: &'a mut Graph,
    pub(super) emitted: &'a mut HashSet<NodeId>,
}

impl Builder<'_> {
    pub(super) fn scalar(&mut self, ty: DataType, bytes: Vec<u8>) -> ValueId {
        let v = self.g.create_value(ty, Shape::new());
        self.g.set_initializer(
            v,
            WeightRef::Inline(TensorData::from_raw(ty, vec![], bytes).into()),
        );
        v
    }
    pub(super) fn op(
        &mut self,
        op: &str,
        inputs: &[ValueId],
        ty: DataType,
        shape: Vec<Dim>,
        attrs: HashMap<String, Attribute>,
    ) -> ValueId {
        let out = self.g.create_value(ty, shape);
        self.emitted.insert(self.g.insert_node(make_default_node(
            op,
            inputs.iter().copied().map(Some).collect(),
            vec![Some(out)],
            attrs,
            String::new(),
        )));
        out
    }
    pub(super) fn ints(&mut self, values: &[usize]) -> ValueId {
        self.signed_ints(values.iter().map(|&d| d as i64))
    }
    pub(super) fn signed_ints(&mut self, values: impl ExactSizeIterator<Item = i64>) -> ValueId {
        let count = values.len();
        let v = self
            .g
            .create_value(DataType::Int64, vec![Dim::Static(count)]);
        let bytes = values.flat_map(i64::to_le_bytes).collect();
        self.g.set_initializer(
            v,
            WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![count], bytes).into()),
        );
        v
    }
    pub(super) fn wide(&mut self, v: ValueId) -> ValueId {
        if self.g.value(v).dtype() == DataType::Float32 {
            v
        } else {
            emit_cast(self.g, v, DataType::Float32, String::new(), self.emitted)
        }
    }
}
