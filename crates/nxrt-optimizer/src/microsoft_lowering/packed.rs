//! Keep byte tables packed until after row selection. Unpack counts describe
//! logical elements, including the partially filled last byte of zero points.
use super::*;

struct Builder<'a> {
    g: &'a mut Graph,
    emitted: &'a mut HashSet<NodeId>,
}

impl Builder<'_> {
    fn scalar(&mut self, ty: DataType, bytes: Vec<u8>) -> ValueId {
        let v = self.g.create_value(ty, Shape::new());
        self.g.set_initializer(
            v,
            WeightRef::Inline(TensorData::from_raw(ty, vec![], bytes).into()),
        );
        v
    }
    fn op(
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
    fn rows(&mut self, x: ValueId, i: ValueId) -> ValueId {
        let shape = self
            .g
            .value(i)
            .shape()
            .iter()
            .chain(&self.g.value(x).shape()[1..])
            .copied()
            .collect();
        self.op(
            "Gather",
            &[x, i],
            self.g.value(x).dtype(),
            shape,
            HashMap::new(),
        )
    }
    fn unpack(&mut self, x: ValueId, bits: i64, count: usize) -> ValueId {
        let mut shape = self.g.value(x).shape().to_vec();
        *shape.last_mut().unwrap() = Dim::Static(count);
        let len = self.scalar(DataType::Int64, (count as i64).to_le_bytes().to_vec());
        self.op(
            "Unpack",
            &[x, len],
            DataType::Uint8,
            shape,
            HashMap::from([("bits".into(), Attribute::Int(bits))]),
        )
    }
    fn midpoint(&mut self, scale: ValueId, bits: i64) -> ValueId {
        let v = self.scalar(DataType::Uint8, vec![1 << (bits - 1)]);
        let shape = self.g.value(scale).shape().to_vec();
        let dims = self.op(
            "Shape",
            &[scale],
            DataType::Int64,
            vec![Dim::Static(shape.len())],
            HashMap::new(),
        );
        self.op("Expand", &[v, dims], DataType::Uint8, shape, HashMap::new())
    }
}

pub(super) fn gather(
    g: &mut Graph,
    id: NodeId,
    _: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let n = g.node(id);
    let ([Some(x), Some(i), Some(s), rest @ ..], [Some(y)]) = (n.inputs(), n.outputs()) else {
        return false;
    };
    let (x, i, s, y, z) = (*x, *i, *s, *y, rest.first().copied().flatten());
    if rest.len() > 1
        || n.attributes.iter().any(|(k, a)| {
            !matches!(
                k.as_str(),
                "bits" | "block_size" | "gather_axis" | "quantize_axis"
            ) || a.as_int().is_none()
        })
    {
        return false;
    }
    let attr = |key: &str, default| n.attr(key).and_then(Attribute::as_int).unwrap_or(default);
    let (bits, block) = (attr("bits", 4), attr("block_size", 128));
    let shape = g.value(x).shape();
    let rank = shape.len() as i64;
    if rank < 2
        || ![0, -rank].contains(&attr("gather_axis", 0))
        || ![-1, rank - 1].contains(&attr("quantize_axis", 1))
        || !matches!(bits, 2 | 4 | 8)
        || block < 16
        || !(block as usize).is_power_of_two()
        || g.value(x).dtype() != DataType::Uint8
        || !matches!(
            g.value(s).dtype(),
            DataType::Float16 | DataType::Float32 | DataType::BFloat16
        )
        || !matches!(g.value(i).dtype(), DataType::Int32 | DataType::Int64)
        || g.value(i).tensor_shape().is_none()
    {
        return false;
    }
    let Some(Dim::Static(bytes)) = shape.last() else {
        return false;
    };
    let lanes = 8 / bits as usize;
    let Some(width) = bytes
        .checked_mul(lanes)
        .filter(|&v| v > 0 && v <= i64::MAX as usize)
    else {
        return false;
    };
    let blocks = width.div_ceil(block as usize);
    let mut expected = shape.to_vec();
    *expected.last_mut().unwrap() = Dim::Static(blocks);
    if g.value(s).shape() != expected {
        return false;
    }
    *expected.last_mut().unwrap() = Dim::Static(blocks.div_ceil(lanes));
    if z.is_some_and(|v| g.value(v).dtype() != DataType::Uint8 || g.value(v).shape() != expected) {
        return false;
    }
    let name = n.name.clone();
    let mut b = Builder { g, emitted };
    let data = b.rows(x, i);
    let data = b.unpack(data, bits, width);
    let scale = b.rows(s, i);
    let zp = if let Some(z) = z {
        let rows = b.rows(z, i);
        b.unpack(rows, bits, blocks)
    } else {
        b.midpoint(scale, bits)
    };
    let attrs = HashMap::from([
        ("axis".into(), Attribute::Int(-1)),
        ("block_size".into(), Attribute::Int(block)),
    ]);
    emitted.insert(g.replace_node(
        id,
        make_default_node(
            "DequantizeLinear",
            vec![Some(data), Some(scale), Some(zp)],
            vec![Some(y)],
            attrs,
            name,
        ),
    ));
    true
}
