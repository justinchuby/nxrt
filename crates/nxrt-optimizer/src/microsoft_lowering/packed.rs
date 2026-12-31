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

impl Builder<'_> {
    fn ints(&mut self, values: &[usize]) -> ValueId {
        let v = self
            .g
            .create_value(DataType::Int64, vec![Dim::Static(values.len())]);
        let bytes = values
            .iter()
            .flat_map(|&d| (d as i64).to_le_bytes())
            .collect();
        self.g.set_initializer(
            v,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![values.len()], bytes).into(),
            ),
        );
        v
    }
    fn matrix(&mut self, v: ValueId, n: usize, k: usize) -> ValueId {
        let shape = vec![Dim::Static(n), Dim::Static(k)];
        if self.g.value(v).shape() == shape {
            return v;
        }
        let dims = self.ints(&[n, k]);
        self.op(
            "Reshape",
            &[v, dims],
            self.g.value(v).dtype(),
            shape,
            HashMap::new(),
        )
    }
    fn prefix(&mut self, v: ValueId, k: usize) -> ValueId {
        let mut shape = self.g.value(v).shape().to_vec();
        if shape.last() == Some(&Dim::Static(k)) {
            return v;
        }
        *shape.last_mut().unwrap() = Dim::Static(k);
        let start = self.ints(&[0]);
        let end = self.ints(&[k]);
        let axis = self.ints(&[shape.len() - 1]);
        self.op(
            "Slice",
            &[v, start, end, axis],
            self.g.value(v).dtype(),
            shape,
            HashMap::new(),
        )
    }
    fn wide(&mut self, v: ValueId) -> ValueId {
        if self.g.value(v).dtype() == DataType::Float32 {
            v
        } else {
            emit_cast(self.g, v, DataType::Float32, String::new(), self.emitted)
        }
    }
}

fn matrix_shape(g: &Graph, v: ValueId, n: usize, k: usize) -> bool {
    g.value(v).shape() == [Dim::Static(n), Dim::Static(k)]
        || n.checked_mul(k)
            .is_some_and(|size| g.value(v).shape() == [Dim::Static(size)])
}

/// The byte layout has a padded last K block per output channel. Decode each
/// block independently before flattening, so no padding crosses a row boundary.
pub(super) fn projection(
    g: &mut Graph,
    id: NodeId,
    _: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = g.node(id);
    let ([Some(a), Some(w), Some(s), rest @ ..], [Some(y)]) = (node.inputs(), node.outputs())
    else {
        return false;
    };
    let (a, w, s, y) = (*a, *w, *s, *y);
    if rest.len() > 3
        || node.attributes.iter().any(|(k, v)| {
            !matches!(
                k.as_str(),
                "K" | "N" | "bits" | "block_size" | "accuracy_level" | "weight_prepacked"
            ) || v.as_int().is_none()
        })
    {
        return false;
    }
    let attr = |key: &str, default| {
        node.attr(key)
            .and_then(Attribute::as_int)
            .unwrap_or(default)
    };
    let (k, n, bits, block, accuracy) = (
        attr("K", 0),
        attr("N", 0),
        attr("bits", 4),
        attr("block_size", 0),
        attr("accuracy_level", 0),
    );
    if k <= 0
        || n <= 0
        || block < 16
        || !(block as usize).is_power_of_two()
        || !matches!(bits, 2 | 4 | 8)
        || attr("weight_prepacked", 0) != 0
        || !(0..=4).contains(&accuracy)
    {
        return false;
    }
    let (k, n, block, lanes) = (k as usize, n as usize, block as usize, 8 / bits as usize);
    let groups = k.div_ceil(block);
    let Some(padded) = groups
        .checked_mul(block)
        .filter(|&p| p <= i64::MAX as usize)
    else {
        return false;
    };
    let ty = g.value(a).dtype();
    let (z, indices, bias) = (
        rest.first().copied().flatten(),
        rest.get(1).copied().flatten(),
        rest.get(2).copied().flatten(),
    );
    if !matches!(
        ty,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || g.value(s).dtype() != ty
        || g.value(w).dtype() != DataType::Uint8
        || g.value(w).shape()
            != [
                Dim::Static(n),
                Dim::Static(groups),
                Dim::Static(block / lanes),
            ]
        || !matrix_shape(g, s, n, groups)
        || z.is_some_and(|v| {
            g.value(v).dtype() != DataType::Uint8 || !matrix_shape(g, v, n, groups.div_ceil(lanes))
        })
        || indices.is_some_and(|v| {
            g.value(v).dtype() != DataType::Int32
                || !matches!(g.value(v).shape(),[Dim::Static(size)] if *size==k || *size==padded)
        })
        || bias.is_some_and(|v| g.value(v).dtype() != ty || g.value(v).shape() != [Dim::Static(n)])
    {
        return false;
    }
    let name = node.name.clone();
    // Preserve the author's speed/accuracy policy independently of the
    // arithmetic graph. Unnamed results conservatively use exact arithmetic.
    if accuracy != 0
        && let Some(output) = &g.value(y).name
        && !output.is_empty()
    {
        let key = format!("nxrt.quantization.accuracy_level.{output}");
        let mut props = g.model_metadata_props.to_vec();
        props.retain(|p| p.key != key);
        props.push(nxrt_ir::onnx::StringStringEntryProto {
            key,
            value: accuracy.to_string(),
        });
        g.model_metadata_props = props.into();
    }
    let mut b = Builder { g, emitted };
    let codes = b.unpack(w, bits, block);
    let codes = b.matrix(codes, n, padded);
    let codes = b.prefix(codes, k);
    let scales = b.matrix(s, n, groups);
    let mut scales = b.wide(scales);
    let mut zeros = if let Some(z) = z {
        let z = b.matrix(z, n, groups.div_ceil(lanes));
        b.unpack(z, bits, groups)
    } else {
        b.midpoint(scales, bits)
    };
    let shape = vec![Dim::Static(n), Dim::Static(k)];
    let effective = if let Some(i) = indices {
        let i = b.prefix(i, k);
        // ONNX Gather accepts negative indices. Redirect those to a guaranteed
        // out-of-bounds sentinel to preserve the source's failure contract.
        let zero = b.scalar(DataType::Int32, 0i32.to_le_bytes().to_vec());
        let invalid = b.scalar(DataType::Int32, i32::MAX.to_le_bytes().to_vec());
        let negative = b.op(
            "Less",
            &[i, zero],
            DataType::Bool,
            vec![Dim::Static(k)],
            HashMap::new(),
        );
        let idx = b.op(
            "Where",
            &[negative, invalid, i],
            DataType::Int32,
            vec![Dim::Static(k)],
            HashMap::new(),
        );
        for v in [&mut scales, &mut zeros] {
            *v = b.op(
                "Gather",
                &[*v, idx],
                b.g.value(*v).dtype(),
                shape.clone(),
                HashMap::from([("axis".into(), Attribute::Int(1))]),
            );
        }
        1
    } else {
        block
    };
    let weights = b.op(
        "DequantizeLinear",
        &[codes, scales, zeros],
        DataType::Float32,
        shape,
        HashMap::from([
            ("axis".into(), Attribute::Int(1)),
            ("block_size".into(), Attribute::Int(effective as i64)),
        ]),
    );
    let rhs = b.op(
        "Transpose",
        &[weights],
        DataType::Float32,
        vec![Dim::Static(k), Dim::Static(n)],
        HashMap::new(),
    );
    let lhs = b.wide(a);
    let mut product = make_default_node(
        "MatMul",
        vec![Some(lhs), Some(rhs)],
        vec![Some(y)],
        HashMap::new(),
        name.clone(),
    );
    if let Some(bias) = bias {
        let mm = create_typed_value_like(b.g, y, DataType::Float32);
        product.set_outputs(vec![Some(mm)]);
        product.name.clear();
        b.emitted.insert(b.g.insert_node(product));
        let bias = b.wide(bias);
        product = make_default_node(
            "Add",
            vec![Some(mm), Some(bias)],
            vec![Some(y)],
            HashMap::new(),
            name.clone(),
        );
    }
    if ty != DataType::Float32 {
        let result = create_typed_value_like(b.g, y, DataType::Float32);
        product.set_outputs(vec![Some(result)]);
        product.name.clear();
        b.emitted.insert(b.g.insert_node(product));
        product = cast_node(result, y, ty, name);
    }
    b.emitted.insert(b.g.replace_node(id, product));
    true
}
