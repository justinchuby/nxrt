//! Preserve the logical coefficient table. A later provider can choose
//! different packing, transpose handling or explicit weight dequantization.
use super::*;

fn value(t: &LoweredTensor) -> Option<ValueId> {
    if let LoweredTensor::OnnxValue { value_id, .. } = t {
        Some(*value_id)
    } else {
        None
    }
}

pub(in crate::lowering) fn freeze(g: &Graph, n: &Node, u: &LoweredUnit) -> Option<Node> {
    if !u.consumed_nodes.iter().all(|&id| builtin(g, g.node(id))) {
        return None;
    }
    let [Some(a), Some(rhs)] = n.inputs() else {
        return None;
    };
    let [Some(y)] = n.outputs() else { return None };
    let producer = |v| g.value(v).producer().map(|id| g.node(id));
    let rhs = producer(*rhs)?;
    let transposed = rhs.op_type == "Transpose";
    let w = if transposed {
        producer(rhs.inputs()[0]?)?
    } else {
        rhs
    };
    if w.op_type != "DequantizeLinear" {
        return None;
    }
    // The accepted unit may leave either floating boundary intact, or
    // consume the quantizer even when a shared DQ remains in the graph.
    let x = u.ops.iter().flat_map(|op| &op.inputs).find_map(value)?;
    let z = u.ops.last()?.outputs.first().and_then(value)?;
    let lhs = if x == *a { None } else { Some(producer(*a)?) };
    let out = if z == *y { None } else { Some(producer(z)?) };
    if lhs.is_some_and(|d| {
        !builtin(g, d) || d.op_type != "DequantizeLinear" || d.inputs().first() != Some(&Some(x))
    }) || out.is_some_and(|q| {
        !builtin(g, q) || q.op_type != "QuantizeLinear" || q.inputs().first() != Some(&Some(*y))
    }) {
        return None;
    }
    let mut inputs = Vec::new();
    let mut axes = Vec::new();
    let mut blocks = Vec::new();
    for (data, op) in [(Some(x), lhs), (Some(w.inputs()[0]?), Some(w)), (None, out)] {
        if data.is_some() {
            inputs.push(data)
        }
        if let Some(q) = op {
            inputs.push(Some(q.inputs().get(1).copied().flatten()?));
            inputs.push(q.inputs().get(2).copied().flatten());
            axes.push(integer(q, "axis", 1)?);
            blocks.push(integer(q, "block_size", 0)?);
        } else {
            inputs.extend([None, None]);
            axes.push(0);
            blocks.push(0);
        }
    }
    let mut call = Node::new(n.id(), Kind::Weight.signature().0, inputs, vec![z]);
    call.set_domain(DOMAIN);
    call.version = Some(1);
    call.attributes.insert(
        "compute".into(),
        Attribute::Int(i64::from(g.value(*y).dtype().to_onnx())),
    );
    call.attributes
        .insert("transB".into(), Attribute::Int(i64::from(transposed)));
    call.attributes.insert("axes".into(), Attribute::Ints(axes));
    call.attributes
        .insert("blocks".into(), Attribute::Ints(blocks));
    Some(call)
}

fn a16(g: &Graph, scale: ValueId, t: &LoweredTensor) -> bool {
    let (lo, hi) = match value(t).map(|id| g.value(id).dtype()) {
        Some(DataType::Int16) => (-32768, 32767),
        Some(DataType::Uint16) => (0, 65535),
        _ => return false,
    };
    g.value(scale).dtype() == DataType::Float16
        && g.value(scale).shape().is_empty()
        && matches!(*t.quant(),QuantEncoding::ScaleOffset{scale,offset} if finite_fp16_affine_range(scale,-offset,lo,hi))
}

pub(super) fn replay(
    call: &Call<'_>,
    runtime: &QnnRuntime,
    g: &Graph,
    r: Option<&dyn InitializerResolver>,
) -> Option<LoweredUnit> {
    let n = call.node;
    let backend = runtime.backend();
    let compute = DataType::from_onnx(i32::try_from(n.attr("compute")?.as_int()?).ok()?)?;
    if !matches!(compute, DataType::Float16 | DataType::Float32) {
        return None;
    }
    let transpose_rhs = match n.attr("transB")?.as_int()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let ports = n.inputs();
    let boundary = |i: usize, id: ValueId, base: usize| {
        if ports[base].is_some() {
            return call.tensor(backend, g, r, i);
        }
        if ports[base + 1].is_some()
            || call.axes[i] != 0
            || call.blocks[i] != 0
            || g.value(id).dtype() != compute
        {
            return None;
        }
        Some(LoweredTensor::OnnxValue {
            value_id: id,
            data_type: onnx_to_qnn_dtype(compute)?,
            dims: require_static_dims(backend, g, id).ok()?,
            quant: QuantEncoding::None,
        })
    };
    let a = boundary(0, ports[0]?, 1)?;
    let y = boundary(2, n.outputs()[0]?, 6)?;
    let w = ports[3]?;
    let dims = exact_storage(g, w, r)?;
    let weights = call.tensor(backend, g, r, 1)?;
    let shape = |t: &LoweredTensor| t.dims().iter().map(|&d| d as usize).collect::<Vec<_>>();
    if dims.contains(&0) || matmul(&shape(&a), &dims, transpose_rhs)? != shape(&y) {
        return None;
    }
    let dtype = g.value(w).dtype();
    let block = usize::try_from(call.blocks[1]).ok()?;
    let signed = matches!(dtype, DataType::Int4 | DataType::Int8);
    let eligible = backend == QnnBackendKind::Htp
        && runtime.config().htp.precision == HtpPrecision::Float16
        && signed
        && compute == DataType::Float16
        && block >= 16
        && block.is_power_of_two()
        && dims.len() == 2
        && normalize_axis(call.axes[1], 2, &n.name).ok()? == u32::from(transpose_rhs)
        && g.value(ports[4]?).dtype() == DataType::Float16
        && ports[1].is_some_and(|s| a16(g, s, &a))
        && ports[6].is_some_and(|s| a16(g, s, &y));
    let try_block = |codes: BwFloatBlockCodes<'_>| {
        if !eligible
            || !matches!(
                (dtype, &codes),
                (DataType::Int8, BwFloatBlockCodes::Int8)
                    | (DataType::Int4, BwFloatBlockCodes::Int4(_))
            )
        {
            return None;
        }
        let block = BlockProjection {
            weight: w,
            scale: ports[4]?,
            zero_point: ports[5],
            transposed: transpose_rhs,
            k: dims[usize::from(transpose_rhs)],
            n: dims[usize::from(!transpose_rhs)],
            block,
        };
        let unit = block
            .build(g, n.id(), codes, r, vec![n.id()], (a.clone(), y.clone()))
            .ok()?;
        validate_lowered_unit(runtime, g, r, &unit).ok()?;
        Some(unit)
    };
    if let Some(unit) = try_block(BwFloatBlockCodes::Int8) {
        return Some(unit);
    }
    WeightRequest {
        matmul: n,
        weight_vid: w,
        weight_dims: weights.dims().to_vec(),
        weight_bytes: read_initializer_bytes(g, w, r)?,
        weight_quant: weights.quant().clone(),
        weight_qnn_dtype: weights.data_type(),
        act_tensor: a.clone(),
        out_tensor: y.clone(),
        consumed: vec![n.id()],
        compute,
        transpose_rhs,
    }
    .select(
        runtime,
        g,
        r,
        eligible && dtype == DataType::Int4,
        try_block,
    )?
    .ok()
}
