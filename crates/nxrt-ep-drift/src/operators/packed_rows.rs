//! Fuse row selection before unpacking. The original table, scales and
//! optional packed zero points remain independent resident candidates.
use super::gather_block_quantized::Gather;
pub(super) const OP: &str = "PackedRows";
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, ValueId, WeightRef, as_static_shape, graph_rewrite,
};

pub(super) struct PackedRows;
impl graph_rewrite::OptimizationPass for PackedRows {
    fn name(&self) -> &str {
        "DriftPackedRows"
    }
    fn run(&self, g: &mut Graph, _: &graph_rewrite::PassContext) -> graph_rewrite::Result<()> {
        let groups = g
            .nodes()
            .values()
            .filter(|n| n.op_type == "DequantizeLinear")
            .filter_map(|n| recognize(g, n))
            .collect::<Vec<_>>();
        if !groups.is_empty() {
            crate::drift::rewrite::install(g, groups)?;
        }
        Ok(())
    }
}

fn producer<'a>(g: &'a Graph, v: ValueId, op: &str) -> Option<&'a Node> {
    let n = g.node(g.value(v).producer()?);
    (n.op_type == op
        && n.is_default_domain()
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
        && g.effective_opset(n)? == 29
        && n.outputs() == [Some(v)])
    .then_some(n)
}

fn scalar(g: &Graph, id: ValueId, ty: DataType) -> Option<&[u8]> {
    if !g.is_constant_initializer(id) {
        return None;
    }
    let WeightRef::Inline(t) = g.initializer(id)? else {
        return None;
    };
    (t.dtype == ty && t.dims.is_empty()).then_some(t.data.as_slice())
}

fn recognize(g: &Graph, dq: &Node) -> Option<(Vec<NodeId>, Node)> {
    let [Some(y)] = *dq.outputs() else {
        return None;
    };
    let [Some(x), Some(s), Some(z)] = *dq.inputs() else {
        return None;
    };
    let dq = producer(g, y, "DequantizeLinear")?;
    if dq.attributes.len() != 2
        || dq.attr("axis")?.as_int()? != -1
        || g.value(y).dtype() != DataType::Float32
    {
        return None;
    }
    let block = dq.attr("block_size")?.as_int()?;
    let scale = producer(g, s, "Gather")?;
    let [Some(scales), Some(index)] = *scale.inputs() else {
        return None;
    };
    if !scale.attributes.is_empty() {
        return None;
    }
    let bits = producer(g, x, "Unpack")?.attr("bits")?.as_int()?;
    if !matches!(bits, 2 | 4 | 8) || block < 16 {
        return None;
    }
    let mut ids = vec![scale.id()];
    let mut unpack = |v| {
        let n = producer(g, v, "Unpack")?;
        let [Some(bytes), Some(count)] = *n.inputs() else {
            return None;
        };
        if n.attributes.len() != 1 || n.attr("bits")?.as_int()? != bits {
            return None;
        }
        let count = i64::from_le_bytes(scalar(g, count, DataType::Int64)?.try_into().ok()?);
        let rows = producer(g, bytes, "Gather")?;
        let [Some(data), Some(i)] = *rows.inputs() else {
            return None;
        };
        if i != index || !rows.attributes.is_empty() {
            return None;
        }
        ids.extend([rows.id(), n.id()]);
        Some((data, usize::try_from(count).ok()?))
    };
    let (data, width) = unpack(x)?;
    let mut inputs = vec![Some(data), Some(index), Some(scales)];
    if let Some((zeros, count)) = unpack(z) {
        if count != width.div_ceil(usize::try_from(block).ok()?) {
            return None;
        }
        inputs.push(Some(zeros));
    } else {
        let expand = producer(g, z, "Expand")?;
        let [Some(mid), Some(dims)] = *expand.inputs() else {
            return None;
        };
        let shape = producer(g, dims, "Shape")?;
        if !expand.attributes.is_empty()
            || !shape.attributes.is_empty()
            || shape.inputs() != [Some(s)]
            || scalar(g, mid, DataType::Uint8)? != [1u8 << (bits - 1)]
        {
            return None;
        }
        ids.extend([shape.id(), expand.id()]);
    }
    let mut node = Node::new(dq.id(), OP, inputs, vec![y]);
    node.set_domain(crate::drift::DRIFT_DOMAIN);
    node.version = Some(1);
    for (key, value) in [("bits", bits), ("block_size", block), ("quantize_axis", -1)] {
        node.attributes.insert(key.into(), Attribute::Int(value));
    }
    let spec = decode(g, &node, 1)?;
    if spec.output.last() != Some(&width) {
        return None;
    }
    ids.push(dq.id());
    Some((ids, node))
}

// Replay accepts only a complete static signature. The graph kernel
// publishes the logical width, including for scalar row indices.
pub(super) fn decode(g: &Graph, node: &Node, opset: u64) -> Option<Gather> {
    if opset != 1
        || !crate::drift::rewrite::dense_call(g, node, OP)
        || !matches!(
            node.inputs(),
            [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), Some(_)]
        )
        || node.attributes.len() != 3
        || node.attr("quantize_axis")?.as_int()? != -1
        || node.attr("bits")?.as_int().is_none()
        || node.attr("block_size")?.as_int().is_none()
    {
        return None;
    }
    let [Some(y)] = *node.outputs() else {
        return None;
    };
    let shapes = node
        .inputs()
        .iter()
        .flatten()
        .map(|&i| as_static_shape(g.value(i).tensor_shape()?))
        .collect::<Option<Vec<_>>>()?;
    let types = node
        .inputs()
        .iter()
        .flatten()
        .map(|&i| g.value(i).dtype())
        .collect::<Vec<_>>();
    let spec = Gather::geometry(node, opset, &shapes)?;
    (spec.supports(&types)
        && g.value(y).dtype() == DataType::Float32
        && as_static_shape(g.value(y).tensor_shape()?)? == spec.output)
        .then_some(spec)
}

#[test]
fn packed_rows_replays_both_zero_point_forms_and_preserves_escaping_rows() {
    use nxrt_ir::{
        graph_rewrite::{OptimizationPass, PassContext},
        static_shape,
    };
    for explicit in [false, true] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        g.set_opset_import("com.microsoft", 1);
        let table = g.create_named_value("table", DataType::Uint8, static_shape([2, 18]));
        let index = g.create_named_value("index", DataType::Int32, static_shape([]));
        let scales = g.create_named_value("scales", DataType::Float32, static_shape([2, 3]));
        let mut inputs = vec![Some(table), Some(index), Some(scales)];
        if explicit {
            inputs.push(Some(g.create_named_value(
                "zeros",
                DataType::Uint8,
                static_shape([2, 2]),
            )));
        }
        for &i in inputs.iter().flatten() {
            g.add_input(i);
        }
        let y = g.create_named_value("y", DataType::Float32, static_shape([36]));
        g.add_output(y);
        let mut gather = Node::new(NodeId(0), "GatherBlockQuantized", inputs, vec![y]);
        gather.set_domain("com.microsoft");
        gather
            .attributes
            .insert("block_size".into(), Attribute::Int(16));
        g.insert_node(gather);
        nxrt_optimizer::MicrosoftDomainLowering::new()
            .run(&mut g, &PassContext::new())
            .unwrap();
        let mut shared = g.clone();
        let rows = shared
            .nodes()
            .values()
            .find(|node| node.op_type == "Unpack")
            .unwrap()
            .outputs()[0]
            .unwrap();
        shared.add_output(rows);
        PackedRows.run(&mut shared, &PassContext::new()).unwrap();
        assert!(shared.nodes().values().all(|node| node.op_type != OP));
        crate::drift::rewrite::controlled(&PackedRows, &mut g);
        assert_eq!(g.nodes().len(), 1);
        let replay = crate::drift::rewrite::reload(g);
        let call = replay.nodes().values().next().unwrap();
        let spec = decode(&replay, call, 1).unwrap();
        assert_eq!(spec.output, [36]);
        assert_eq!(call.inputs().len(), 3 + usize::from(explicit));
        let mut malformed = call.clone();
        malformed
            .attributes
            .insert("bits".into(), Attribute::Int(8));
        assert!(decode(&replay, &malformed, 1).is_none());
    }
}
