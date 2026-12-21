use std::sync::Arc;

use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};

const CAP: usize = 6;
pub(super) const CACHE: [usize; 4] = [1, 2, CAP, 2];
pub(super) const ROW: [usize; 4] = [1, 2, 1, 2];

pub(super) fn authored(index: i64, escape: bool) -> Graph {
    use DataType::{Bool, Float16, Float32, Int64};

    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [pk, pv, uk, uv, q, pos] = [
        ("pk", Float16, CACHE.as_slice()),
        ("pv", Float16, CACHE.as_slice()),
        ("uk", Float16, ROW.as_slice()),
        ("uv", Float16, ROW.as_slice()),
        ("q", Float32, ROW.as_slice()),
        ("position_ids", Int64, &[1, 1]),
    ]
    .map(|(name, dtype, shape)| {
        let value = g.create_named_value(name, dtype, static_shape(shape.iter().copied()));
        g.add_input(value);
        value
    });
    let [index, first, limit, step, axes] = [
        ("gather_index", &[][..], &[index][..]),
        ("range_first", &[], &[0]),
        ("range_limit", &[], &[CAP as i64]),
        ("range_step", &[], &[1]),
        ("query_axes", &[2], &[1, 3]),
    ]
    .map(|(name, dims, ints)| {
        let id = g.create_named_value(name, Int64, static_shape(dims.iter().copied()));
        g.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                Int64,
                dims.to_vec(),
                ints.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ))),
        );
        id
    });
    let mut op =
        |name, kind, inputs: &[ValueId], dtype, shape: &[usize], attrs: &[(&str, Attribute)]| {
            let output = g.create_named_value(name, dtype, static_shape(shape.iter().copied()));
            let mut node = Node::new(
                NodeId(0),
                kind,
                inputs.iter().copied().map(Some).collect(),
                vec![output],
            );
            node.attributes.extend(
                attrs
                    .iter()
                    .map(|(name, value)| ((*name).into(), value.clone())),
            );
            g.insert_node(node);
            output
        };
    let start = op(
        "start",
        "Gather",
        &[pos, index],
        Int64,
        &[1],
        &[("axis", Attribute::Int(1))],
    );
    let scatter = [
        ("axis", Attribute::Int(2)),
        ("mode", Attribute::String(b"linear".to_vec())),
    ];
    let nk = op(
        "nk",
        "TensorScatter",
        &[pk, uk, start],
        Float16,
        &CACHE,
        &scatter,
    );
    let nv = op(
        "nv",
        "TensorScatter",
        &[pv, uv, start],
        Float16,
        &CACHE,
        &scatter,
    );
    let widen = [("to", Attribute::Int(i64::from(Float32.to_onnx())))];
    let k = op("widened_k", "Cast", &[nk], Float32, &CACHE, &widen);
    let v = op("widened_v", "Cast", &[nv], Float32, &CACHE, &widen);
    let cols = op("cols", "Range", &[first, limit, step], Int64, &[CAP], &[]);
    let rows = op("rows", "Unsqueeze", &[pos, axes], Int64, &[1, 1, 1, 1], &[]);
    let mask = op(
        "mask",
        "LessOrEqual",
        &[cols, rows],
        Bool,
        &[1, 1, 1, CAP],
        &[],
    );
    let y = op("y", "Attention", &[q, k, v, mask], Float32, &ROW, &[]);
    for id in [nk, nv, y] {
        g.add_output(id);
    }
    if escape {
        g.add_output(k);
    }
    g
}
