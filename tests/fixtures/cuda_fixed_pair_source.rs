use std::sync::Arc;

use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};

const CAP: usize = 6;
pub(super) const CACHE: [usize; 4] = [1, 2, CAP, 2];
pub(super) const ROW: [usize; 4] = [1, 2, 1, 2];
pub(super) const PREFILL_ROWS: usize = 2;
pub(super) const PREFILL_CACHE: [usize; 4] = [1, 2, 8, 2];
// Cross the d128 kernel's 16-key tile boundary before filling capacity.
pub(super) const SINGLETON_FLASH_CAPACITY: usize = 18;
pub(super) const TRANSITION_CAPACITY: usize = 16;

pub(super) fn authored(index: i64, escape: bool) -> Graph {
    authored_fixed(index, escape, ROW[2], CACHE[2])
}

pub(super) fn authored_transition(index: i64, escape: bool) -> Graph {
    let mut graph = authored_fixed(index, escape, PREFILL_ROWS, TRANSITION_CAPACITY);
    let width = Dim::Symbolic(graph.intern_symbol("fixed_pair_query_rows"));
    for (name, axis) in [
        ("uk", 2),
        ("uv", 2),
        ("q", 2),
        ("position_ids", 1),
        ("rows", 2),
        ("mask", 2),
        ("y", 2),
    ] {
        let (id, value) = graph
            .values()
            .iter()
            .find(|(_, value)| value.name.as_deref() == Some(name))
            .expect("authored fixed-pair port");
        let mut shape = value.shape().to_vec();
        shape[axis] = width;
        graph.value_mut(id).set_shape(shape);
    }
    graph
}

pub(super) fn authored_fixed(index: i64, escape: bool, query: usize, capacity: usize) -> Graph {
    use DataType::{Bool, Float16, Float32, Int64};

    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let cache = [1, 2, capacity, 2];
    let row = [1, 2, query, 2];
    let [pk, pv, uk, uv, q, pos] = [
        ("pk", Float16, cache.as_slice()),
        ("pv", Float16, cache.as_slice()),
        ("uk", Float16, row.as_slice()),
        ("uv", Float16, row.as_slice()),
        ("q", Float32, row.as_slice()),
        ("position_ids", Int64, &[1, query]),
    ]
    .map(|(name, dtype, shape)| {
        let value = g.create_named_value(name, dtype, static_shape(shape.iter().copied()));
        g.add_input(value);
        value
    });
    let [index, first, limit, step, axes] = [
        ("gather_index", &[][..], &[index][..]),
        ("range_first", &[], &[0]),
        ("range_limit", &[], &[i64::try_from(capacity).unwrap()]),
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
        &cache,
        &scatter,
    );
    let nv = op(
        "nv",
        "TensorScatter",
        &[pv, uv, start],
        Float16,
        &cache,
        &scatter,
    );
    let widen = [("to", Attribute::Int(i64::from(Float32.to_onnx())))];
    let k = op("widened_k", "Cast", &[nk], Float32, &cache, &widen);
    let v = op("widened_v", "Cast", &[nv], Float32, &cache, &widen);
    let cols = op(
        "cols",
        "Range",
        &[first, limit, step],
        Int64,
        &[capacity],
        &[],
    );
    let rows = op(
        "rows",
        "Unsqueeze",
        &[pos, axes],
        Int64,
        &[1, 1, query, 1],
        &[],
    );
    let mask = op(
        "mask",
        "LessOrEqual",
        &[cols, rows],
        Bool,
        &[1, 1, query, capacity],
        &[],
    );
    let y = op("y", "Attention", &[q, k, v, mask], Float32, &row, &[]);
    for id in [nk, nv, y] {
        g.add_output(id);
    }
    if escape {
        g.add_output(k);
    }
    g
}
