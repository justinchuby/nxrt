//! Whole-graph acceptance, execution and compiler regression tests.
use super::*;
#[test]
fn inactive_cache_bounds_repacked_weights_and_preserves_recent_shapes() {
    let limit = MAX_INACTIVE_PROFILE_BYTES;
    assert_eq!(profile_suffix_to_keep(limit + 1, 3, [].into_iter()), None);
    assert_eq!(profile_suffix_to_keep(limit, 3, [1].into_iter()), Some(0));
    assert_eq!(
        profile_suffix_to_keep(1, 3, [limit - 1, 1, 0].into_iter()),
        Some(1)
    );
    for profiles in [MAX_CACHED_PREFILL_SHAPES, MAX_CACHED_DECODE_SHAPES] {
        assert_eq!(
            profile_suffix_to_keep(0, profiles - 1, std::iter::repeat(0)),
            Some(profiles - 1)
        );
    }
}

#[test]
fn direct_weight_layout_rejects_channel_reordering_and_padding() {
    assert!(direct_weight_layout([1, 1, 1, 4096]));
    assert!(direct_weight_layout([1, 16, 8, 4]));
    assert!(!direct_weight_layout([1, 1, 2048, 4096]));
    assert!(!direct_weight_layout([1, 1, 1, 7]));
    assert!(!direct_weight_layout([2, 1, 1, 1024]));
}

fn matrix_product_graph(columns: usize) -> Graph {
    use nxrt_ir::static_shape;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [a, b, y] = [[3, 17], [17, columns], [3, columns]]
        .map(|s| graph.create_value(DataType::Float32, static_shape(s)));
    graph.set_inputs(vec![a, b]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    graph
}

fn transposed_product_graph(inner: usize, bias: bool) -> Graph {
    use nxrt_ir::static_shape;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [a, w, b, y] = [[33, inner], [12, inner], [inner, 12], [33, 12]]
        .map(|s| graph.create_value(DataType::Float32, static_shape(s)));
    graph.set_inputs(vec![a, w]);
    graph.set_outputs(vec![y]);
    if bias {
        let c = graph.create_value(DataType::Float32, static_shape([12]));
        graph.add_input(c);
        let mut node = Node::new(NodeId(0), "Gemm", vec![Some(a), Some(w), Some(c)], vec![y]);
        node.attributes
            .insert("transB".into(), nxrt_ir::Attribute::Int(1));
        graph.insert_node(node);
        return graph;
    }
    graph.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(w)], vec![b]));
    graph.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    graph
}

#[test]
fn matrix_layout_requires_a_live_private_transpose() {
    let mut g = transposed_product_graph(64, false);
    let w = g.inputs()[1];
    let t = g.uses(w)[0].0;
    let view = g.node(t).outputs()[0].unwrap();
    let biased = transposed_product_graph(65, true);
    assert!(transposed_weight_port(&biased, biased.inputs()[1], &Default::default()).is_some());
    for trans in [true, false] {
        let tail = batched_affine(trans, 5, 29);
        assert!(transposed_weight_port(&tail, tail.inputs()[1], &Default::default()).is_none());
    }
    let empty = Default::default();
    assert_eq!(
        transposed_weight_port(&g, w, &empty).unwrap().shape(),
        [1, 1, 1, 12 * 64]
    );
    assert!(transposed_weight_port(&g, w, &[t].into()).is_none());
    g.add_output(view);
    assert!(transposed_weight_port(&g, w, &empty).is_none());
    let mut g = transposed_product_graph(64, false);
    let w = g.inputs()[1];
    g.add_output(w);
    assert!(transposed_weight_port(&g, w, &empty).is_none());
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_matrix_transposed_rhs_preserves_rows_and_tails() -> anyhow::Result<()> {
    for k in [64, 65, 768] {
        let a: Vec<_> = (0..33 * k).map(|i| (i % 7) as f32 - 2.).collect();
        let w: Vec<_> = (0..12 * k).map(|i| (i % 29) as f32 - 14.).collect();
        let actual = run_static_metal(&transposed_product_graph(k, false), &[&a, &w])?;
        let bias = [3.; 12];
        let biased = run_static_metal(&transposed_product_graph(k, true), &[&a, &w, &bias])?;
        assert_eq!(actual.len(), 33 * 12);
        assert_eq!(biased.len(), actual.len());
        for (i, &value) in actual.iter().enumerate() {
            let expected: f32 = (0..k).map(|j| a[i / 12 * k + j] * w[i % 12 * k + j]).sum();
            assert_eq!(value, expected, "k={k} index={i}");
            assert_eq!(biased[i], expected + 3., "biased k={k} index={i}");
        }
    }
    Ok(())
}

#[test]
fn matrix_layout_requires_a_private_right_operand() {
    let mut g = matrix_product_graph(12);
    let a = g.inputs()[0];
    let b = g.inputs()[1];
    assert!(private_matrix_rhs(&g, b));
    assert!(!private_matrix_rhs(&g, a));
    let y = g.outputs()[0];
    g.add_output(b);
    assert!(!private_matrix_rhs(&g, b));
    g.set_outputs(vec![y]);
    let copy = g.create_value(DataType::Float32, nxrt_ir::static_shape([17, 12]));
    g.insert_node(Node::new(NodeId(1), "Identity", vec![Some(b)], vec![copy]));
    assert!(!private_matrix_rhs(&g, b));
}

#[test]
#[ignore = "requires a Drift Metal backend with the optional matrix input"]
fn metal_matrix_profile_keeps_only_aligned_imports() -> anyhow::Result<()> {
    use nxrt_ir::{TensorData, WeightRef};
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let api = backend.primitive_api;
    assert!(
        api.matrix_input.is_some(),
        "rebuild the Metal backend with nxrt_drift_matrix_input_v1"
    );
    for (matrix, columns, mapped) in [
        (true, 1024, true),
        (true, 1025, false),
        (false, 1024, false),
    ] {
        let mut api = api.clone();
        if !matrix {
            api.matrix_input = None;
        }
        let mut g = matrix_product_graph(columns);
        let w = g.inputs()[1];
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![17, columns],
                    vec![0; 17 * columns * 4],
                )
                .into(),
            ),
        );
        let mut kernel = prepare_graph_kernel(
            Device::open_device(api, 0)?,
            &g,
            crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
            &[],
            None,
        )?;
        assert_eq!(kernel.mapped_input_slots(), &[1]);
        kernel.set_profile_constants(&[false, true])?;
        assert_eq!(
            kernel.is_mapped_slot,
            [false, mapped],
            "matrix={matrix}, columns={columns}"
        );
        assert_eq!(kernel.repack_bytes, 17 * columns.next_multiple_of(4) * 4);
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_matrix_right_operand_preserves_dense_rows_and_tails() -> anyhow::Result<()> {
    let left: Vec<_> = (0..51).map(|i| (i % 7) as f32 - 2.).collect();
    for columns in [12, 13, 1024] {
        let right: Vec<_> = (0..17 * columns).map(|i| (i % 29) as f32 - 14.).collect();
        let actual = run_static_metal(&matrix_product_graph(columns), &[&left, &right])?;
        for (i, &value) in actual.iter().enumerate() {
            let expected: f32 = (0..17)
                .map(|k| left[i / columns * 17 + k] * right[k * columns + i % columns])
                .sum();
            assert_eq!(value, expected, "columns={columns} index={i}");
        }
    }
    Ok(())
}

mod projections;
pub(super) use projections::*;

mod cache;
use cache::*;

mod packed;

mod attention;
pub(super) use attention::*;

mod convolution;
use convolution::*;

mod filters;
use filters::*;

mod arithmetic;
use arithmetic::*;

mod resize;
pub(super) use resize::*;

mod spatial;

#[test]
fn terminal_projection_replay_checks_all_ports_and_preserves_selection() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, RUNTIME_DOMAIN, packed_matmul, sample_logits, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([1, 32]));
    let w = g.create_value(DataType::Uint8, static_shape([136]));
    let c = g.create_value(DataType::Float32, static_shape([4]));
    let params = g.create_value(DataType::Float32, static_shape([sample_logits::PARAMS_LEN]));
    let [raw, scores] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 4])));
    let token = g.create_value(DataType::Int32, static_shape([sample_logits::RESULT_LEN]));
    g.set_inputs(vec![x, w, c, params]);
    g.set_outputs(vec![raw, scores, token]);
    let mut projection = Node::new(
        NodeId(0),
        packed_matmul::OP,
        vec![Some(x), Some(w)],
        vec![raw],
    )
    .with_domain(RUNTIME_DOMAIN);
    projection
        .attributes
        .insert("format".into(), Attribute::String("gguf:q8_0".into()));
    projection
        .attributes
        .insert("shape".into(), Attribute::Ints(vec![4, 32]));
    g.insert_node(projection);
    g.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(c), Some(raw)],
        vec![scores],
    ));
    g.insert_node(
        Node::new(
            NodeId(2),
            sample_logits::OP,
            vec![Some(scores), Some(params)],
            vec![token],
        )
        .with_domain(RUNTIME_DOMAIN),
    );
    assert!(admits_source(&g));
    assert!(!admits_source_on_target(&g, || false, |_| true));
    assert!(!admits_source_on_target(&g, || true, |_| false));
    let mut consumed = g.clone();
    let copy = consumed.create_value(DataType::Int32, static_shape([sample_logits::RESULT_LEN]));
    consumed.insert_node(Node::new(
        NodeId(3),
        "Identity",
        vec![Some(token)],
        vec![copy],
    ));
    assert!(!admits_source(&consumed));
    let mut input = g.clone();
    let ids = input.create_value(DataType::Int32, static_shape([2]));
    input.add_input(ids);
    assert!(!admits_source(&input));
    assert_eq!(plan::lowered(&g, true)?.unwrap().steps.len(), 3);
    assert!(plan::lowered(&g, false)?.is_none());
    for (id, dims) in [
        (w, vec![132]),
        (x, vec![2, 32]),
        (raw, vec![1, 1]),
        (c, vec![5]),
        (params, vec![6]),
    ] {
        let mut bad = g.clone();
        bad.value_mut(id).set_shape(static_shape(dims));
        assert!(plan::lowered(&bad, true)?.is_none());
    }
    g.set_opset_import(RUNTIME_DOMAIN, 2);
    assert!(plan::lowered(&g, true)?.is_none());
    Ok(())
}

fn mask_max_graph(columns: usize) -> Graph {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, y, scores] =
        [(); 3].map(|_| g.create_value(DataType::Float32, static_shape([1, columns])));
    let mask = g.create_value(DataType::Bool, static_shape([1, columns]));
    let max = g.create_value(DataType::Float32, static_shape([1, 1]));
    g.set_inputs(vec![x, y]);
    g.set_outputs(vec![max]);
    g.insert_node(Node::new(
        NodeId(0),
        "Less",
        vec![Some(x), Some(y)],
        vec![mask],
    ));
    let mut cast = Node::new(NodeId(1), "Cast", vec![Some(mask)], vec![scores]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    g.insert_node(cast);
    g.insert_node(Node::new(
        NodeId(2),
        "ReduceMax",
        vec![Some(scores)],
        vec![max],
    ));
    g
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_wide_mask_max_includes_last_tile() -> anyhow::Result<()> {
    for n in [65535, 65536, 65792, 65793] {
        let g = mask_max_graph(n);
        let zeros = vec![0.; n];
        let mut flags = zeros.clone();
        assert_eq!(run_static_metal(&g, &[&zeros, &flags])?, [0.]);
        flags[n - 1] = 1.;
        assert_eq!(run_static_metal(&g, &[&zeros, &flags])?, [1.]);
    }
    Ok(())
}

#[test]
fn wide_mask_tiles_require_exact_boolean_values_and_complete_tiles() {
    use super::operators::wide_mask_tiles;
    let graph = mask_max_graph(65536);
    let max = graph.node(graph.value(graph.outputs()[0]).producer().unwrap());
    let input = max.input_values().next().unwrap();
    let shape = [1, 1, 1, 65536];
    assert_eq!(
        wide_mask_tiles(&graph, input, shape, 8),
        Some([1, 1, 256, 256])
    );
    assert_eq!(wide_mask_tiles(&graph, graph.inputs()[0], shape, 8), None);
    assert_eq!(wide_mask_tiles(&graph, input, shape, 4), None);
    for other in [[1, 1, 1, 65280], [1, 1, 1, 65537], [1, 1, 2, 65536]] {
        assert_eq!(wide_mask_tiles(&graph, input, other, 8), None);
    }
}
