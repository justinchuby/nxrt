use super::*;

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_shared_attention_mask_bounds_handle_holes_and_empty_rows() -> anyhow::Result<()> {
    // Smallest block-aligned split-K cache. Even with the last key
    // visible, ceil-dividing 65 blocks leaves trailing splits empty.
    check_shared_attention_mask_bound(260)?;
    check_shared_attention_mask_bound(1024)?;
    check_shared_attention_mask_bound(1025)?;
    check_shared_attention_mask_bound(4096)
}

fn check_shared_attention_mask_bound(keys: i32) -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let q = value(&mut graph, 0, [1, 1, 1, 4]);
    let k = value(&mut graph, 1, [1, 1, keys, 4]);
    let v = value(&mut graph, 2, [1, 1, keys, 4]);
    let visibility = value(&mut graph, 3, [1, 1, 1, keys]);
    let zero = graph.create_value(DataType::Float32, static_shape([]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 1, keys as usize]));
    for id in [q, k, v, visibility, zero] {
        graph.add_input(id);
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(visibility), Some(zero)],
        vec![mask],
    ));
    for layer in 0..2 {
        let output = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 4]));
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(layer + 1),
            "Attention",
            vec![Some(q), Some(k), Some(v), Some(mask)],
            vec![output],
        ));
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![1.; 4],
        vec![0.; keys as usize * 4],
        vec![0.; keys as usize * 4],
        vec![0.; keys as usize],
        vec![0.],
        vec![0.; 4],
        vec![0.; 4],
    ];
    values[2][..4].fill(2.);
    values[2][32..36].fill(6.);
    values[1][(keys as usize - 1) * 4] = f32::NAN;
    values[3][0] = 1.;
    values[3][8] = 1.;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert_eq!(values[5], [4.; 4]);
    assert_eq!(values[6], [4.; 4]);
    values[3][8] = 0.;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert_eq!(values[5], [2.; 4]);
    assert_eq!(values[6], [2.; 4]);
    values[3][0] = 0.;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert_eq!(values[5], [0.; 4]);
    assert_eq!(values[6], [0.; 4]);
    values[1][0] = f32::NAN;
    values[3][0] = 1.;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert!(values[5].iter().chain(&values[6]).all(|x| x.is_nan()));
    let last = keys as usize - 1;
    values[3][0] = 0.;
    values[3][last] = 1.;
    values[1][last * 4] = 0.;
    values[2][last * 4..last * 4 + 4].fill(9.);
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
    assert_eq!(values[5], [9.; 4]);
    assert_eq!(values[6], [9.; 4]);
    if keys % 4 == 0 {
        // Split-K visits both ends of the cache. Positive infinity ties
        // share mass across splits, while negative infinity has no mass.
        values[3][0] = 1.;
        values[1][0] = f32::INFINITY;
        values[1][last * 4] = f32::INFINITY;
        host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
        assert_eq!(values[5], [5.5; 4]);
        assert_eq!(values[6], [5.5; 4]);
        values[1][0] = f32::NEG_INFINITY;
        values[1][last * 4] = f32::NEG_INFINITY;
        host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5, 6])?;
        assert_eq!(values[5], [0.; 4]);
        assert_eq!(values[6], [0.; 4]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_clip_upper_bound_only() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};
    let device = metal_device()?;
    let mut graph = ir();
    let data = graph.create_value(DataType::Float32, static_shape([4]));
    let upper = graph.create_value(DataType::Float32, static_shape([]));
    let output = graph.create_value(DataType::Float32, static_shape([4]));
    graph.add_input(data);
    graph.add_input(upper);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Clip",
        vec![Some(data), None, Some(upper)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![f32::NEG_INFINITY, -1., f32::NAN, 8.],
        vec![2.],
        vec![0.; 4],
    ];
    host_run(&executable, &mut values, &[0, 1], &[2])?;
    assert_eq!(&values[2][..2], [f32::NEG_INFINITY, -1.]);
    assert!(values[2][2].is_nan());
    assert_eq!(values[2][3], 2.);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_packed_expert_routes() -> anyhow::Result<()> {
    for (tokens, local_topk) in [(1, false), (2, false), (2, true)] {
        for swiglu in [false, true] {
            let graph = packed_expert_routes_graph(tokens, swiglu, local_topk);
            check_whole_graph_packed_expert_routes(&graph, tokens, swiglu, local_topk)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_retained_packed_expert_routes() -> anyhow::Result<()> {
    let mut graph = packed_expert_routes_graph(2, false, false);
    retain_expert_dequantize(&mut graph)?;
    check_whole_graph_packed_expert_routes(&graph, 2, false, false)
}

#[test]
fn whole_graph_packed_grouped_projection_admission() -> anyhow::Result<()> {
    use crate::drift::graph::{admits_source, diagnose_source_rejection};
    use nxrt_ir::{Node, NodeId};

    let canonical = packed_expert_routes_graph(2, false, false);
    let decoded = canonical.node(NodeId(0)).outputs()[0].unwrap();
    let mut retained = canonical.clone();
    retain_expert_dequantize(&mut retained)?;

    let mut unverified = retained.clone();
    let key = nxrt_ir::ModelFunctionKey::from_node(unverified.node(NodeId(0)));
    unverified
        .model_functions
        .get_mut(&key)
        .unwrap()
        .declaration
        .node[0]
        .op_type = "Identity".into();
    assert!(!admits_source(&unverified));
    assert!(diagnose_source_rejection(&unverified).contains("unspecialized model_functions"));

    for mut graph in [canonical, retained] {
        assert!(
            admits_source(&graph),
            "{}",
            diagnose_source_rejection(&graph)
        );

        let mut exposed = graph.clone();
        exposed.add_output(decoded);
        assert!(!admits_source(&exposed));
        assert!(diagnose_source_rejection(&exposed).contains("GroupedMatMul"));

        let outside = graph.create_value(
            graph.value(decoded).dtype(),
            graph.value(decoded).shape().to_vec(),
        );
        graph.insert_node(Node::new(
            NodeId(2),
            "Neg",
            vec![Some(decoded)],
            vec![outside],
        ));
        graph.add_output(outside);
        assert!(!admits_source(&graph));
        assert!(diagnose_source_rejection(&graph).contains("GroupedMatMul"));
    }
    Ok(())
}

#[test]
fn whole_graph_retained_grouped_requires_transferable_host_buffers() -> anyhow::Result<()> {
    use crate::drift::graph::{admits_source_on_backend, whole_graph_capable};
    use mldrift_sys::v5::{NXRT_DRIFT_FFI_HOST_VISIBLE, NXRT_DRIFT_FFI_THREAD_TRANSFER};

    let canonical = packed_expert_routes_graph(2, false, false);
    let mut retained = canonical.clone();
    retain_expert_dequantize(&mut retained)?;

    for (capabilities, expected) in [
        (NXRT_DRIFT_FFI_HOST_VISIBLE, false),
        (NXRT_DRIFT_FFI_THREAD_TRANSFER, false),
        (
            NXRT_DRIFT_FFI_HOST_VISIBLE | NXRT_DRIFT_FFI_THREAD_TRANSFER,
            true,
        ),
    ] {
        assert_eq!(
            admits_source_on_backend(&retained, || whole_graph_capable(u64::from(capabilities))),
            expected,
            "retained projection with capabilities {capabilities:#x}"
        );
    }
    assert!(admits_source_on_backend(&canonical, || {
        panic!("canonical source admission must not probe the backend")
    }));
    Ok(())
}

#[test]
fn whole_graph_retained_grouped_requires_bindable_bank() -> anyhow::Result<()> {
    use crate::{drift::graph::admits_source, packed_grouped};
    use nxrt_ir::{
        NodeId,
        dequantize_packed::Format,
        graph_rewrite::{OptimizationPass, PassContext},
        quantized_grouped::PACKED_OP,
    };
    use nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion;

    let cases = [(2, true), (3, false)];
    // Even expert counts immediately below and above the signed byte limit.
    #[cfg(target_pointer_width = "64")]
    let cases = cases
        .into_iter()
        .chain([(119_304_646, true), (119_304_648, false)]);
    for (groups, bindable) in cases {
        let mut canonical = packed_grouped_graph(2, false, false, Format::Q4_0, [groups, 1, 32]);
        let mut retained = canonical.clone();
        retain_expert_dequantize(&mut retained)?;
        assert_eq!(
            admits_source(&retained),
            bindable,
            "retained Q4_0: {groups} experts"
        );
        QuantizedGroupedFusion::selecting(packed_grouped::accepts)
            .run(&mut canonical, &PassContext::new())?;
        assert_eq!(
            canonical.node(NodeId(1)).op_type,
            PACKED_OP,
            "standalone Q4_0: {groups} experts"
        );
    }
    Ok(())
}

#[test]
fn whole_graph_retained_grouped_does_not_claim_consumers() -> anyhow::Result<()> {
    use crate::drift::graph::admits_source;
    use nxrt_ir::{DataType, Dim, Node, NodeId, static_shape};

    let mut retained = packed_expert_routes_graph(2, false, false);
    retain_expert_dequantize(&mut retained)?;
    let projection = retained.outputs()[0];
    let consumer = retained.create_value(DataType::Float32, static_shape([2, 2, 2]));
    retained.insert_node(Node::new(
        NodeId(2),
        "Neg",
        vec![Some(projection)],
        vec![consumer],
    ));
    retained.set_outputs(vec![consumer]);
    assert!(
        !admits_source(&retained),
        "a supported consumer is still outside the retained proof"
    );

    let mut empty = packed_expert_routes_graph(2, false, false);
    retain_expert_dequantize(&mut empty)?;
    let routes = empty.inputs()[2];
    let projection = empty.outputs()[0];
    empty.value_mut(routes).set_dim(1, Dim::Static(0));
    empty.value_mut(projection).set_dim(1, Dim::Static(0));
    assert!(
        !admits_source(&empty),
        "empty routes stay on standalone dispatch"
    );
    Ok(())
}

fn dense_expert_graph() -> nxrt_ir::Graph {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let bank = graph.create_named_value("w", DataType::Float32, static_shape([2, 2, 2]));
    let ids = graph.create_named_value("ids", DataType::Int64, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2, 2]));
    let bytes = [1_f32, 2., 3., 4., 5., 6., 7., 8.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    graph.set_initializer(
        bank,
        WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![2, 2, 2], bytes).into()),
    );
    graph.set_inputs(vec![x, ids]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(bank), Some(ids)],
        vec![y],
    ));
    graph
}

#[test]
fn dense_expert_graph_requires_whole_graph_support() {
    let graph = dense_expert_graph();
    assert!(crate::drift::graph::admits_source(&graph));
    assert!(!crate::drift::graph::admits_source_on_backend(
        &graph,
        || false
    ));
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_dense_expert_routes() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId};
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let graph = dense_expert_graph();
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let x = [1_f32, 0., 0., 2.];
    let cpu = DeviceId::cpu();
    let run = |ids: [i64; 4], result: &mut [f32; 8]| {
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(x.as_ptr().cast()),
                    DataType::Float32,
                    &[2, 2],
                    &[2, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(ids.as_ptr().cast()),
                    DataType::Int64,
                    &[2, 2],
                    &[2, 1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &[2, 2, 2],
                &[4, 2, 1],
                cpu,
            )],
        )
    };
    let mut result = [0.; 8];
    for invalid in [-1, 2, 1_i64 << 32] {
        assert!(run([1, 0, 0, invalid], &mut result).is_err());
        assert_eq!(result, [0.; 8]);
    }
    run([1, 0, 0, 1], &mut result)?;
    assert_eq!(result, [5., 6., 1., 2., 6., 8., 14., 16.]);
    Ok(())
}

#[test]
fn whole_graph_leaves_runtime_dense_banks_to_standalone_dispatch() {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([3, 2, 5]));
    let routes = graph.create_named_value("routes", DataType::Int64, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2, 5]));
    graph.set_inputs(vec![x, w, routes]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(w), Some(routes)],
        vec![y],
    ));
    assert!(!crate::drift::graph::admits_source(&graph));
    assert!(crate::drift::graph::diagnose_source_rejection(&graph).contains("GroupedMatMul"));
}

fn packed_expert_routes_graph(tokens: usize, swiglu: bool, local_topk: bool) -> nxrt_ir::Graph {
    packed_grouped_graph(
        tokens,
        swiglu,
        local_topk,
        nxrt_ir::dequantize_packed::Format::Q4K,
        [2, 2, 256],
    )
}
