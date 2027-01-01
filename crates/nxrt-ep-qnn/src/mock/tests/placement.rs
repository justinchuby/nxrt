use super::*;

#[test]
fn legacy_placement_does_not_probe_exclusive_qnn_for_leaf_support() {
    use nxrt_ep_api::EpId;
    use nxrt_session::{EpCandidate, OnnxLoadLimits, PlacementPlanner};

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let input = add_val(&mut graph, "x", DataType::Float32, &[2]);
    let output = add_val(&mut graph, "y", DataType::Float32, &[2]);
    graph.add_input(input);
    graph.add_output(output);
    let relu = add_op(&mut graph, "Relu", vec![Some(input)], vec![Some(output)]);
    let mut cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
    cpu.initialize(&Default::default()).unwrap();
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(cpu);
    for fallback in [None, Some(cpu.clone())] {
        let exclusive = fallback.is_none();
        let (runtime, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        let mut npu = QnnExecutionProvider::with_shared_context(
            QnnSharedContext::new(runtime).unwrap(),
            None,
        );
        if let Some(fallback) = fallback {
            npu = npu.with_host_fallback(fallback).unwrap();
        }
        let plan = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), Arc::new(npu)),
            EpCandidate::from_provider(EpId(1), cpu.clone()),
        ])
        .plan(&graph, None, &OnnxLoadLimits::default())
        .unwrap();
        assert_eq!(
            plan.summary().contains("requires a closed source region"),
            exclusive
        );
        if exclusive {
            assert_eq!(plan.heterogeneous.node_placement[&relu], EpId(1));
        }
    }
}

#[test]
fn qnn_source_offers_keep_retained_regions_indivisible() {
    use nxrt_ep_api::SourceRegionClaim;

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, bias, sum, clipped, y] = ["x", "bias", "sum", "clipped", "y"]
        .map(|name| add_val(&mut graph, name, DataType::Float32, &[1, 4]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    set_inline_init(
        &mut graph,
        bias,
        DataType::Float32,
        vec![1, 4],
        [1_f32, 2., 3., 4.].map(f32::to_le_bytes).concat(),
    );
    let add = add_op(
        &mut graph,
        "Add",
        vec![Some(x), Some(bias)],
        vec![Some(sum)],
    );
    let retained = [add_op(
        &mut graph,
        "Relu",
        vec![Some(sum)],
        vec![Some(clipped)],
    )];
    let mul = add_op(
        &mut graph,
        "Mul",
        vec![Some(clipped), Some(bias)],
        vec![Some(y)],
    );
    let (runtime, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
    let provider =
        QnnExecutionProvider::with_shared_context(QnnSharedContext::new(runtime).unwrap(), None);
    struct Inline;
    impl nxrt_ir::graph_rewrite::InitializerResolver for Inline {
        fn bytes<'a>(&'a self, weight: &'a WeightRef) -> Option<&'a [u8]> {
            match weight {
                WeightRef::Inline(tensor) => Some(tensor.data.as_slice()),
                _ => None,
            }
        }
    }
    let resolver = Inline;
    let whole = SourceRegionClaim::query(&provider, &graph, &resolver, None).unwrap();
    let [whole] = whole.as_slice() else {
        panic!("expected one whole offer, got {whole:?}");
    };
    assert_eq!(whole.node_ids, [add, retained[0], mul]);

    for overridable in [false, true] {
        if overridable {
            graph.set_inputs(vec![bias, x]);
        }
        let offers = SourceRegionClaim::query_with_retained_regions(
            &provider,
            &graph,
            &resolver,
            None,
            &[&retained],
        )
        .unwrap();
        let [first, last] = offers.as_slice() else {
            panic!("expected two offers separated by the retained region, got {offers:?}");
        };
        for (claim, node, input, output) in [(first, add, x, sum), (last, mul, clipped, y)] {
            assert_eq!(claim.node_ids, [node]);
            let expected_inputs = if overridable {
                vec![bias, input]
            } else {
                vec![input]
            };
            assert_eq!(claim.input_values, expected_inputs);
            assert_eq!(claim.output_values, [output]);
        }
    }
    let observed = telemetry.lock().unwrap();
    assert!(observed.ops_added.is_empty(), "discovery must not compile");
    assert_eq!(observed.graphs_finalized, 0);
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_preprocessing_keeps_integer_exactness_and_float_precision_on_qnn() {
    use nxrt_session::{InferenceSession, Tensor};

    let ints = |data: [i32; 4]| {
        data.into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let floats = |data: [f32; 4]| {
        data.into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let wide_ints = |data: [i64; 4]| data.map(i64::to_le_bytes).concat();
    let wide = 1_i64 << 40;
    let unit = 1_i64 << 32;
    for (config, op, dtype, output_dtype, attributes, input, expected) in [
        (
            QnnConfig::htp(),
            "Binarizer",
            DataType::Int32,
            DataType::Int32,
            vec![("threshold", Attribute::Float(16_777_216.0))],
            ints([16_777_216, 16_777_217, i32::MIN, i32::MAX]),
            ints([0, 1, 0, 1]),
        ),
        (
            QnnConfig::htp(),
            "Imputer",
            DataType::Int32,
            DataType::Int32,
            vec![
                ("replaced_value_int64", Attribute::Int(16_777_217)),
                ("imputed_value_int64s", Attribute::Ints(vec![-2, 5])),
            ],
            ints([16_777_217, 16_777_216, 0, 16_777_217]),
            ints([-2, 16_777_216, 0, 5]),
        ),
        (
            QnnConfig::gpu(),
            "Binarizer",
            DataType::Int64,
            DataType::Int64,
            vec![("threshold", Attribute::Float(wide as f32))],
            wide_ints([wide, wide + 1, i64::MIN, i64::MAX]),
            wide_ints([0, 1, 0, 1]),
        ),
        (
            QnnConfig::gpu(),
            "Binarizer",
            DataType::Int64,
            DataType::Int64,
            vec![("threshold", Attribute::Float(i64::MAX as f32))],
            wide_ints([wide, wide + 1, i64::MIN, i64::MAX]),
            wide_ints([0, 0, 0, 0]),
        ),
        (
            QnnConfig::gpu(),
            "Imputer",
            DataType::Int64,
            DataType::Int64,
            vec![
                ("replaced_value_int64", Attribute::Int(wide + 1)),
                (
                    "imputed_value_int64s",
                    Attribute::Ints(vec![i64::MAX, i64::MIN]),
                ),
            ],
            wide_ints([wide + 1, wide, wide + 2, wide + 1]),
            wide_ints([i64::MAX, wide, wide + 2, i64::MIN]),
        ),
        (
            QnnConfig::gpu(),
            "Imputer",
            DataType::Float32,
            DataType::Float32,
            vec![
                ("replaced_value_float", Attribute::Float(f32::NAN)),
                ("imputed_value_floats", Attribute::Floats(vec![3.0, 4.0])),
            ],
            floats([f32::NAN, -0.0, f32::INFINITY, f32::NAN]),
            floats([3.0, -0.0, f32::INFINITY, 4.0]),
        ),
        (
            QnnConfig::gpu(),
            "Scaler",
            DataType::Int32,
            DataType::Float32,
            vec![
                ("offset", Attribute::Floats(vec![2.0, -1.0])),
                ("scale", Attribute::Floats(vec![0.5])),
            ],
            ints([1, 2, 3, 4]),
            floats([-0.5, 1.5, 0.5, 2.5]),
        ),
        (
            QnnConfig::gpu(),
            "Scaler",
            DataType::Int64,
            DataType::Float32,
            vec![
                ("offset", Attribute::Floats(vec![wide as f32])),
                ("scale", Attribute::Floats(vec![2.0_f32.powi(-17)])),
            ],
            wide_ints([wide + 1, wide + (1 << 17), -wide, 0]),
            floats([0.0, 1.0, -16_777_216.0, -8_388_608.0]),
        ),
        (
            QnnConfig::gpu(),
            "Normalizer",
            DataType::Int32,
            DataType::Float32,
            vec![("norm", Attribute::String(b"L2".to_vec()))],
            ints([3, -4, 0, 0]),
            floats([0.6, -0.8, 0.0, 0.0]),
        ),
        (
            QnnConfig::gpu(),
            "Normalizer",
            DataType::Int64,
            DataType::Float32,
            vec![("norm", Attribute::String(b"L2".to_vec()))],
            wide_ints([3 * unit, -4 * unit, 0, 0]),
            floats([0.6, -0.8, 0.0, 0.0]),
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", dtype, &[2, 2]);
        let y = add_val(&mut graph, "y", output_dtype, &[2, 2]);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .extend(attributes.into_iter().map(|(key, attr)| (key.into(), attr)));
        graph.insert_node(node);
        let unsupported = if matches!(op, "Scaler" | "Normalizer") {
            vec![
                QnnConfig::htp(),
                QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16),
            ]
        } else if dtype == DataType::Int64 {
            vec![QnnConfig::htp()]
        } else {
            vec![]
        };
        for other in unsupported {
            let backend = other.backend;
            let (runtime, _) = mock_runtime(other, false, false, false);
            let provider = QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            );
            let unsupported = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .execution_provider(Arc::new(provider))
                .build();
            assert!(
                unsupported.is_err(),
                "{op} {dtype:?} must fail on {backend:?}"
            );
        }
        let backend = config.backend;
        let (runtime, telemetry) = mock_runtime(config, false, false, false);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        let partition = session.graph().nodes().values().next().unwrap();
        assert_eq!(crate::compiled_qnn_backend(partition), Some(backend));
        let input = Tensor::from_raw(dtype, vec![2, 2], &input).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].as_bytes(),
            expected,
            "{op}"
        );
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}

#[test]
#[cfg_attr(miri, ignore = "drives full InferenceSession")]
fn ml_float64_preprocessing_preserves_comparisons_bits_and_reductions_on_adreno() {
    use nxrt_session::{InferenceSession, Tensor};

    let huge = 2.0f64.powi(200);
    let tiny = 2.0f64.powi(-537);
    let nan = f64::from_bits(0x7ff8_0000_0000_0067);
    // The small terms are lost one at a time but move the final Float32
    // quotient across a rounding midpoint if added together first.
    let midpoint = 2.0f64.powi(-25) + 2.0f64.powi(-50);
    let small = 2.0f64.powi(-54);
    let reordered = (1.0 / (1.0 + (midpoint + 8.0 * small))) as f32;
    assert_eq!(reordered, 1.0f32.next_down());
    for (op, shape, dtype, values, attrs) in [
        (
            "Binarizer",
            vec![4],
            DataType::Float64,
            vec![1.0, 1.0f64.next_up(), nan, f64::INFINITY],
            vec![("threshold", Attribute::Float(1.0))],
        ),
        (
            "Imputer",
            vec![2, 2],
            DataType::Float64,
            vec![nan, -0.0, 1.0f64.next_up(), f64::INFINITY],
            vec![
                ("replaced_value_float", Attribute::Float(f32::NAN)),
                ("imputed_value_floats", Attribute::Floats(vec![3.0, 4.0])),
            ],
        ),
        (
            "Imputer",
            vec![2, 2],
            DataType::Float64,
            vec![1.0, 1.0f64.next_up(), nan, -0.0],
            vec![
                ("replaced_value_float", Attribute::Float(1.0)),
                ("imputed_value_floats", Attribute::Floats(vec![3.0])),
            ],
        ),
        (
            "Scaler",
            vec![1, 3],
            DataType::Float32,
            vec![16_777_217.0, 16_777_216.0, 16_777_215.0],
            vec![
                ("offset", Attribute::Floats(vec![16_777_216.0])),
                ("scale", Attribute::Floats(vec![0.5])),
            ],
        ),
        (
            "Normalizer",
            vec![2],
            DataType::Float32,
            vec![-3.0, -6.0],
            vec![("norm", Attribute::String("MAX".into()))],
        ),
        (
            "Normalizer",
            vec![3, 2],
            DataType::Float32,
            vec![-2.0, -4.0, -0.0, 0.0, nan, 1.0],
            vec![("norm", Attribute::String("MAX".into()))],
        ),
        (
            "Normalizer",
            vec![2, 2],
            DataType::Float32,
            vec![huge, -2.0 * huge, -0.0, 0.0],
            vec![("norm", Attribute::String("L1".into()))],
        ),
        (
            "Normalizer",
            vec![10],
            DataType::Float32,
            [&[1.0, midpoint][..], &[small; 8]].concat(),
            vec![("norm", Attribute::String("L1".into()))],
        ),
        (
            "Normalizer",
            vec![2, 2],
            DataType::Float32,
            vec![tiny, -tiny, huge, -2.0 * huge],
            vec![("norm", Attribute::String("L2".into()))],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = add_val(&mut graph, "x", DataType::Float64, &shape);
        let y = add_val(&mut graph, "y", dtype, &shape);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .extend(attrs.into_iter().map(|(key, attr)| (key.into(), attr)));
        graph.insert_node(node);
        if op == "Binarizer" {
            let config = QnnConfig::gpu().with_gpu(|gpu| gpu.precision = GpuPrecision::Float16);
            let (narrow, _) = mock_runtime(config, false, false, false);
            let error = crate::lowering::lower_graph_candidates(&narrow, &graph, None)
                .into_values()
                .next()
                .unwrap()
                .expect_err("Float64 preprocessing must not allow implicit FP16");
            assert!(
                error.to_string().contains("user-provided precision"),
                "{error}"
            );
            let config = QnnConfig::gpu();
            let policy = MockPolicy {
                backend_id: config.backend.expected_backend_id(),
                reject_float64_outputs: true,
                ..Default::default()
            };
            let (rejects_wide, _) = mock_runtime_with_policy(config, policy);
            let error = crate::lowering::lower_graph_candidates(&rejects_wide, &graph, None)
                .into_values()
                .next()
                .unwrap()
                .expect_err("Float64 preprocessing must honor QAIRT validation");
            assert!(error.to_string().contains("ElementWiseSelect"), "{error}");
        }
        let bytes: Vec<_> = values.into_iter().flat_map(f64::to_le_bytes).collect();
        let input = Tensor::from_raw(DataType::Float64, shape, &bytes).unwrap();
        let expected = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .build()
            .unwrap()
            .run(&[("x", &input)])
            .unwrap();
        let (runtime, telemetry) = mock_runtime(QnnConfig::gpu(), false, false, false);
        let mut qnn = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(QnnExecutionProvider::with_shared_context(
                QnnSharedContext::new(runtime).unwrap(),
                None,
            )))
            .build()
            .unwrap();
        assert_eq!(qnn.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(qnn.execution_provider_fallback_report().is_none());
        assert_eq!(
            crate::compiled_qnn_backend(qnn.graph().nodes().values().next().unwrap()),
            Some(QnnBackendKind::Gpu)
        );
        let actual = qnn.run(&[("x", &input)]).unwrap();
        assert_eq!(actual[0].shape, expected[0].shape);
        assert_eq!(actual[0].dtype, dtype);
        if dtype == DataType::Float64 {
            assert_eq!(actual[0].as_bytes(), expected[0].as_bytes(), "{op}");
        } else {
            if input.shape == [10] {
                assert_eq!(expected[0].to_vec_f32()[0], 1.0);
            }
            for (got, want) in actual[0]
                .to_vec_f32()
                .into_iter()
                .zip(expected[0].to_vec_f32())
            {
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "{op}: {got} != {want}"
                );
            }
        }
        assert_eq!(telemetry.lock().unwrap().graphs_executed, 1);
    }
}
