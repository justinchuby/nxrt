use super::*;

fn opts(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn ctx_of(pairs: &[(&str, &str)]) -> Result<EpContextDumpConfig> {
    SessionBuilder::parse_options(&opts(pairs))
}

#[test]
fn optimization_folds_shape_after_inferring_slice_with_folded_bounds() {
    use nxrt_ir::{DataType, Dim, Graph, Node, NodeId, TensorData, WeightRef, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 14);
    let data = graph.create_named_value("data", DataType::Float32, static_shape([4]));
    let start = graph.create_named_value("start", DataType::Int64, static_shape([1]));
    let end = graph.create_named_value("end", DataType::Int64, static_shape([1]));
    let axis = graph.create_symbol(None);
    let sliced = graph.create_named_value("sliced", DataType::Float32, vec![Dim::Symbolic(axis)]);
    let output = graph.create_named_value("output", DataType::Int64, static_shape([1]));
    graph.add_input(data);
    graph.add_output(output);
    graph.set_initializer(
        start,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 1i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(data)], vec![end]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Slice",
        vec![Some(data), Some(start), Some(end)],
        vec![sliced],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Shape",
        vec![Some(sliced)],
        vec![output],
    ));

    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let ep = session_build::auto_detect_cpu_ep().unwrap();
    let ctx = PreparationOptions::Provider.pass_context(&weights);
    nxrt_ep_ops::optimize::standard(&mut graph, &ctx, ep.as_ref()).unwrap();

    let WeightRef::Inline(output_data) = &graph.initializers()[&output] else {
        panic!("expected an inline output for Shape(Slice(...))");
    };
    assert_eq!(&output_data.data[..], &3i64.to_le_bytes());
}

#[test]
fn runtime_policy_propagates_to_executor_and_enforces_ordered_cuda_requirement() {
    use nxrt_ir::{DataType, Graph, Node, NodeId, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let input = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    let output = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(input)],
        vec![output],
    ));

    let cpu = session_build::auto_detect_cpu_ep().unwrap();
    let policy = SessionRuntimePolicy::default().with_log_growing_symbols(true);
    let session = SessionBuilder::new()
        .model_graph(
            graph.clone(),
            std::sync::Arc::new(nxrt_loader::WeightStore::new()),
        )
        .execution_provider(cpu.clone())
        .runtime_policy(policy)
        .build()
        .unwrap();
    assert_eq!(session.runtime_policy, policy);

    let err = match SessionBuilder::new()
        .model_graph(graph, std::sync::Arc::new(nxrt_loader::WeightStore::new()))
        .execution_providers(ExecutionProviderOrder::new(cpu.clone()).then(cpu))
        .runtime_policy(SessionRuntimePolicy::default().with_require_cuda(true))
        .build()
    {
        Err(err) => err,
        Ok(_) => panic!("require_cuda with non-CUDA primary in ordered list must fail"),
    };
    assert!(matches!(err, SessionError::ExecutionProviderUnavailable(_)));
}

#[test]
fn explicit_execution_provider_is_retained_by_builder() {
    let builder =
        SessionBuilder::new().execution_provider(session_build::auto_detect_cpu_ep().unwrap());
    assert!(matches!(
        builder.execution_policy,
        ExecutionPolicy::Explicit(_)
    ));
    let overridden = builder.device(DevicePreference::Cpu);
    assert!(matches!(
        overridden.execution_policy,
        ExecutionPolicy::Auto(DevicePreference::Cpu)
    ));
}

#[test]
fn model_source_setters_are_mutually_exclusive() {
    let bytes_last = SessionBuilder::new()
        .model("/nonexistent/ignored.onnx")
        .model_bytes(vec![1, 2, 3]);
    assert!(matches!(
        bytes_last.model_source.as_ref(),
        Some(ModelSource::Bytes(bytes)) if bytes == &[1, 2, 3]
    ));

    let path_last = SessionBuilder::new()
        .model_bytes(vec![1, 2, 3])
        .model("/tmp/selected.onnx");
    assert!(matches!(
        path_last.model_source.as_ref(),
        Some(ModelSource::Path(path)) if path == Path::new("/tmp/selected.onnx")
    ));
}

#[test]
fn inference_rejects_compiler_switches_and_unknown_keys() {
    for (key, value) in [
        ("optimization", "all"),
        ("opset_conversion", "auto"),
        ("optimisation", "all"),
    ] {
        assert!(
            matches!(ctx_of(&[(key, value)]), Err(SessionError::UnknownOption { key: rejected }) if rejected == key)
        );
    }
}

#[test]
fn basic_folding_does_not_enable_fusion() {
    let passes = nxrt_optimizer::default_passes();
    assert_eq!(
        passes.iter().map(|pass| pass.name()).collect::<Vec<_>>(),
        ["ConstantFolding", "DeadNodeElimination"]
    );
}

// ── EPContext dump options ──────────────────────────────────────────────

#[test]
fn ep_context_defaults_to_disabled() {
    let ctx = ctx_of(&[]).unwrap();
    assert_eq!(ctx, EpContextDumpConfig::default());
    assert!(!ctx.enable);
    assert_eq!(ctx.file_path, None);
    assert_eq!(ctx.embed_mode, 1);
}

#[test]
fn ep_context_enable_parses_bool_forms() {
    for (v, want) in [
        ("1", true),
        ("0", false),
        ("true", true),
        ("TRUE", true),
        ("false", false),
        ("False", false),
    ] {
        let ctx = ctx_of(&[("ep.context_enable", v)]).unwrap();
        assert_eq!(ctx.enable, want, "value {v:?}");
    }
}

#[test]
fn ep_context_enable_rejects_garbage() {
    let err = ctx_of(&[("ep.context_enable", "yes")]).unwrap_err();
    assert!(matches!(
        err,
        SessionError::InvalidOption { key, value, .. }
            if key == "ep.context_enable" && value == "yes"
    ));
}

#[test]
fn ep_context_file_path_parses_and_empty_clears() {
    let ctx = ctx_of(&[("ep.context_file_path", "/out/net_ctx.onnx")]).unwrap();
    assert_eq!(ctx.file_path, Some(PathBuf::from("/out/net_ctx.onnx")));

    // Empty value falls back to the `<orig>_ctx.onnx` default (None).
    let ctx = ctx_of(&[("ep.context_file_path", "")]).unwrap();
    assert_eq!(ctx.file_path, None);
}

#[test]
fn ep_context_embed_mode_parses_and_rejects() {
    assert_eq!(
        ctx_of(&[("ep.context_embed_mode", "0")])
            .unwrap()
            .embed_mode,
        0
    );
    assert_eq!(
        ctx_of(&[("ep.context_embed_mode", "1")])
            .unwrap()
            .embed_mode,
        1
    );

    let err = ctx_of(&[("ep.context_embed_mode", "2")]).unwrap_err();
    assert!(matches!(
        err,
        SessionError::InvalidOption { key, value, expected }
            if key == "ep.context_embed_mode" && value == "2" && expected == "0, 1"
    ));
}

#[test]
fn ep_context_options_combine() {
    let ctx = SessionBuilder::parse_options(&opts(&[
        ("ep.context_enable", "1"),
        ("ep.context_file_path", "/tmp/out_ctx.onnx"),
        ("ep.context_embed_mode", "0"),
    ]))
    .unwrap();
    assert!(ctx.enable);
    assert_eq!(ctx.file_path, Some(PathBuf::from("/tmp/out_ctx.onnx")));
    assert_eq!(ctx.embed_mode, 0);
}
