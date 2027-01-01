use super::*;
use nxrt_ir::{Attribute, Dim, NodeId, ValueId, static_shape};

fn node(name: &str, inputs: u32) -> Node {
    Node::new(
        NodeId(0),
        name,
        (0..inputs).map(|i| Some(ValueId(i))).collect(),
        vec![ValueId(inputs)],
    )
}

#[test]
fn runtime_metadata_survives_onnx_and_checks_target_and_layouts() -> anyhow::Result<()> {
    runtime_matrix(None)
}

#[test]
#[ignore = "requires a built Drift Metal backend"]
fn metal_reloaded_runtime_kernels() -> anyhow::Result<()> {
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = Backend::load(std::path::Path::new(&path))?;
    #[cfg(feature = "fusion-ablation")]
    let backend = {
        let mut backend = backend;
        let rules = crate::fusion::Rules::RULES;
        backend.primitive_api.ablation = nxrt_optimizer::ablation::Ablation::default()
            .without_exact(
                rules
                    .iter()
                    .filter(|r| r.optional() && r.descriptor().2 != "compiler")
                    .cloned(),
            )
            .with_registry(rules);
        backend
    };
    runtime_matrix(Some(Arc::new(DriftProvider::with_native_compiler(
        backend,
    )?)))
}

fn runtime_matrix(provider: Option<Arc<dyn ExecutionProvider>>) -> anyhow::Result<()> {
    use DataType::{Float32, Int32, Int64, Uint8};
    use nxrt_ir::{RUNTIME_DOMAIN, packed_matmul, quantized_grouped, sample_logits};
    let metal = Target {
        metal: true,
        subgroup: true,
        max_x: 256,
    };
    for (op, inputs, outputs) in [
        (
            sample_logits::OP,
            vec![
                (Float32, vec![1, 320]),
                (Float32, vec![sample_logits::PARAMS_LEN]),
            ],
            vec![(Int32, vec![sample_logits::RESULT_LEN])],
        ),
        (
            packed_matmul::OP,
            vec![(Float32, vec![1, 32]), (Uint8, vec![136])],
            vec![(Float32, vec![1, 4])],
        ),
        (
            packed_matmul::PARALLEL_OP,
            vec![
                (Float32, vec![1, 32]),
                (Uint8, vec![136]),
                (Uint8, vec![272]),
            ],
            vec![(Float32, vec![1, 4]), (Float32, vec![1, 8])],
        ),
        (
            quantized_grouped::PACKED_OP,
            vec![
                (Float32, vec![1, 32]),
                (Uint8, vec![272]),
                (Int64, vec![1, 2]),
            ],
            vec![(Float32, vec![1, 2, 4])],
        ),
    ] {
        let mut g = Graph::new();
        g.set_opset_import(RUNTIME_DOMAIN, 1);
        let args = inputs
            .iter()
            .enumerate()
            .map(|(index, (ty, dims))| {
                let v = g.create_named_value(
                    format!("x{index}"),
                    *ty,
                    static_shape(dims.iter().copied()),
                );
                g.add_input(v);
                Some(v)
            })
            .collect();
        let results = outputs
            .iter()
            .map(|(ty, dims)| {
                let v = g.create_value(*ty, static_shape(dims.iter().copied()));
                g.add_output(v);
                v
            })
            .collect();
        let mut n = Node::new(NodeId(0), op, args, results);
        n.set_domain(RUNTIME_DOMAIN);
        n.version = Some(1);
        match op {
            packed_matmul::PARALLEL_OP => {
                n.attributes.insert("depth".into(), Attribute::Int(32));
                n.attributes
                    .insert("widths".into(), Attribute::Ints(vec![4, 8]));
                n.attributes.insert(
                    "weight_dtypes".into(),
                    Attribute::Ints(vec![Uint8 as i64; 2]),
                );
            }
            sample_logits::OP => {}
            _ => {
                let shape = if op == packed_matmul::OP {
                    vec![4, 32]
                } else {
                    vec![2, 4, 32]
                };
                n.attributes
                    .insert("format".into(), Attribute::String("gguf:q8_0".into()));
                n.attributes.insert("shape".into(), Attribute::Ints(shape));
            }
        }
        g.insert_node(n);
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g))?;
        drop(g);
        let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        let n = g.nodes().values().next().unwrap();
        assert_eq!(n.local_opset(), None);
        let entry = MetadataOp::resolve(n, g.effective_opset(n).unwrap()).unwrap();
        let shapes = inputs
            .iter()
            .map(|(_, d)| static_shape(d.iter().copied()))
            .collect::<Vec<_>>();
        let types = inputs.iter().map(|(t, _)| *t).collect::<Vec<_>>();
        let matched = entry.supports(metal, &shapes, &types);
        let KernelMatch::Supported {
            required_input_layouts: Some(layouts),
            output_layouts,
            ..
        } = matched
        else {
            panic!("{op}: {matched:?}")
        };
        assert_eq!(layouts, vec![TensorLayout::contiguous(); inputs.len()]);
        assert_eq!(
            output_layouts,
            vec![TensorLayout::contiguous(); outputs.len()]
        );
        assert!(
            !entry
                .supports(
                    Target {
                        metal: false,
                        ..metal
                    },
                    &shapes,
                    &types
                )
                .is_supported()
        );
        if op == sample_logits::OP {
            for insufficient in [
                Target {
                    subgroup: false,
                    ..metal
                },
                Target {
                    max_x: 255,
                    ..metal
                },
            ] {
                assert!(!entry.supports(insufficient, &shapes, &types).is_supported());
            }
            assert!(crate::sample_logits::accepts_graph(&g, n));
            let mut wrong = shapes.clone();
            wrong[1] = static_shape([6]);
            assert!(!entry.supports(metal, &wrong, &types).is_supported());
        }
        if op != sample_logits::OP {
            let mut stale = shapes.clone();
            stale[1] = static_shape([135]);
            assert!(!entry.supports(metal, &stale, &types).is_supported());
        }
        assert!(MetadataOp::resolve(n, 2).is_none());
        let mut foreign = n.clone();
        foreign.overload = "future".into();
        assert!(MetadataOp::resolve(&foreign, 1).is_none());
        if let Some(ep) = &provider {
            let mut session = nxrt_session::InferenceSession::from_graph_with_provider(
                g,
                Arc::new(nxrt_loader::WeightStore::default()),
                std::path::Path::new("."),
                Arc::clone(ep),
                None,
            )?;
            assert!(session.execution_provider_fallback_report().is_none());
            run_runtime_kernel(op, &mut session)?;
        }
    }
    Ok(())
}

#[test]
fn metadata_selection_requires_the_matching_domain_and_revision() {
    for (name, since) in [
        ("TfIdfVectorizer", 9),
        ("NegativeLogLikelihoodLoss", 12),
        ("SoftmaxCrossEntropyLoss", 12),
        ("LayerNormalization", 17),
        ("RotaryEmbedding", 23),
    ] {
        let mut op = node(name, 3);
        assert!(MetadataOp::resolve(&op, since - 1).is_none(), "{name}");
        assert!(MetadataOp::resolve(&op, since).is_some(), "{name}");
        op.set_domain("example.org");
        assert!(MetadataOp::resolve(&op, since).is_none(), "{name}");
    }
    let mut op = node("FusedMatMul", 2);
    op.set_domain("com.microsoft");
    assert!(MetadataOp::resolve(&op, 1).is_some());
    assert!(MetadataOp::resolve(&op, 2).is_none());
    op.set_domain(drift::DRIFT_DOMAIN);
    assert!(MetadataOp::resolve(&op, 1).is_none());
}

#[test]
fn rotary_checks_metadata_and_reserves_the_optional_position_slot() {
    let op = node("RotaryEmbedding", 3);
    let entry = MetadataOp::resolve(&op, 29).unwrap();
    let shapes = [
        static_shape([1, 4, 2, 16]),
        static_shape([1, 2, 8]),
        static_shape([1, 2, 8]),
    ];
    let KernelMatch::Supported {
        workspace_planning,
        required_input_layouts,
        output_layouts,
        ..
    } = entry.supports(Target::default(), &shapes, &[DataType::Float32; 3])
    else {
        panic!("valid preselected caches rejected")
    };
    assert!(matches!(workspace_planning, WorkspacePlanning::Metadata));
    assert_eq!(required_input_layouts.unwrap().len(), 4);
    assert_eq!(output_layouts.len(), 1);
    assert!(
        !entry
            .supports(Target::default(), &shapes, &[DataType::Int32; 3])
            .is_supported()
    );
}

#[test]
fn latent_attention_keeps_the_optional_value_cache_slot() {
    let mut op = Node::new(
        NodeId(0),
        "PagedAttention",
        (0..8)
            .map(|i| (!matches!(i, 2 | 4)).then_some(ValueId(i)))
            .collect(),
        vec![ValueId(8), ValueId(9)],
    );
    op.set_domain("com.microsoft");
    op.attributes
        .insert("kv_cache_layout".into(), Attribute::String("LATENT".into()));
    for (key, value) in [("num_heads", 2), ("kv_num_heads", 1), ("v_head_size", 2)] {
        op.attributes.insert(key.into(), Attribute::Int(value));
    }
    let token = Dim::Symbolic(Graph::new().intern_symbol("token"));
    let shapes = [
        vec![token, Dim::Static(6)],
        vec![token, Dim::Static(3)],
        vec![],
        static_shape([4, 1, 4, 3]),
        vec![],
        static_shape([3]),
        static_shape([2]),
        static_shape([2, 2]),
    ];
    use DataType::{Float16, Int32, Undefined};
    let types = [
        Float16, Float16, Undefined, Float16, Undefined, Int32, Int32, Int32,
    ];
    let matched = MetadataOp::resolve(&op, 1)
        .unwrap()
        .supports(Target::default(), &shapes, &types);
    let KernelMatch::Supported { output_layouts, .. } = matched else {
        panic!("{matched:?}")
    };
    assert_eq!(output_layouts.len(), 3);
}

#[test]
fn random_like_requires_no_input_layout_and_rejects_string_storage() {
    let op = node("RandomUniformLike", 1);
    let entry = MetadataOp::resolve(&op, 22).unwrap();
    let shapes = [static_shape([3])];
    assert!(matches!(
        entry.supports(Target::default(), &shapes, &[DataType::Float32]),
        KernelMatch::Supported {
            required_input_layouts: None,
            ..
        }
    ));
    assert!(
        matches!(entry.supports(Target::default(),&shapes, &[DataType::String]),
        KernelMatch::Unsupported { reason } if reason.contains("RandomUniformLike"))
    );
}

#[test]
#[ignore = "requires the --region-calls, --transposed-products and --group-swish ONNX fixtures"]
fn region_call_matrix() -> anyhow::Result<()> {
    use crate::drift::rewrite::{controlled, reload};
    use nxrt_ir::graph_rewrite::OptimizationPass;
    let root = std::path::PathBuf::from(std::env::var("NXRT_DRIFT_TEST_MODELS")?);
    for (name, pass) in [
        (
            "CastInt64View-insert",
            &region::FuseCastViews as &dyn OptimizationPass,
        ),
        ("CompareSelect-repeated-port", &region::FuseCompareSelect),
        ("Region-repeated-port", &region::FuseCompareSelect),
        ("SigmoidMul-0", &elementwise::FuseSigmoidMul),
        ("SigmoidMul-1", &elementwise::FuseSigmoidMul),
        ("HalfConv-fp16", &region::HalfConvFusion),
        ("HalfConv-bf16", &region::HalfConvFusion),
        ("FusedMatMul-shared-prefill", &drift::transpose_matmul::Fuse),
        ("FusedMatMul-tile", &drift::transpose_matmul::Fuse),
        ("FusedMatMul-wide", &drift::transpose_matmul::Fuse),
        ("FusedMatMul-decode", &drift::transpose_matmul::Fuse),
        ("FusedMatMul-tail", &drift::transpose_matmul::Fuse),
        ("FusedMatMul-prefill", &drift::transpose_matmul::Fuse),
        ("FusedMatMul-batch", &drift::transpose_matmul::Fuse),
        ("FusedMatMul-broadcast", &drift::transpose_matmul::Fuse),
        ("FusedMatMul-batch-prefill", &drift::transpose_matmul::Fuse),
    ] {
        let bytes = std::fs::read(root.join(format!("{name}.onnx")))?;
        let mut g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        controlled(pass, &mut g);
        if name.starts_with("Region-") {
            g = reload(g);
            controlled(&region::FuseRegions, &mut g);
        }
        let mut g = reload(g);
        assert_eq!(g.num_nodes(), 1, "{name}");
        let n = g.nodes().values().next().unwrap().clone();
        assert_eq!(n.op_type, name.split_once('-').unwrap().0);
        assert!(n.local_opset().is_none());
        let accepts = |g: &Graph, n: &Node| {
            let version = g.effective_opset(n).unwrap();
            if n.op_type == "HalfConv" {
                let inputs = n.input_values().map(|v| g.value(v)).collect::<Vec<_>>();
                let shapes = inputs
                    .iter()
                    .map(|v| v.shape().to_vec())
                    .collect::<Vec<_>>();
                let types = inputs.iter().map(|v| v.dtype()).collect::<Vec<_>>();
                return region::supports_half_conv(n, version, &shapes, &types);
            }
            GraphOp::resolve(g, n, version, || {
                panic!("unexpected partition probe for {name}")
            })
            .is_some()
        };
        assert!(accepts(&g, &n), "{name}");
        let mut bad = n.clone();
        bad.overload = "foreign".into();
        assert!(!accepts(&g, &bad), "{name}");
        if matches!(
            n.op_type.as_str(),
            "CastInt64View" | "CompareSelect" | "SigmoidMul" | "FusedMatMul"
        ) {
            let wrong = g.create_value(DataType::Float32, static_shape([3, 2]));
            let mut bad = n.clone();
            bad.set_output(0, Some(wrong));
            assert!(!accepts(&g, &bad), "{name}");
        }
        g.set_opset_import(drift::DRIFT_DOMAIN, 2);
        assert!(!accepts(&g, &n), "{name}");
    }
    // GroupNormSwish needs live Metal capabilities for GraphOp resolution.
    // Decode the same wire contract here without manufacturing a device.
    let pass = layer_normalization::FuseSwish { tensor_ops: true };
    for dtype in ["fp16", "bf16"] {
        for (mode, residual) in [
            ("plain", 0),
            ("dense", 1),
            ("channel", 2),
            ("reverse", 2),
            ("long", 2),
        ] {
            let name = format!("GroupNormSwish-{dtype}-{mode}");
            let bytes = std::fs::read(root.join(format!("{name}.onnx")))?;
            let mut g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
            controlled(&pass, &mut g);
            let g = reload(g);
            assert_eq!(g.num_nodes(), 1, "{name}");
            let n = g.nodes().values().next().unwrap();
            assert_eq!(n.op_type, layer_normalization::GROUP_SWISH);
            assert!(n.local_opset().is_none());
            assert_eq!(
                n.attr("residual").and_then(Attribute::as_int),
                Some(residual)
            );
            assert_eq!(n.attr("alpha").and_then(Attribute::as_float), Some(0.75));
            let accepts = |node, version| {
                layer_normalization::Spec::claim_channel(node, &g, version).is_some()
            };
            assert!(accepts(n, g.effective_opset(n).unwrap()), "{name}");
            assert!(!accepts(n, 2), "{name}");
            let mut bad = n.clone();
            bad.attributes.insert("residual".into(), Attribute::Int(3));
            assert!(!accepts(&bad, 1), "{name}");
        }
    }
    Ok(())
}

#[test]
fn private_graph_dispatch_requires_valid_geometry_before_preparation() {
    for (dtype, width, valid) in [
        (DataType::Float32, 4, true),
        (DataType::Int32, 4, false),
        (DataType::Float32, 5, false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(drift::DRIFT_DOMAIN, 1);
        let x = graph.create_named_value("x", dtype, static_shape([2, 4]));
        let y = graph.create_named_value("y", dtype, static_shape([2, width]));
        let out = graph.create_named_value("out", dtype, static_shape([2, 2]));
        let mut op = Node::new(NodeId(0), "FusedMatMul", vec![Some(x), Some(y)], vec![out]);
        op.version = Some(1);
        op.set_domain(drift::DRIFT_DOMAIN);
        op.attributes.insert("transB".into(), Attribute::Int(1));
        let no_probe = || panic!("unrelated backend probe");
        assert_eq!(
            matches!(
                GraphOp::resolve(&graph, &op, 1, no_probe),
                Some(GraphOp::PrivateMatMul(_))
            ),
            valid
        );
        let mut gate = op.clone();
        gate.op_type = elementwise::SIGMOID_MUL.into();
        let gate_out = graph.create_value(dtype, static_shape([2, 4]));
        gate.set_output(0, Some(gate_out));
        gate.attributes.clear();
        gate.attributes
            .insert("sigmoid_slot".into(), Attribute::Int(1));
        assert_eq!(
            matches!(
                GraphOp::resolve(&graph, &gate, 1, no_probe),
                Some(GraphOp::SigmoidMul(1))
            ),
            valid
        );
        gate.overload = "foreign".into();
        assert!(GraphOp::resolve(&graph, &gate, 1, no_probe).is_none());
    }
}

// Use exact powers of two for the Q8_0 scale and inputs. The row index
// determines the expected dot product, including reordered expert rows.
fn run_runtime_kernel(
    op: &str,
    session: &mut nxrt_session::InferenceSession,
) -> anyhow::Result<()> {
    use nxrt_ir::{packed_matmul, quantized_grouped, sample_logits};
    use nxrt_session::Tensor;
    if op == sample_logits::OP {
        let params = Tensor::from_f32(
            &[sample_logits::PARAMS_LEN],
            &sample_logits::DeviceSampleParams::greedy().encode(),
        )?;
        for token in [73, 319] {
            let mut logits = [-1f32; 320];
            logits[token] = 3.;
            let x = Tensor::from_f32(&[1, 320], &logits)?;
            let result = session.run(&[("x0", &x), ("x1", &params)])?;
            assert_eq!(result[0].dtype, DataType::Int32);
            assert_eq!(
                nxrt_ir::read_vec_le::<i32>(result[0].as_bytes())?,
                [token as i32, 0]
            );
        }
        return Ok(());
    }
    let x = Tensor::from_f32(&[1, 32], &[1f32; 32])?;
    let mut bank = [0u8; 272];
    for (row, block) in bank.chunks_exact_mut(34).enumerate() {
        block[..2].copy_from_slice(&half::f16::from_f32(1. / 32.).to_le_bytes());
        block[2..].fill(row as u8 + 1);
    }
    let full = Tensor::from_raw(DataType::Uint8, vec![272], &bank)?;
    if op == quantized_grouped::PACKED_OP {
        let routes = Tensor::from_i64(&[1, 2], &[1, 0])?;
        let out = session.run(&[("x0", &x), ("x1", &full), ("x2", &routes)])?;
        assert_eq!(out[0].to_vec_f32(), [5., 6., 7., 8., 1., 2., 3., 4.]);
    } else {
        let first = Tensor::from_raw(DataType::Uint8, vec![136], &bank[..136])?;
        let mut args = vec![("x0", &x), ("x1", &first)];
        if op == packed_matmul::PARALLEL_OP {
            args.push(("x2", &full));
        }
        let out = session.run(&args)?;
        assert_eq!(out[0].to_vec_f32(), [1., 2., 3., 4.]);
        if op == packed_matmul::PARALLEL_OP {
            assert_eq!(out[1].to_vec_f32(), [1., 2., 3., 4., 5., 6., 7., 8.]);
        }
    }
    Ok(())
}

#[test]
fn image_decoder_feature_controls_admission() {
    let mut graph = Graph::new();
    let input = graph.create_named_value("encoded", DataType::Uint8, static_shape([12]));
    let output = graph.create_named_value("pixels", DataType::Uint8, static_shape([2, 2, 3]));
    let op = Node::new(NodeId(0), "ImageDecoder", vec![Some(input)], vec![output]);
    assert_eq!(
        GraphOp::resolve(&graph, &op, 20, || panic!("host decode needs no device")).is_some(),
        cfg!(feature = "image-decoder")
    );
}
