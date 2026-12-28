#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
use half::f16;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    Attribute, DataType, DataType::Float16, Graph, Node, NodeId, TensorData, ValueId, WeightRef,
    static_shape,
};
use nxrt_session::{
    InferenceSession, PluginExecutionProvider, Tensor,
    plugin_interop::{NativePluginSpec, PluginPlacement, is_plugin_fused_node},
};
use std::{sync::Arc, time::Instant};

fn constant(g: &mut Graph, dims: &[usize], data: &[f16]) -> ValueId {
    let v = g.create_named_value(
        format!("w{}", g.initializers().len()),
        Float16,
        static_shape(dims.iter().copied()),
    );
    g.set_initializer(
        v,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            Float16,
            dims.to_vec(),
            bytemuck::cast_slice(data).to_vec(),
        ))),
    );
    v
}
fn op(g: &mut Graph, ty: &str, args: &[ValueId], dims: [usize; 2]) -> ValueId {
    let v = g.create_named_value(format!("v{}", g.num_nodes()), Float16, static_shape(dims));
    g.insert_node(Node::new(
        NodeId(0),
        ty,
        args.iter().copied().map(Some).collect(),
        vec![v],
    ));
    v
}
fn transformer<const M: usize, const D: usize>() -> (Graph, Vec<f16>) {
    let mut seed = 17u32;
    let mut vals = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f16::from_f32(((seed >> 16) as f32 / 32768. - 1.) * 0.08 * (128. / D as f32).sqrt())
            })
            .collect::<Vec<_>>()
    };
    let data = vals(M * D);
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_named_value("x", Float16, static_shape([M, D]));
    g.add_input(x);
    let gamma = constant(&mut g, &[D], &[f16::ONE; D]);
    let scale = constant(&mut g, &[1], &[f16::from_f32(1. / (D as f32).sqrt())]);
    let mut proj = |g: &mut Graph, x, k, n| {
        let w = constant(g, &[k, n], &vals(k * n));
        op(g, "MatMul", &[x, w], [M, n])
    };
    let h = op(&mut g, "LayerNormalization", &[x, gamma], [M, D]);
    let q = proj(&mut g, h, D, D);
    let k = proj(&mut g, h, D, D);
    let v = proj(&mut g, h, D, D);
    let kt = op(&mut g, "Transpose", &[k], [D, M]);
    let scores = op(&mut g, "MatMul", &[q, kt], [M, M]);
    let scaled = op(&mut g, "Mul", &[scores, scale], [M, M]);
    let probs = op(&mut g, "Softmax", &[scaled], [M, M]);
    let z = op(&mut g, "MatMul", &[probs, v], [M, D]);
    let attn = proj(&mut g, z, D, D);
    let r = op(&mut g, "Add", &[x, attn], [M, D]);
    let u = op(&mut g, "LayerNormalization", &[r, gamma], [M, D]);
    let a = proj(&mut g, u, D, 4 * D);
    let mid = op(&mut g, "Relu", &[a], [M, 4 * D]);
    let down = proj(&mut g, mid, 4 * D, D);
    let y = op(&mut g, "Add", &[r, down], [M, D]);
    g.add_output(y);
    (g, data)
}

#[test]
#[ignore = "requires Apple Silicon, IOSurface access and NXRT_ANE_PLUGIN"]
fn strict_transformer() -> Result<(), Box<dyn std::error::Error>> {
    compare::<64, 128>()?;
    compare::<256, 256>()
}

#[test]
#[ignore = "requires Apple Silicon, IOSurface access and NXRT_ANE_PLUGIN"]
fn strict_opset_upgrade_executes_activations_on_ane() -> Result<(), Box<dyn std::error::Error>> {
    let provider = exclusive_ane(Default::default())?;
    let x_data = [-2.0f32, -0.5, 0.0, 2.0].repeat(16);
    let data = x_data
        .iter()
        .copied()
        .map(f16::from_f32)
        .collect::<Vec<_>>();
    for (name, source) in [("Sigmoid", 13), ("Swish", 24)] {
        let mut g = Graph::new();
        g.set_opset_import("", source);
        let dims = [1, x_data.len()];
        let x = g.create_named_value("x", Float16, static_shape(dims));
        g.add_input(x);
        let y = op(&mut g, name, &[x], dims);
        g.add_output(y);
        let mut session = InferenceSession::builder()
            .model_graph(g, Default::default())
            .execution_provider(provider.clone())
            .build()?;
        // The plugin converts a private partition. The session retains the source opset.
        assert_eq!(session.graph().opset_import(""), Some(source));
        assert!(session.execution_provider_fallback_report().is_none());
        assert_eq!(session.graph().num_nodes(), 1);
        assert!(session.graph().nodes().values().all(is_plugin_fused_node));
        let tensor = Tensor::from_raw(Float16, dims.to_vec(), bytemuck::cast_slice(&data))?;
        let actual = session.run(&[("x", &tensor)])?;
        let payload = actual[0].as_bytes();
        assert_eq!(payload.len(), 2 * x_data.len());
        for (&input, bytes) in x_data.iter().zip(payload.chunks_exact(2)) {
            let gate = 1.0 / (1.0 + (-input).exp());
            let expected = if name == "Swish" { input * gate } else { gate };
            let observed = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
            assert!(
                (observed - expected).abs() <= 0.007,
                "{name}({input}): {observed} != {expected}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon, IOSurface access and NXRT_ANE_PLUGIN"]
fn strict_group_normalization_upgrade_executes_on_ane() -> Result<(), Box<dyn std::error::Error>> {
    let provider = exclusive_ane(Default::default())?;
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_named_value("x", Float16, static_shape([1, 4, 1]));
    let scale = g.create_named_value("scale", Float16, static_shape([2]));
    let bias = g.create_named_value("bias", Float16, static_shape([2]));
    let y = g.create_named_value("y", Float16, static_shape([1, 4, 1]));
    g.set_inputs(vec![x, scale, bias]);
    g.set_outputs(vec![y]);
    let mut node = Node::new(
        NodeId(0),
        "GroupNormalization",
        vec![Some(x), Some(scale), Some(bias)],
        vec![y],
    );
    node.attributes
        .insert("num_groups".into(), nxrt_ir::Attribute::Int(2));
    node.attributes
        .insert("epsilon".into(), nxrt_ir::Attribute::Float(0.0));
    g.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(g, Default::default())
        .execution_provider(provider)
        .build()?;
    assert_eq!(session.graph().opset_import(""), Some(18));
    assert_eq!(session.graph().num_nodes(), 1);
    assert!(session.graph().nodes().values().all(is_plugin_fused_node));
    assert!(session.execution_provider_fallback_report().is_none());
    let tensor = |shape, values: &[f32]| {
        let bytes: Vec<_> = values
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect();
        Tensor::from_raw(Float16, shape, &bytes)
    };
    let scale = tensor(vec![2], &[2.0, 3.0])?;
    let bias = tensor(vec![2], &[0.25, 0.5])?;
    // The second pair of groups has the same centered values. Raw FP16
    // squares would lose the variance at 128 and overflow at 512.
    for values in [[1., 3., 5., 9.], [127., 129., 510., 514.]] {
        let x = tensor(vec![1, 4, 1], &values)?;
        let output = session.run(&[("x", &x), ("scale", &scale), ("bias", &bias)])?;
        assert_eq!(output[0].shape, [1, 4, 1]);
        for (actual, expected) in output[0]
            .as_bytes()
            .chunks_exact(2)
            .zip([-1.75, 2.25, -2.5, 3.5])
        {
            let actual = f16::from_le_bytes([actual[0], actual[1]]).to_f32();
            assert!(
                (actual - expected).abs() <= 0.01,
                "{values:?}: {actual} != {expected}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon, IOSurface access and NXRT_ANE_PLUGIN"]
fn strict_group_normalization_keeps_batches_groups_and_channels_distinct()
-> Result<(), Box<dyn std::error::Error>> {
    for dims in [[2, 4, 8, 16], [1, 4, 32, 32]] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_named_value("x", Float16, static_shape(dims));
        let y = g.create_named_value("y", Float16, static_shape(dims));
        let scales = [0.5, -1., 2., -0.25];
        let biases = [-1., 0.5, 0.25, 1.];
        let scale = constant(&mut g, &[4], &scales.map(f16::from_f32));
        let bias = constant(&mut g, &[4], &biases.map(f16::from_f32));
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        let mut node = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(scale), Some(bias)],
            vec![y],
        );
        node.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        node.attributes
            .insert("stash_type".into(), Attribute::Int(10));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.25));
        g.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(g, Default::default())
            .execution_provider(exclusive_ane(Default::default())?)
            .build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        assert!(session.graph().nodes().values().all(is_plugin_fused_node));
        let mut values = Vec::new();
        let mut expected = Vec::new();
        for batch in 0..dims[0] {
            for c in 0..4 {
                let mean = [128., 512., -256., -64.][batch * 2 + c / 2];
                let delta: f32 = if c % 2 == 0 { -1. } else { 1. };
                let spatial = dims[2] * dims[3];
                values.extend(std::iter::repeat_n(f16::from_f32(mean + delta), spatial));
                expected.extend(std::iter::repeat_n(
                    delta / 1.25f32.sqrt() * scales[c] + biases[c],
                    spatial,
                ));
            }
        }
        let input = Tensor::from_raw(Float16, dims.to_vec(), bytemuck::cast_slice(&values))?;
        let output = session.run(&[("x", &input)])?;
        assert_eq!(output[0].shape, dims);
        for (bytes, expected) in output[0].as_bytes().chunks_exact(2).zip(expected) {
            let actual = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
            assert!(
                (actual - expected).abs() < 0.01,
                "{dims:?}: {actual} != {expected}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon, IOSurface access and NXRT_ANE_PLUGIN"]
fn strict_ml_forest_preserves_fp16_root_order_and_sparse_targets_on_ane()
-> Result<(), Box<dyn std::error::Error>> {
    let provider = exclusive_ane(Default::default())?;
    let mut g = Graph::new();
    g.set_opset_import("ai.onnx.ml", 5);
    let x = g.create_named_value("x", Float16, static_shape([2, 1]));
    let y = g.create_named_value("y", Float16, static_shape([2, 2]));
    g.set_inputs(vec![x]);
    g.set_outputs(vec![y]);
    let mut node = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    node.attributes
        .insert("n_targets".into(), Attribute::Int(2));
    for (name, data) in [
        ("tree_roots", vec![0, 1, 2]),
        ("nodes_featureids", vec![0, 0, 0]),
        ("nodes_truenodeids", vec![0, 1, 3]),
        ("nodes_falsenodeids", vec![0, 2, 3]),
        ("nodes_trueleafs", vec![1; 3]),
        ("nodes_falseleafs", vec![1; 3]),
        ("leaf_targetids", vec![0, 0, 1, 0]),
    ] {
        node.attributes.insert(name.into(), Attribute::Ints(data));
    }
    node.attributes.insert(
        "nodes_modes".into(),
        Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![3], vec![0; 3])),
    );
    for (name, values) in [
        ("nodes_splits", &[0.0, 0.5, 0.0][..]),
        ("leaf_weights", &[2048.0, 1.0, 2.0, -2048.0][..]),
    ] {
        node.attributes.insert(
            name.into(),
            Attribute::Tensor(TensorData::from_raw(
                Float16,
                vec![values.len()],
                values
                    .iter()
                    .flat_map(|&f| f16::from_f32(f).to_le_bytes())
                    .collect(),
            )),
        );
    }
    let id = g.insert_node(node);
    let x = Tensor::from_raw(
        Float16,
        vec![2, 1],
        &[0.0, 1.0].map(f16::from_f32).map(f16::to_le_bytes).concat(),
    )?;
    for (aggregate, transform, expected) in [
        (1, 0, [0.0, 0.0, 0.0, 2.0]),
        (2, 0, [-2048.0, 65504.0, -2048.0, 2.0]),
        (3, 0, [2048.0, -65504.0, 2048.0, 2.0]),
        (1, 3, [f32::NAN, f32::NAN, 0.0, 1.0]),
    ] {
        let mut graph = g.clone();
        graph
            .node_mut(id)
            .attributes_mut()
            .insert("aggregate_function".into(), Attribute::Int(aggregate));
        graph
            .node_mut(id)
            .attributes_mut()
            .insert("post_transform".into(), Attribute::Int(transform));
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(provider.clone())
            .build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        assert!(session.graph().nodes().values().all(is_plugin_fused_node));
        let result = session.run(&[("x", &x)])?;
        assert_eq!(result[0].shape, [2, 2]);
        for (got, want) in result[0].as_bytes().chunks_exact(2).zip(expected) {
            let got = f16::from_le_bytes(got.try_into().unwrap()).to_f32();
            assert!(
                got == want || (got.is_nan() && want.is_nan()),
                "{aggregate}/{transform}: {got} != {want}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon, IOSurface access and NXRT_ANE_PLUGIN"]
fn strict_ml_tree_ensemble_executes_on_ane() -> Result<(), Box<dyn std::error::Error>> {
    let provider = exclusive_ane(Default::default())?;
    let mut g = Graph::new();
    g.set_opset_import("ai.onnx.ml", 5);
    let x = g.create_named_value("x", Float16, static_shape([4, 2]));
    let y = g.create_named_value("y", Float16, static_shape([4, 1]));
    g.add_input(x);
    g.add_output(y);
    let mut node = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    node.attributes
        .insert("n_targets".into(), Attribute::Int(1));
    for (name, data) in [
        ("tree_roots", vec![0]),
        ("nodes_featureids", vec![1]),
        ("nodes_truenodeids", vec![0]),
        ("nodes_falsenodeids", vec![1]),
        ("nodes_trueleafs", vec![1]),
        ("nodes_falseleafs", vec![1]),
        ("nodes_missing_value_tracks_true", vec![1]),
        ("leaf_targetids", vec![0, 0]),
    ] {
        node.attributes.insert(name.into(), Attribute::Ints(data));
    }
    node.attributes.insert(
        "nodes_modes".into(),
        Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![1], vec![0])),
    );
    for (name, values) in [
        ("nodes_splits", &[0.5f32][..]),
        ("leaf_weights", &[3.0f32, -2.0][..]),
    ] {
        node.attributes.insert(
            name.into(),
            Attribute::Tensor(TensorData::from_raw(
                Float16,
                vec![values.len()],
                values
                    .iter()
                    .flat_map(|&f| f16::from_f32(f).to_le_bytes())
                    .collect(),
            )),
        );
    }
    let id = g.insert_node(node);
    let rows = [0.0, 0.5, 0.0, 0.75, 0.0, f32::NAN, 4.0, -0.5].map(f16::from_f32);
    let tensor = Tensor::from_raw(Float16, vec![4, 2], bytemuck::cast_slice(&rows))?;
    for transform in [0, 1, 2, 3, 4] {
        let mut graph = g.clone();
        graph
            .node_mut(id)
            .attributes_mut()
            .insert("post_transform".into(), Attribute::Int(transform));
        if transform == 4 {
            let scores = [0.25f32, 0.75].map(f16::from_f32);
            graph.node_mut(id).attributes_mut().insert(
                "leaf_weights".into(),
                Attribute::Tensor(TensorData::from_raw(
                    Float16,
                    vec![2],
                    bytemuck::cast_slice(&scores).to_vec(),
                )),
            );
        }
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(provider.clone())
            .build()?;
        assert_eq!(session.graph().num_nodes(), 1);
        assert!(session.graph().nodes().values().all(is_plugin_fused_node));
        let actual = session.run(&[("x", &tensor)])?;
        let expected = if transform == 4 {
            [-0.674_574_2, 0.674_574_2, -0.674_574_2, -0.674_574_2]
        } else {
            [3.0f32, -2., 3., 3.].map(|score| match transform {
                1 | 3 => 1.0,
                2 => 1.0 / (1.0 + (-score).exp()),
                _ => score,
            })
        };
        for (got, want) in actual[0].as_bytes().chunks_exact(2).zip(expected) {
            let got = f16::from_le_bytes(got.try_into().unwrap()).to_f32();
            assert!(
                (got - want).abs() <= 1.0e-3,
                "transform {transform}: got {got}, want {want}"
            );
        }
        assert_eq!(
            actual[0].as_bytes().len(),
            expected.len() * size_of::<f16>()
        );
    }
    Ok(())
}

fn compare<const M: usize, const D: usize>() -> Result<(), Box<dyn std::error::Error>> {
    println!("single-head encoder M={M}, D={D}");
    let path = std::env::var("NXRT_ANE_PLUGIN")?;
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let plugin = Arc::new(PluginExecutionProvider::new(
        NativePluginSpec::host(
            path.into(),
            Some("ane".into()),
            "ane",
            "ane",
            Default::default(),
            PluginPlacement::Exclusive,
        )?,
        cpu.clone(),
    )?);
    let (g, data) = transformer::<M, D>();
    let mut reference = InferenceSession::builder()
        .model_graph(g.clone(), Arc::new(Default::default()))
        .execution_provider(cpu)
        .build()?;
    let t = Instant::now();
    let mut session = InferenceSession::builder()
        .model_graph(g, Arc::new(Default::default()))
        .execution_provider(plugin)
        .build()?;
    println!("ANE session build {:?}", t.elapsed());
    assert_eq!(session.graph().num_nodes(), 1);
    assert!(session.graph().nodes().values().all(is_plugin_fused_node));
    for sign in [1., -1.] {
        let values: Vec<_> = data
            .iter()
            .map(|x| f16::from_f32(sign * x.to_f32()))
            .collect();
        let x = Tensor::from_raw(Float16, vec![M, D], bytemuck::cast_slice(&values))?;
        let expect = reference.run(&[("x", &x)])?;
        let actual = session.run(&[("x", &x)])?;
        let read = |t: &Tensor| {
            t.as_bytes()
                .chunks_exact(2)
                .map(|p| f16::from_le_bytes([p[0], p[1]]).to_f32())
                .collect::<Vec<_>>()
        };
        let (a, b) = (read(&expect[0]), read(&actual[0]));
        assert_eq!(a.len(), M * D);
        assert_eq!(b.len(), a.len());
        let mut max = 0f32;
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let diff = (x - y).abs();
            assert!(diff < 0.005, "output {i}: CPU {x}, ANE {y}");
            max = max.max(diff);
        }
        println!("max abs error {max}");
        if sign > 0. {
            for (label, s) in [("cpu", &mut reference), ("ane", &mut session)] {
                let mut samples = Vec::new();
                for i in 0..111 {
                    let start = Instant::now();
                    std::hint::black_box(s.run(&[("x", &x)])?);
                    if i >= 10 {
                        samples.push(start.elapsed());
                    }
                }
                samples.sort();
                println!("{label} p50 {:?} p95 {:?}", samples[50], samples[95]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon, IOSurface access and NXRT_ANE_PLUGIN"]
fn fp32_ports_require_session_opt_in() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::PluginSessionOptions;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 16, 1, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 16, 1, 1]));
    // The provider must infer this output from the fixed input without
    // changing the public graph's symbolic declaration.
    let batch = nxrt_ir::Dim::Symbolic(graph.intern_symbol("result_batch"));
    graph.value_mut(y).set_dim(0, batch);
    graph.add_input(x);
    graph.add_output(y);
    let w = graph.create_named_value("filter", DataType::Float32, static_shape([16, 16, 1, 1]));
    // A 1 KiB filter exceeds the adapter's small literal metadata budget.
    let mut filter = vec![0f32; 16 * 16];
    for i in 0..16 {
        filter[17 * i] = -1.;
    }
    graph.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![16, 16, 1, 1],
            bytemuck::cast_slice(&filter).to_vec(),
        ))),
    );
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1, 16, 1, 1]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Conv",
        vec![Some(x), Some(w)],
        vec![z],
    ));
    graph.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(z)], vec![y]));
    let variable = nxrt_ir::Dim::Symbolic(graph.intern_symbol("width"));
    let mut dynamic = graph.clone();
    for id in [x, y, z] {
        dynamic.value_mut(id).set_dim(3, variable);
    }
    let build = |setting: Option<&str>| -> Result<InferenceSession, Box<dyn std::error::Error>> {
        let options = PluginSessionOptions::new(
            setting.map(|v| ("ep.ane.allow_fp16_compute".into(), v.to_owned())),
        )?;
        let provider = exclusive_ane(options)?;
        Ok(InferenceSession::builder()
            .model_graph(graph.clone(), Arc::new(Default::default()))
            .execution_provider(provider)
            .build()?)
    };
    let mut session = build(Some("1"))?;
    let mut hidden_states = 0;
    session.visit_initial_node_execution_states(|_, _| {
        hidden_states += 1;
        Ok(())
    })?;
    assert_eq!(hidden_states, 0);
    assert!(build(None).is_err());
    assert!(build(Some("0")).is_err());
    assert!(build(Some("true")).is_err());
    assert_eq!(session.graph().num_nodes(), 1);
    assert!(session.graph().nodes().values().all(is_plugin_fused_node));
    let data = std::array::from_fn::<_, 16, _>(|i| i as f32 / 2. - 4.);
    let input = Tensor::from_f32(&[1, 16, 1, 1], &data)?;
    let wrong = Tensor::from_f32(&[2, 16, 1, 1], &[0.; 32])?;
    assert!(session.run(&[("x", &wrong)]).is_err());
    let result = session.run(&[("x", &input)])?;
    assert_eq!(result[0].shape, [1, 16, 1, 1]);
    assert_eq!(result[0].dtype, DataType::Float32);
    for (actual, x) in result[0].to_vec_f32().into_iter().zip(data) {
        assert!((actual - 1. / (1. + x.exp())).abs() < 0.002);
    }
    // Exercise the same immutable filter across alternating spatial extents.
    let provider = exclusive_ane(PluginSessionOptions::new([(
        "ep.ane.allow_fp16_compute".into(),
        "1".into(),
    )])?)?;
    let mut dynamic = InferenceSession::builder()
        .model_graph(dynamic, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    assert!(dynamic.graph().nodes().values().all(is_plugin_fused_node));
    for width in [3, 7, 3] {
        let shape = [1, 16, 1, width];
        let values = (0..16 * width)
            .map(|i| (i % 11) as f32 / 2. - 2.)
            .collect::<Vec<_>>();
        let input = Tensor::from_f32(&shape, &values)?;
        let result = dynamic.run(&[("x", &input)])?;
        assert_eq!(result[0].shape, shape);
        for (actual, x) in result[0].to_vec_f32().into_iter().zip(values) {
            assert!((actual - 1. / (1. + x.exp())).abs() < 0.002);
        }
    }
    Ok(())
}

fn exclusive_ane(
    options: nxrt_ep_api::abi::PluginSessionOptions,
) -> Result<Arc<PluginExecutionProvider>, Box<dyn std::error::Error>> {
    Ok(Arc::new(PluginExecutionProvider::new(
        NativePluginSpec::host(
            std::env::var("NXRT_ANE_PLUGIN")?.into(),
            Some("ane".into()),
            "ane",
            "ane",
            options,
            PluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?))
}

#[path = "transformer/cache.rs"]
mod cache;

#[path = "transformer/feedback.rs"]
mod feedback;
