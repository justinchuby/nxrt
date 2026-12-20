#![allow(clippy::result_large_err)]

use std::{path::PathBuf, sync::Arc};

use nxrt_ep_api::abi::PluginPartitionArtifact;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{DataType, DeviceType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use nxrt_session::{
    InferenceSession, PluginExecutionProvider, Tensor, plugin_interop::PluginDeviceEnumeration,
    plugin_interop::PluginDeviceFactory, plugin_interop::PluginDeviceGeometry,
    plugin_interop::StrictDevicePluginSpec,
};

#[path = "support/half_tree.rs"]
mod half_tree;
#[path = "support/legacy_ml_classifier.rs"]
mod legacy_ml_classifier;

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn ml_fp64_legacy_classifier_runs_exact_label_selection_on_cuda()
-> Result<(), Box<dyn std::error::Error>> {
    legacy_ml_classifier::check_converted_classifier(strict_cuda_ml_builder()?)
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn ml_float16_tree_rounds_scores_on_cuda() -> Result<(), Box<dyn std::error::Error>> {
    half_tree::check_half_tree(strict_cuda_ml_builder()?)
}

type SessionResult = Result<InferenceSession, Box<dyn std::error::Error>>;

fn strict_cuda_ml_builder() -> Result<impl Fn(Graph) -> SessionResult, Box<dyn std::error::Error>> {
    let library = cuda_plugin_path()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    // SAFETY: the runner supplies a trusted CUDA plugin with synchronous readback.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            library,
            None,
            "cuda_ep",
            DeviceType::Cuda,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }?;
    let plugin = Arc::new(PluginExecutionProvider::new(spec, cpu)?);
    Ok(move |graph| {
        let session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(plugin.clone())
            .option("opset_conversion", "strict")
            .build()?;
        for node in session.graph().nodes().values() {
            let artifact = node
                .runtime_artifact::<PluginPartitionArtifact>()
                .expect("all converted operators must run on CUDA");
            assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
        }
        Ok(session)
    })
}

fn cuda_plugin_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
    Ok(std::env::var_os("NXRT_CUDA_PLUGIN_PATH")
        .map(PathBuf::from)
        .ok_or("set NXRT_CUDA_PLUGIN_PATH to the separately built CUDA-enabled plugin cdylib")?
        .canonicalize()?)
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn configured_cuda_retains_canonical_packed_projection() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_ir::{ModelFunctionKey, dequantize_packed::Format, gguf_functions};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use prost::Message as _;

    let path = cuda_plugin_path()?;
    let memory = GovernedDeviceMemory::new(
        0,
        Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::device(0),
            64 << 20,
            0,
            0,
        ))),
    )?;
    // SAFETY: the test runner supplies the CUDA plugin built from this checkout.
    let spec = unsafe {
        nxrt_session::plugin_interop::cuda::configured_device_spec(
            path,
            memory,
            PluginDeviceGeometry::Static,
        )
    }?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |gather: bool, tamper: bool, extra: bool, short: bool| -> SessionResult {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        graph.set_opset_import(gguf_functions::DOMAIN, gguf_functions::VERSION as u64);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 32]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
        graph.add_output(y);
        let mut quant = Vec::new();
        for code in [1u8, 2] {
            quant.extend_from_slice(&0x3c00u16.to_le_bytes());
            quant.extend([code; 32]);
        }
        let weight =
            graph.create_named_value("packed", DataType::Uint8, static_shape([quant.len()]));
        graph.set_initializer(
            weight,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![quant.len()],
                quant,
            ))),
        );
        if gather {
            let ids = graph.create_named_value("ids", DataType::Int64, static_shape([2]));
            graph.add_input(ids);
            let rows = gguf_functions::PackedGetRows {
                format: Format::Q8_0,
                shape: vec![2, 32],
                batch_dims: 0,
                output_dtype: DataType::Float32,
            }
            .function()
            .unwrap();
            let mut call = Node::new(
                NodeId(0),
                &rows.name,
                vec![Some(weight), Some(ids)],
                vec![x],
            );
            call.set_domain(&rows.domain);
            call.overload.clone_from(&rows.overload);
            call.version = Some(gguf_functions::VERSION);
            graph.insert_node(call);
            graph.model_functions.insert(
                ModelFunctionKey::from_function(&rows),
                nxrt_loader::build_model_function(&rows, Some(12), Arc::from([]))?,
            );
        } else {
            graph.add_input(x);
        }
        let declaration = gguf_functions::packed_mul_mat(Format::Q8_0, 2, 32).unwrap();
        let mut f = declaration.clone();
        if tamper {
            f.node.last_mut().unwrap().output[0] = "product".into();
            f.node.push(nxrt_ir::onnx::NodeProto {
                op_type: "Identity".into(),
                input: vec!["product".into()],
                output: vec!["Y".into()],
                ..Default::default()
            });
        }
        let mut inputs = vec![Some(x), Some(weight)];
        if extra {
            let bias = graph.create_named_value("extra", DataType::Float32, static_shape([2]));
            graph.add_input(bias);
            inputs.push(Some(bias));
        }
        let mut node = Node::new(NodeId(0), &f.name, inputs, vec![y]);
        node.set_domain(&f.domain);
        node.overload.clone_from(&f.overload);
        node.version = Some(gguf_functions::VERSION);
        graph.insert_node(node);
        let mut function = nxrt_loader::build_model_function(&f, Some(12), Arc::from([]))?;
        function.declaration = declaration;
        graph
            .model_functions
            .insert(ModelFunctionKey::from_function(&f), function);
        let builder = InferenceSession::builder()
            .execution_provider(Arc::new(PluginExecutionProvider::new(
                spec.clone(),
                cpu.clone(),
            )?))
            .option("optimization", "none");
        if tamper {
            // Isolate executable IR tampering without altering the canonical declaration.
            return Ok(builder.model_graph(graph, Default::default()).build()?);
        }
        let mut bytes = nxrt_loader::encode_model(&nxrt_loader::encoder::Model::new(&graph))?;
        if short {
            let mut proto = nxrt_ir::onnx::ModelProto::decode(bytes.as_slice())?;
            proto.graph.as_mut().unwrap().initializer[0].raw_data.pop();
            bytes = proto.encode_to_vec();
        }
        Ok(builder.model_bytes(bytes).build()?)
    };

    let mut session = build(false, false, false, false)?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.graph().num_nodes(), 1);
    let artifact = session
        .graph()
        .nodes()
        .values()
        .next()
        .unwrap()
        .runtime_artifact::<PluginPartitionArtifact>()
        .expect("strict configured partition");
    assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
    let projected = artifact.shape_graph();
    assert_eq!(
        projected.inputs().len(),
        1,
        "packed weight must not become a runtime input"
    );
    assert_eq!(
        projected.num_nodes(),
        1,
        "portable body must not expand into dense scratch"
    );
    assert_eq!(
        projected.nodes().values().next().unwrap().domain(),
        gguf_functions::DOMAIN
    );

    let x = Tensor::from_f32(&[2, 32], &[1.; 64])?;
    let output = session.run(&[("x", &x)])?;
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].to_vec_f32(), [32., 64., 32., 64.]);
    assert!(
        build(false, true, false, false).is_err(),
        "tampered body must not be retained"
    );
    assert!(
        build(false, false, true, false).is_err(),
        "extra operand must not become a CUDA bias"
    );
    assert!(
        build(false, false, false, true).is_err(),
        "short weight must be refused at load"
    );
    let mut decoder = build(true, false, false, false)?;
    assert!(decoder.execution_provider_fallback_report().is_none());
    assert_eq!(decoder.graph().num_nodes(), 1);
    let artifact = decoder
        .graph()
        .nodes()
        .values()
        .next()
        .unwrap()
        .runtime_artifact::<PluginPartitionArtifact>()
        .expect("configured CUDA decoder partition");
    let projected = artifact.shape_graph();
    assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
    assert_eq!(
        projected.inputs().len(),
        1,
        "the table remains owned by the plugin"
    );
    assert_eq!(projected.num_nodes(), 2);
    assert!(projected.nodes().values().any(|node| {
        node.domain() == gguf_functions::DOMAIN && node.op_type == gguf_functions::PACKED_GET_ROWS
    }));
    for (ids, expected) in [
        ([1, 0], [64., 128., 32., 64.]),
        ([0, 1], [32., 64., 64., 128.]),
    ] {
        let ids = Tensor::from_i64(&[2], &ids)?;
        let output = decoder.run(&[("ids", &ids)])?;
        assert_eq!(output[0].to_vec_f32(), expected);
    }
    Ok(())
}

fn relu_graph(extent: usize) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let input = graph.create_named_value("x", DataType::Float32, static_shape([extent]));
    let output = graph.create_named_value("y", DataType::Float32, static_shape([extent]));
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![output],
    ));
    graph
}

#[cfg(feature = "cuda")]
#[test]
fn explicit_cuda_missing_plugin_never_falls_back() -> Result<(), Box<dyn std::error::Error>> {
    const CHILD: &str = "NXRT_TEST_EXPLICIT_CUDA_MISSING_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let exe = std::env::current_exe()?;
        let expected = exe.join("missing-cuda-plugin");
        let result = std::process::Command::new(exe)
            .args(["--exact", "explicit_cuda_missing_plugin_never_falls_back"])
            .env(CHILD, &expected)
            .env(
                nxrt_session::plugin_interop::cuda::CUDA_EP_LIB_ENV,
                &expected,
            )
            .output()?;
        assert!(
            result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return Ok(());
    }
    for preference in [
        explicit_cuda_preference(),
        nxrt_session::DevicePreference::Gpu { index: Some(0) },
    ] {
        let result = InferenceSession::builder()
            .model_graph(relu_graph(2), Default::default())
            .device(preference)
            .build();
        let Err(error) = result else {
            panic!("CUDA selection accepted a missing plugin");
        };
        assert!(error.to_string().contains("missing-cuda-plugin"), "{error}");
    }
    let mut automatic = InferenceSession::builder()
        .model_graph(relu_graph(2), Default::default())
        .build()?;
    let x = Tensor::from_f32(&[2], &[-2., 3.])?;
    assert_eq!(automatic.run(&[("x", &x)])?[0].to_vec_f32(), [0., 3.]);
    Ok(())
}

#[cfg(feature = "cuda")]
fn explicit_cuda_preference() -> nxrt_session::DevicePreference {
    nxrt_session::DevicePreference::Explicit {
        device_type: DeviceType::Cuda,
        index: 0,
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires device 0 and the configured CUDA cdylib discoverable by ordinary Session selection"]
fn explicit_cuda_device_preferences_use_the_configured_plugin()
-> Result<(), Box<dyn std::error::Error>> {
    let mut session = InferenceSession::builder()
        .model_graph(relu_graph(2), Default::default())
        .device(explicit_cuda_preference())
        .build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let node = session
        .graph()
        .nodes()
        .values()
        .next()
        .expect("one CUDA partition");
    let artifact = node
        .runtime_artifact::<PluginPartitionArtifact>()
        .expect("explicit CUDA must load a Device plugin partition");
    assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
    let x = Tensor::from_f32(&[2], &[-2., 3.])?;
    assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), [0., 3.]);
    let mut preferred = InferenceSession::builder()
        .model_graph(relu_graph(2), Default::default())
        .device(nxrt_session::DevicePreference::Gpu { index: Some(0) })
        .build()?;
    assert!(preferred.execution_provider_fallback_report().is_none());
    let partition = preferred
        .graph()
        .nodes()
        .values()
        .next()
        .unwrap()
        .runtime_artifact::<PluginPartitionArtifact>()
        .expect("generic GPU selection must load a Device plugin partition");
    assert_eq!(partition.kernel().registered_device_ordinal(), Some(0));
    assert_eq!(preferred.run(&[("x", &x)])?[0].to_vec_f32(), [0., 3.]);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn trusted_cuda_plugin_executes_without_cpu_fallback() -> Result<(), Box<dyn std::error::Error>> {
    let library = cuda_plugin_path()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |library, extent| {
        // SAFETY: the runner supplies a trusted CUDA plugin whose stream work
        // completes before synchronous readback returns the staged output.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                library,
                None,
                "cuda_ep",
                DeviceType::Cuda,
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Static,
            )
        }
        .expect("configure the trusted CUDA Device profile");
        let plugin = PluginExecutionProvider::new(spec, cpu.clone())
            .expect("bind trusted CUDA Device provider to CPU staging");
        InferenceSession::builder()
            .model_graph(relu_graph(extent), Default::default())
            .execution_provider(Arc::new(plugin))
            .cpu_fallback_provider(cpu.clone())
            .option("optimization", "none")
            .build()
    };

    let mut session = build(library.clone(), 4)?;
    let nodes: Vec<_> = session
        .graph()
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(
        nodes,
        ["NativePluginFused"],
        "Relu must execute in the CUDA plugin"
    );
    let x = Tensor::from_f32(&[4], &[-3., 2., -1., 5.])?;
    let outputs = session.run(&[("x", &x)])?;
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 5.]);
    drop(session);

    let Err(error) = build(library, 0) else {
        panic!("an empty Device boundary must fail even with a CPU fallback configured");
    };
    assert!(error.to_string().contains("empty or oversized"), "{error}");
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_plugin_denies_then_runs_with_host_funding()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
    use nxrt_memory_governor::{
        HolderId, LeaseAccounting, LeaseLedger, MemoryAuthorityId, MemoryGovernor, MemoryLease,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Debug)]
    struct Observed {
        ledger: Arc<LeaseLedger>,
        largest_claim: AtomicU64,
    }
    impl LeaseAccounting for Observed {
        fn try_claim(&self, tier: Tier, bytes: u64, role: MemoryRole) -> Result<(), MemoryError> {
            LeaseAccounting::try_claim(self.ledger.as_ref(), tier, bytes, role)?;
            self.largest_claim.fetch_max(bytes, Ordering::Relaxed);
            Ok(())
        }

        fn release(&self, tier: Tier, bytes: u64) {
            LeaseAccounting::release(self.ledger.as_ref(), tier, bytes);
        }
    }
    struct Governor(Arc<Observed>);
    impl MemoryGovernor for Governor {
        fn authority_id(&self, _: Tier) -> MemoryAuthorityId {
            LeaseAccounting::authority_id(self.0.ledger.as_ref()).unwrap()
        }

        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> Result<MemoryLease, MemoryError> {
            self.0.try_claim(tier, bytes, role)?;
            Ok(MemoryLease::new(tier, bytes, role, holder, self.0.clone()))
        }

        fn available(&self, tier: Tier) -> u64 {
            self.0.ledger.available(tier)
        }

        fn used(&self, tier: Tier) -> u64 {
            self.0.ledger.used(tier)
        }
    }

    let path = cuda_plugin_path()?;
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 0, 0, 0);
    let observed = Arc::new(Observed {
        ledger: ledger.clone(),
        largest_claim: AtomicU64::new(0),
    });
    let memory = GovernedDeviceMemory::new(0, Arc::new(Governor(observed.clone())))?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |graph| -> Result<InferenceSession, Box<dyn std::error::Error>> {
        // SAFETY: the runner supplies a trusted image with synchronous readback.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                path.clone(),
                None,
                "cuda_ep",
                DeviceType::Cuda,
                Default::default(),
                PluginDeviceFactory::Governed(memory.clone()),
                PluginDeviceGeometry::Static,
            )
        }?;
        let plugin = PluginExecutionProvider::new(spec, cpu.clone())?;
        Ok(InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(plugin))
            .cpu_fallback_provider(cpu.clone())
            .option("optimization", "none")
            .build()?)
    };

    let input = Tensor::from_f32(&[4], &[-3., 2., -1., 5.])?;
    {
        let mut denied = build(relu_graph(4))?;
        let error = denied
            .run(&[("x", &input)])
            .expect_err("zero budget must deny staging");
        assert!(
            format!("{error:#}").contains("allocator rejected"),
            "{error:#}"
        );
        assert_eq!(ledger.used(Tier::Device), 0);
        assert_eq!(observed.largest_claim.load(Ordering::Relaxed), 0);
    }
    ledger.set_limit(Tier::Device, 64 << 20);
    let mut funded = build(relu_graph(4))?;
    let nodes: Vec<_> = funded
        .graph()
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(nodes, ["NativePluginFused"]);
    assert_eq!(observed.largest_claim.load(Ordering::Relaxed), 0);
    let outputs = funded.run(&[("x", &input)])?;
    assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 5.]);
    assert!(observed.largest_claim.load(Ordering::Relaxed) >= 16);
    drop(outputs);
    drop(funded);

    let add_graph = || {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        let bias = graph.create_named_value("bias", DataType::Float32, static_shape([1]));
        let next_bias = graph.create_named_value("next_bias", DataType::Float32, static_shape([1]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([4]));
        graph.add_input(x);
        graph.add_output(z);
        graph.set_initializer(
            bias,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                1_f32.to_le_bytes().to_vec(),
            ))),
        );
        graph.set_initializer(
            next_bias,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                3_f32.to_le_bytes().to_vec(),
            ))),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(bias)],
            vec![y],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(y), Some(next_bias)],
            vec![z],
        ));
        graph
    };
    ledger.set_limit(Tier::Device, 0);
    let Err(error) = build(add_graph()) else {
        panic!("an unfunded initializer must fail during Compile, before any Run");
    };
    assert!(
        format!("{error:#}").contains("governed initializer"),
        "{error:#}"
    );

    ledger.set_limit(Tier::Device, 64 << 20);
    let mut funded = build(add_graph())?;
    assert!(
        ledger.used(Tier::Device) >= 4,
        "Compile must fund the initializer before Run"
    );
    assert_eq!(
        funded
            .graph()
            .nodes()
            .values()
            .map(|n| n.op_type.as_str())
            .collect::<Vec<_>>(),
        ["NativePluginFused"]
    );
    for _ in 0..2 {
        let outputs = funded.run(&[("x", &input)])?;
        assert_eq!(outputs[0].to_vec_f32(), [1., 6., 3., 9.]);
    }
    drop(funded);
    // CUDA retires sealed allocations on its release worker, even after the
    // last session owner drops.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let remaining = ledger.used(Tier::Device);
        if remaining == 0 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{remaining} Device bytes remain funded after waiting for CUDA retirement"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(())
}
#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn trusted_cuda_plugin_reuses_resident_input() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{
        PluginDeviceInput, PluginDeviceOutput, PluginExecutionPlan, PluginLibrary,
        PluginOutputDisposition,
    };

    let path = cuda_plugin_path()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    // SAFETY: the runner supplies a trusted image whose CUDA work completes
    // on the invocation stream before Flush returns.
    let library = unsafe { PluginLibrary::open(&path)?.with_device_execution() }
        .with_empty_device_enumeration();
    let (_, kernel) = PluginExecutionPlan::compile_tensor_body(
        &relu_graph(4),
        None,
        &library,
        None,
        "cuda:0",
        cpu,
    )?;
    let seed = [-3_f32, 2., -1., 5.].map(f32::to_ne_bytes).concat();
    let invocation = kernel.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
    let run = |input| {
        let mut outputs = invocation.run(vec![input], None)?;
        assert_eq!(outputs.len(), 1);
        let Some(PluginDeviceOutput::Resident(output)) = outputs.pop() else {
            panic!("expected a resident output");
        };
        Ok::<_, nxrt_ep_api::EpError>(output)
    };
    let resident = run(PluginDeviceInput::Host(&seed))?;
    let first = run(PluginDeviceInput::Resident(&resident))?;
    let second = run(PluginDeviceInput::Resident(&resident))?;
    // Both independently produced outputs can also serve as resident inputs.
    for output in [&first, &second] {
        run(PluginDeviceInput::Resident(output))?;
    }
    Ok(())
}
