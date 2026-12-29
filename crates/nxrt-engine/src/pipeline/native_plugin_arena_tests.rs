use super::*;
use crate::NativePluginHostArenaCapacities;
use std::collections::BTreeSet;

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn fixture_plugin(root: &Path) -> anyhow::Result<PathBuf> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let library = root.join("fixture.so");
    anyhow::ensure!(
        std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-I"])
            .arg(crates.join("nxrt-ort-sys/third_party/onnxruntime/include"))
            .arg(crates.join("nxrt-session/tests/fixtures/plugin_device_profile.c"))
            .arg("-o")
            .arg(&library)
            .status()?
            .success(),
        "compile the synchronous test plugin"
    );
    Ok(library)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn named_host_plugin_preserves_compiled_identity_across_siblings() -> anyhow::Result<()> {
    use crate::native_decode::{HostPlacement, WorkflowPlugin, WorkflowPlugins};
    use nxrt_session::plugin_interop::{NativePluginSpec, PluginPlacement, is_plugin_fused_node};
    let root = tempfile::tempdir()?;
    let plugin = WorkflowPlugin::new(
        NativePluginSpec::host(
            fixture_plugin(root.path())?,
            Some("host-add".into()),
            "fixture",
            "cpu",
            Default::default(),
            PluginPlacement::Exclusive,
        )?,
        vec![("x".into(), 0, 2)],
    )?;
    let policy = WorkflowPlugins {
        default: None,
        components: BTreeMap::from([("selected".into(), plugin.clone())]),
    };
    assert!(policy.validate_components(&["other"]).is_err());
    let governor = crate::engine::EngineResourceGovernor::new(
        crate::ResourceLimits {
            host_ram_limit: crate::ResourceLimit::Bytes(16 << 20),
            vram_limit: crate::ResourceLimit::Bytes(1024),
            ..Default::default()
        },
        false,
        nxrt_scheduler::ModelKvConfig::known(1, 1),
        0,
    )?;
    let scope = crate::ProcessorAllocationScope::external_host(
        Arc::new(governor.memory().clone()),
        &governor.process_memory_manager(),
    )?;
    let fallback = WorkflowPlugins {
        default: Some(plugin),
        components: Default::default(),
    };
    assert!(fallback.for_component("other", &scope)?.is_some());
    let mut g = nxrt_ir::Graph::new();
    g.set_opset_import("", 29);
    let dim = nxrt_ir::Dim::Symbolic(g.intern_symbol("batch"));
    let [x, y, z] =
        ["x", "y", "z"].map(|n| g.create_named_value(n, IrDataType::Float32, vec![dim]));
    g.set_inputs(vec![x, y]);
    g.set_outputs(vec![z]);
    g.insert_node(nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "Add",
        vec![Some(x), Some(y)],
        vec![z],
    ));
    let models = ["selected", "other"]
        .into_iter()
        .map(|name| {
            (
                name.to_owned(),
                NativeComponentGraph {
                    graph: g.clone(),
                    weights: vec![],
                },
            )
        })
        .collect();
    let mut set = NativeComponentSet::load(
        NativeComponentSources::KeyedGraphs(&models, Some((&policy, &scope))),
        &NativeDecodeDevice::Cpu,
        governor.managed_cpu_memory_resources(Default::default())?,
        Some(governor.mapping_admission()),
        &Default::default(),
    )?;
    set.bind_semantic_payload_scope(scope)?;
    assert_eq!(set.device_label(), "native-cpu [selected=fixture]");
    assert!(
        !set.components["other"]
            .session
            .graph()
            .nodes()
            .values()
            .any(is_plugin_fused_node)
    );
    let run = |set: &mut NativeComponentSet| -> anyhow::Result<()> {
        let session = &mut set.components.get_mut("selected").unwrap().session;
        assert!(
            session
                .whole_native_graph()
                .unwrap()
                .nodes()
                .values()
                .any(is_plugin_fused_node)
        );
        let x = Tensor::from_f32(&[2], &[1., 2.])?;
        let out = session.run(&[("x", &x), ("y", &x)])?;
        assert_eq!(out[0].to_vec_f32(), [2., 4.]);
        Ok(())
    };
    run(&mut set)?;
    let sources = set.invocation_sources()?;
    let selected = sources.subset(&BTreeSet::from(["selected".to_owned()]));
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let worker = scope.spawn(move || -> anyhow::Result<()> {
            let mut sibling = sources.build()?;
            assert_eq!(sibling.device_label(), "native-cpu [selected=fixture]");
            assert!(sibling.components.contains_key("other"));
            run(&mut sibling)
        });
        run(&mut set)?;
        worker.join().unwrap()
    })?;
    drop(set);
    run(&mut selected.build()?)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn trusted_device_plugin_runs_static_engine_component_without_host_fallback() -> anyhow::Result<()>
{
    use nxrt_session::{
        plugin_interop::PluginDeviceEnumeration, plugin_interop::PluginDeviceFactory,
        plugin_interop::PluginDeviceGeometry,
    };
    let root = tempfile::tempdir()?;
    let library = fixture_plugin(root.path())?;
    let path = root.path().join("component.onnx.textproto");
    std::fs::write(
        &path,
        r#"
        ir_version: 10
        opset_import { domain: "" version: 13 }
        graph {
            name: "static-device-component"
            node { input: "w" input: "x" output: "sum" op_type: "Add" }
            node { input: "sum" input: "y" output: "out" op_type: "Sub" }
            initializer { name: "w" data_type: 1 dims: 1 float_data: 6 }
            input { name: "x" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
            input { name: "y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
            output { name: "out" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
        }
        "#,
    )?;
    let load = |device| {
        NativeComponentSet::load(
            NativeComponentSources::Files {
                placement: None,
                models: &BTreeMap::from([("projection".into(), path.clone())]),
                weights: &crate::keyed_weights::GraphWeightFiles::default(),
            },
            device,
            Default::default(),
            None,
            &Default::default(),
        )
    };
    let host = NativeDecodeDevice::Plugin {
        library: library.clone(),
        registration_name: Some("initializer".into()),
        session_options: Default::default(),
        provider_name: "custom:42".into(),
        require_full_graph: true,
        dimension_overrides: vec![],
        plugin_host_resources: None,
    };
    let error = load(&host)
        .err()
        .expect("strict Host must not opt in to Device");
    assert!(
        format!("{error:#}").contains("fixture reached Host CreateEp"),
        "{error:#}"
    );
    // SAFETY: The fixture copies and computes synchronously and never retains boundary buffers.
    let strict_spec = |library, geometry| unsafe {
        crate::StrictDevicePluginSpec::new(
            library,
            Some("initializer".into()),
            "fixture",
            nxrt_ir::DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            geometry,
        )
    };
    let symbolic = NativeDecodeDevice::TrustedDevicePlugin(strict_spec(
        root.path().join("must-not-load.so"),
        PluginDeviceGeometry::Symbolic,
    )?);
    let error = load(&symbolic)
        .err()
        .expect("workflow must reject symbolic geometry before loading the plugin");
    assert!(
        format!("{error:#}").contains("requires Strict Device with Static geometry"),
        "{error:#}"
    );
    let device = NativeDecodeDevice::TrustedDevicePlugin(strict_spec(
        library,
        PluginDeviceGeometry::Static,
    )?);
    let device = crate::engine::resolve_native_decode_device(Some(device), &Default::default())?;
    let error =
        crate::native_decode::NativeDecodeSession::load_with_io(&path, device.clone(), None, None)
            .err()
            .expect("decoder construction must reject a trusted Device profile");
    assert!(
        error
            .to_string()
            .contains("does not support trusted Device retained state"),
        "{error:#}"
    );
    let mut components = load(&device)?;
    let x = Value::from_f32_slice_as(&[5.], &[1], DataType::Float32)?;
    let y = Value::from_f32_slice_as(&[2.], &[1], DataType::Float32)?;
    let mut run = |storage| {
        components.run_component(
            "projection",
            &[("x", &x), ("y", &y)],
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            storage,
        )
    };
    let error = run(NativeHostInvocationStorage::PrivateScratch)
        .err()
        .expect("private scratch must not fall back to reusable storage");
    assert!(
        format!("{error:#}").contains("cannot use private Host arenas"),
        "{error:#}"
    );
    for _ in 0..2 {
        let output = run(NativeHostInvocationStorage::CompletedReusable)?;
        assert_eq!(output[0].0, "out");
        assert_eq!(output[0].1.to_vec_f32_lossy()?, [9.]);
    }
    drop(components);

    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../tests/fixtures/onnx_genai_workflows/transcription_features/tokenizer.json",
        ),
        root.path().join("tokenizer.json"),
    )?;
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        r#"
schema_version: v2
package:
  tokenizer:
    algorithm: word_level
    vocab_size: 32
    artifacts: [{location: tokenizer.json}]
    special_tokens: {bos_token_id: 2, eos_token_id: [3]}
pipeline:
  workflow:
    manifest: {}
    publication_mode: commit_only
    inputs:
      x:
        contract: {dtype: float32, shape: [1]}
        role: {kind: opaque}
        source: {kind: application, name: x}
        externally_suppliable: true
      y:
        contract: {dtype: float32, shape: [1]}
        role: {kind: opaque}
        source: {kind: application, name: y}
        externally_suppliable: true
    outputs:
      result:
        contract: {dtype: float32, shape: [1]}
        role: tensor
        stage: pre_adapter
        family: {kind: materialized}
    components:
      projection:
        implementation: {kind: onnx, artifact: component.onnx.textproto}
    steps:
      - kind: invoke
        component: projection
        inputs: {x: x, y: y}
        outputs: {out: projected}
      - {kind: emit, value: projected, output: result, mode: replace}
"#,
    )?;
    let config = crate::EngineConfig {
        decode_backend: crate::EngineDecodeBackend::Native,
        native_device: Some(device),
        ..crate::fixture_engine_config()
    };
    let mut engine = crate::Engine::from_dir(root.path(), config)?;
    let request = crate::PipelineGenerateRequest::new(crate::GenerateRequest::new(
        crate::GeneratePrompt::TokenIds(vec![2]),
    ))
    .with_input("x", x)
    .with_input("y", y);
    assert_eq!(
        engine
            .run_pipeline_outputs(request)?
            .aggregate("result")
            .context("read the Device component output published by Engine")?
            .to_vec_f32_lossy()?,
        [9.]
    );
    Ok(())
}

#[test]
#[ignore = "requires production resource-enabled MLX/Metal; set NXRT_MLX_PLUGIN_PATH"]
fn component_loader_keeps_plugin_arenas_across_real_warm_invocations() -> anyhow::Result<()> {
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .map(PathBuf::from)
        .context("set NXRT_MLX_PLUGIN_PATH to the resource-enabled production MLX plugin")?;
    anyhow::ensure!(
        library.is_file(),
        "MLX plugin does not exist: {}",
        library.display()
    );
    let root = tempfile::tempdir()?;
    let path = root.path().join("component.onnx.textproto");
    std::fs::write(
        &path,
        r#"
        ir_version: 10
        opset_import { domain: "" version: 13 }
        graph {
            name: "retained-native-plugin-arenas"
            node { input: "x" input: "w" output: "y" op_type: "Add" }
            initializer { name: "w" data_type: 1 dims: 2 float_data: -1 float_data: 1 }
            input { name: "x" type { tensor_type { elem_type: 1 shape { dim { dim_value: 2 } } } } }
            output { name: "y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 2 } } } } }
        }
    "#,
    )?;
    let governor = crate::EngineResourceGovernor::new(
        crate::ResourceLimits {
            host_ram_limit: crate::ResourceLimit::Bytes(64 << 20),
            vram_limit: crate::ResourceLimit::Bytes(1 << 20),
            ..Default::default()
        },
        false,
        nxrt_scheduler::ModelKvConfig::known(1, 1),
        0,
    )?;
    let manager = governor.process_memory_manager();
    let device = NativeDecodeDevice::Plugin {
        library,
        registration_name: None,
        session_options: Default::default(),
        provider_name: "mlx".into(),
        require_full_graph: false,
        dimension_overrides: Vec::new(),
        plugin_host_resources: Some(crate::NativePluginHostResources::Arenas(
            NativePluginHostArenaCapacities {
                weights: nxrt_ep_api::CapacityRange::exact(8 << 20),
                session_workspace: nxrt_ep_api::CapacityRange::exact(8 << 20),
                step_workspace: nxrt_ep_api::CapacityRange::exact(8 << 20),
            },
        )),
    };
    let mut components = NativeComponentSet::load(
        crate::pipeline::native_component::NativeComponentSources::Files {
            placement: None,
            models: &BTreeMap::from([("projection".into(), path)]),
            weights: &crate::keyed_weights::GraphWeightFiles::default(),
        },
        &device,
        governor.managed_cpu_memory_resources(Default::default())?,
        Some(governor.mapping_admission()),
        &nxrt_loader::OnnxLoadLimits::default(),
    )?;
    let arenas = || -> BTreeSet<u64> {
        manager
            .snapshot()
            .unwrap()
            .external_capacities
            .into_iter()
            .filter(|row| row.tier == nxrt_memory_api::Tier::Host && row.bytes >= 8 << 20)
            .map(|row| row.id)
            .collect()
    };
    let original = arenas();
    assert_eq!(
        original.len(),
        3,
        "one real component prepares its own three retained arenas"
    );
    for values in [[-3., 2.], [4., 5.], [-1., 0.]] {
        let x = Value::from_f32_slice_as(&values, &[2], DataType::Float32)?;
        let output = components.run_component(
            "projection",
            &[("x", &x)],
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            NativeHostInvocationStorage::CompletedReusable,
        )?;
        assert_eq!(output[0].0, "y");
        assert_eq!(
            output[0].1.to_vec_f32_lossy()?,
            [values[0] - 1., values[1] + 1.]
        );
        assert_eq!(
            arenas(),
            original,
            "warm component calls retain their original arenas"
        );
    }
    assert_eq!(components.run_count(), 3);
    drop(components);
    assert!(
        arenas().is_disjoint(&original),
        "component destruction releases its native arena backing"
    );
    Ok(())
}

#[test]
#[ignore = "requires production MLX semantic inventory/Metal; set NXRT_MLX_PLUGIN_PATH"]
fn shared_plugin_provider_keeps_each_graphs_actual_compiled_artifact() -> anyhow::Result<()> {
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .map(PathBuf::from)
        .context("set NXRT_MLX_PLUGIN_PATH to the production MLX plugin with semantic inventory")?;
    let root = tempfile::tempdir()?;
    let paths = [
        root.path().join("add.onnx.textproto"),
        root.path().join("mul.onnx.textproto"),
    ];
    for (path, operation, weight) in [(&paths[0], "Add", 1), (&paths[1], "Mul", 2)] {
        std::fs::write(
            path,
            format!(
                r#"
            ir_version: 10
            opset_import {{ domain: "" version: 13 }}
            graph {{
                name: "same-local-ids-distinct-compiled-plan"
                node {{ input: "x" input: "w" output: "y" op_type: "{operation}" }}
                initializer {{ name: "w" data_type: 1 dims: 2 float_data: {weight} float_data: {weight} }}
                input {{ name: "x" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 2 }} }} }} }} }}
                output {{ name: "y" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 2 }} }} }} }} }}
            }}
        "#
            ),
        )?;
    }
    let cpu: Arc<dyn nxrt_ep_api::ExecutionProvider> = Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())?,
    );
    let plugin = Arc::new(nxrt_session::PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            library,
            None,
            "shared_semantic_plugin",
            "mlx",
            Default::default(),
            nxrt_session::plugin_interop::PluginPlacement::AllowCpuFallback,
        )?,
        cpu.clone(),
    )?);
    let build = |path: &Path| {
        InferenceSession::builder()
            .model(path)
            .execution_provider(plugin.clone())
            .cpu_fallback_provider(cpu.clone())
            .build()
            .map_err(anyhow::Error::from)
    };
    let mut first = build(&paths[0])?;
    // No first Run or inventory may populate an executor kernel cache before
    // compiling the second graph with the same provider and local node IDs.
    let mut second = build(&paths[1])?;
    let mut cloned = InferenceSession::builder()
        .model_graph(first.graph().clone(), first.initializer_store().clone())
        .execution_provider(plugin)
        .cpu_fallback_provider(cpu)
        .build()?;
    let x = Tensor::from_f32(&[2], &[1., 2.])?;
    for (session, expected) in [
        (&mut first, [2., 3.]),
        (&mut second, [2., 4.]),
        (&mut cloned, [2., 3.]),
    ] {
        let mut semantic_states = 0;
        session.visit_node_execution_states(|_, _| {
            semantic_states += 1;
            Ok(())
        })?;
        assert_eq!(
            semantic_states, 0,
            "only an actual stateless declaration certifies this plan"
        );
        assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), expected);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires NXRT_DRIFT_PLUGIN_PATH and the Metal backend"]
fn shared_workflow_outputs_survive_checked_failure_and_shape_changes() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("gather.onnx.textproto");
    std::fs::write(
        &path,
        r#"
ir_version: 14
opset_import { domain: "" version: 29 }
graph {
 name: "checked-output"
 node { op_type: "Gather" input: "data" input: "ids" output: "rows" }
 input { name: "data" type { tensor_type { elem_type: 1 shape { dim { dim_value: 3 } dim { dim_value: 2 } } } } }
 input { name: "ids" type { tensor_type { elem_type: 7 shape { dim { dim_param: "n" } } } } }
 output { name: "rows" type { tensor_type { elem_type: 1 shape { dim { dim_param: "n" } dim { dim_value: 2 } } } } }
}
"#,
    )?;
    let device = NativeDecodeDevice::Plugin {
        library: std::env::var_os("NXRT_DRIFT_PLUGIN_PATH")
            .context("set NXRT_DRIFT_PLUGIN_PATH to the Drift plugin")?
            .into(),
        registration_name: Some("ml_drift:metal".into()),
        session_options: Default::default(),
        provider_name: "ml_drift".into(),
        require_full_graph: true,
        dimension_overrides: Vec::new(),
        plugin_host_resources: None,
    };
    let mut components = NativeComponentSet::load(
        NativeComponentSources::Files {
            placement: None,
            models: &BTreeMap::from([("lookup".into(), path)]),
            weights: &Default::default(),
        },
        &device,
        Default::default(),
        None,
        &Default::default(),
    )?;
    components.bind_semantic_payload_scope(crate::ProcessorAllocationScope::standalone(32))?;
    let publications = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let observed = publications.clone();
    let _guard = observe_host_allocations(move |event| {
        if event.phase == "shared-output" {
            observed.borrow_mut().push(event.buffer_bytes);
        }
    })?;
    let data = Value::from_f32_slice_as(&[1., 2., 3., 4., 5., 6.], &[3, 2], DataType::Float32)?;
    let mut run = |ids: &[i64]| -> anyhow::Result<Value> {
        let indices = Value::from_slice_i64(ids, &[ids.len() as i64])?;
        let mut outputs = components.run_component(
            "lookup",
            &[("data", &data), ("ids", &indices)],
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            NativeHostInvocationStorage::CompletedReusable,
        )?;
        Ok(outputs.remove(0).1)
    };
    let first = run(&[2, 0])?;
    // The first output retains half of the budget. Admission rejects a
    // 24-byte sibling before Compute and leaves the session usable.
    let error = run(&[0, 1, 2])
        .err()
        .context("retained output lost its admission")?;
    assert!(
        format!("{error:#}").contains("admit shared workflow"),
        "{error:#}"
    );
    assert_eq!(run(&[1, 2])?.to_vec_f32_lossy()?, [3., 4., 5., 6.]);
    assert_eq!(run(&[0])?.to_vec_f32_lossy()?, [1., 2.]);
    // A failed plugin Compute retires its workspace lane. No output
    // from this call may be adopted, even after partial device writes.
    let err = run(&[0, 3])
        .err()
        .context("out-of-range index was accepted")?;
    assert!(format!("{err:#}").contains("index"), "{err:#}");
    assert_eq!(first.to_vec_f32_lossy()?, [5., 6., 1., 2.]);
    assert_eq!(*publications.borrow(), [Some(16), Some(16), Some(8)]);
    Ok(())
}
