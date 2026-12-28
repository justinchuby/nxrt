#[path = "../../nxrt-mobius/tests/support/stateless_linear.rs"]
mod stateless_linear;

use std::{fs, path::Path, sync::Arc};

use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    PipelineGenerateRequest, pipeline::WorkflowOutputPublication,
};
use nxrt_ir::{DataType, Graph, Node, NodeId, WeightRef, static_shape};
use nxrt_loader::{
    KeyedWeightFile, Model, bind_graph_keyed_weights, encoder::encode_model_with_external_data,
};
use nxrt_metadata::{
    BatchLayout, ComponentPorts, MetadataBuilder, WorkflowBuilder, WorkflowEmitMode,
    WorkflowOutputRole,
};
use nxrt_mobius::{
    assembly::{ModelAssembly, tensor_contract},
    component::ComponentArtifact,
};
use nxrt_model_io::Value;

const WEIGHTS: &str = "weights.safetensors";
const METADATA: &str = "assembly.json";
const STAGES: [(&str, &str, &str, &str); 3] = [
    ("encoder", "features", "encoded", "encoder_features"),
    ("denoiser", "encoded", "denoised", "denoiser_features"),
    ("vae", "denoised", "pixels", "image"),
];

fn bias_stage(op: &str, bias: WeightRef) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), nxrt_ir::TARGET_ONNX_OPSET);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    graph.add_input(x);
    let b = graph.create_named_value("shared_bias", DataType::Float32, static_shape([4]));
    graph.set_initializer(b, bias);
    let y = graph.create_named_value("out", DataType::Float32, static_shape([2, 4]));
    graph.insert_node(Node::new(NodeId(0), op, vec![Some(x), Some(b)], vec![y]));
    graph.add_output(y);
    graph
}

fn write_assembly(source: &Path, variant: &Path) -> anyhow::Result<[(usize, usize); 2]> {
    let (encoder, owner) = bind_graph_keyed_weights(
        stateless_linear::graph(true),
        &[KeyedWeightFile::safetensors(source)],
        None,
        &Default::default(),
    )?;
    let ranges = ["weight", "bias"].map(|name| {
        let weight = owner.named_initializer(name).expect("fixture parameter");
        let (_, offset, length) = owner
            .external_backing_location(weight.weight())
            .expect("original SafeTensors backing");
        (offset, length)
    });
    let bias = owner
        .named_initializer("bias")
        .expect("shared fixture bias");
    let denoiser = bias_stage("Add", bias.weight().clone());
    let vae = bias_stage("Sub", bias.weight().clone());
    let features = tensor_contract(&encoder, encoder.inputs()[0], BatchLayout::Shared)?;
    let mut workflow = WorkflowBuilder::new().application_input("features", "features", features);
    for ((name, input, value, output), graph) in STAGES.into_iter().zip([&encoder, &denoiser, &vae])
    {
        let x = tensor_contract(graph, graph.inputs()[0], BatchLayout::Shared)?;
        let out = tensor_contract(graph, graph.outputs()[0], BatchLayout::Shared)?;
        let ports = ComponentPorts {
            inputs: [("x".into(), x)].into(),
            outputs: [("out".into(), out.clone())].into(),
            ..Default::default()
        };
        // This fixture exposes intermediates through ordinary workflow outputs.
        workflow = workflow
            .onnx_component(name, format!("{name}.onnx"), ports)
            .output(output, WorkflowOutputRole::Tensor, out)
            .invoke(
                name,
                [("x".into(), input.into())].into(),
                [("out".into(), value.into())].into(),
            )
            .emit(output, value, WorkflowEmitMode::Replace);
    }
    let metadata = MetadataBuilder::new()
        .workflow(workflow.build().expect("valid three-stage workflow"))
        .build()
        .expect("valid assembly metadata");
    let model = ModelAssembly::new(
        "encoder",
        ComponentArtifact::from_graph(encoder),
        Arc::clone(&owner),
    )
    .component(
        "denoiser",
        ComponentArtifact::from_graph(denoiser),
        Arc::clone(&owner),
    )?
    .component("vae", ComponentArtifact::from_graph(vae), owner)?
    .metadata(metadata)?
    .finish()?;
    let locations = [(source.canonicalize()?, WEIGHTS.to_owned())].into();
    for (name, component) in model.components() {
        let graph = Model::new(component.component().graph()).with_weights(component.weights());
        fs::write(
            variant.join(format!("{name}.onnx")),
            encode_model_with_external_data(&graph, &locations)?,
        )?;
    }
    fs::write(
        variant.join(METADATA),
        serde_json::to_vec(model.metadata().expect("assembled workflow"))?,
    )?;
    fs::copy(source, variant.join(WEIGHTS))?;
    Ok(ranges)
}

#[test]
fn native_reopens_manifest_assembly_with_shared_original_weights() -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let original = source.path().join(WEIGHTS);
    let weights = stateless_linear::safetensors(true);
    fs::write(&original, &weights)?;

    let package = tempfile::tempdir()?;
    let variant = package.path().join("portable");
    fs::create_dir(&variant)?;
    let [weight_range, bias_range] = write_assembly(&original, &variant)?;
    source.close()?;
    fs::write(
        variant.join("tokenizer.json"),
        br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0},"unk_token":"<unk>"}}"#,
    )?;
    fs::write(
        package.path().join("manifest.json"),
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "1.0",
            "components": {"model": {
                "component_name": "model",
                "variants": {"portable": {
                    "variant_directory": "portable",
                    "executor_info": {"nxrt": {
                        "model_file": "encoder.onnx",
                        "inference_metadata": METADATA
                    }}
                }}
            }}
        }))?,
    )?;

    let config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        package_variant: Some("portable".into()),
        ..EngineConfig::default()
    };
    let mut engine = Engine::from_dir(package.path(), config)?;
    let assets = &engine.models()?.directory;
    let variant = variant.canonicalize()?;
    let backing = variant.join(WEIGHTS);
    assert_eq!(
        assets.metadata_path.as_deref(),
        Some(variant.join(METADATA).as_path())
    );
    assert_eq!(assets.model_paths.len(), STAGES.len());
    for ((name, ..), mut expected) in STAGES.into_iter().zip([
        vec![weight_range, bias_range],
        vec![bias_range],
        vec![bias_range],
    ]) {
        let path = &assets.model_paths[name];
        assert_eq!(*path, variant.join(format!("{name}.onnx")));
        let (graph, store) = nxrt_loader::load_model_ir_with_weights(path, &Default::default())?;
        let mut actual = Vec::new();
        for weight in graph.initializers().values() {
            let (path, offset, length) = store
                .external_backing_location(weight)
                .expect("each packaged initializer must reference original external bytes");
            assert_eq!(path.canonicalize()?, backing, "{name}");
            actual.push((offset, length));
        }
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected, "{name} external byte ranges");
    }

    let request = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(Vec::new()),
        options: Default::default(),
    })
    .with_input(
        "features",
        Value::from_slice_f32(&stateless_linear::INPUT, &[2, 3])?,
    );
    assert_eq!(engine.native_component_run_count(), Some(0));
    let outputs = engine.run_pipeline_outputs(request)?;
    assert_eq!(engine.native_component_run_count(), Some(3));
    let encoded = stateless_linear::expected(true);
    let denoised = [-2., 1., 13., 11.5, 5., 10., -6., -15.5];
    for ((_, _, _, output), expected) in STAGES.into_iter().zip([encoded, denoised, encoded]) {
        let value = outputs.aggregate(output).expect("declared stage output");
        assert_eq!(value.dtype(), nxrt_model_io::DataType::Float32, "{output}");
        assert_eq!(value.shape(), [2, 4], "{output}");
        assert_eq!(value.to_vec_f32()?, expected, "{output}");
    }
    assert_eq!(
        outputs
            .publications()
            .iter()
            .filter_map(|record| match record {
                WorkflowOutputPublication::Materialized { output, .. } => Some(output.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>(),
        STAGES.map(|(_, _, _, output)| output)
    );
    drop(outputs);
    drop(engine);

    assert_eq!(fs::read(backing)?, weights);
    let mut files = fs::read_dir(variant)?
        .map(|entry| entry.map(|entry| entry.file_name()))
        .collect::<Result<Vec<_>, _>>()?;
    files.sort_unstable();
    assert_eq!(
        files,
        [
            METADATA,
            "denoiser.onnx",
            "encoder.onnx",
            "tokenizer.json",
            "vae.onnx",
            WEIGHTS
        ]
        .map(std::ffi::OsString::from)
    );
    Ok(())
}

fn kv_variant() -> anyhow::Result<ComponentArtifact> {
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits, Module, Parameter},
        component::TensorBinding,
        state::KvSpec,
    };
    use std::num::NonZeroUsize;
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 12,
        max_inline_bytes: 32,
    });
    let p = g.symbol("past")?;
    let cache = g.kv_input(
        "kv",
        0,
        KvSpec {
            batch: 1.into(),
            heads: NonZeroUsize::MIN,
            key_width: NonZeroUsize::MIN,
            value_width: NonZeroUsize::new(4).unwrap(),
            capacity: NonZeroUsize::new(8).unwrap(),
        },
        p,
    )?;
    let q = g.input("q", DataType::Float32, vec![1.into(); 4])?;
    let k = g.input("k", DataType::Float32, vec![1.into(); 4])?;
    let hidden = g.input(
        "hidden",
        DataType::Float32,
        vec![1.into(), 1.into(), 3.into()],
    )?;
    let value_projection = nxrt_mobius::nn::Linear::new(
        Parameter::new(TensorBinding {
            name: "weight".into(),
            storage_dtype: DataType::Float32,
            storage_shape: vec![4, 3],
            logical_shape: vec![4, 3],
            packed_format: None,
        }),
        None,
        DataType::Float32,
    )?;
    let v = value_projection.forward(&mut g.ops(), hidden)?;
    let v = g.ops().reshape_to(&v, &[0, 0, 1, 4])?;
    let v = g.ops().transpose(&v, &[0, 2, 1, 3])?;
    let next = g.ops().kv_append(&cache, &k, &v)?;
    let y = g.ops().kv_attention(&q, &next, None)?;
    let bias = g.ops().parameter(&Parameter::new(TensorBinding {
        name: "bias".into(),
        storage_dtype: DataType::Float32,
        storage_shape: vec![4],
        logical_shape: vec![4],
        packed_format: None,
    }))?;
    let result = g.ops().add(&y, &bias)?;
    g.output("out", &result)?;
    g.kv_output(&cache, &next)?;
    Ok(g.finish_component()?)
}

#[test]
fn ordinary_and_guarded_sessions_share_packaged_projection_and_bias() -> anyhow::Result<()> {
    use nxrt_session::{DevicePreference, InferenceSession, Tensor};
    use onnx_model_package::{ModelPackage, SelectionRequest};
    let source = tempfile::tempdir()?;
    let original = source.path().join(WEIGHTS);
    fs::write(&original, stateless_linear::safetensors(true))?;
    let dir = tempfile::tempdir()?;
    let shared = dir.path().join("shared");
    fs::create_dir(&shared)?;
    let locations = [(original.canonicalize()?, WEIGHTS.to_owned())].into();
    {
        let (portable, owner) = kv_variant()?.bind_weights(|g| -> anyhow::Result<_> {
            Ok(bind_graph_keyed_weights(
                g,
                &[KeyedWeightFile::safetensors(&original)],
                None,
                &Default::default(),
            )?)
        })?;
        let write = |file: &str, component: &ComponentArtifact| -> anyhow::Result<()> {
            let model = Model::new(component.graph()).with_weights(&owner);
            fs::write(
                shared.join(file),
                encode_model_with_external_data(&model, &locations)?,
            )?;
            Ok(())
        };
        let plan = portable.kv_plan()?.unwrap();
        assert_eq!(plan.operations().len(), 3);
        assert_eq!(portable.parameters().len(), 2);
        assert_eq!(portable.kv_feedback()?.len(), 1);
        write("portable.onnx", &portable)?;
    }
    fs::copy(&original, shared.join(WEIGHTS))?;
    source.close()?;
    use onnx_model_package::{PreparedArtifact, PreparedSelection, PreparedTarget};
    let warm = {
        let (g, weights) = nxrt_loader::load_model_ir_with_weights(
            shared.join("portable.onnx"),
            &Default::default(),
        )?;
        nxrt_session::compute_stage_fingerprint(&g, &weights)?
    };
    let target = PreparedTarget {
        graph: warm.graph,
        weights: warm.weights,
        profile: onnx_model_package::PreparedProfile {
            semantics: "full-attention-v1".into(),
            provider_abi: "cpu-1".into(),
            compiler_abi: "compiler-1".into(),
            runtime_abi: "runtime-1".into(),
            device: "cpu".into(),
            precision: "fp32".into(),
            shape: "single".into(),
            capacity: "8".into(),
            options: "default".into(),
        },
    };
    // Optional plan for another capacity was deliberately not distributed.
    let other = PreparedArtifact {
        target: PreparedTarget {
            profile: onnx_model_package::PreparedProfile {
                capacity: "16".into(),
                ..target.profile.clone()
            },
            ..target.clone()
        },
        file: "other.plan".into(),
    };
    let manifest = |plan: PreparedArtifact| {
        let variant = serde_json::json!({
            "variant_directory":"shared","executor_info":{"nxrt":{"model_file":"portable.onnx","prepared_v1":[plan]}}
        });
        serde_json::to_vec(&serde_json::json!({
            "schema_version":"1.0","components":{"model":{"component_name":"model",
                "variants":{"portable":variant}}}
        }))
    };
    fs::write(dir.path().join("manifest.json"), manifest(other)?)?;
    let package = ModelPackage::open(dir.path())?;
    let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
    let selected = package
        .select_index("model", &SelectionRequest::default())?
        .resolve()?;
    let (imported, owner) =
        nxrt_loader::load_model_ir_with_weights(selected.model_path, &Default::default())?;
    let identities = |g: &Graph, weights: &nxrt_loader::WeightStore| -> anyhow::Result<_> {
        let mut keys = Vec::new();
        for (name, _, values) in stateless_linear::parameters(true) {
            let (_, weight) = g
                .initializers()
                .iter()
                .find(|(id, _)| g.value(**id).name.as_deref() == Some(name))
                .unwrap();
            let range = weights.external_backing_location(weight).unwrap();
            assert_eq!(
                range.0.canonicalize()?,
                shared.join(WEIGHTS).canonicalize()?
            );
            assert_eq!(range.2, std::mem::size_of_val(values));
            keys.push(weights.external_mapping_key(weight).unwrap());
        }
        assert_eq!(keys[0].0, keys[1].0);
        assert_ne!(keys[0].1, keys[1].1);
        Ok(keys)
    };
    // A receiver can rebind the model from a different root and mapped
    // range. Keep an old profile in both packages, changing only a bias byte.
    for changed in [false, true] {
        use onnx_model_package::archive::PackageWriter;
        let path = dir.path().join(format!("receiver-{changed}.nxrtpackage"));
        let mut data = fs::read(shared.join(WEIGHTS))?;
        if changed {
            *data.last_mut().unwrap() ^= 1;
        }
        let manifest = manifest(PreparedArtifact {
            target: target.clone(),
            file: "warm.plan".into(),
        })?;
        let model = fs::read(shared.join("portable.onnx"))?;
        let mut writer = PackageWriter::new(fs::File::create_new(&path)?)
            .add_file("manifest.json", manifest.len() as u64, &manifest[..])?
            .add_file("shared/portable.onnx", model.len() as u64, &model[..])?;
        if !changed {
            writer = writer.add_file("shared/warm.plan", 4, &b"plan"[..])?;
        }
        writer
            .add_file(&format!("shared/{WEIGHTS}"), data.len() as u64, &data[..])?
            .finish()?;
        let open = || {
            nxrt_model_io::open_package_graph_with_artifacts(
                &path,
                None,
                &SelectionRequest::default(),
                &Default::default(),
                None,
            )
        };
        let (g, weights, artifacts) = open()?;
        let mut foreign = target.profile.clone();
        foreign.device = "other".into();
        let skip = nxrt_engine::StagePreparation::embedded(foreign, 0, |_, _| {
            panic!("foreign profile reached authorization")
        })
        .resolver(artifacts);
        assert_eq!(weights.cached_digest_count(), 0);
        assert!(skip(&g, &weights).unwrap().is_none());
        assert_eq!(weights.cached_digest_count(), 0);

        let providers = nxrt_session::ExecutionProviderOrder::new(Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::new()?,
        ));
        nxrt_session::SessionResources::from(providers)
            .ep_context_resolver(skip)
            .builder()
            .model_graph(g, weights)
            .build()?;

        let (g, weights, artifacts) = open()?;
        let expected = target.clone();
        let resolve = nxrt_engine::StagePreparation::embedded(
            target.profile.clone(),
            4,
            move |actual, bytes| {
                assert!(!changed);
                assert_eq!(actual, &expected);
                assert_eq!(bytes, b"plan");
                Ok(nxrt_engine::EpContextApproval::Plugin(
                    "approved-claim".to_owned(),
                ))
            },
        )
        .resolver(artifacts);
        // Another tensor stage can share this profile and the complete
        // external mapping. A graph miss must leave its weights cold.
        let mut sibling = g.clone();
        sibling.ir_version = Some(g.ir_version.unwrap_or_default() + 1);
        assert_eq!(weights.cached_digest_count(), 0);
        assert!(resolve(&sibling, &weights).unwrap().is_none());
        assert_eq!(weights.cached_digest_count(), 0, "graph miss read weights");
        let selected = resolve(&g, &weights).unwrap();
        assert!(weights.cached_digest_count() > 0);
        let live = nxrt_session::compute_stage_fingerprint(&g, &weights)?;
        assert_eq!(live.graph, target.graph);
        assert_eq!(live.weights != target.weights, changed);
        if changed {
            assert!(selected.is_none());
        } else {
            let hit = selected.expect("exact target");
            assert_eq!(hit.wrapper, b"plan");
            assert_eq!(hit.compatibility.as_deref(), Some("approved-claim"));
        }
    }
    let identity = identities(&imported, &owner)?;
    let mut mappings = nxrt_loader::WeightStore::new();
    mappings.seed_shared_external_mappings_from(&owner);
    let feedback = nxrt_ir::state::KvBinding {
        past: imported.inputs()[..2].try_into().unwrap(),
        present: Some(imported.outputs()[1..].try_into().unwrap()),
        capacity: 8.try_into().unwrap(),
    };
    let mut guarded = cpu().build_kv_graph(imported, owner, &[feedback])?;
    let portable = package.select_index("model", &SelectionRequest::default())?;
    assert_eq!(
        portable.load_prepared(&target, 128, |_, _| unreachable!())?,
        PreparedSelection::Incompatible
    );
    let portable = portable.resolve()?;
    let (graph, owner) =
        nxrt_loader::load_model_bytes_with_keyed_weights_filtered_and_shared_mappings(
            &fs::read(&portable.model_path)?,
            &portable.variant_directory,
            &[],
            &|_, _, _, _, _| false,
            None,
            &std::sync::Mutex::new(mappings),
            &Default::default(),
        )?;
    assert!(graph.nodes().values().all(|n| n.is_default_domain()));
    assert_eq!(identities(&graph, &owner)?, identity);
    let mut plain = cpu().model_graph(graph, owner).build()?;
    drop(package);
    let pk = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 1])?;
    let pv = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 4])?;
    let q = Tensor::zeros(DataType::Float32, vec![1; 4])?;
    let k = Tensor::from_f32(&[1; 4], &[1.0])?;
    let mut history = [pk, pv];
    for (step, x) in stateless_linear::INPUT.chunks_exact(3).enumerate() {
        let hidden = Tensor::from_f32(&[1, 1, 3], x)?;
        let inputs = [
            ("past_key_values.0.key", &history[0]),
            ("past_key_values.0.value", &history[1]),
            ("q", &q),
            ("k", &k),
            ("hidden", &hidden),
        ];
        let expected = plain.run(&inputs)?;
        let actual = guarded.run(&inputs)?;
        assert_eq!(expected.len(), 3);
        assert_eq!(actual.len(), 3);
        let values = stateless_linear::expected(false);
        assert_eq!(actual[2].to_vec_f32(), values[..(step + 1) * 4]);
        let context = std::array::from_fn::<_, 4, _>(|d| {
            let sum = (0..=step).map(|row| values[4 * row + d]).sum::<f32>();
            sum / (step + 1) as f32 + stateless_linear::BIAS[d]
        });
        assert_eq!(actual[0].to_vec_f32(), context);
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.shape, b.shape);
            assert_eq!(a.to_vec_f32(), b.to_vec_f32());
        }
        history = [actual[1].clone(), actual[2].clone()];
    }
    Ok(())
}

#[path = "mobius_assembly_package/paged.rs"]
mod paged;

#[test]
fn stateless_classifier_runs_from_memory_directory_and_zip_without_workflow() -> anyhow::Result<()>
{
    for name in [
        "classifier.onnx",
        "classifier.onnx.textproto",
        "classifier.onnx.json",
    ] {
        run_classifier_package(name)?;
    }
    Ok(())
}

fn run_classifier_package(name: &str) -> anyhow::Result<()> {
    use nxrt_model_io::open_package_graph;
    use nxrt_session::{DevicePreference, InferenceSession, Tensor};
    use onnx_model_package::{SelectionRequest, archive::PackageWriter};

    let limits = nxrt_loader::OnnxLoadLimits::default();
    let request = SelectionRequest::named("cpu");
    let dir = tempfile::tempdir()?;
    let variant = dir.path().join("cpu");
    fs::create_dir(&variant)?;
    let source = variant.join(WEIGHTS);
    fs::write(&source, stateless_linear::safetensors(true))?;
    let (graph, owner) = bind_graph_keyed_weights(
        stateless_linear::graph(true),
        &[KeyedWeightFile::safetensors(&source)],
        None,
        &limits,
    )?;
    let locations = [(source.canonicalize()?, WEIGHTS.to_owned())].into();
    let bytes =
        encode_model_with_external_data(&Model::new(&graph).with_weights(&owner), &locations)?;
    let binary = variant.join("classifier.onnx");
    fs::write(&binary, bytes)?;
    match nxrt_loader::ModelFormat::for_path(std::path::Path::new(name)) {
        nxrt_loader::ModelFormat::Binary => {}
        nxrt_loader::ModelFormat::TextProto => {
            fs::write(
                variant.join(name),
                onnx_std::textproto::to_textproto(&onnx_std::load_model(&binary)?)?,
            )?;
        }
        nxrt_loader::ModelFormat::ProtoJson => {
            fs::write(
                variant.join(name),
                onnx_std::json::to_json(&onnx_std::load_model(&binary)?)?,
            )?;
        }
    }
    fs::write(
        dir.path().join("manifest.json"),
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "1.0",
            "components": {"classifier": {"component_name":"classifier","variants":{
                "other":{"variant_directory":"absent","executor_info":{"nxrt":"missing.json"}},
                "cpu":{"variant_directory":"cpu","executor_info":{"nxrt":{"model_file":name}}}
            }}}
        }))?,
    )?;
    let archive = dir.path().join("classifier.nxrtpackage");
    let mut writer = PackageWriter::new(fs::File::create(&archive)?);
    for member in [
        &format!("cpu/{name}"),
        "cpu/weights.safetensors",
        "manifest.json",
    ] {
        let file = fs::File::open(dir.path().join(member))?;
        writer = writer.add_file(member, file.metadata()?.len(), file)?;
    }
    drop(writer.finish()?);
    let input = Tensor::from_f32(&[2, 3], &stateless_linear::INPUT)?;
    let run = |graph: Graph, weights: Arc<nxrt_loader::WeightStore>| -> anyhow::Result<_> {
        assert!(!nxrt_ir::state::uses_state_domain(&graph));
        assert_eq!(graph.inputs().len(), 1);
        assert_eq!(graph.outputs().len(), 1);
        let weight = weights.named_initializer("weight").unwrap();
        // An archive member has no reopenable filesystem path. Check the
        // actual mapping and span used by the retained tensor for every source.
        let (id, offset, length, _) = weights.external_mapping_key(weight.weight()).unwrap();
        let view = weights.retained_bytes(weight.weight()).unwrap();
        assert!(std::ptr::eq(
            &*view,
            weights.mmap_region_bytes(id, offset, length).unwrap()
        ));
        let mut session = InferenceSession::builder()
            .model_graph(graph, weights)
            .device(DevicePreference::Cpu)
            .build()?;
        let outputs = session.run(&[("x", &input)])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape, [2, 4]);
        assert_eq!(outputs[0].to_vec_f32(), stateless_linear::expected(true));
        Ok(view)
    };
    let original = run(graph, owner)?;
    for path in [dir.path(), archive.as_path()] {
        let small = nxrt_loader::OnnxLoadLimits {
            text_bytes: 8.try_into().unwrap(),
            ..limits
        };
        assert!(open_package_graph(path, None, &request, &small, None).is_err());
        assert!(
            open_package_graph(path, None, &SelectionRequest::named("other"), &limits, None)
                .is_err()
        );
        let (graph, weights) = open_package_graph(path, None, &request, &limits, None)?;
        // Only the returned view survives the reader, graph, weight store and session.
        let retained = run(graph, weights)?;
        assert_eq!(&*retained, &*original);
    }

    // Corrupt a separate copy, never bytes that still back a live mapping.
    let mut corrupt = fs::read(&archive)?;
    let zip = onnx_model_package::archive::PackageArchive::open(
        std::io::Cursor::new(&corrupt),
        Default::default(),
    )?;
    let span = zip.stored_range_unverified_full("cpu/weights.safetensors")?;
    corrupt[span.end as usize - 1] ^= 1;
    let damaged = dir.path().join("damaged.nxrtpackage");
    fs::write(&damaged, corrupt)?;
    let error = open_package_graph(&damaged, None, &request, &limits, None).unwrap_err();
    assert!(
        error.to_string().contains("cpu/weights.safetensors"),
        "{error}"
    );
    Ok(())
}
