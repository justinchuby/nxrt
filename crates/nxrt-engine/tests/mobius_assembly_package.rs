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
