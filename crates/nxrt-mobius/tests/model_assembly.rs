#[path = "support/stateless_linear.rs"]
mod stateless_linear;

use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

use nxrt_ir::{DataType, Graph, Node, NodeId, WeightRef, static_shape};
use nxrt_loader::{
    KeyedWeightFile, LoaderError, Model, WeightStore, bind_graph_keyed_weights,
    encoder::encode_model_with_external_data, load_model_bytes_with_weights, proto::decode_model,
};
use nxrt_metadata::{
    BatchLayout, ComponentPorts, InferenceMetadata, LiteralValue, MetadataBuilder, ScalarValue,
    StateManagement, StatePortAccess, StatePortAlias, StateReleaseBoundary, TensorContract,
    TensorStateGroupBuilder, WorkflowBuilder, WorkflowEmitMode, WorkflowInputSource,
    WorkflowOutputRole, WorkflowStateCell, WorkflowStateScope,
};
use nxrt_mobius::{
    assembly::{ModelArtifact, ModelAssembly, ModelComponent, finalize_metadata, tensor_contract},
    builder::{GraphBuilder, Limits},
    component::ComponentArtifact,
    state::{
        LinearAttentionInputs, LinearAttentionOptions, LinearAttentionUpdate, RecurrentStateSpec,
        RngDistribution, StateNames,
    },
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};

const COMPONENTS: [&str; 3] = ["encoder", "denoiser", "vae"];

fn bind_linear(path: &Path, bias: bool) -> (Graph, Arc<WeightStore>) {
    std::fs::write(path, stateless_linear::safetensors(bias)).unwrap();
    bind_graph_keyed_weights(
        stateless_linear::graph(bias),
        &[KeyedWeightFile::safetensors(path)],
        None,
        &Default::default(),
    )
    .unwrap()
}

fn external_locations(
    component: &ModelComponent<WeightStore>,
    package_location: &str,
) -> BTreeMap<std::path::PathBuf, String> {
    component
        .component()
        .graph()
        .initializers()
        .values()
        .filter_map(|weight| {
            component
                .weights()
                .external_backing_location(weight)
                .map(|(original, _, _)| (original, package_location.to_string()))
        })
        .collect()
}

fn materialize(
    component: &ModelComponent<WeightStore>,
    output: &Path,
    locations: &BTreeMap<std::path::PathBuf, String>,
) {
    let model = Model::new(component.component().graph()).with_weights(component.weights());
    std::fs::write(
        output,
        encode_model_with_external_data(&model, locations).unwrap(),
    )
    .unwrap();
}

fn evaluate(session: &mut InferenceSession, input: &Tensor) -> Tensor {
    let mut results = session.run(&[("x", input)]).unwrap();
    assert_eq!(results.len(), 1);
    results.remove(0)
}

fn memory_session(component: &ModelComponent<WeightStore>) -> InferenceSession {
    InferenceSession::builder()
        .model_graph(
            component.component().graph().clone(),
            Arc::clone(component.weights()),
        )
        .device(DevicePreference::Cpu)
        .build()
        .unwrap()
}

fn directory_session(path: &Path) -> InferenceSession {
    InferenceSession::builder()
        .model(path)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap()
}

#[test]
fn classifier_matches_in_memory_and_directory_with_original_safetensors() {
    fn check_signature(graph: &Graph) {
        assert!(!nxrt_ir::state::uses_state_domain(graph));
        let names = |ports: &[nxrt_ir::ValueId]| {
            ports
                .iter()
                .map(|&id| graph.value(id).name.as_deref().unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(graph.inputs()), ["x"]);
        assert_eq!(names(graph.outputs()), ["out"]);
    }
    for bias in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("linear.safetensors");
        let (graph, owner) = bind_linear(&source, bias);
        let weak = Arc::downgrade(&owner);
        let authored = stateless_linear::component(bias);
        let remap = authored
            .graph()
            .inputs()
            .iter()
            .chain(authored.graph().outputs())
            .chain(authored.parameters().keys())
            .map(|&id| (id, id))
            .collect();
        let candidate = authored.rebind_graph(graph, &remap).unwrap();
        assert_eq!(candidate.parameters().len(), if bias { 2 } else { 1 });
        let model = ModelAssembly::new("classifier", candidate, owner)
            .finish()
            .unwrap();
        assert!(model.metadata().is_none());
        assert!(model.assets().is_empty());
        let component = model.single().unwrap();
        assert!(component.component().state_groups().is_empty());
        assert!(component.component().kv_plan().unwrap().is_none());
        check_signature(component.component().graph());
        assert!(weak.upgrade().is_some());
        let input = Tensor::from_f32(&[2, 3], &stateless_linear::INPUT).unwrap();
        let actual = evaluate(&mut memory_session(component), &input);
        assert_eq!(actual.shape, [2, 4]);
        assert_eq!(actual.to_vec_f32(), stateless_linear::expected(bias));
        drop(actual);

        let model_path = directory.path().join("classifier.onnx");
        let locations = external_locations(component, "linear.safetensors");
        assert_eq!(locations.len(), 1);
        let unsafe_location = external_locations(component, "../linear.safetensors");
        let export = Model::new(component.component().graph()).with_weights(component.weights());
        assert!(encode_model_with_external_data(&export, &unsafe_location).is_err());
        assert!(encode_model_with_external_data(&export, &BTreeMap::new()).is_err());
        materialize(component, &model_path, &locations);
        drop(model);
        assert!(weak.upgrade().is_none());
        let reopened = nxrt_loader::load_model(&model_path, &Default::default()).unwrap();
        check_signature(&reopened);
        assert!(
            reopened
                .initializers()
                .values()
                .all(|weight| matches!(weight, WeightRef::External { .. }))
        );
        assert_eq!(
            std::fs::read(&source).unwrap(),
            stateless_linear::safetensors(bias)
        );
        let actual = evaluate(&mut directory_session(&model_path), &input);
        assert_eq!(actual.to_vec_f32(), stateless_linear::expected(bias));
    }
}

#[test]
fn external_data_export_requires_distinct_destination_paths() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    std::fs::create_dir(root.join("nested")).unwrap();
    let mut files = Vec::new();
    let mut locations = BTreeMap::new();
    for (parameter, location) in
        stateless_linear::parameters(true).zip(["weights.bin", "./nested//weights.bin"])
    {
        let path = root.join(location);
        std::fs::write(&path, stateless_linear::safetensors_from([parameter])).unwrap();
        locations.insert(path.canonicalize().unwrap(), location.to_owned());
        files.push(KeyedWeightFile::safetensors(path));
    }

    let limits = Default::default();
    let (graph, store) =
        bind_graph_keyed_weights(stateless_linear::graph(true), &files, None, &limits).unwrap();
    assert_eq!(graph.initializers().len(), locations.len());
    let model = Model::new(&graph).with_weights(&store);
    for (first, second) in [
        ("weights.bin", "./weights.bin"),
        ("nested/weights.bin", "nested//./weights.bin"),
        #[cfg(windows)]
        ("nested/weights.bin", r"nested\weights.bin"),
    ] {
        let aliases = locations
            .keys()
            .cloned()
            .zip([first.to_owned(), second.to_owned()])
            .collect();
        let error = encode_model_with_external_data(&model, &aliases).unwrap_err();
        assert!(matches!(
            error,
            LoaderError::GraphBuild(message)
                if message.contains("same package path")
                    && message.contains(&format!("{first:?}"))
                    && message.contains(&format!("{second:?}"))
        ));
    }

    let encoded = encode_model_with_external_data(&model, &locations).unwrap();
    let proto = decode_model(&encoded, &limits).unwrap().graph.unwrap();
    let (reopened, reopened_store) =
        load_model_bytes_with_weights(&encoded, root, &limits).unwrap();
    assert_eq!(reopened.initializers().len(), locations.len());
    for (&id, weight) in graph.initializers() {
        let name = graph.value(id).name.as_ref().unwrap();
        let tensor = proto.initializer.iter().find(|t| &t.name == name).unwrap();
        let (source, offset, length) = store.external_backing_location(weight).unwrap();
        assert!(tensor.raw_data.is_empty());
        assert!(
            tensor
                .external_data
                .iter()
                .any(|entry| entry.key == "location" && entry.value == locations[&source])
        );
        let reopened_weight = reopened
            .initializers()
            .iter()
            .find_map(|(&id, weight)| {
                (reopened.value(id).name.as_ref() == Some(name)).then_some(weight)
            })
            .unwrap();
        assert_eq!(
            reopened_store.external_backing_location(reopened_weight),
            Some((source, offset, length))
        );
        assert_eq!(reopened_store.bytes(reopened_weight), store.bytes(weight));
    }
}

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

fn passthrough(width: usize) -> Graph {
    let mut builder = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let input = builder
        .input("x", DataType::Float32, static_shape([2, width]))
        .unwrap();
    builder.output("out", &input).unwrap();
    builder.finish().unwrap()
}

fn workflow(graphs: [&Graph; 3]) -> InferenceMetadata {
    let ports = |graph: &Graph| ComponentPorts {
        inputs: [(
            "x".into(),
            tensor_contract(graph, graph.inputs()[0], BatchLayout::Shared).unwrap(),
        )]
        .into(),
        outputs: [(
            "out".into(),
            tensor_contract(graph, graph.outputs()[0], BatchLayout::Shared).unwrap(),
        )]
        .into(),
        ..Default::default()
    };
    let mut workflow = WorkflowBuilder::new()
        .application_input("features", "features", ports(graphs[0]).inputs["x"].clone())
        .output(
            "image",
            WorkflowOutputRole::Tensor,
            ports(graphs[2]).outputs["out"].clone(),
        );
    for ((name, graph), (input, output)) in COMPONENTS.into_iter().zip(graphs).zip([
        ("features", "encoded"),
        ("encoded", "denoised"),
        ("denoised", "pixels"),
    ]) {
        workflow = workflow
            .onnx_component(name, format!("{name}.onnx"), ports(graph))
            .invoke(
                name,
                [("x".into(), input.into())].into(),
                [("out".into(), output.into())].into(),
            );
    }
    MetadataBuilder::new()
        .workflow(
            workflow
                .emit("image", "pixels", WorkflowEmitMode::Replace)
                .build()
                .unwrap(),
        )
        .build()
        .unwrap()
}

fn assemble(
    graphs: [Graph; 3],
    owner: &Arc<WeightStore>,
    metadata: InferenceMetadata,
) -> nxrt_mobius::Result<ModelArtifact<WeightStore>> {
    let [encoder, denoiser, vae] = graphs;
    ModelAssembly::new(
        COMPONENTS[0],
        ComponentArtifact::from_graph(encoder),
        Arc::clone(owner),
    )
    .component(
        COMPONENTS[1],
        ComponentArtifact::from_graph(denoiser),
        Arc::clone(owner),
    )?
    .component(
        COMPONENTS[2],
        ComponentArtifact::from_graph(vae),
        Arc::clone(owner),
    )?
    .metadata(metadata)?
    .finish()
}

#[test]
fn three_component_workflow_reopens_without_cache_or_duplicate_weight_files() {
    let directory = tempfile::tempdir().unwrap();
    let original = directory.path().join("weights.safetensors");
    let (encoder, owner) = bind_linear(&original, true);
    let bias = owner.named_initializer("bias").unwrap();
    let denoiser = bias_stage("Add", bias.weight().clone());
    let vae = bias_stage("Sub", bias.weight().clone());
    let metadata = workflow([&encoder, &denoiser, &vae]);
    let model = assemble([encoder, denoiser, vae], &owner, metadata).unwrap();
    assert!(model.single().is_none());
    assert_eq!(owner.retained_external_mappings().count(), 1);
    let mut input = Tensor::from_f32(&[2, 3], &stateless_linear::INPUT).unwrap();
    let locations = external_locations(model.component("encoder").unwrap(), "weights.safetensors");
    assert_eq!(locations.len(), 1);
    let encoded = stateless_linear::expected(true);
    let denoised = [-2., 1., 13., 11.5, 5., 10., -6., -15.5];
    let stages = COMPONENTS.into_iter().zip([encoded, denoised, encoded]);
    for (name, expected) in stages.clone() {
        let component = model.component(name).unwrap();
        assert!(Arc::ptr_eq(&owner, component.weights()));
        for weight in component
            .component()
            .graph()
            .initializers()
            .values()
            .filter(|w| w.dims() == [4])
        {
            owner
                .validate_shared_backing(bias.weight(), component.weights(), weight)
                .unwrap();
        }
        materialize(
            component,
            &directory.path().join(format!("{name}.onnx")),
            &locations,
        );
        input = evaluate(&mut memory_session(component), &input);
        assert_eq!(input.to_vec_f32(), expected, "in-memory {name}");
    }
    let metadata_path = directory.path().join("inference_metadata.json");
    let value = serde_json::to_value(model.metadata().unwrap()).unwrap();
    std::fs::write(&metadata_path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    drop(model);
    drop(owner);
    drop(bias);

    let reopened = nxrt_metadata::load_metadata(&metadata_path).unwrap();
    assert_eq!(serde_json::to_value(&reopened).unwrap(), value);
    let mut input = Tensor::from_f32(&[2, 3], &stateless_linear::INPUT).unwrap();
    for (name, expected) in stages {
        input = evaluate(
            &mut directory_session(&directory.path().join(format!("{name}.onnx"))),
            &input,
        );
        assert_eq!(input.to_vec_f32(), expected, "reopened {name}");
    }
    assert_eq!(
        std::fs::read(&original).unwrap(),
        stateless_linear::safetensors(true)
    );
}

#[test]
fn rejects_stale_ports_missing_owners_duplicate_components_and_bad_links() {
    let directory = tempfile::tempdir().unwrap();
    let (encoder, owner) = bind_linear(&directory.path().join("weights.safetensors"), true);
    let bias = owner.named_initializer("bias").unwrap();
    let good = || bias_stage("Add", bias.weight().clone());
    let bad = passthrough(5);
    let metadata = workflow([&encoder, &bad, &good()]);
    assert!(
        assemble([encoder.clone(), bad, good()], &owner, metadata)
            .err()
            .unwrap()
            .to_string()
            .contains("incompatible dimensions at axis 1")
    );

    let bad = passthrough(5);
    let mut metadata = workflow([&encoder, &bad, &good()]);
    let components = &mut metadata.pipeline.as_mut().unwrap().workflow.components;
    for (component, direction, port) in [
        ("encoder", false, "out"),
        ("denoiser", true, "x"),
        ("denoiser", false, "out"),
        ("vae", true, "x"),
    ] {
        let ports = &mut components.get_mut(component).unwrap().ports;
        let ports = if direction {
            &mut ports.inputs
        } else {
            &mut ports.outputs
        };
        ports.get_mut(port).unwrap().shape[1] = nxrt_metadata::TensorDimension::Any;
    }
    let error = assemble([encoder.clone(), bad, good()], &owner, metadata)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("encoder.out to denoiser.x with incompatible dimensions at axis 1: 4 -> 5")
    );

    let mut metadata = workflow([&encoder, &good(), &good()]);
    metadata
        .pipeline
        .as_mut()
        .unwrap()
        .workflow
        .inputs
        .get_mut("features")
        .unwrap()
        .source = WorkflowInputSource::Artifact {
        path: "features.dat".into(),
    };
    assert!(
        assemble([encoder.clone(), good(), good()], &owner, metadata)
            .err()
            .unwrap()
            .to_string()
            .contains("missing asset \"features.dat\"")
    );

    let component = || ComponentArtifact::from_graph(encoder.clone());
    assert!(
        ModelAssembly::new("encoder", component(), Arc::clone(&owner))
            .component("encoder", component(), Arc::clone(&owner))
            .err()
            .unwrap()
            .to_string()
            .contains("duplicate component")
    );
    assert!(
        ModelAssembly::new("encoder", component(), Arc::new(WeightStore::new()))
            .finish()
            .err()
            .unwrap()
            .to_string()
            .contains("exact immutable window")
    );
    assert!(
        ModelAssembly::new(
            "encoder",
            ComponentArtifact::from_graph(stateless_linear::graph(true)),
            Arc::clone(&owner),
        )
        .finish()
        .err()
        .unwrap()
        .to_string()
        .contains("has no resolved source")
    );

    let mut renamed = encoder.clone();
    let output = renamed.outputs()[0];
    renamed.value_mut(output).set_name(Some("scores".into()));
    assert!(
        component()
            .rebind_graph(renamed.clone(), &BTreeMap::new())
            .err()
            .unwrap()
            .to_string()
            .contains("removed the binding")
    );
    let remap = encoder
        .inputs()
        .iter()
        .chain(encoder.outputs())
        .map(|&id| (id, id))
        .collect();
    let rebound = component().rebind_graph(renamed, &remap).unwrap();
    assert_eq!(
        rebound.graph().value(output).name.as_deref(),
        Some("scores")
    );

    let mut collapsed = encoder.clone();
    let input = encoder.inputs()[0];
    collapsed.set_outputs(vec![input]);
    let remap = BTreeMap::from([(input, input), (output, input)]);
    assert!(
        component()
            .rebind_graph(collapsed, &remap)
            .err()
            .unwrap()
            .to_string()
            .contains("merged distinct public values")
    );

    let stale = workflow([&encoder, &good(), &good()]);
    assert!(
        assemble([rebound.into_parts().0, good(), good()], &owner, stale)
            .err()
            .unwrap()
            .to_string()
            .contains("output inventory disagrees")
    );
}

#[test]
fn graph_scoped_role_rejects_an_identical_value_id_from_another_builder() {
    let build = || {
        let mut builder = GraphBuilder::new(Limits {
            max_nodes: 1,
            max_inline_bytes: 0,
        });
        let value = builder
            .input("input", DataType::Int64, static_shape([1, 2]))
            .unwrap();
        builder.output("out", &value).unwrap();
        (builder.finish_component().unwrap(), value)
    };
    let (mut component, input) = build();
    let (_, foreign_input) = build();
    let role = nxrt_metadata::PortRole::TokenIds;
    assert!(component.declare_role(&foreign_input, role).is_err());
    component.declare_role(&input, role).unwrap();
    assert!(component.declare_role(&input, role).is_err());
}

#[test]
fn standalone_metadata_checks_tokenizer_assets_without_a_workflow() {
    let metadata = MetadataBuilder::new()
        .package(nxrt_metadata::PackageFacts {
            tokenizer: Some(nxrt_metadata::TokenizerFacts {
                algorithm: None,
                vocab_size: None,
                byte_level: false,
                artifacts: vec![nxrt_metadata::schema::TokenizerArtifact {
                    location: "tokenizer.json".into(),
                    format: nxrt_metadata::TokenizerArtifactFormat::HuggingFaceJson,
                }],
                special_tokens: None,
            }),
            ..Default::default()
        })
        .build()
        .unwrap();
    let build = || {
        let graph = bias_stage(
            "Add",
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(DataType::Float32, vec![4], vec![0; 16]).into(),
            ),
        );
        ModelAssembly::new(
            "one",
            ComponentArtifact::from_graph(graph),
            Arc::new(WeightStore::new()),
        )
        .metadata(metadata.clone())
        .unwrap()
    };
    assert!(
        build()
            .finish()
            .err()
            .unwrap()
            .to_string()
            .contains("tokenizer requires missing asset \"tokenizer.json\"")
    );
    let artifact = build()
        .asset("tokenizer.json", b"{}".to_vec().into())
        .unwrap()
        .finish()
        .unwrap();
    assert!(artifact.metadata().unwrap().pipeline.is_none());
    assert!(artifact.single().is_some());
}

#[test]
fn explicit_random_state_is_not_given_a_legacy_zero_seed() {
    let mut builder = GraphBuilder::new(Limits {
        max_nodes: 512,
        max_inline_bytes: 4096,
    });
    let input = builder.rng_input("rng_input").unwrap();
    let (samples, next) = builder
        .ops()
        .rng_draw(&input, &[4], RngDistribution::Raw)
        .unwrap();
    builder.output("samples", &samples).unwrap();
    builder.rng_output("rng_next", &next).unwrap();
    let component = builder.finish_component().unwrap();
    let model = ModelAssembly::new("random", component, Arc::new(WeightStore::new()))
        .finish()
        .unwrap();
    let component = model.single().unwrap().component();
    assert!(component.state_groups().is_empty());
    let graph = component.graph();
    let stream = graph.inputs()[0];
    assert_eq!(graph.value(stream).name.as_deref(), Some("rng_input"));
    assert!(!graph.is_initializer(stream));
    let schema = nxrt_ir::state::native_schema(graph).unwrap();
    assert_eq!(
        schema.bundle_spec(stream).unwrap().schema,
        nxrt_mobius::state::RngState::SCHEMA
    );
    assert!(model.metadata().is_none());
}

#[test]
fn workflow_must_keep_authored_state_reuse_and_capabilities() {
    let build_component = || {
        let mut builder = GraphBuilder::new(Limits {
            max_nodes: 64,
            max_inline_bytes: 4096,
        });
        let x = builder
            .input("x", DataType::Float32, static_shape([1, 1, 1]))
            .unwrap();
        let state = builder
            .tensor_recurrent_state_input(
                StateNames {
                    group: "history",
                    input: "past",
                    output: "present",
                },
                RecurrentStateSpec {
                    batch: 1.into(),
                    heads: NonZeroUsize::MIN,
                    key_width: NonZeroUsize::MIN,
                    value_width: NonZeroUsize::MIN,
                    dtype: DataType::Float32,
                },
            )
            .unwrap();
        let step = builder
            .ops()
            .linear_attention(
                LinearAttentionInputs {
                    query: &x,
                    key: &x,
                    value: &x,
                    update: LinearAttentionUpdate::Linear,
                },
                &state,
                LinearAttentionOptions {
                    query_heads: NonZeroUsize::MIN,
                    key_heads: NonZeroUsize::MIN,
                    value_heads: None,
                    scale: 1.0,
                    trajectory: false,
                },
            )
            .unwrap();
        builder.output("out", &step.output).unwrap();
        builder
            .tensor_recurrent_state_output(&state, &step.next)
            .unwrap();
        builder.finish_component().unwrap()
    };
    let component = build_component();
    let mut decoder = nxrt_metadata::DecoderAbi {
        state_groups: component.state_groups().to_vec(),
        ..Default::default()
    };
    decoder.state_groups[0].ports[0].initializer = None;
    let error = nxrt_mobius::metadata::declare_decoder_metadata(
        decoder,
        0,
        &component.graph_info().unwrap(),
        nxrt_metadata::ComponentImplementation::Graph,
        InferenceMetadata::default(),
        &nxrt_metadata::TokenFacts::default(),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("past"));
    assert!(
        error
            .to_string()
            .contains("explicit caller or graph initializer")
    );
    let authored = &component.state_groups()[0];
    let port = &authored.ports[0];
    let graph = component.graph();
    let batch = BatchLayout::RequestAligned { axis: 0 };
    let x = tensor_contract(graph, graph.inputs()[0], batch.clone()).unwrap();
    let out = tensor_contract(graph, graph.outputs()[0], batch).unwrap();
    let ports = ComponentPorts {
        inputs: [
            ("x".into(), x.clone()),
            (port.input.clone(), port.contract.clone()),
        ]
        .into(),
        outputs: [
            ("out".into(), out.clone()),
            (port.output.clone(), port.contract.clone()),
        ]
        .into(),
        ..Default::default()
    };
    let mut group = TensorStateGroupBuilder::recurrent(&authored.layout)
        .port(
            "recur",
            "matrix",
            StatePortAlias {
                input: port.input.clone(),
                output: Some(port.output.clone()),
                access: StatePortAccess::ReadWrite,
                role: port.role,
                layer: port.layer,
            },
        )
        .build();
    group.reuse = authored.reuse;
    group.recovery = authored.recovery.clone();
    let seed = port.initializer.as_ref().unwrap();
    let mut workflow = WorkflowBuilder::new()
        .onnx_component("recur", "recur.onnx", ports)
        .application_input("x", "x", x)
        .literal_input("seed", seed.contract.clone(), seed.value.clone())
        .state(
            "matrix",
            WorkflowStateCell {
                contract: port.contract.clone(),
                class: Default::default(),
                scope: WorkflowStateScope::Invocation,
                initializer: "seed".into(),
                recurrence: port.recurrence.clone(),
                management: StateManagement::Runtime,
                release_boundary: Some(StateReleaseBoundary::Invocation),
                service_group: Some(authored.name.clone()),
                session: None,
            },
        )
        .state_group(&authored.name, group.clone())
        .serving("active", "done", Some("accepted".into()));
    for (name, dtype, value) in [
        ("active", "bool", ScalarValue::Bool(true)),
        ("done", "bool", ScalarValue::Bool(false)),
        ("accepted", "int64", ScalarValue::Integer(1)),
    ] {
        workflow = workflow.literal_input(
            name,
            TensorContract {
                dtype: dtype.into(),
                ..Default::default()
            },
            LiteralValue::Scalar(value),
        );
    }
    let workflow = workflow
        .output("out", WorkflowOutputRole::Tensor, out)
        .invoke(
            "recur",
            [
                ("x".into(), "x".into()),
                (port.input.clone(), "seed".into()),
            ]
            .into(),
            [
                ("out".into(), "result".into()),
                (port.output.clone(), "matrix.next".into()),
            ]
            .into(),
        )
        .emit("out", "result", WorkflowEmitMode::Replace)
        .build()
        .unwrap();
    let metadata = MetadataBuilder::new().workflow(workflow).build().unwrap();
    let owner = Arc::new(WeightStore::new());
    let assemble = |metadata| {
        ModelAssembly::new("recur", build_component(), Arc::clone(&owner))
            .metadata(metadata)
            .unwrap()
            .finish()
    };
    let serialized = serde_json::to_vec(&metadata).unwrap();
    let reopened = assemble(serde_json::from_slice(&serialized).unwrap()).unwrap();
    let workflow = &reopened
        .metadata()
        .unwrap()
        .pipeline
        .as_ref()
        .unwrap()
        .workflow;
    assert_eq!(
        workflow.serving.as_ref().unwrap().state_service.groups[&authored.name],
        group
    );
    // Recurrent state is described by actual ports, recurrence and update. An
    // operator tag cannot stand in for a compatible tensor on the feedback edge.
    let mut candidate = metadata.clone();
    candidate
        .pipeline
        .as_mut()
        .unwrap()
        .workflow
        .state
        .get_mut("matrix")
        .unwrap()
        .contract
        .dtype = "uint32".into();
    let error = assemble(candidate).err().expect("state dtype changed");
    assert!(error.to_string().contains("matrix"), "{error}");

    let mut publish_reuse = group.clone();
    publish_reuse.reuse.prefix_reusable = true;
    let mut coordinate = group.clone();
    coordinate
        .recovery
        .coordinate_with
        .insert(authored.name.clone());
    let mut disable_fork = group;
    disable_fork.recovery.branch_access = nxrt_metadata::BranchAccess::Denied;
    for modified in [publish_reuse, coordinate, disable_fork] {
        let mut parallel = metadata.clone();
        let pipeline = parallel.pipeline.as_mut().unwrap();
        let mut other = pipeline.workflow.clone();
        other.components = Default::default();
        pipeline.additional_workflows.insert("other".into(), other);
        assemble(parallel.clone()).unwrap();
        let other = parallel
            .pipeline
            .as_mut()
            .unwrap()
            .additional_workflows
            .get_mut("other")
            .unwrap();
        *other
            .serving
            .as_mut()
            .unwrap()
            .state_service
            .groups
            .get_mut(&authored.name)
            .unwrap() = modified.clone();
        let err = assemble(parallel)
            .err()
            .expect("additional workflow changed authored contract");
        assert!(
            err.to_string().contains("other")
                && err.to_string().contains("must publish authored reuse"),
            "{err}"
        );

        let mut candidate = metadata.clone();
        let groups = &mut candidate
            .pipeline
            .as_mut()
            .unwrap()
            .workflow
            .serving
            .as_mut()
            .unwrap()
            .state_service
            .groups;
        *groups.get_mut(&authored.name).unwrap() = modified;
        let candidate = finalize_metadata(candidate, [("recur", graph)], |_| false).unwrap();
        let err = assemble(candidate)
            .err()
            .expect("changed authored contract");
        assert!(
            err.to_string()
                .contains(r#""recur" state group "history" must publish authored reuse"#),
            "{err}"
        );
    }
}

#[test]
fn weight_binding_preserves_authored_identity_and_rejects_changed_ports() {
    let component = stateless_linear::component(true);
    let err = component
        .bind_weights(|_| {
            Ok::<_, nxrt_mobius::MobiusError>((passthrough(3), Arc::new(WeightStore::new())))
        })
        .err()
        .expect("loader substituted an unrelated graph");
    assert!(err.to_string().contains("public ports"), "{err}");
}
