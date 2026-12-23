//! Move a closed package and compare its published values with explicit calls.
use super::*;
use nxrt_engine::managed::ManagedLoadOptions;
use nxrt_loader::proto::onnx::{NodeProto, StringStringEntryProto, TensorProto};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use prost::Message;
use serde_json::json;
use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

#[derive(Debug, Default)]
struct Mappings(AtomicUsize);

impl ExternalMappingAdmission for Mappings {
    fn reserve(
        &self,
        path: &Path,
        bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        assert!(path.ends_with("bias.bin"));
        assert_eq!(bytes, 8);
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(()))
    }
}

fn options(grants: Arc<Mappings>) -> anyhow::Result<ManagedLoadOptions> {
    Ok(ManagedLoadOptions {
        providers: cpu()?,
        scope: ProcessorAllocationScope::standalone(4 * 1024 * 1024),
        allocator: HostTensorAllocator::standalone(),
        owners: Default::default(),
        capacity: 16.try_into()?,
        limits: Default::default(),
        mapping_admission: Some(grants),
    })
}

// Drive both an ordinary tensor graph and an opaque graph from the same
// external initializer. Each use affects the history observed by the reader.
fn with_bias(graph: Graph, input: &str) -> anyhow::Result<Vec<u8>> {
    let mut model = nxrt_loader::encoder::encode_model_proto(&nxrt_loader::Model::new(&graph))?;
    let g = model.graph.as_mut().unwrap();
    for port in g.node.iter_mut().flat_map(|n| &mut n.input) {
        if port == input {
            *port = "incremented".into();
        }
    }
    // State admission checks the original (pre-inference) tensor contract.
    let mut info = g
        .input
        .iter()
        .find(|port| port.name == input)
        .unwrap()
        .clone();
    info.name = "incremented".into();
    g.value_info.push(info);
    g.initializer.push(TensorProto {
        name: "offset".into(),
        dims: vec![2],
        data_type: 1,
        data_location: 1,
        external_data: vec![StringStringEntryProto {
            key: "location".into(),
            value: "bias.bin".into(),
        }],
        ..Default::default()
    });
    g.node.insert(
        0,
        NodeProto {
            op_type: "Add".into(),
            input: vec![input.into(), "offset".into()],
            output: vec!["incremented".into()],
            ..Default::default()
        },
    );
    Ok(model.encode_to_vec())
}

fn write_package(root: &Path) -> anyhow::Result<serde_json::Value> {
    fs::create_dir(root)?;
    fs::write(
        root.join("bias.bin"),
        [0.5f32, 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    fs::write(root.join("sum.onnx"), with_bias(sum_graph()?, "delta")?)?;
    fs::write(root.join("populate.onnx"), with_bias(pair_graph()?, "x")?)?;
    fs::write(
        root.join("inspect.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&reader_graph()?))?,
    )?;
    let mut spec = serde_json::to_value(workflow()?)?;
    for (name, component) in spec["components"].as_object_mut().unwrap() {
        component["implementation"] = json!({"kind":"onnx", "artifact": format!("{name}.onnx")});
    }
    spec["inputs"]["seed"]["source"] = json!({"kind":"literal"});
    spec["inputs"]["seed"]["default"] = json!([3.0, 4.0]);
    spec["inputs"]["seed"]["required"] = json!(false);
    let doc = json!({"schema_version":"v1", "pipeline":{"workflow":spec}});
    save(root, &doc)?;
    Ok(doc)
}

fn save(root: &Path, doc: &serde_json::Value) -> anyhow::Result<()> {
    fs::write(
        root.join("inference_metadata.json"),
        serde_json::to_vec(doc)?,
    )?;
    Ok(())
}

fn inputs(delta: f32) -> anyhow::Result<nxrt_engine::PipelineTensors> {
    let mut inputs = request(delta)?.inputs;
    inputs.remove("seed");
    Ok(inputs)
}

#[test]
fn moved_package_matches_explicit_calls_and_shares_external_weights() -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let clean = tempfile::tempdir()?;
    let root = clean.path().join("moved");
    write_package(&source.path().join("original"))?;
    fs::rename(source.path().join("original"), &root)?;
    source.close()?;
    let grants = Arc::new(Mappings::default());
    let mut opts = options(grants.clone())?;
    let pool = pool(32)?;
    opts.owners.insert(
        "left".into(),
        KvOwner::with_store(16.try_into()?, Arc::new(pool.clone())),
    );
    let mut program = ManagedWorkflow::open_directory(&root, None, opts)?;
    assert_eq!(grants.0.load(Ordering::Relaxed), 1);
    let mut state = program.start(&[])?;

    let owner = KvOwner::dense(16.try_into()?);
    let (graph, weights) =
        nxrt_loader::load_model_ir_with_weights(root.join("populate.onnx"), &Default::default())?;
    let mut writer = InvocationSession::new(
        graph,
        weights,
        cpu()?,
        &[("a", owner.clone()), ("b", owner.clone())],
    )?;
    let mut reader = reader_session(owner)?;
    let mut a = writer.empty("a")?;
    let mut b = writer.empty("b")?;
    let query = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let mut acc = [3., 4.];
    for delta in [1., 2., -1.] {
        for _ in 0..2 {
            acc[0] += delta + 0.5;
            acc[1] += delta + 1.;
            let x = Tensor::from_f32(&[1, 1, 1, 2], &acc)?;
            let out = writer.invoke(&[("x", &x)], &[("a", &a), ("b", &b)])?;
            a = out.state("a_out")?.clone();
            b = out.state("b_out")?.clone();
        }
        let reference = reader.invoke(&[("query", &query)], &[("bank", &a)])?;
        let actual = program.run_tensors(&mut state, inputs(delta)?)?;
        assert_eq!(
            actual["average"].to_vec_f32()?,
            reference.tensor("result")?.to_vec_f32()
        );
        for (id, value) in [("left", &a), ("right", &b)] {
            for (actual, expected) in state.export_kv(id)?.iter().zip(value.export()?) {
                assert_eq!(actual.shape, expected.shape);
                assert_eq!(actual.to_vec_f32(), expected.to_vec_f32());
            }
        }
    }
    assert_eq!(state.turn(), 3);
    drop(state);
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn required_initial_history_is_checked_before_the_first_turn() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    let mut doc = write_package(&root)?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["binding"]["slots"]["left"]["initializer"] =
        json!("required");
    save(&root, &doc)?;
    let mut program = ManagedWorkflow::open_directory(&root, None, options(Default::default())?)?;
    assert!(program.start(&[]).is_err());
    let pair = || -> anyhow::Result<_> {
        Ok([
            Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?,
            Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?,
        ])
    };
    assert!(program.initial_kv("right", pair()?).is_err());
    let mut invalid = pair()?;
    invalid[1] = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 3])?;
    assert!(program.initial_kv("left", invalid).is_err());
    let value = program.initial_kv("left", pair()?)?;
    let mut state = program.start(&[("left", value)])?;
    assert_eq!(state.export_kv("left")?[1].to_vec_f32(), [3., 4.]);
    program.run_tensors(&mut state, inputs(1.)?)?;
    assert_eq!(
        state.export_kv("left")?[1].to_vec_f32(),
        [3., 4., 5., 7., 6.5, 9.]
    );
    assert_eq!(state.export_kv("right")?[1].to_vec_f32(), [5., 7., 6.5, 9.]);
    Ok(())
}

fn refuses(root: &Path, entry: Option<&str>, opts: ManagedLoadOptions, expected: &str) {
    let error = ManagedWorkflow::open_directory(root, entry, opts)
        .err()
        .expect("package must fail");
    assert!(format!("{error:#}").contains(expected), "{error:#}");
}

#[test]
fn explicit_entrypoint_limits_and_bad_bindings_fail_closed() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    let mut doc = write_package(&root)?;
    let grants = Arc::new(Mappings::default());
    let opts = || options(grants.clone());
    refuses(&root, Some("missing"), opts()?, "missing");
    let mut limited = opts()?;
    limited.limits.text_bytes = 12.try_into()?;
    refuses(&root, None, limited, "text_bytes");
    let mut wrong = opts()?;
    wrong
        .owners
        .insert("unknown".into(), KvOwner::dense(8.try_into()?));
    refuses(&root, None, wrong, "unknown");
    assert_eq!(grants.0.load(Ordering::Relaxed), 0);
    let mut selected = doc["pipeline"]["workflow"].clone();
    selected.as_object_mut().unwrap().remove("components");
    doc["pipeline"]["additional_workflows"] = json!({"other":selected});
    save(&root, &doc)?;
    let _ = ManagedWorkflow::open_directory(&root, Some("other"), opts()?)?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["binding"]["slots"]["left"]["bindings"]
        ["inspect"]["input"] = json!("missing_bank");
    save(&root, &doc)?;
    refuses(&root, None, opts()?, "missing_bank");
    fs::remove_file(root.join("inspect.onnx"))?;
    refuses(&root, None, opts()?, "inspect.onnx");
    Ok(())
}

#[cfg(unix)]
#[test]
fn linked_members_cannot_escape_before_mapping() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    write_package(&root)?;
    let grants = Arc::new(Mappings::default());
    for member in ["inference_metadata.json", "populate.onnx", "bias.bin"] {
        let inside = root.join(member);
        let outside = temp.path().join(member);
        fs::rename(&inside, &outside)?;
        std::os::unix::fs::symlink(&outside, &inside)?;
        refuses(
            &root,
            None,
            options(grants.clone())?,
            "escapes package root",
        );
        assert_eq!(grants.0.load(Ordering::Relaxed), 0);
        fs::remove_file(&inside)?;
        fs::rename(outside, inside)?;
    }
    Ok(())
}

#[test]
fn bias_broadcast_must_not_expand_time_even_with_a_forged_output_shape() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    write_package(&root)?;
    let path = root.join("populate.onnx");
    let mut model = nxrt_loader::proto::onnx::ModelProto::decode(fs::read(&path)?.as_slice())?;
    let graph = model.graph.as_mut().unwrap();
    let bias = graph
        .initializer
        .iter_mut()
        .find(|t| t.name == "offset")
        .unwrap();
    // Same file length, but broadcasting [2,1] would turn one row into two.
    bias.dims = vec![2, 1];
    fs::write(path, model.encode_to_vec())?;
    refuses(&root, None, options(Default::default())?, "axis-preserving");
    Ok(())
}

#[test]
fn selected_graphs_only_and_declared_tensor_contracts_are_checked() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    let mut doc = write_package(&root)?;
    let mut other = doc["pipeline"]["workflow"].clone();
    other.as_object_mut().unwrap().remove("components");
    other["steps"][0]["steps"][0]["component"] = json!("alternate_sum");
    doc["pipeline"]["additional_workflows"] = json!({"alternate":other});
    let components = &mut doc["pipeline"]["workflow"]["components"];
    components["alternate_sum"] = components["sum"].clone();
    components["alternate_sum"]["implementation"]["artifact"] = json!("absent.onnx");
    save(&root, &doc)?;
    let _ = ManagedWorkflow::open_directory(&root, None, options(Default::default())?)?;
    refuses(
        &root,
        Some("alternate"),
        options(Default::default())?,
        "absent.onnx",
    );
    let ports = &mut doc["pipeline"]["workflow"]["components"]["inspect"]["ports"];
    *ports = json!({"inputs":{"query":{"dtype":"float32","shape":[1,2,3,2]}},"outputs":{"result":{"dtype":"float32","shape":[1,2,1,2]}}});
    save(&root, &doc)?;
    refuses(&root, None, options(Default::default())?, "axis 2");
    Ok(())
}
