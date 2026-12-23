//! Execution policy may change without changing the distributed graph.
use super::*;
use nxrt_engine::native_decode::PagedKvStore;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::state::{KvFeedback, KvRowInputs, KvRowRegion};
use nxrt_kv::{KvDType, PageTensorConfig, PagedKvCache};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits},
    state::KvSpec,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor, state::StateProgram};
use onnx_model_package::{ModelPackage, SelectionRequest};

const ROWS: usize = 10;

fn package(root: &Path) -> anyhow::Result<ModelPackage> {
    let dir = root.join("portable");
    fs::create_dir(&dir)?;
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let p = g.symbol("past")?;
    let past = g.kv_input(
        "kv",
        0,
        KvSpec {
            batch: 1.into(),
            heads: 1.try_into()?,
            key_width: 3.try_into()?,
            value_width: 3.try_into()?,
            capacity: ROWS.try_into()?,
        },
        p,
    )?;
    let mut row = |name, heads: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), heads.into(), 1.into(), 3.into()],
        )
    };
    let q = row("q", 2)?;
    let k = row("k", 1)?;
    let v = row("v", 1)?;
    let next = g.ops().kv_append(&past, &k, &v)?;
    let context = g.ops().kv_attention(&q, &next, None)?;
    g.output("context", &context)?;
    g.kv_output(&past, &next)?;
    let model = g.finish_component()?;
    fs::write(
        dir.join("attention.onnx"),
        nxrt_loader::encoder::encode_model(&Model::new(model.graph()))?,
    )?;

    let source = dir.join(WEIGHTS);
    fs::write(&source, stateless_linear::safetensors(true))?;
    let (linear, owner) = bind_graph_keyed_weights(
        stateless_linear::graph(true),
        &[KeyedWeightFile::safetensors(&source)],
        None,
        &Default::default(),
    )?;
    fs::write(
        dir.join("linear.onnx"),
        encode_model_with_external_data(
            &Model::new(&linear).with_weights(&owner),
            &[(source.canonicalize()?, WEIGHTS.to_owned())].into(),
        )?,
    )?;
    let component = |name: &str, file: &str| {
        serde_json::json!({
            "component_name":name,"variants":{"portable":{"variant_directory":"portable",
            "executor_info":{"nxrt":{"model_file":file}}}}
        })
    };
    fs::write(
        root.join("manifest.json"),
        serde_json::to_vec(&serde_json::json!({
            "schema_version":"1.0", "components":{
                "model":component("model","attention.onnx"), "readout":component("readout","linear.onnx")}
        }))?,
    )?;
    Ok(ModelPackage::open(root)?)
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (a, b) in got.iter().zip(want) {
        assert!((a - b).abs() < 2e-5, "{a} vs {b}");
    }
}

#[test]
fn same_portable_graph_matches_tensor_history_and_logits_across_page_cuts() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let package = package(dir.path())?;
    let load = |name| -> anyhow::Result<_> {
        let path = package
            .select_index(name, &SelectionRequest::default())?
            .resolve()?
            .model_path;
        Ok(nxrt_loader::load_model_ir_with_weights(
            path,
            &Default::default(),
        )?)
    };
    let (graph, weights) = load("model")?;
    assert!(graph.opset_import(nxrt_ir::state::DOMAIN).is_none());
    // The caller explicitly declares the portable graph's feedback ABI.
    // No page size, layout, device or compiled plan in the package.
    let port = |ports: &[nxrt_ir::ValueId], name: &str| {
        *ports
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(name))
            .unwrap()
    };
    let feedback = KvFeedback {
        past: ["past_key_values.0.key", "past_key_values.0.value"].map(|s| port(graph.inputs(), s)),
        present: ["present.0.key", "present.0.value"].map(|s| port(graph.outputs(), s)),
        capacity: ROWS.try_into()?,
    };
    let proof = KvRowRegion::probe(&graph, Some(feedback))
        .map_err(anyhow::Error::msg)?
        .unwrap();
    let cpu = CpuExecutionProvider::new()?;
    let plan = StateProgram::select(proof, &[&cpu])?.program.unwrap();
    let store = PagedKvStore::new(PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 3,
            page_size: 4,
            dtype: KvDType::F32,
        },
        4,
    ))?;
    let pages = store.bind(plan);
    let head = store.start()?;
    let builder = || InferenceSession::builder().device(DevicePreference::Cpu);
    let mut dense = builder().model_graph(graph, weights).build()?;
    let (linear, weights) = load("readout")?;
    let mut readout = builder().model_graph(linear, weights).build()?;
    drop(package);
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 3])?;
    let mut history = [empty.clone(), empty];
    let mut query = stateless_linear::INPUT;
    let mut paged_query = query;
    for step in 0..ROWS {
        let x = step as f32 / 8.;
        let k = [x, 1. - x, -x];
        let v = [x - 0.5, 1. + x, x * x];
        let expected = dense.run(&[
            ("past_key_values.0.key", &history[0]),
            ("past_key_values.0.value", &history[1]),
            ("q", &Tensor::from_f32(&[1, 2, 1, 3], &query)?),
            ("k", &Tensor::from_f32(&[1, 1, 1, 3], &k)?),
            ("v", &Tensor::from_f32(&[1, 1, 1, 3], &v)?),
        ])?;
        let context = expected[0].to_vec_f32();
        let logits = readout.run(&[("x", &Tensor::from_f32(&[2, 3], &context)?)])?[0].to_vec_f32();
        let version = head.version()?;
        let stage = || {
            pages.stage(
                head.reserve(&version)?,
                KvRowInputs::unmasked(&[("q", &paged_query), ("k", &k), ("v", &v)]),
            )
        };
        if step == 4 {
            // Downstream failure after allocating a new page. Retry exactly
            // this row without committing the failed projection's input.
            let before = store.live_page_counts()?;
            let pending = stage()?;
            assert!(readout.run(&[]).is_err());
            drop(pending);
            assert_eq!(head.version()?, version);
            assert_eq!(store.live_page_counts()?, before);
        }
        let pending = stage()?;
        // The committed prefix still owns every previous page. Only the
        // tail is private, even when a second full page can be shared.
        assert_eq!(store.live_page_counts()?, (step.div_ceil(4) + 1, step / 4));
        let actual = &pending.contexts()[0];
        close(actual, &context);
        let projected = readout.run(&[("x", &Tensor::from_f32(&[2, 3], actual)?)])?[0].to_vec_f32();
        close(&projected, &logits);
        let result = pending.publish()?;
        let n = step + 1;
        assert_eq!(result.bytes_read, 2 * 2 * n * 3 * 4);
        assert_eq!(store.live_page_counts()?, (n.div_ceil(4), 0));
        history = [expected[1].clone(), expected[2].clone()];
        // Only explicit observers request dense K/V at these cuts.
        if matches!(n, 3 | 4 | 5 | ROWS) {
            let present = result.state.get().export()?;
            assert_eq!(present.layers[0].key, history[0].to_vec_f32());
            assert_eq!(present.layers[0].value, history[1].to_vec_f32());
        }
        // Feed each plan its own projection so that a difference can propagate.
        query.copy_from_slice(&logits[..6]);
        paged_query.copy_from_slice(&projected[..6]);
    }
    drop(head);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}
