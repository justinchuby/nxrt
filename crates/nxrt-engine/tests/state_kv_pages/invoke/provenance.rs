//! Source state effects must survive EP-private tensor preparation.
use super::*;
use negotiation::rewriting;
use nxrt_ir::{Node, NodeId};
use nxrt_session::state::TensorKvBinding;

fn swap_results(graph: &mut Graph) {
    let mut outputs = graph.outputs().to_vec();
    let n = outputs.len();
    outputs.swap(n - 2, n - 1);
    graph.set_outputs(outputs);
}

fn paired(rewrite: fn(&mut Graph)) -> anyhow::Result<InvocationSession> {
    let graph = fixture()?;
    let ports = fixture_binding(&graph, 16);
    Ok(InvocationSession::from_tensor_kv(
        graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        rewriting(rewrite)?,
        &[TensorKvBinding {
            input: "kv_tensor_0",
            past: ports.past,
            present: Some(("next", ports.present.unwrap())),
            owner: KvOwner::dense(ports.capacity),
        }],
    )?)
}

fn rejected_port<T>(opened: anyhow::Result<T>, side: &str) {
    let error = opened.err().expect("accepted a changed state signature");
    assert!(
        format!("{error:#}").contains(&format!("prepared {side}")),
        "{error:#}"
    );
}

#[test]
fn private_optimizer_cannot_exchange_key_and_value_exports() -> anyhow::Result<()> {
    // Both fields have the same shape. Swapping them used to silently commit
    // K=[3,6], V=[3,1] instead of K=[3,1], V=[3,6] on the first step.
    let owner = KvOwner::dense(16.try_into()?);
    let (graph, _) = native::reload()?;
    rejected_port(paired(swap_results), "output");
    rejected_port(session(graph, rewriting(swap_results)?, &owner), "output");
    let graph = fixture()?;
    let ports = fixture_binding(&graph, 16);
    rejected_port(
        nxrt_session::InferenceSession::builder()
            .execution_providers(rewriting(swap_results)?)
            .build_kv_graph(graph, Arc::new(nxrt_loader::WeightStore::new()), &[ports])
            .map_err(Into::into),
        "output",
    );
    Ok(())
}

#[test]
fn preserve_input_order_and_tensor_facts_and_every_result() {
    rejected_port(
        paired(|g| {
            let mut ids = g.inputs().to_vec();
            ids.swap(0, 1);
            g.set_inputs(ids);
        }),
        "input",
    );
    rejected_port(
        paired(|g| {
            let id = g.inputs()[0];
            g.value_mut(id).set_dtype(DataType::Float16);
        }),
        "input",
    );
    rejected_port(
        paired(|g| {
            let id = g.inputs()[0];
            let mut shape = g.value(id).shape().to_vec();
            *shape.last_mut().unwrap() = 99.into();
            g.value_mut(id).set_shape(shape);
        }),
        "input",
    );
    rejected_port(
        paired(|g| {
            let mut ids = g.outputs().to_vec();
            ids.pop();
            g.set_outputs(ids);
        }),
        "output",
    );
}

#[test]
fn failed_lazy_preparation_leaves_the_row_path_and_parent_intact() -> anyhow::Result<()> {
    let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3)],
        10,
    ))?;
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(store));
    let group = nxrt_session::SharedWeightGroup::new("retry");
    let resources =
        nxrt_session::SessionResources::from(rewriting(swap_results)?).weight_sharing_group(&group);
    let mut s = session(dynamic()?, resources, &owner)?;
    assert_eq!(group.stats().active_sessions, 0);
    assert!(s.row_provider().is_some());
    let empty = s.empty("kv_tensor_0")?;
    let first = chunk(&mut s, &empty, 1, 1.)?;
    let parent = first.state("next")?;
    let before = (counts.calls(), counts.reads());
    for _ in 0..2 {
        rejected_port(chunk(&mut s, parent, 2, 3.), "output");
        assert_eq!(group.stats().active_sessions, 0);
        assert_eq!(group.stats().unique_weights, 0);
        assert_eq!((counts.calls(), counts.reads()), before);
        assert!(!s.has_tensor_projection());
    }
    let next = chunk(&mut s, parent, 1, 3.)?;
    assert_eq!(next.state("next")?.history()?.length, 2);
    assert_eq!(parent.history()?.length, 1);
    Ok(())
}

fn replace_results(graph: &mut Graph) {
    let outputs = graph.outputs().to_vec();
    let mut fresh = Vec::new();
    for old in outputs {
        let name = graph.value_mut(old).name_mut().take().unwrap();
        let v = graph.value(old);
        let new = graph.create_named_value(name, v.dtype(), v.shape().to_vec());
        assert_ne!(old, new);
        graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(old)], vec![new]));
        fresh.push(new);
    }
    graph.set_outputs(fresh);
}

#[test]
fn new_graph_local_ids_preserve_the_source_versions() -> anyhow::Result<()> {
    let owner = KvOwner::dense(16.try_into()?);
    let (graph, _) = native::reload()?;
    for mut s in [
        paired(replace_results)?,
        session(graph, rewriting(replace_results)?, &owner)?,
    ] {
        let empty = s.empty("kv_tensor_0")?;
        let first = step(&mut s, &empty, 3.)?;
        let parent = first.state("next")?;
        let second = step(&mut s, parent, 5.)?;
        let [key, value] = second.state("next")?.export()?;
        assert_eq!(key.to_vec_f32(), [3., 1., 5., 1.]);
        assert_eq!(value.to_vec_f32(), [3., 6., 5., 10.]);
        assert_eq!(second.tensor("context")?.to_vec_f32(), [4., 8., 4., 8.]);
        assert_eq!(parent.history()?.length, 1);
    }
    Ok(())
}

pub(super) fn projected_context(
    original: Graph,
    capacity: std::num::NonZeroUsize,
) -> anyhow::Result<(Vec<u8>, Vec<u8>, onnx_model_package::PreparedTarget)> {
    use nxrt_ir::{
        Attribute,
        state::{NativeKvInput, NativeStateGraph},
    };
    use nxrt_loader::{Model, encode_model};
    use nxrt_session::compute_stage_fingerprint;
    use onnx_model_package::PreparedTarget;
    let input = NativeKvInput {
        input: original.inputs()[0],
        capacity,
    };
    let mut projection = NativeStateGraph::new(original, &[input])
        .and_then(NativeStateGraph::lower)
        .map_err(anyhow::Error::msg)?
        .graph;
    let expected = encode_model(&Model::new(&projection))?;
    let producer = compute_stage_fingerprint(&projection, &nxrt_loader::WeightStore::new())?;
    // Cover both updates. Leaving one inferred Concat would split
    // the shared successor symbol across the compiled boundary.
    let pair = projection
        .nodes()
        .iter()
        .filter_map(|(id, n)| (n.op_type == "Concat").then_some(id))
        .collect::<Vec<_>>();
    assert_eq!(pair.len(), 2);
    projection.set_opset_import(nxrt_ir::EP_CONTEXT_DOMAIN, 1);
    for id in pair {
        let mut n = projection.node_mut(id);
        n.set_domain(nxrt_ir::EP_CONTEXT_DOMAIN);
        n.set_op_type(nxrt_ir::EP_CONTEXT_OP);
        let attrs = n.attributes_mut();
        attrs.clear();
        attrs.insert("source".into(), Attribute::String(b"test-concat".to_vec()));
        attrs.insert(
            "ep_cache_context".into(),
            Attribute::String(b"concat-axis-2".to_vec()),
        );
    }
    let wrapper = encode_model(&Model::new(&projection))?;
    let target = PreparedTarget {
        graph: producer.graph,
        weights: producer.weights,
        profile: onnx_model_package::PreparedProfile {
            semantics: "causal-v1".into(),
            provider_abi: "test-concat-v1".into(),
            compiler_abi: "concat-v1".into(),
            runtime_abi: "tensor-v1".into(),
            device: "cpu".into(),
            precision: "fp32".into(),
            shape: "dynamic".into(),
            capacity: capacity.to_string(),
            options: "default".into(),
        },
    };
    Ok((expected, wrapper, target))
}

#[test]
fn packaged_context_identity_and_restore_share_one_mapping() -> anyhow::Result<()> {
    use nxrt_ir::Attribute;
    use nxrt_loader::{Model, encode_model, ep_context_node_ids};
    use nxrt_session::{SessionResources, compute_stage_fingerprint};
    use onnx_model_package::{SelectionRequest, archive::PackageWriter};
    use std::{fs, path::Path};

    let (_, wrapper, _) = projected_context(dynamic()?, 8.try_into()?)?;
    let mut graph = nxrt_loader::load_model_ir_bytes(&wrapper, &Default::default())?;
    let mut source = |name: &str| -> anyhow::Result<Vec<u8>> {
        for id in ep_context_node_ids(&graph) {
            let mut node = graph.node_mut(id);
            let attrs = node.attributes_mut();
            attrs.insert("embed_mode".into(), Attribute::Int(0));
            attrs.insert(
                "ep_cache_context".into(),
                Attribute::String(name.as_bytes().to_vec()),
            );
        }
        Ok(encode_model(&Model::new(&graph))?)
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let archive = root.join("state.nxrtpackage");
    let manifest = serde_json::to_vec(&serde_json::json!({
        "schema_version":"1.0", "components":{"model":{"component_name":"model","variants":{
            "cpu":{"variant_directory":"v","executor_info":{"nxrt":{"model_file":"source.onnx"}}}
        }}}
    }))?;
    let model = source("ctx.bin")?;
    let payload = b"concat-axis-2";
    fs::create_dir(root.join("v"))?;
    let mut writer = PackageWriter::new(fs::File::create(&archive)?);
    for (name, data) in [
        ("manifest.json", manifest.as_slice()),
        ("v/ctx.bin", payload),
        ("v/source.onnx", &model),
    ] {
        fs::write(root.join(name), data)?;
        writer = writer.add_file(name, data.len() as u64, data)?;
    }
    drop(writer.finish()?);

    let open = |path: &Path| {
        nxrt_model_io::open_package_graph(
            path,
            None,
            &SelectionRequest::named("cpu"),
            &Default::default(),
            None,
        )
    };
    let mut expected = None;
    for path in [root, archive.as_path()] {
        let (graph, weights) = open(path)?;
        assert_eq!(weights.mapped_external_bytes(), payload.len() as u64);
        let key = compute_stage_fingerprint(&graph, &weights)?;
        assert_eq!(&key, expected.get_or_insert(key.clone()));
        assert!(compute_stage_fingerprint(&graph, &Default::default()).is_err());
        #[cfg(unix)]
        if path == archive {
            fs::rename(path, root.join("original"))?;
            fs::write(path, b"replacement")?;
        }
        let error = SessionResources::from(negotiation::filename_plugin()?)
            .builder()
            .model_graph_in(graph.clone(), weights.clone(), &root.join("missing"))
            .build()
            .err()
            .expect("plugin cannot borrow a mapped region");
        assert!(error.to_string().contains("embed_mode=1"), "{error}");
        // The provider checks both occurrences share the original borrowed bytes.
        SessionResources::from(negotiation::replay_concat()?)
            .builder()
            .model_graph_in(graph, weights, &root.join("missing"))
            .build()?;
    }

    let first = expected.unwrap();
    fs::write(root.join("v/ctx.bin"), b"concat-axis-1")?;
    {
        let (graph, weights) = open(root)?;
        let changed = compute_stage_fingerprint(&graph, &weights)?;
        assert_eq!(first.graph, changed.graph);
        assert_ne!(first.weights, changed.weights);
    }
    fs::rename(root.join("v/ctx.bin"), root.join("ctx.bin"))?;
    let missing = open(root).expect_err("missing sidecar");
    assert!(missing.to_string().contains("ctx.bin"), "{missing}");
    fs::write(root.join("v/source.onnx"), source("../ctx.bin")?)?;
    let escape = open(root).expect_err("sidecar traversal");
    assert!(escape.to_string().contains("../ctx.bin"), "{escape}");
    Ok(())
}

#[test]
fn projected_context_reads_the_pinned_package_only_after_row_decline() -> anyhow::Result<()> {
    use nxrt_loader::{Model, encode_model};
    use nxrt_session::SessionResources;
    use onnx_model_package::SelectionRequest;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    let original = dynamic()?;
    let capacity = 8.try_into()?;
    let source = encode_model(&Model::new(&original))?;
    let (expected, wrapper, target) = projected_context(original, capacity)?;
    let (dir, archive) = native::write_package(&source, &wrapper, &target)?;
    for path in [dir.path(), archive.as_path()] {
        let (graph, weights, artifacts) = nxrt_model_io::open_package_graph_with_artifacts(
            path,
            None,
            &SelectionRequest::named("cpu"),
            &Default::default(),
            None,
        )?;
        let attempts = Arc::new(AtomicUsize::new(0));
        let seen = attempts.clone();
        let (expected_target, authorized) = (target.clone(), wrapper.clone());
        let resolve = nxrt_engine::StagePreparation::embedded(
            target.profile.clone(),
            authorized.len() as u64,
            move |actual, bytes| {
                assert_eq!(actual, &expected_target);
                assert_eq!(bytes, authorized);
                anyhow::ensure!(seen.fetch_add(1, SeqCst) != 0, "signature denied");
                Ok(nxrt_engine::EpContextApproval::Native)
            },
        )
        .resolver(artifacts);
        let stage = expected.clone();
        let resources = SessionResources::from(negotiation::replay_concat()?).ep_context_resolver(
            move |graph, weights| {
                assert_eq!(encode_model(&Model::new(graph))?, stage);
                resolve(graph, weights)
            },
        );
        let counts = Arc::new(StoreCounts::default());
        let store = limited_pool(10, nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3))?;
        let owner = KvOwner::with_store(capacity, counts.observe(store));
        let misses = Arc::new(AtomicUsize::new(0));
        let count = misses.clone();
        let fallback = SessionResources::from(cpu()?).ep_context_resolver(move |_, _| {
            count.fetch_add(1, SeqCst);
            Ok(None)
        });
        let mut reference = session(graph.clone(), fallback, &KvOwner::dense(capacity))?;
        assert_eq!(misses.load(SeqCst), 1);
        let mut s = InvocationSession::new(graph, weights, resources, &[("kv_tensor_0", owner)])?;
        let empty = s.empty("kv_tensor_0")?;
        let first = chunk(&mut s, &empty, 1, 1.)?;
        let parent = first.state("next")?;
        assert_eq!(attempts.load(SeqCst), 0);
        #[cfg(unix)]
        if path == archive {
            std::fs::rename(path, dir.path().join("original"))?;
            std::fs::write(path, b"replaced after first row")?;
        }
        let before = (counts.calls(), counts.reads());
        let error = chunk(&mut s, parent, 2, 3.).err().expect("approval denied");
        assert!(format!("{error:#}").contains("prepared"), "{error:#}");
        assert!(
            format!("{error:#}").contains("signature denied"),
            "{error:#}"
        );
        assert_eq!((counts.calls(), counts.reads()), before);
        assert!(!s.has_tensor_projection());
        assert_eq!(attempts.load(SeqCst), 1);
        let start = reference.empty("kv_tensor_0")?;
        let mut oracle = chunk(&mut reference, &start, 1, 1.)?.state("next")?.clone();
        let mut past = parent.clone();
        for (width, offset) in [(2, 3.), (1, 9.), (2, 12.)] {
            let result = chunk(&mut s, &past, width, offset)?;
            let control = chunk(&mut reference, &oracle, width, offset)?;
            assert_eq!(
                result.tensor("y")?.to_vec_f32(),
                control.tensor("y")?.to_vec_f32()
            );
            past = result.state("next")?.clone();
            oracle = control.state("next")?.clone();
            for (a, b) in past.export()?.iter().zip(oracle.export()?) {
                assert_eq!(a.as_bytes(), b.as_bytes());
            }
        }
        assert_eq!(parent.history()?.length, 1);
        assert_eq!(attempts.load(SeqCst), 2);
        assert!(
            s.tensor_projection_graph()
                .unwrap()
                .nodes()
                .values()
                .any(|n| n.op_type == "BoundConcat")
        );
    }
    Ok(())
}
