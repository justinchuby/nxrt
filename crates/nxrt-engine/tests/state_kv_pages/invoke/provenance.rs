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
