//! The existing causal paged GQA is equivalent to a full read only for the
//! single new row, no window and default scale. K and V may differ in width.
use nxrt_engine::native_decode::{PagedKvStep, gqa_present_allocations};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    DataType,
    state::{KvRowInputs, KvRowMask, KvRowRegion},
};
use nxrt_kv::{KvCacheOps, KvDType, LayerKv, PageTensorConfig, PagedKvCache};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits},
    state::KvSpec,
};
use nxrt_session::state::StateProgram;
use nxrt_session::{InferenceSession, Tensor};
use std::{num::NonZeroUsize, sync::Arc};

// The test graph ABI declares two past ports and two exports after both reads.
fn fixture_binding(g: &nxrt_ir::Graph, capacity: usize) -> nxrt_ir::state::KvBinding {
    nxrt_ir::state::KvBinding {
        past: g.inputs()[..2].try_into().unwrap(),
        present: Some(g.outputs()[2..4].try_into().unwrap()),
        capacity: capacity.try_into().unwrap(),
    }
}

fn fixture() -> anyhow::Result<nxrt_ir::Graph> {
    fixture_with_geometry(16, 2)
}

fn fixture_with_length() -> anyhow::Result<nxrt_ir::Graph> {
    let mut g = fixture()?;
    let valid = g.create_named_value("valid", DataType::Int64, vec![1.into()]);
    g.add_input(valid);
    let node = g.value(g.outputs()[0]).producer().unwrap();
    let mut inputs = g.node(node).inputs().to_vec();
    inputs.resize(6, None);
    inputs.push(Some(valid));
    let mut reader = g.node(node).clone();
    reader.set_inputs(inputs);
    g.replace_node(node, reader);
    Ok(g)
}

fn fixture_with_geometry(capacity: usize, value_width: usize) -> anyhow::Result<nxrt_ir::Graph> {
    fixture_with_masks(capacity, value_width, [None, None])
}

fn fixture_with_masks(
    capacity: usize,
    value_width: usize,
    masks: [Option<&str>; 2],
) -> anyhow::Result<nxrt_ir::Graph> {
    fixture_with_heads(capacity, value_width, masks, 1, 2)
}

fn fixture_with_heads(
    capacity: usize,
    value_width: usize,
    masks: [Option<&str>; 2],
    kv_heads: usize,
    query_heads: usize,
) -> anyhow::Result<nxrt_ir::Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let p = g.symbol("prefix")?;
    let two = NonZeroUsize::new(2).unwrap();
    let past = g.kv_input(
        "kv",
        0,
        KvSpec {
            batch: 1.into(),
            heads: kv_heads.try_into()?,
            key_width: two,
            value_width: value_width.try_into()?,
            capacity: NonZeroUsize::new(capacity).unwrap(),
        },
        p,
    )?;
    let mut input = |name, h: usize, width: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), h.into(), 1.into(), width.into()],
        )
    };
    let q = input("q", query_heads, 2)?;
    let other = input("q2", query_heads, 2)?;
    let k = input("k", kv_heads, 2)?;
    let v = input("v", kv_heads, value_width)?;
    let next = g.ops().kv_append(&past, &k, &v)?;
    let first = masks[0]
        .map(|name| g.kv_visibility_input(name, &q, &next))
        .transpose()?;
    let second = if masks[1] == masks[0] {
        first.clone()
    } else {
        masks[1]
            .map(|name| g.kv_visibility_input(name, &other, &next))
            .transpose()?
    };
    let y = g.ops().kv_attention(&q, &next, first.as_ref())?;
    let z = g.ops().kv_attention(&other, &next, second.as_ref())?;
    g.output("context", &y)?;
    g.output("second", &z)?;
    g.kv_output(&past, &next)?;
    Ok(g.finish_component()?.into_parts().0)
}

#[test]
fn closed_proof_never_skips_an_export_or_assumes_port_order() -> anyhow::Result<()> {
    let mut g = fixture()?;
    let binding = fixture_binding(&g, 16);
    let mut outputs = g.outputs().to_vec();
    outputs.swap(2, 3);
    g.set_outputs(outputs.clone());
    assert!(KvRowRegion::probe(&g, binding).is_none());
    outputs.swap(2, 3);
    g.set_outputs(outputs);
    assert!(KvRowRegion::probe(&g, binding).is_some());
    g.add_output(g.inputs()[2]);
    assert!(KvRowRegion::probe(&g, binding).is_none());
    Ok(())
}

#[path = "state_kv_pages/invoke.rs"]
mod invoke;
#[path = "state_kv_pages/native.rs"]
mod native;

#[test]
fn staged_page_forks_match_typed_kv_before_at_and_after_a_boundary() -> anyhow::Result<()> {
    let (g, binding) = native::reload()?;
    let cpu = CpuExecutionProvider::new()?;
    let tensor_only = CpuExecutionProvider::for_ort_plugin()?;
    let admitted =
        nxrt_ir::state::NativeStateGraph::new(g, &[binding]).map_err(anyhow::Error::msg)?;
    let g = admitted.graph();
    let region = admitted.kv_row_region().unwrap();
    assert!(std::ptr::eq(region.plan(), admitted.plan().kv().unwrap()));
    assert_eq!(g.num_nodes(), 3);
    assert!(
        g.nodes()
            .values()
            .all(|n| n.domain() == nxrt_ir::state::DOMAIN)
    );
    assert_eq!(region.nodes().len(), g.num_nodes());
    let selection = StateProgram::select(region, &[&tensor_only, &cpu])?;
    assert_eq!(selection.declines.len(), 1);
    let program = selection.program.unwrap();
    assert_eq!(program.device(), nxrt_ir::DeviceId::cpu());
    let direct = PagedKvStep::new(program);
    // The tensor-only backend declines the same graph before any rewrite.
    let fallback = admitted.kv_row_region().unwrap();
    assert!(std::ptr::eq(fallback.plan(), admitted.plan().kv().unwrap()));
    assert!(
        StateProgram::select(fallback, &[&tensor_only])?
            .program
            .is_none()
    );
    let next = g.outputs()[2];
    let lowered = admitted.lower().map_err(anyhow::Error::msg)?;
    let g = lowered.graph;
    let feedback = nxrt_ir::state::KvBinding {
        past: lowered.kv_ports[&binding.input],
        present: Some(lowered.kv_ports[&next]),
        capacity: binding.capacity,
    };
    let [pk_name, pv_name] = feedback.past.map(|id| g.value(id).name.clone().unwrap());
    assert!(g.opset_import(nxrt_ir::state::DOMAIN).is_none());
    assert!(g.nodes().values().all(|n| n.is_default_domain()));
    let recognized = KvRowRegion::probe(&g, feedback).unwrap();
    assert_eq!(
        recognized.plan().operations(),
        lowered.plan.kv().unwrap().operations()
    );
    let recognized = PagedKvStep::new(StateProgram::select(recognized, &[&cpu])?.program.unwrap());
    let mut oracle = InferenceSession::builder()
        .execution_provider(Arc::new(tensor_only))
        .build_kv_graph(g, Arc::new(nxrt_loader::WeightStore::new()), &[feedback])?;
    drop(cpu);
    let q2 = [0.125, 0., -0.75, 1.];
    let second = Tensor::from_f32(&[1, 2, 1, 2], &q2)?;
    let q = [0.75, -1.25, 0.25, 0.5];
    let query = Tensor::from_f32(&[1, 2, 1, 2], &q)?;
    let flat_allocations = gqa_present_allocations();
    for p in [0, 3, 4, 5, 15] {
        let mut cache = PagedKvCache::new_with_tensor_config(
            PageTensorConfig {
                num_layers: 1,
                num_kv_heads: 1,
                head_dim: 2,
                page_size: 4,
                dtype: KvDType::F32,
            },
            12,
        );
        let root = cache.create_sequence();
        for i in 0..p {
            let x = i as f32 / 4.;
            cache.append_token_kv(
                root,
                &[LayerKv {
                    key: &[x, 1. - x],
                    value: &[x + 1., -x],
                }],
            )?;
        }
        let saved = cache.materialize_sequence(root)?;
        let key = Tensor::from_f32(&[1, 1, p, 2], &saved.layers[0].key)?;
        let value = Tensor::from_f32(&[1, 1, p, 2], &saved.layers[0].value)?;
        let pages = cache.page_table.get_sequence(root).unwrap().to_vec();
        let mut committed = Vec::new();
        for (plan, x) in [(&direct, 1.5), (&recognized, -0.5)] {
            let k = [x, -x];
            let v = [x + 2., x - 3.];
            let dk = Tensor::from_f32(&[1, 1, 1, 2], &k)?;
            let dv = Tensor::from_f32(&[1, 1, 1, 2], &v)?;
            let expected = oracle.run(&[
                (pk_name.as_str(), &key),
                (pv_name.as_str(), &value),
                ("q", &query),
                ("q2", &second),
                ("k", &dk),
                ("v", &dv),
            ])?;
            let feeds = [("q2", q2.as_slice()), ("k", &k), ("v", &v), ("q", &q)];
            let before = cache.page_table.sequences.len();
            let cancelled = plan.stage(&mut cache, root, KvRowInputs::unmasked(&feeds))?;
            assert_eq!(cancelled.contexts().len(), 2);
            drop(cancelled);
            assert_eq!(cache.page_table.sequences.len(), before);
            let staged = plan.stage(&mut cache, root, KvRowInputs::unmasked(&feeds))?;
            // Two readers x two query heads x (K + V), two FP32 lanes.
            assert_eq!(staged.bytes_read(), 2 * 2 * 2 * (p + 1) * 2 * 4);
            for (out, want) in staged.contexts().iter().zip(&expected) {
                for (actual, want) in out.iter().zip(want.to_vec_f32()) {
                    assert!((actual - want).abs() < 2e-5, "P={p}: {actual} vs {want}");
                }
            }
            let branch = staged.commit();
            committed.push(branch);
            assert_eq!(cache.len(branch)?, p + 1);
            let result = cache.materialize_sequence(branch)?;
            assert_eq!(result.layers[0].key, expected[2].to_vec_f32());
            assert_eq!(result.layers[0].value, expected[3].to_vec_f32());
            if p == 15 {
                assert!(
                    plan.stage(&mut cache, branch, KvRowInputs::unmasked(&feeds))
                        .is_err()
                );
                assert_eq!(cache.len(branch)?, 16);
            } else {
                // Continue the actual returned state, not an independently
                // rebuilt prefix. Check the next invocation and both exports.
                let again = oracle.run(&[
                    (pk_name.as_str(), &expected[2]),
                    (pv_name.as_str(), &expected[3]),
                    ("q", &query),
                    ("q2", &second),
                    ("k", &dk),
                    ("v", &dv),
                ])?;
                let staged = plan.stage(&mut cache, branch, KvRowInputs::unmasked(&feeds))?;
                for (out, want) in staged.contexts().iter().zip(&again[..2]) {
                    for (actual, want) in out.iter().zip(want.to_vec_f32()) {
                        assert!(
                            (actual - want).abs() < 2e-5,
                            "next P={p}: {actual} vs {want}"
                        );
                    }
                }
                let child = staged.commit();
                let result = cache.materialize_sequence(child)?;
                assert_eq!(result.layers[0].key, again[2].to_vec_f32());
                assert_eq!(result.layers[0].value, again[3].to_vec_f32());
                cache.remove(child)?;
            }
            let ids = cache.page_table.get_sequence(branch).unwrap();
            assert_eq!(&ids[..p / 4], &pages[..p / 4]);
            if p % 4 != 0 {
                assert_ne!(ids[p / 4], pages[p / 4]);
            }
        }
        let [a, b] = committed[..] else {
            unreachable!()
        };
        cache.remove(a)?;
        assert_eq!(cache.len(b)?, p + 1);
        assert_eq!(cache.page_table.get_sequence(root).unwrap(), pages);
        let parent = cache.materialize_sequence(root)?;
        assert_eq!(parent.layers[0].key, saved.layers[0].key);
        assert_eq!(parent.layers[0].value, saved.layers[0].value);
        if p == 5 {
            // A full read cannot use a sequence with an evicted prefix.
            // The store checks the cut before granting a writer.
            cache.apply_sliding_window(root, 1)?;
            assert_eq!(cache.retained_range(root)?, 4..5);
            let live = cache.page_table.live_page_counts();
            let rows = [
                ("q", q.as_slice()),
                ("q2", &q2),
                ("k", &q[..2]),
                ("v", &q2[..2]),
            ];
            let error = direct
                .stage(&mut cache, root, KvRowInputs::unmasked(&rows))
                .err()
                .expect("evicted prefix admitted");
            assert!(
                matches!(
                    error.downcast_ref::<nxrt_kv::KvError>(),
                    Some(nxrt_kv::KvError::PositionEvicted { .. })
                ),
                "{error:#}"
            );
            assert_eq!(cache.page_table.sequences.len(), 2);
            assert_eq!(cache.page_table.live_page_counts(), live);
            assert_eq!(cache.retained_range(root)?, 4..5);
        }
        cache.remove(root)?;
        let remaining = cache.materialize_sequence(b)?;
        assert_eq!(&remaining.layers[0].key[2 * p..], &[-0.5, 0.5]);
        cache.remove(b)?;
    }
    assert_eq!(gqa_present_allocations(), flat_allocations);
    Ok(())
}

#[test]
fn rejection_and_page_exhaustion_do_not_publish_or_leak_candidates() -> anyhow::Result<()> {
    let g = fixture()?;
    let region = KvRowRegion::probe(&g, fixture_binding(&g, 16)).unwrap();
    let plan = PagedKvStep::new(
        StateProgram::select(region, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    );
    use nxrt_kv::{KvQuantConfig, LayerTensorConfig, PageTable};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
    let layers = vec![LayerTensorConfig::new(1, 2)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let bytes = PageTable::planned_pool_bytes(4, 1, &layers, Some(&quant));
    let governor = LedgerGovernor::new(LeaseLedger::new(0, bytes, 0));
    let mut cache = PagedKvCache::new_leased(
        4,
        KvDType::F32,
        layers,
        1,
        &governor,
        Tier::Host,
        HolderId::new(1),
    )?;
    let parent = cache.create_sequence();
    cache.append_token_kv(
        parent,
        &[LayerKv {
            key: &[3., 4.],
            value: &[5., 6.],
        }],
    )?;
    let row = &[1., 2.][..];
    let q = &[1., 0., 0., 1.][..];
    let pages = cache.page_table.get_sequence(parent).unwrap().to_vec();
    let live = cache.page_table.live_page_counts();
    for inputs in [
        [("q", q), ("q2", q), ("k", row), ("k", row)],
        [("q", q), ("q2", row), ("k", row), ("v", row)],
        [("q", q), ("q2", q), ("k", row), ("v", row)],
    ] {
        let error = plan
            .stage(&mut cache, parent, KvRowInputs::unmasked(&inputs))
            .err()
            .expect("invalid or unfunded append succeeded");
        if inputs[1].1.len() == 4 && inputs[3].0 == "v" {
            assert!(
                matches!(
                    error.downcast_ref::<nxrt_kv::KvError>(),
                    Some(nxrt_kv::KvError::MigrationPressure(_))
                ),
                "{error:#}"
            );
        }
        assert_eq!(governor.used(Tier::Host), bytes);
        assert_eq!(cache.page_table.live_page_counts(), live);
        assert_eq!(cache.page_table.sequences.len(), 1);
        assert_eq!(cache.page_table.get_sequence(parent).unwrap(), pages);
        assert_eq!(cache.page_table.pages[&pages[0]].ref_count, 1);
        assert_eq!(
            cache.materialize_sequence(parent)?.layers[0].value,
            [5., 6.]
        );
    }
    Ok(())
}

#[path = "state_kv_pages/negotiation.rs"]
mod negotiation;

#[path = "state_kv_pages/versions.rs"]
mod versions;

#[path = "state_kv_pages/batch.rs"]
mod batch;

#[test]
fn a_shared_query_obeys_each_output_mask_even_after_reordering() -> anyhow::Result<()> {
    let mut graph = fixture_with_masks(16, 2, [Some("old"), Some("new")])?;
    let first = graph.value(graph.outputs()[0]).producer().unwrap();
    let second = graph.value(graph.outputs()[1]).producer().unwrap();
    let q = graph.node(first).inputs()[0].unwrap();
    let other = graph.node(second).inputs()[0].unwrap();
    graph.replace_all_uses(other, q);
    // A whole-program claim must not drop an unconsumed public port.
    assert!(KvRowRegion::probe(&graph, fixture_binding(&graph, 16)).is_none());
    graph.retain_inputs(|id| id != other);
    let mut outputs = graph.outputs().to_vec();
    outputs.swap(0, 1);
    graph.set_outputs(outputs);
    let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 16)).unwrap();
    let cpu = CpuExecutionProvider::new()?;
    let step = PagedKvStep::new(StateProgram::select(proof, &[&cpu])?.program.unwrap());
    let mut cache = PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::new(1, 2)],
        2,
    );
    let root = cache.create_sequence();
    cache.append_token_kv(
        root,
        &[LayerKv {
            key: &[0., 1.],
            value: &[1., 2.],
        }],
    )?;
    let staged = step.stage(
        &mut cache,
        root,
        KvRowInputs {
            rows: &[("q", &[1., 0., 0., 1.]), ("k", &[1., 2.]), ("v", &[7., 8.])],
            masks: &[
                ("old", KvRowMask::padding(&[1, 0])),
                ("new", KvRowMask::padding(&[0, 1])),
            ],
        },
    )?;
    assert_eq!(
        staged.contexts(),
        [vec![7., 8., 7., 8.], vec![1., 2., 1., 2.]]
    );
    Ok(())
}

#[test]
fn hidden_additive_keys_are_never_borrowed_on_a_private_append() -> anyhow::Result<()> {
    let mut graph = fixture_with_masks(16, 2, [Some("bias"); 2])?;
    let id = *graph
        .inputs()
        .iter()
        .find(|&&id| graph.value(id).name.as_deref() == Some("bias"))
        .unwrap();
    graph.value_mut(id).set_dtype(DataType::Float32);
    graph.value_mut(id).set_dim(1, 2.into());
    let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 16)).unwrap();
    let cpu = CpuExecutionProvider::new()?;
    let step = PagedKvStep::new(StateProgram::select(proof, &[&cpu])?.program.unwrap());
    let mut cache = PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::new(1, 2)],
        2,
    );
    let root = cache.create_sequence();
    cache.append_token_kv(
        root,
        &[LayerKv {
            key: &[0., 1.],
            value: &[1., 2.],
        }],
    )?;
    let hidden = f32::NEG_INFINITY;
    let mask = KvRowMask::Additive([1, 2, 1, 2], &[hidden, 0., hidden, hidden]);
    let staged = step.stage(
        &mut cache,
        root,
        KvRowInputs {
            rows: &[
                ("q", &[1.; 4]),
                ("q2", &[2.; 4]),
                ("k", &[1., 2.]),
                ("v", &[7., 8.]),
            ],
            masks: &[("bias", mask)],
        },
    )?;
    assert_eq!(
        staged.contexts(),
        [vec![7., 8., 0., 0.], vec![7., 8., 0., 0.]]
    );
    // Two readers, one visible key/value pair each.
    assert_eq!(staged.bytes_read(), 2 * (2 + 2) * 4);
    Ok(())
}

#[path = "state_kv_pages/layers.rs"]
mod layers;

#[path = "state_kv_pages/replica.rs"]
mod replica;

/// Shape slices use the query heads even for grouped attention. The final
/// axis is the logical key length, independent of allocation capacity.
fn live_score_grid(
    g: &mut GraphBuilder,
    history: &nxrt_mobius::builder::KvState,
    q: &nxrt_mobius::builder::Value,
    mask: &nxrt_mobius::builder::Value,
) -> anyhow::Result<nxrt_mobius::builder::Value> {
    use nxrt_ir::Attribute::Int;
    let [k, _] = history.read(&mut g.ops())?;
    let q_axes = g.ops().onnx("Shape", &[q.into()], &[("end", Int(3))])?;
    let length = g.ops().onnx(
        "Shape",
        &[(&k).into()],
        &[("start", Int(2)), ("end", Int(3))],
    )?;
    let target = g.ops().onnx(
        "Concat",
        &[(&q_axes).into(), (&length).into()],
        &[("axis", Int(0))],
    )?;
    Ok(g.ops()
        .onnx("Expand", &[mask.into(), (&target).into()], &[])?)
}
