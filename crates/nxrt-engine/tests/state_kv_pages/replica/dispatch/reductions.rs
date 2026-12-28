//! Only reduced rows cross the replica output boundary.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvScoreMode, NativeKvInput};
use nxrt_mobius::builder::Input;

fn native(graph: &Graph) -> anyhow::Result<KvRowRegion> {
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 64.try_into()?,
    };
    Ok(KvRowRegion::native(graph, input)
        .map_err(anyhow::Error::msg)?
        .unwrap())
}

#[test]
fn mixed_outputs_survive_a_partial_cut_and_single_step_retry() -> anyhow::Result<()> {
    mixed(None)
}

#[test]
#[ignore = "requires Drift Metal whole-partition compilation for the score reduction"]
fn metal_mixed_outputs_survive_a_partial_cut_and_single_step_retry() -> anyhow::Result<()> {
    mixed(Some(metal()?))
}

fn mixed(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let graph = crate::batch::reduction_graph(KvScoreMode::Masked, -1)?;
    let (store, _) = setup()?;
    let values = [[2., 4.], [4., 6.]];
    let rows = values.each_ref().map(|v| {
        [
            ("k", &[1., 0.][..]),
            ("v", &v[..]),
            ("q", &[1000., 0., -1000., 0.][..]),
        ]
    });
    let masks = [
        [("keep", KvRowMask::padding(&[0]))],
        [("keep", KvRowMask::padding(&[1, 0]))],
    ];
    let steps: [_; 2] = std::array::from_fn(|i| KvRowInputs {
        rows: &rows[i],
        masks: &masks[i],
    });
    let direct = store.bind(
        StateProgram::select(native(&graph)?, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    );
    let reference = store.start()?;
    let mut expected = Vec::new();
    for step in steps {
        expected.push(direct.stage(reserve(&reference), step)?.publish()?);
    }
    for bound in [false, true] {
        let head = store.start()?;
        let builder = match &plugin {
            Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
            None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
        };
        let mut reader = if bound {
            store.compile_bound_rows(LAYOUT, native(&graph)?, builder, 4096, false)?
        } else {
            store
                .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
                .compile_rows(native(&graph)?, builder)?
        };
        if plugin.is_some() {
            assert!(
                reader.graph().num_nodes() > 0
                    && reader.graph().nodes().values().all(is_plugin_fused_node)
            );
        }
        assert_eq!(reader.runs_per_batch(), 1);
        let (mut pending, _) = reader.stage_chunks([(reserve(&head), steps)])?;
        let chunk = pending.pop().unwrap();
        for (i, expected) in expected.iter().enumerate() {
            assert_eq!(chunk.contexts()[i], expected.contexts);
            for r in 0..3 {
                assert_eq!(chunk.log_normalizer(i, r), expected.log_normalizer(r));
            }
        }
        if bound {
            let stats = reader
                .binding_transfers()
                .collect::<std::collections::HashMap<_, _>>();
            assert_eq!(stats["log_normalizer"].host_download_bytes, 16);
            assert_eq!(stats["log_normalizer2"].host_download_bytes, 16);
            assert!(!stats.contains_key("log_normalizer1"));
        }
        let cut = chunk.publish_prefix(NonZeroUsize::MIN)?;
        let other = cut.fork();
        let (pending, _) = reader.stage(vec![
            (reserve(&head), steps[1]),
            (reserve(&other), steps[1]),
        ])?;
        for step in pending {
            assert_eq!(step.log_normalizer(0), expected[1].log_normalizer(0));
            let published = step.publish()?;
            assert_eq!(published.log_normalizer(2), expected[1].log_normalizer(2));
            assert_eq!(published.state.get().rows(), 2);
        }
    }
    Ok(())
}

fn bank(repeat: bool) -> anyhow::Result<KvRowRegion> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 12,
        max_inline_bytes: 128,
    });
    let history = g.kv_state_input("history")?;
    let n = g.symbol("queries")?;
    let shape = vec![1.into(), 2.into(), n, 2.into()];
    let q = g.input("q", DataType::Float32, shape.clone())?;
    let q2 = if repeat {
        q.clone()
    } else {
        g.input("q2", DataType::Float32, shape)?
    };
    for (i, q) in [q, q2].iter().enumerate() {
        let opts = KvAttentionOptions {
            scale: Some(1.),
            ..Default::default()
        };
        let [y, scores] =
            history.attention_with_scores(&mut g.ops(), q, opts, None, KvScoreMode::Masked)?;
        let z = g.ops().onnx(
            "ReduceLogSumExp",
            &[(&scores).into(), Input::Ints(&[-1])],
            &[],
        )?;
        g.output(&format!("y{i}"), &y)?;
        g.output(&format!("z{i}"), &z)?;
    }
    native(&g.finish()?)
}

#[test]
fn grouped_reductions_follow_head_order_and_binding_budget() -> anyhow::Result<()> {
    grouped(None)
}

#[test]
#[ignore = "requires Drift Metal whole-partition compilation for the score reduction"]
fn metal_grouped_reductions_follow_head_order_and_binding_budget() -> anyhow::Result<()> {
    grouped(Some(metal()?))
}

fn grouped(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    append(&cpu, &head, 0.)?;
    let pin = append(&cpu, &head, 2.)?;
    let layout = ReplicaLayout {
        blocks: 1,
        blocks_per_sequence: 1,
        batch: 1,
        queries: 2,
    };
    // Two 16-row pools, one block index and a live length. Each reader
    // contributes Q, context and one log denominator per head and query.
    let base = 2 * 16 * 2 * 4 + 4 + 8;
    let single = base + (2 + 2 + 1) * 2 * 2 * 4;
    let packed = base + 2 * (single - base);
    let build = |repeat, limit| {
        store.compile_bound_rows(
            layout,
            bank(repeat)?,
            match &plugin {
                Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
                None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
            },
            limit,
            false,
        )
    };
    let err = build(false, single - 1).err().unwrap();
    assert!(err.to_string().contains("binding bytes"), "{err:#}");
    let queries = [
        ("q", &[0., 1., 0., 2., 0., 3., 0., 4.][..]),
        ("q2", &[0., -1., 0., -2., 0., -3., 0., -4.][..]),
    ];
    for (repeat, limit, runs) in [
        (false, packed, 1),
        (false, packed - 1, 2),
        (true, single, 1),
    ] {
        let mut reader = build(repeat, limit)?;
        if plugin.is_some() {
            assert!(
                reader.graph().num_nodes() > 0
                    && reader.graph().nodes().values().all(is_plugin_fused_node)
            );
        }
        assert_eq!(reader.runs_per_batch(), runs);
        let feeds = KvRowInputs::unmasked(&queries[..if repeat { 1 } else { 2 }]);
        let (outputs, _) = reader.read(&[(pin.get(), feeds)])?;
        assert_eq!(outputs.contexts[0].len(), 2);
        for i in 0..2 {
            assert_eq!(outputs.contexts[0][i], [1., -1.].repeat(4));
            let z = outputs.log_normalizer(0, i).unwrap();
            assert_eq!(z.len(), 4);
            let sign = if repeat || i == 0 { 1. } else { -1. };
            for (j, &value) in z.iter().enumerate() {
                let expected = sign * (j + 1) as f32 + 2f32.ln();
                assert!((value - expected).abs() < 1e-6, "{value} vs {expected}");
            }
        }
    }
    Ok(())
}

#[test]
fn a_failed_reduction_retires_every_candidate_before_publication() -> anyhow::Result<()> {
    let graph = crate::batch::reduction_graph(KvScoreMode::Masked, -1)?;
    let (store, _) = setup()?;
    let a = store.start()?;
    let b = store.start()?;
    let original = [a.version()?, b.version()?];
    let rows = [
        ("k", &[1., 0.][..]),
        ("v", &[2., 4.]),
        ("q", &[7., 0., -7., 0.]),
    ];
    let masks = [("keep", KvRowMask::padding(&[1]))];
    let feed = KvRowInputs {
        rows: &rows,
        masks: &masks,
    };
    let batch = || vec![(reserve(&a), feed), (reserve(&b), feed)];
    for bound in [false, true] {
        let builder = InferenceSession::builder().execution_provider(
            crate::negotiation::fail_second_tensor_read("ReduceLogSumExp")?,
        );
        let mut reader = if bound {
            store.compile_bound_rows(LAYOUT, native(&graph)?, builder, 4096, false)?
        } else {
            store
                .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
                .compile_rows(native(&graph)?, builder)?
        };
        let err = reader
            .stage(batch())
            .err()
            .expect("second reduction must fail");
        assert!(
            format!("{err:#}").contains("injected second reader failure"),
            "{err:#}"
        );
        assert_eq!([a.version()?, b.version()?], original);
        assert_eq!(store.live_page_counts()?, (0, 0));
        if bound {
            let err = reader.stage(batch()).err().unwrap();
            assert!(
                format!("{err:#}").contains("rebuild the bound reader"),
                "{err:#}"
            );
        } else {
            let (retry, _) = reader.stage(batch())?;
            for step in retry {
                assert_eq!(step.log_normalizer(2), Some(&[7., -7.][..]));
            }
        }
        assert_eq!([a.version()?, b.version()?], original);
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}
