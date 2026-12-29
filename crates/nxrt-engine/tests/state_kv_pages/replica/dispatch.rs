#[path = "dispatch/borrow.rs"]
mod borrow;
#[path = "dispatch/chunks.rs"]
mod chunks;
#[path = "dispatch/groups.rs"]
mod groups;
#[path = "dispatch/import.rs"]
mod import;
#[path = "dispatch/lengths.rs"]
mod lengths;
#[path = "dispatch/positions.rs"]
mod positions;
use super::*;
use nxrt_session::state::WriteTicket;

fn boundary_reader(
    store: &PagedKvStore,
    plugin: Option<&Arc<PluginExecutionProvider>>,
    layout: ReplicaLayout,
    region: KvRowRegion,
    budget: usize,
) -> anyhow::Result<nxrt_engine::native_decode::ReplicaRowSession> {
    let builder = match plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let reader = store.compile_bound_rows(layout, region, builder, budget, false)?;
    if plugin.is_some() {
        assert!(
            reader.graph().num_nodes() > 0
                && reader.graph().nodes().values().all(is_plugin_fused_node)
        );
    }
    Ok(reader)
}

fn reserve(head: &StateHandle<PagedHistory>) -> WriteTicket<PagedHistory> {
    head.reserve(&head.version().unwrap()).unwrap()
}

fn with_reader_lengths(plan: nxrt_ir::state::NativeStateGraph) -> anyhow::Result<KvRowRegion> {
    // Exercise the tensor recognition path with two independent live
    // lengths over one physical history. Remove the unused full-length
    // calculation so every node still belongs to the recognized region.
    let mut graph = plan.lower().map_err(anyhow::Error::msg)?.graph;
    for (i, name) in ["a", "b"].into_iter().enumerate() {
        let end = graph.create_named_value(name, DataType::Int64, vec![1.into()]);
        graph.add_input(end);
        let id = graph.value(graph.outputs()[i]).producer().unwrap();
        let mut inputs = graph.node(id).inputs().to_vec();
        let full = inputs[6].replace(end).unwrap();
        graph.set_node_inputs(id, inputs);
        if graph.value(full).consumers().is_empty() {
            let expand = graph.value(full).producer().unwrap();
            let extents = graph.predecessors(expand);
            graph.remove_node(expand);
            graph.remove_nodes(&extents);
        }
    }
    let binding = fixture_binding(&graph, 64);
    let recognized = nxrt_ir::state::RecognizedKvGraph::new(graph, &[binding])
        .expect("independent prefix readers");
    let mut parts = recognized
        .partition_kv_rows()
        .expect("independent prefix partition");
    assert_eq!(parts.regions.len(), 1);
    Ok(parts.regions.pop().unwrap().0)
}

fn region() -> anyhow::Result<KvRowRegion> {
    let g = fixture_with_heads(64, 3, [Some("visible"), None], 2, 4)?;
    Ok(KvRowRegion::probe(&g, fixture_binding(&g, 64)).unwrap())
}

fn setup_reader(
    plugin: Option<Arc<PluginExecutionProvider>>,
    bound: bool,
    queries: usize,
) -> anyhow::Result<(
    PagedKvStore,
    PagedKvSession,
    nxrt_engine::native_decode::ReplicaRowSession,
)> {
    let layout = ReplicaLayout {
        queries,
        batch: queries,
        ..LAYOUT
    };
    // Per row: two Q, two contexts, one table row, one mask and one length.
    let limit = 1920 + (2 * 32 + 2 * 48 + 8 + 32 + 8) * queries;
    let cache = PagedKvCache::new_with_layer_tensor_configs(
        16,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3)],
        16,
    );
    let store = PagedKvStore::new(cache)?;
    let reference = store.bind(
        StateProgram::select(region()?, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    );
    let host = HostTensorAllocator::standalone();
    let builder = InferenceSession::builder();
    let reader = if bound {
        let placement = || match &plugin {
            Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
            None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
        };
        let err = store
            .compile_bound_rows(layout, region()?, placement(), limit - 1, true)
            .err()
            .unwrap();
        assert!(
            format!("{err:#}").contains(&format!("{limit} binding bytes")),
            "{err:#}"
        );
        store.compile_bound_rows(layout, region()?, placement(), limit, true)?
    } else {
        let (replica, builder) = match &plugin {
            Some(ep) => {
                let shared = ep.shared_tensor_allocator()?.unwrap();
                (
                    store.shared_replica(
                        layout,
                        &host,
                        &shared,
                        &nxrt_engine::ProcessorAllocationScope::standalone(
                            (1924 + 20 * queries) as u64,
                        ),
                    )?,
                    builder.execution_provider(ep.clone()),
                )
            }
            None => (
                store.host_replica(layout, &host)?,
                builder.device(nxrt_session::DevicePreference::Cpu),
            ),
        };
        replica.compile_rows(region()?, builder)?
    };
    if plugin.is_some() {
        assert!(
            reader.graph().num_nodes() > 0
                && reader.graph().nodes().values().all(is_plugin_fused_node)
        );
    }
    Ok((store, reference, reader))
}

fn exercise_dispatch(
    plugin: Option<Arc<PluginExecutionProvider>>,
    bound: bool,
) -> anyhow::Result<()> {
    let (store, reference, mut reader) = setup_reader(plugin, bound, 2)?;
    let q = [1., 0., 0., 1., -1., 1., 0.5, -0.5];
    let q2 = [-1., 0., 1., 1., 0.5, 0., 0., -1.];
    let a = store.start()?;
    for i in 0..16 {
        let x = i as f32 / 8.;
        let rows = [
            ("q", &q[..]),
            ("q2", &q2),
            ("k", &[x, 1., 0., -x]),
            ("v", &[x, 0., -x, 1., 2., x]),
        ];
        reference
            .stage(
                reserve(&a),
                KvRowInputs {
                    rows: &rows,
                    masks: &[("visible", KvRowMask::padding(&[1; 16][..i + 1]))],
                },
            )?
            .publish()?;
    }
    let b = a.pin()?.fork();
    let a_rows = [
        ("q", &q[..]),
        ("q2", &q2),
        ("k", &[2., 0., 0., 1.]),
        ("v", &[5., 6., 7., -1., -2., -3.]),
    ];
    let b_rows = [
        ("q", &q2[..]),
        ("q2", &q),
        ("k", &[-1., 0., 2., 1.]),
        ("v", &[-3., -4., -5., 8., 9., 10.]),
    ];
    let mut last = [0; 17];
    last[16] = 1;
    let mut old = [1; 18];
    old[16..].fill(0);
    let a_feed = KvRowInputs {
        rows: &a_rows,
        masks: &[("visible", KvRowMask::padding(&last))],
    };
    let b_feed = KvRowInputs {
        rows: &b_rows,
        masks: &[("visible", KvRowMask::padding(&old[..17]))],
    };
    let check = |head: &StateHandle<PagedHistory>, feed| -> anyhow::Result<_> {
        Ok(reference.stage(reserve(head), feed)?.contexts().to_vec())
    };
    let expected = [check(&a, a_feed)?, check(&b, b_feed)?];
    let before = [a.version()?, b.version()?];
    let held = a.pin()?;
    let cancel = reserve(&b);
    let cancellation = cancel.cancellation();
    let (mut steps, writes) = reader.stage(vec![(reserve(&a), a_feed), (cancel, b_feed)])?;
    assert_eq!(writes.pages, 3);
    assert_eq!(writes.kv_bytes, 18 * 40);
    assert_eq!(writes.cleared_bytes, if bound { 1200 } else { 0 });
    if bound {
        assert_eq!(writes.index_bytes, 16);
    }
    assert_eq!([a.version()?, b.version()?], before);
    for (step, expected) in steps.iter().zip(expected) {
        assert_eq!(step.contexts().len(), 2);
        for (actual, expected) in step
            .contexts()
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
        {
            assert!((actual - expected).abs() < 3e-5, "{actual} vs {expected}");
        }
    }
    cancellation.cancel();
    assert!(matches!(
        steps.pop().unwrap().publish(),
        Err(StateConflict::Cancelled)
    ));
    let committed = steps.pop().unwrap().publish()?;
    assert_eq!(committed.state.get().rows(), 17);
    assert_eq!(b.version()?, before[1]);
    assert_eq!(held.get().rows(), 16);
    let next = KvRowInputs {
        rows: &a_rows,
        masks: &[("visible", KvRowMask::padding(&old))],
    };
    let want = [check(&b, b_feed)?, check(&a, next)?];
    let (staged, changes) = reader.stage(vec![(reserve(&b), b_feed), (reserve(&a), next)])?;
    // B restarts from a page boundary. A inherits one row from its
    // committed tail even though its private append changed page ID.
    assert_eq!(changes.kv_bytes, 2 * 40);
    assert_eq!(changes.cleared_bytes, 0);
    if bound {
        let stats = reader
            .binding_transfers()
            .collect::<std::collections::HashMap<_, _>>();
        assert_eq!(stats["keys"].host_upload_bytes, 768 + 32);
        assert_eq!(stats["values"].host_upload_bytes, 1152 + 48);
        assert_eq!(
            stats["blocks"].host_upload_bytes,
            16 + changes.index_bytes as u64
        );
        for name in ["q", "q1"] {
            assert_eq!(stats[name].host_upload_bytes, 2 * 64);
        }
        // Only the first member changes, from the last key to its prefix.
        assert_eq!(stats["mask"].host_upload_bytes, 64 + 17);
        assert_eq!(stats["lengths"].host_upload_bytes, 2 * 16);
        for name in ["context", "context1"] {
            assert_eq!(stats[name].host_download_bytes, 2 * 96);
        }
        assert!(reader.capture_decline().is_some() || reader.captured_segments() > 0);
    } else {
        assert_eq!(reader.binding_transfers().count(), 0);
    }
    for (candidate, expected) in staged.iter().zip(want) {
        for (x, y) in candidate
            .contexts()
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
        {
            assert!((x - y).abs() < 3e-5, "reordered {x} vs {y}");
        }
    }
    drop(staged);
    assert_eq!(store.live_page_counts()?, (2, 1));
    let pin = committed.state;
    drop((a, b, held, reader, reference, store));
    let export = pin.get().export()?;
    assert_eq!(export.sequence_len, 17);
    let layer = &export.layers[0];
    for (component, step, width) in [(&layer.key, a_rows[2].1, 2), (&layer.value, a_rows[3].1, 3)] {
        // Explicit export is head-major. The reader input was token-major.
        for (head, row) in component
            .chunks_exact(17 * width)
            .zip(step.chunks_exact(width))
        {
            assert_eq!(&head[16 * width..], row);
        }
    }
    Ok(())
}

#[test]
fn recognized_rows_can_commit_after_tensor_dispatch() -> anyhow::Result<()> {
    exercise_dispatch(None, false)?;
    Ok(())
}

#[test]
fn bound_dispatch_uploads_only_changed_pages_across_readers() -> anyhow::Result<()> {
    exercise_dispatch(None, true)?;
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin and shared FP32 and INT32 storage"]
fn metal_runs_all_readers_before_publication() -> anyhow::Result<()> {
    let ep = metal()?;
    exercise_dispatch(Some(ep.clone()), false)?;
    Ok(())
}

#[test]
#[ignore = "requires the exclusive Drift Metal plugin with Host I/O"]
fn metal_reads_changed_pages_through_persistent_host_bindings() -> anyhow::Result<()> {
    let ep = metal()?;
    exercise_dispatch(Some(ep.clone()), true)?;
    Ok(())
}

#[test]
fn routed_reader_keeps_bound_pages_after_capture_declines() -> anyhow::Result<()> {
    check_routed_reader(InferenceSession::builder().execution_provider(Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?,
    )))
}

#[test]
#[ignore = "requires the Drift Metal plugin with compiled Host regions"]
fn metal_routed_reader_keeps_bound_pages_after_capture_declines() -> anyhow::Result<()> {
    check_routed_reader(InferenceSession::builder().execution_provider(metal()?))
}

fn check_routed_reader(builder: nxrt_session::SessionBuilder) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let a = store.start()?;
    append(&cpu, &a, 1.)?;
    let b = a.pin()?.fork();
    let graph = fixture_with_geometry(64, 2)?;
    let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 64)).unwrap();
    #[expect(
        clippy::result_large_err,
        reason = "The admission callback must return the session's public error type"
    )]
    let mut reader = store.compile_bound_rows(
        LAYOUT,
        proof,
        builder.compiled_host_placement(|_| Ok(true)),
        1024,
        true,
    )?;
    // The packed graph warms once, attempts capture next and then runs
    // eagerly. Each batch must see the same prefix after rollback.
    assert_eq!(reader.runs_per_batch(), 1);
    for (batch, value) in [3., 9., 5.].into_iter().enumerate() {
        let rows = [
            ("q", &[0.; 4][..]),
            ("q2", &[0.; 4]),
            ("k", &[value, 1.]),
            ("v", &[value, -value]),
        ];
        let feed = KvRowInputs::unmasked(&rows);
        let (steps, _) = reader.stage(vec![(reserve(&a), feed), (reserve(&b), feed)])?;
        let mean = (1. + value) / 2.;
        for step in steps {
            assert_eq!(
                step.contexts(),
                [
                    vec![mean, -mean, mean, -mean],
                    vec![mean, -mean, mean, -mean]
                ]
            );
        }
        assert_eq!(store.live_page_counts()?, (1, 0));
        if batch == 0 {
            assert!(reader.capture_decline().is_none());
            continue;
        }
        let decline = reader
            .capture_decline()
            .expect("expected a routed capture decline");
        assert!(decline.contains("per-call binding"), "{decline}");
        assert_eq!(reader.captured_segments(), 0);
    }
    Ok(())
}

#[test]
fn packed_heads_preserve_kv_groups_and_the_binding_limit() -> anyhow::Result<()> {
    packed_heads(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_packed_heads_preserve_kv_groups_and_the_binding_limit() -> anyhow::Result<()> {
    packed_heads(Some(metal()?))
}

#[test]
fn different_query_heads_share_one_append() -> anyhow::Result<()> {
    let mut graph = fixture_with_readers(64, 3, [Some("keep"); 2], 2, [2, 4])?;
    let keep = *graph.inputs().last().unwrap();
    let mut shape = graph.value(keep).tensor_shape().unwrap().clone();
    shape[1] = nxrt_ir::Dim::Symbolic(graph.intern_symbol("mask_heads"));
    graph.value_mut(keep).set_shape(shape);
    let region = KvRowRegion::probe(&graph, fixture_binding(&graph, 64))
        .expect("one tensor region with two different GQA ratios");
    let cache = PagedKvCache::new_with_layer_tensor_configs(
        16,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3)],
        8,
    );
    let (store, cpu) = bind(cache, graph)?;
    let rows = [
        ("q", &[0.; 4][..]),
        ("q2", &[0.; 8]),
        ("k", &[0.; 4]),
        ("v", &[1., 2., 3., 4., 5., 6.]),
    ];
    let feed = KvRowInputs {
        rows: &rows,
        masks: &[("keep", KvRowMask::padding(&[1]))],
    };
    let expected = [
        vec![1., 2., 3., 4., 5., 6.],
        vec![1., 2., 3., 1., 2., 3., 4., 5., 6., 4., 5., 6.],
    ];
    let head = store.start()?;
    assert_eq!(
        cpu.stage(reserve(&head), feed)?.publish()?.contexts,
        expected
    );
    assert_eq!(head.pin()?.get().rows(), 1);
    let layout = ReplicaLayout {
        batch: 1,
        queries: 1,
        ..LAYOUT
    };
    let mut replica = boundary_reader(&store, None, layout, region, 4096)?;
    assert_eq!(replica.runs_per_batch(), 1);
    let other = store.start()?;
    // Two mask heads fit only the first reader. Reject before publishing.
    let bad = KvRowInputs {
        masks: &[("keep", KvRowMask::Boolean([1, 2, 1, 1], &[1, 0]))],
        ..feed
    };
    assert!(replica.stage(vec![(reserve(&other), bad)]).is_err());
    assert_eq!(other.pin()?.get().rows(), 0);
    let (mut steps, writes) = replica.stage(vec![(reserve(&other), feed)])?;
    assert_eq!(writes.pages, 1);
    assert_eq!(steps.pop().unwrap().publish()?.contexts, expected);
    assert_eq!(other.pin()?.get().rows(), 1);
    let stats = replica
        .binding_transfers()
        .collect::<std::collections::HashMap<_, _>>();
    assert_eq!(stats["mask"].host_upload_bytes, 32);
    assert!(!stats.contains_key("mask1"));
    Ok(())
}

fn packed_heads(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let cache = PagedKvCache::new_with_layer_tensor_configs(
        16,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3)],
        8,
    );
    let (store, reference) = bind(cache, fixture_with_heads(64, 3, [Some("keep"); 2], 2, 4)?)?;
    let graph = fixture_with_heads(64, 3, [Some("keep"); 2], 2, 4)?;
    let proof = || KvRowRegion::probe(&graph, fixture_binding(&graph, 64)).unwrap();
    let placement = || match &plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let q = [0., 1., 1., 0., -1., 0., 0., -1.];
    let q2 = [1., 1., -1., 1., 2., 1., -2., -1.];
    let data = [
        [
            ("q", &q[..]),
            ("q2", &q2),
            ("k", &[1., 0., 0., -1.]),
            ("v", &[2., 1., -3., 4., -5., 6.]),
        ],
        [
            ("q", &q2[..]),
            ("q2", &q),
            ("k", &[0., 1., -1., 0.]),
            ("v", &[-2., 3., 1., -4., 2., 5.]),
        ],
    ];
    let masks = [
        [("keep", KvRowMask::padding(&[1]))],
        [("keep", KvRowMask::padding(&[1, 1]))],
    ];
    let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
        rows: &data[i],
        masks: &masks[i],
    });
    let control = store.start()?;
    let expected = feeds
        .into_iter()
        .map(|feed| -> anyhow::Result<_> {
            Ok(reference
                .stage(reserve(&control), feed)?
                .publish()?
                .contexts)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    assert_ne!(expected[1][0], expected[1][1]);
    // Two pools, one table, one mask and either one or two Q/context pairs.
    let fixed = 3 * 16 * 2 * (2 + 3) * 4 + 16 + 2 * 32;
    let pair = 2 * 4 * (2 + 3) * 4;
    let err = store
        .compile_bound_rows(LAYOUT, proof(), placement(), fixed + pair - 1, false)
        .err()
        .unwrap();
    assert!(
        err.to_string()
            .contains(&format!("{} binding bytes", fixed + pair)),
        "{err:#}"
    );
    for (limit, runs) in [(fixed + 2 * pair, 1), (fixed + 2 * pair - 1, 2)] {
        let mut reader = store.compile_bound_rows(LAYOUT, proof(), placement(), limit, false)?;
        assert_eq!(reader.runs_per_batch(), runs);
        if plugin.is_some() {
            assert!(
                reader.graph().num_nodes() > 0
                    && reader.graph().nodes().values().all(is_plugin_fused_node)
            );
        }
        let head = store.start()?;
        let (mut staged, _) = reader.stage_chunks([(reserve(&head), feeds)])?;
        let pending = staged.pop().unwrap();
        for (got, want) in pending.contexts().iter().zip(&expected) {
            assert_eq!(got.len(), 2);
            for (a, b) in got.iter().zip(want) {
                assert_eq!(a.len(), 12);
                assert!(
                    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 4e-5),
                    "{a:?} vs {b:?}"
                );
            }
        }
        assert_eq!(head.pin()?.get().rows(), 0);
        assert_eq!(pending.publish_prefix(NonZeroUsize::MIN)?.get().rows(), 1);
        let stats = reader
            .binding_transfers()
            .collect::<std::collections::HashMap<_, _>>();
        assert_eq!(stats["mask"].host_upload_bytes, 64);
        assert_eq!(stats["q"].host_upload_bytes, 128);
        assert_eq!(stats["context"].host_download_bytes, 192);
    }
    Ok(())
}

#[test]
fn second_reader_failure_retires_both_private_forks_and_allows_retry() -> anyhow::Result<()> {
    exercise_failure(false, false)?;
    exercise_failure(true, false)
}

#[test]
fn failure_inside_a_multi_output_graph_publishes_neither_context_nor_state() -> anyhow::Result<()> {
    exercise_failure(false, true)?;
    exercise_failure(true, true)
}

fn exercise_failure(bound: bool, mixed: bool) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let a = store.start()?;
    append(&cpu, &a, 1.)?;
    let b = a.pin()?.fork();
    let versions = [a.version()?, b.version()?];
    // Independent masks require distinct staged rows. The unmasked
    // binding case instead forces serial execution by its byte limit.
    let masked = !bound && !mixed;
    let mut graph = if masked {
        fixture_with_masks(64, 2, [Some("a"), Some("b")])?
    } else {
        fixture_with_geometry(64, 2)?
    };
    if mixed {
        let reader = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "Attention")
            .unwrap()
            .id();
        graph
            .node_mut(reader)
            .attributes_mut()
            .insert("scale".into(), Attribute::Float(0.25));
    }
    let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 64)).unwrap();
    let builder = InferenceSession::builder().execution_provider(
        super::super::negotiation::fail_second_tensor_read("Attention")?,
    );
    let mut session = if bound {
        store.compile_bound_rows(
            LAYOUT,
            proof,
            builder,
            if mixed { 1024 } else { 864 },
            false,
        )?
    } else {
        store
            .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
            .compile_rows(proof, builder)?
    };
    let rows = [
        ("q", &[0.; 4][..]),
        ("q2", &[0.; 4]),
        ("k", &[2., 1.]),
        ("v", &[3., -3.]),
    ];
    let masks = ["a", "b"].map(|name| (name, KvRowMask::padding(&[1, 1])));
    let feed = KvRowInputs {
        rows: &rows,
        masks: if masked { &masks } else { &[] },
    };
    assert_eq!(session.runs_per_batch(), if mixed { 1 } else { 2 });
    let batch = || vec![(reserve(&a), feed), (reserve(&b), feed)];
    assert_eq!(session.graph().outputs().len(), if mixed { 2 } else { 1 });
    let err = session
        .stage(batch())
        .err()
        .expect("injected failure did not reach the reader");
    assert!(
        format!("{err:#}").contains("injected second reader failure"),
        "{err:#}"
    );
    assert_eq!([a.version()?, b.version()?], versions);
    assert_eq!(store.live_page_counts()?, (1, 0));
    if bound {
        let error = session.stage(batch()).err().unwrap();
        assert!(
            format!("{error:#}").contains("rebuild the bound reader"),
            "{error:#}"
        );
        assert_eq!([a.version()?, b.version()?], versions);
        drop(session);
        let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 64)).unwrap();
        session = store.compile_bound_rows(
            LAYOUT,
            proof,
            InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
            1024,
            false,
        )?;
    }
    // Recycled page IDs must never read the failed attempt's values.
    let mut retry_rows = rows;
    retry_rows[3].1 = &[9., -9.];
    let retry = KvRowInputs {
        rows: &retry_rows,
        ..feed
    };
    let (retried, writes) = session.stage(vec![(reserve(&a), retry), (reserve(&b), retry)])?;
    assert_eq!(writes.pages, 2);
    for step in retried {
        assert_eq!(
            step.contexts(),
            [vec![5., -5., 5., -5.], vec![5., -5., 5., -5.]]
        );
        step.publish()?;
    }
    assert_eq!(store.live_page_counts()?, (2, 0));
    Ok(())
}

#[test]
fn reject_foreign_or_invalid_rows_and_rollback_replica_pressure() -> anyhow::Result<()> {
    let (store, _) = setup()?;
    let (other, _) = setup()?;
    let a = store.start()?;
    let b = store.start()?;
    let foreign = other.start()?;
    let layout = ReplicaLayout {
        blocks: 1,
        blocks_per_sequence: 1,
        ..LAYOUT
    };
    let proof = || {
        let g = fixture().unwrap();
        KvRowRegion::probe(&g, fixture_binding(&g, 16)).unwrap()
    };
    let host = HostTensorAllocator::standalone();
    let builder = || InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu);
    let bad = store.host_replica(
        ReplicaLayout {
            queries: 3,
            ..layout
        },
        &host,
    )?;
    assert!(bad.compile_rows(proof(), builder()).is_err());
    let mut reader = store
        .host_replica(layout, &host)?
        .compile_rows(proof(), builder())?;
    let rows = [
        ("q", &[0.; 4][..]),
        ("q2", &[0.; 4]),
        ("k", &[1., 1.]),
        ("v", &[1., 1.]),
    ];
    let feed = KvRowInputs::unmasked(&rows);
    let before = [a.version()?, b.version()?];
    let err = reader.read(&[]).unwrap_err();
    assert!(err.to_string().contains("use stage"), "{err:#}");
    let err = reader
        .stage(vec![(reserve(&a), feed), (reserve(&foreign), feed)])
        .err()
        .unwrap();
    assert_eq!(
        err.downcast_ref::<StateConflict>(),
        Some(&StateConflict::Foreign)
    );
    let err = reader
        .stage(vec![
            (reserve(&a), feed),
            (reserve(&b), KvRowInputs::unmasked(&[])),
        ])
        .err()
        .unwrap();
    assert!(err.to_string().contains("bind paged chunk 1 token 0"));
    let cancelled = reserve(&b);
    cancelled.cancellation().cancel();
    let err = reader
        .stage(vec![(reserve(&a), feed), (cancelled, feed)])
        .err()
        .unwrap();
    assert_eq!(
        err.downcast_ref::<StateConflict>(),
        Some(&StateConflict::Cancelled)
    );
    let err = reader
        .stage(vec![(reserve(&a), feed), (reserve(&b), feed)])
        .err()
        .unwrap();
    assert!(err.to_string().contains("distinct pages"), "{err:#}");
    assert_eq!([a.version()?, b.version()?], before);
    assert_eq!(store.live_page_counts()?, (0, 0));
    assert_eq!(other.live_page_counts()?, (0, 0));
    drop(StateHandle::reserve_many(&[
        (&a, &before[0]),
        (&b, &before[1]),
    ])?);
    Ok(())
}

#[test]
fn partial_upload_discards_candidates_and_forces_a_full_refresh() -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let (store, cpu) = setup()?;
    let a = store.start()?;
    append(&cpu, &a, 1.)?;
    let b = a.pin()?.fork();
    let versions = [a.version()?, b.version()?];
    let graph = fixture_with_geometry(64, 2)?;
    let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 64)).unwrap();
    let armed = Arc::new(AtomicBool::new(false));
    let builder = InferenceSession::builder().execution_provider(
        super::super::negotiation::fail_upload_after_copy(armed.clone(), None)?,
    );
    let mut session = store.compile_bound_rows(LAYOUT, proof, builder, 1024, false)?;
    let rows = [
        ("q", &[0.; 4][..]),
        ("q2", &[0.; 4]),
        ("k", &[2., 1.]),
        ("v", &[3., -3.]),
    ];
    let batch = |feed| vec![(reserve(&a), feed), (reserve(&b), feed)];
    drop(session.stage(batch(KvRowInputs::unmasked(&rows)))?);
    armed.store(true, Ordering::Relaxed);
    let mut dirty = rows;
    dirty[2].1 = &[-2., -1.];
    let error = session
        .stage(batch(KvRowInputs::unmasked(&dirty)))
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("injected failure after ranged upload"),
        "{error:#}"
    );
    assert_eq!([a.version()?, b.version()?], versions);
    assert_eq!(store.live_page_counts()?, (1, 0));
    let mut retry = dirty;
    retry[3].1 = &[9., -9.];
    let (steps, writes) = session.stage(batch(KvRowInputs::unmasked(&retry)))?;
    assert_eq!(writes.kv_bytes, 4 * 16);
    assert_eq!(writes.cleared_bytes, (48 - 4) * 16);
    assert_eq!(writes.index_bytes, 16);
    for step in steps {
        assert_eq!(
            step.contexts(),
            [vec![5., -5., 5., -5.], vec![5., -5., 5., -5.]]
        );
        step.publish()?;
    }
    Ok(())
}

#[path = "dispatch/probe.rs"]
mod probe;

#[path = "dispatch/reductions.rs"]
mod reductions;
