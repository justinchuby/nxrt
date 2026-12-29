//! Independent attention queries can reuse a frozen encoder bank.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility, NativeKvInput};

fn bank(masked: bool) -> anyhow::Result<KvRowRegion> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let source = g.kv_state_input("source")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into(), 2.into()],
    )?;
    let mask = if masked {
        let n = g.symbol("keys")?;
        Some(g.input("keep", DataType::Bool, vec![n])?)
    } else {
        None
    };
    for (name, left) in [("all", None), ("tail", Some(1))] {
        let options = KvAttentionOptions {
            visibility: KvVisibility {
                causal: false,
                left,
                right: None,
            },
            scale: Some(1.),
            softcap: None,
        };
        let y = source.attention_with_options(&mut g.ops(), &q, options, mask.as_ref())?;
        g.output(name, &y)?;
    }
    let graph = g.finish()?;
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 64.try_into()?,
    };
    Ok(KvRowRegion::native(&graph, input)
        .map_err(anyhow::Error::msg)?
        .expect("closed read-only bank"))
}

#[test]
fn queries_borrow_frozen_pages_across_versions() -> anyhow::Result<()> {
    borrow(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_queries_borrow_frozen_pages_across_versions() -> anyhow::Result<()> {
    borrow(Some(metal()?))
}

fn borrow(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for x in 1..16 {
        append(&cpu, &head, x as f32)?;
    }
    let prefix = append(&cpu, &head, 16.)?;
    let full = append(&cpu, &head, 17.)?;
    let before = store.live_page_counts()?;
    assert_eq!(before, (2, 1));
    // Hold the only writer throughout both reads. It must remain usable.
    let writer = reserve(&head);
    for bound in [false, true] {
        for masked in [false, true] {
            let placement = match &plugin {
                Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
                None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
            };
            let mut reader = if bound {
                store.compile_bound_rows(LAYOUT, bank(masked)?, placement, 2048, false)?
            } else {
                store
                    .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
                    .compile_rows(bank(masked)?, placement)?
            };
            if plugin.is_some() {
                assert!(
                    reader.graph().num_nodes() > 0
                        && reader.graph().nodes().values().all(is_plugin_fused_node)
                );
            }
            let q = [("q", &[0.; 4][..])];
            let mut keep = [1; 17];
            keep[15] = 0;
            let masks = [16, 17].map(|n| [("keep", KvRowMask::padding(&keep[..n]))]);
            let feeds = masks.each_ref().map(|mask| KvRowInputs {
                rows: &q,
                masks: if masked { mask } else { &[] },
            });
            let a = (prefix.get(), feeds[0]);
            let b = (full.get(), feeds[1]);
            let (batch_outputs, writes) = reader.read(&[a, b])?;
            let first = batch_outputs.contexts;
            // The first page is shared, the newer bank adds just one row.
            assert_eq!(writes.pages, 2);
            assert_eq!(writes.kv_bytes, 17 * 2 * 2 * 4);
            let means = if masked {
                [[8., 15.], [(120. + 17.) / 16., 17.]]
            } else {
                [[8.5, 15.5], [9., 16.5]]
            };
            assert_eq!(first.len(), 2);
            for (outputs, expected) in first.iter().zip(means) {
                assert_eq!(outputs.len(), 2);
                for (out, x) in outputs.iter().zip(expected) {
                    assert_eq!(out.len(), 4);
                    for (v, target) in out.iter().zip([x, -x, x, -x]) {
                        assert!((v - target).abs() < 3e-5, "{out:?} vs {x}");
                    }
                }
            }
            // Refresh per-query operands even when all pages are resident.
            let (batch_outputs, writes) = reader.read(&[b, b])?;
            let second = batch_outputs.contexts;
            assert_eq!(second, [first[1].clone(), first[1].clone()]);
            assert_eq!((writes.pages, writes.kv_bytes), (0, 0));
            if bound {
                let ports = reader
                    .binding_transfers()
                    .collect::<std::collections::HashMap<_, _>>();
                assert_eq!(ports.contains_key("mask"), masked);
                assert!(!ports.contains_key("mask1"));
                if masked {
                    assert_eq!(ports["mask"].host_upload_bytes, 2 * 32 + 1);
                }
                assert_eq!(reader.runs_per_batch(), 1);
                assert_eq!(ports["lengths"].host_upload_bytes, 2 * 2 * 8);
            }
            assert_eq!(store.live_page_counts()?, before);
            assert_eq!(&head.version()?, full.version());
        }
    }
    writer.ensure_active()?;
    drop((writer, cpu, head, prefix, full));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn invalid_borrows_leave_bindings_and_writers_alone() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let empty = head.pin()?;
    let pin = append(&cpu, &head, 3.)?;
    let (other, remote) = setup()?;
    let foreign = append(&remote, &other.start()?, 8.)?;
    let mut reader = store.compile_bound_rows(
        LAYOUT,
        bank(false)?,
        InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
        2048,
        false,
    )?;
    let q = [("q", &[0.; 4][..])];
    let feeds = KvRowInputs::unmasked(&q);
    let a = (pin.get(), feeds);
    let err = reader.stage(vec![(reserve(&head), feeds)]).err().unwrap();
    assert!(err.to_string().contains("use read"), "{err:#}");
    let writer = reserve(&head);
    let err = reader.read(&[a]).unwrap_err();
    assert!(err.to_string().contains("exactly 2"), "{err:#}");
    let err = reader.read(&[a, (foreign.get(), feeds)]).unwrap_err();
    assert_eq!(
        err.downcast_ref::<StateConflict>(),
        Some(&StateConflict::Foreign)
    );
    let err = reader.read(&[a, (empty.get(), feeds)]).unwrap_err();
    assert!(format!("{err:#}").contains("nonempty KV"), "{err:#}");
    let err = reader
        .read(&[a, (pin.get(), KvRowInputs::unmasked(&[]))])
        .unwrap_err();
    assert!(err.to_string().contains("bind paged read 1"), "{err:#}");
    assert!(
        reader
            .binding_transfers()
            .all(|(_, s)| s.host_upload_bytes == 0)
    );
    let (batch_outputs, writes) = reader.read(&[a, a])?;
    let result = batch_outputs.contexts;
    assert_eq!(writes.pages, 1);
    assert_eq!(result[0][0], [3., -3., 3., -3.]);
    writer.ensure_active()?;
    assert_eq!(&head.version()?, pin.version());
    Ok(())
}

#[test]
fn a_resident_reader_neither_pins_nor_confuses_recycled_pages() -> anyhow::Result<()> {
    let cache = PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 16,
            dtype: KvDType::F32,
        },
        1,
    );
    let (store, cpu) = bind(cache, fixture_with_geometry(64, 2)?)?;
    let mut reader = store.compile_bound_rows(
        ReplicaLayout {
            blocks: 1,
            blocks_per_sequence: 1,
            ..LAYOUT
        },
        bank(false)?,
        InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
        1024,
        false,
    )?;
    let q = [("q", &[0.; 4][..])];
    for x in [3., -9.] {
        let pin = append(&cpu, &store.start()?, x)?;
        let query = (pin.get(), KvRowInputs::unmasked(&q));
        let (batch_outputs, writes) = reader.read(&[query; 2])?;
        let result = batch_outputs.contexts;
        assert_eq!(writes.kv_bytes, 16);
        assert_eq!(result[1][0], [x, -x, x, -x]);
        drop(pin);
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

const PER_LAYER: ReplicaLayout = ReplicaLayout {
    blocks: 3,
    batch: 1,
    blocks_per_sequence: 3,
    queries: 1,
};

fn layered_bank() -> anyhow::Result<(
    PagedKvStore,
    VersionPin<nxrt_engine::native_decode::PagedBundle<usize>>,
)> {
    use nxrt_kv::LayerTensorConfig;
    let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        16,
        KvDType::F32,
        vec![
            LayerTensorConfig::new(1, 2),
            LayerTensorConfig::with_widths(1, 2, 3),
        ],
        6,
    ))?;
    let layers = crate::layers::stack_with_capacity(&store, 64)?;
    let head = layers.start(0usize)?;
    let pin = layers
        .stage(
            head.reserve(&head.version()?)?,
            &[(); 33],
            |step, base, _| {
                let x = (*base + 1) as f32;
                crate::layers::read(step, 0, &[x, -x])?;
                crate::layers::read(step, 1, &[2. * x, -x, 6.])?;
                Ok((*base + 1, ()))
            },
        )?
        .publish_prefix(33.try_into()?)?;
    Ok((store, pin))
}

fn cpu_reader() -> nxrt_session::SessionBuilder {
    InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu)
}

#[test]
fn partial_prefetch_defers_routing_even_when_one_history_fills_the_pool() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for x in 1..16 {
        append(&cpu, &head, x as f32)?;
    }
    let prefix = append(&cpu, &head, 16.)?;
    let full = append(&cpu, &head, 17.)?;
    let layout = ReplicaLayout {
        blocks: 2,
        ..LAYOUT
    };
    let compile = || store.compile_bound_rows(layout, bank(false)?, cpu_reader(), 4096, false);
    let mut reader = compile()?;
    let range = 0..17;
    let hint = (
        full.get().replica_input(NonZeroUsize::MIN),
        std::slice::from_ref(&range),
    );
    // Both physical pages belong to the ready request. The other lane
    // and its position in the final batch are still unknown.
    let bytes = 2 * 16 * 16;
    for invalid in [&[][..], &[hint; 3]] {
        let err = reader.prefetch(invalid, usize::MAX).unwrap_err();
        assert!(
            err.to_string().contains("1 to 2 ready histories"),
            "{err:#}"
        );
    }
    let err = reader.prefetch(&[hint], bytes - 1).unwrap_err();
    assert!(err.to_string().contains("512 upload bytes"), "{err:#}");
    assert!(
        reader
            .binding_transfers()
            .all(|(_, t)| t.host_upload_calls == 0)
    );
    let warm = reader.prefetch(&[hint], bytes)?;
    assert_eq!(
        (
            warm.pages,
            warm.kv_bytes,
            warm.cleared_bytes,
            warm.index_bytes
        ),
        (2, 17 * 16, 15 * 16, 0)
    );
    assert_eq!(reader.prefetch(&[hint], 0)?, ReplicaWrites::default());
    let q = [("q", &[0.; 4][..])];
    let row = KvRowInputs::unmasked(&q);
    let batch = [(prefix.get(), row), (full.get(), row)];
    assert!(reader.read(&batch[..1]).is_err());
    let (out, writes) = reader.read(&batch)?;
    assert_eq!(
        writes,
        ReplicaWrites {
            index_bytes: 16,
            ..Default::default()
        }
    );
    assert_eq!(out.contexts, compile()?.read(&batch)?.0.contexts);
    Ok(())
}

#[test]
fn partial_prefetch_survives_reorder_and_rechecks_recycled_pages() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let layout = ReplicaLayout {
        blocks: 2,
        blocks_per_sequence: 1,
        ..LAYOUT
    };
    let mut reader = store.compile_bound_rows(layout, bank(false)?, cpu_reader(), 4096, false)?;
    let range = 0..1;
    let warm = |reader: &mut nxrt_engine::native_decode::ReplicaRowSession,
                pin: &VersionPin<PagedHistory>,
                budget| {
        reader.prefetch(
            &[(
                pin.get().replica_input(NonZeroUsize::MIN),
                std::slice::from_ref(&range),
            )],
            budget,
        )
    };
    let first = append(&cpu, &store.start()?, 3.)?;
    let cancelled = append(&cpu, &store.start()?, 99.)?;
    for pin in [&first, &cancelled] {
        assert_eq!(warm(&mut reader, pin, 256)?.kv_bytes, 16);
    }
    drop(cancelled);
    assert_eq!(store.live_page_counts()?, (1, 0));
    let replacement = append(&cpu, &store.start()?, 7.)?;
    assert_eq!(warm(&mut reader, &first, 0)?, ReplicaWrites::default());
    // Reuse the cancelled request's slot before evicting another live
    // history, even though the latter is absent from the replacement hint.
    assert_eq!(warm(&mut reader, &replacement, 16)?.kv_bytes, 16);
    assert_eq!(warm(&mut reader, &first, 0)?, ReplicaWrites::default());
    let q = [("q", &[0.; 4][..])];
    let row = KvRowInputs::unmasked(&q);
    let batch = [(replacement.get(), row), (first.get(), row)];
    let (out, writes) = reader.read(&batch)?;
    assert_eq!(
        (writes.kv_bytes, writes.cleared_bytes, writes.index_bytes),
        (0, 0, 8)
    );
    for (lane, x) in out.contexts.iter().zip([7., 3.]) {
        assert_eq!(lane[0], [x, -x, x, -x]);
    }
    assert_eq!(warm(&mut reader, &first, 0)?, ReplicaWrites::default());
    assert_eq!(reader.read(&batch)?.1, ReplicaWrites::default());
    Ok(())
}

#[test]
fn next_layer_prefetch_does_not_need_the_previous_context() -> anyhow::Result<()> {
    let (store, pin) = layered_bank()?;
    let bundle = pin.get();
    let mut first =
        store.compile_bound_layer(0, PER_LAYER, bank(false)?, cpu_reader(), 4096, false)?;
    let mut next =
        store.compile_bound_layer(1, PER_LAYER, bank(false)?, cpu_reader(), 4096, false)?;
    let before = store.live_page_counts()?;
    let range = 0..33;
    let transfers = std::thread::scope(|scope| -> anyhow::Result<_> {
        let (tx, rx) = std::sync::mpsc::sync_channel(0);
        let worker = scope.spawn(move || -> anyhow::Result<_> {
            let input = bundle.replica_input(NonZeroUsize::MIN);
            let batch = [(input, std::slice::from_ref(&range))];
            // Component pages, tail padding and three INT32 table entries.
            let bytes = 3 * 16 * (2 + 3) * 4 + 3 * 4;
            let err = next.prefetch(&batch, bytes - 1).unwrap_err();
            assert!(err.to_string().contains("972 upload bytes"), "{err:#}");
            assert!(
                next.binding_transfers()
                    .all(|(_, t)| t.host_upload_calls == 0)
            );
            let writes = next.prefetch(&batch, bytes)?;
            assert_eq!(writes.kv_bytes, 33 * 20);
            assert_eq!(writes.cleared_bytes, 15 * 20);
            assert_eq!(writes.index_bytes, 12);
            assert_eq!(
                next.binding_transfers()
                    .map(|(_, t)| t.host_upload_bytes)
                    .sum::<u64>(),
                bytes as u64
            );
            assert_eq!(next.prefetch(&batch, 0)?, ReplicaWrites::default());
            // Q depends on a different executor. No query work or download
            // is required for prefetch, even on the first cold binding.
            assert!(
                next.binding_transfers()
                    .all(|(_, t)| t.host_download_calls == 0)
            );
            let context: Vec<f32> = rx.recv()?;
            let q = [("q", context.as_slice())];
            next.read_bundles(&[(bundle, KvRowInputs::unmasked(&q))])
        });
        let q = [("q", &[0.; 4][..])];
        let (out, writes) = first.read_bundles(&[(bundle, KvRowInputs::unmasked(&q))])?;
        assert_eq!(writes.kv_bytes, 33 * 16);
        for (value, expected) in out.contexts[0][0].iter().zip([17., -17., 17., -17.]) {
            assert!((value - expected).abs() < 1e-4);
        }
        let sent = tx.send(out.contexts[0][0].clone());
        let read = worker.join().unwrap()?;
        sent?;
        Ok(read)
    })?;
    let (out, writes) = transfers;
    assert_eq!(writes, ReplicaWrites::default());
    for (context, mean) in out.contexts[0].iter().zip([17., 32.5]) {
        assert_eq!(context.len(), 6);
        for (value, expected) in context
            .iter()
            .zip([2. * mean, -mean, 6., 2. * mean, -mean, 6.])
        {
            assert!((value - expected).abs() < 1e-4, "{context:?}");
        }
    }
    assert_eq!(store.live_page_counts()?, before);
    assert_eq!(*bundle.carry(), 33);
    Ok(())
}

#[test]
fn sparse_layer_hint_cannot_narrow_verification_or_mutate_the_bundle() -> anyhow::Result<()> {
    let (store, pin) = layered_bank()?;
    let bundle = pin.get();
    let input = bundle.replica_input(NonZeroUsize::MIN);
    let mut reader =
        store.compile_bound_layer(1, PER_LAYER, bank(false)?, cpu_reader(), 4096, false)?;
    let original = bundle.export()?;
    let sparse = [0..16, 32..33];
    let writes = reader.prefetch(&[(input, &sparse)], 2 * 16 * 20)?;
    assert_eq!(writes.kv_bytes, 17 * 20);
    assert_eq!((writes.cleared_bytes, writes.index_bytes), (15 * 20, 0));
    let (foreign, other) = layered_bank()?;
    let remote = other.get().replica_input(NonZeroUsize::MIN);
    let err = reader.prefetch(&[(remote, &sparse)], 972).unwrap_err();
    assert_eq!(
        err.downcast_ref::<StateConflict>(),
        Some(&StateConflict::Foreign)
    );
    for invalid in [
        [0..16, 0..33],
        [0..10, 11..20],
        [0..16, 32..34],
        [0..16, 16..16],
    ] {
        assert!(reader.prefetch(&[(input, &invalid)], 972).is_err());
    }
    let full = 0..33;
    let full_batch = [(input, std::slice::from_ref(&full))];
    // The retained first and final pages survive a refused full upload.
    assert!(reader.prefetch(&full_batch, 16 * 20 + 11).is_err());
    assert_eq!(
        reader.prefetch(&[(input, &sparse)], 0)?,
        ReplicaWrites::default()
    );
    let q = [("q", &[0.; 4][..])];
    let (out, demand) = reader.read_bundles(&[(bundle, KvRowInputs::unmasked(&q))])?;
    assert_eq!((demand.kv_bytes, demand.index_bytes), (16 * 20, 12));
    let mut fresh =
        store.compile_bound_layer(1, PER_LAYER, bank(false)?, cpu_reader(), 4096, false)?;
    let (reference, _) = fresh.read_bundles(&[(bundle, KvRowInputs::unmasked(&q))])?;
    assert_eq!(out.contexts, reference.contexts);
    assert_eq!(
        reader.prefetch(&[(input, &sparse)], 0)?,
        ReplicaWrites::default()
    );
    assert_eq!(
        reader
            .read_bundles(&[(bundle, KvRowInputs::unmasked(&q))])?
            .1,
        ReplicaWrites::default()
    );
    assert!(bundle.export()? == original);
    let bad = foreign
        .compile_bound_layer(2, PER_LAYER, bank(false)?, cpu_reader(), 4096, false)
        .err()
        .unwrap();
    assert!(bad.to_string().contains("layer 2"), "{bad:#}");
    Ok(())
}

#[test]
fn disjoint_hints_preserve_longer_hits_and_defer_unused_padding() -> anyhow::Result<()> {
    let (store, pin) = layered_bank()?;
    let layout = ReplicaLayout {
        blocks: 4,
        blocks_per_sequence: 4,
        ..PER_LAYER
    };
    let err = store
        .compile_bound_layer(1, layout, region()?, cpu_reader(), 4096, false)
        .err()
        .unwrap();
    assert!(err.to_string().contains("cannot append"), "{err:#}");
    assert!(
        store
            .compile_bound_rows(layout, bank(false)?, cpu_reader(), 4096, false)
            .is_err()
    );
    let mut reader =
        store.compile_bound_layer(1, layout, bank(false)?, cpu_reader(), 4096, false)?;
    let bundle = pin.get();
    let input = bundle.replica_input(NonZeroUsize::MIN);
    for (range, budget) in [(0..16, 320), (32..33, 320), (0..1, 0), (0..16, 0)] {
        let writes = reader.prefetch(&[(input, std::slice::from_ref(&range))], budget)?;
        assert_eq!(writes.kv_bytes + writes.cleared_bytes, budget);
        assert_eq!(writes.index_bytes, 0);
    }
    let q = [("q", &[0.; 4][..])];
    let batch = [(bundle, KvRowInputs::unmasked(&q))];
    let (out, writes) = reader.read_bundles(&batch)?;
    // Load the middle page and initialize the unused fourth slot once.
    assert_eq!(
        (writes.kv_bytes, writes.cleared_bytes, writes.index_bytes),
        (320, 320, 16)
    );
    let mut fresh =
        store.compile_bound_layer(1, layout, bank(false)?, cpu_reader(), 4096, false)?;
    assert_eq!(out.contexts, fresh.read_bundles(&batch)?.0.contexts);
    assert_eq!(reader.read_bundles(&batch)?.1, ReplicaWrites::default());
    Ok(())
}
