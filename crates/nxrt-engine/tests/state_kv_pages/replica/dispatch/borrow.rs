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
                    assert_eq!(ports["mask"].host_upload_bytes, 2 * 2 * 32);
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
