//! A full fixed bank is a version, not a mutable session buffer.
use super::*;
use nxrt_ir::state::IndexedMode;
use nxrt_metadata::StateAliasing;

fn bank(mode: Option<IndexedMode>, owner: KvOwner, tap: bool) -> anyhow::Result<InvocationSession> {
    let (graph, binding) = writer(mode, owner, tap)?;
    open(graph, binding)
}

fn writer(
    mode: Option<IndexedMode>,
    owner: KvOwner,
    tap: bool,
) -> anyhow::Result<(Graph, TensorKvBinding<'static>)> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 16,
        max_inline_bytes: 256,
    });
    let spec = KvSpec {
        batch: 1.into(),
        heads: 2.try_into()?,
        key_width: 1.try_into()?,
        value_width: 2.try_into()?,
        capacity: 8.try_into()?,
    };
    let storage = match mode {
        Some(IndexedMode::Circular) => spec.circular_slots(),
        _ => spec.into(),
    };
    let past = g.indexed_kv_input("history", 0, storage, StateAliasing::Forbidden)?;
    let t = g.symbol("rows")?;
    let k = g.input(
        "k",
        DataType::Float32,
        vec![1.into(), 2.into(), t, 1.into()],
    )?;
    let v = g.input(
        "v",
        DataType::Float32,
        vec![1.into(), 2.into(), t, 2.into()],
    )?;
    let shape = if mode.is_some() {
        vec![1.into()]
    } else {
        vec![1.into(), t]
    };
    let slots = g.input("slots", DataType::Int64, shape)?;
    let next = if mode.is_some() {
        g.ops().kv_indexed_update(&past, &k, &v, &slots)?
    } else {
        g.ops().kv_indexed_update_positions(&past, &k, &v, &slots)?
    };
    g.kv_output(&past, &next)?;
    let graph = g.finish_component()?.into_parts().0;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
    let mut graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let present: [_; 2] = graph.outputs().try_into().unwrap();
    let binding = TensorKvBinding {
        input: "bank",
        past: graph.inputs()[..2].try_into().unwrap(),
        present: Some(("next", present)),
        owner,
    };
    graph.set_outputs(vec![present[1], present[0]]);
    if tap {
        let id = graph.create_named_value("tap", DataType::Float32, static_shape([1, 2, 8, 1]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(present[0])],
            vec![id],
        ));
        graph.add_output(id);
    }
    Ok((graph, binding))
}

fn pages(n: usize) -> anyhow::Result<(PagedKvStore, KvOwner)> {
    let pool = limited_pool(n, nxrt_kv::LayerTensorConfig::with_widths(2, 1, 2))?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(pool.clone()));
    Ok((pool, owner))
}

fn data(count: usize, start: usize) -> anyhow::Result<[Tensor; 2]> {
    let lane = |width| {
        let values = (start..start + 2 * count * width)
            .map(|n| n as f32)
            .collect::<Vec<_>>();
        Tensor::from_f32(&[1, 2, count, width], &values)
    };
    Ok([lane(1)?, lane(2)?])
}

#[test]
fn migration_rejects_a_withdrawn_block_offer_before_import() -> anyhow::Result<()> {
    use nxrt_ir::state::KvHistory;
    use nxrt_session::{
        SessionError,
        state::{KvBlocks, KvImport, KvRowAccess, KvRowStore, KvTransfer, StoredKv},
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Switch {
        pool: PagedKvStore,
        rows: AtomicBool,
        blocks: AtomicBool,
        exact: AtomicBool,
        withdraw_on_export: Arc<StoreCounts>,
    }

    impl KvRowStore for Switch {
        fn row_import_access(&self) -> Option<KvRowAccess<'_>> {
            if self.rows.load(Ordering::Relaxed) {
                self.pool.row_import_access()
            } else {
                None
            }
        }

        fn import_rows(
            &self,
            h: KvHistory,
            rows: &dyn nxrt_ep_api::state_region::KvRowReader,
        ) -> Result<Box<dyn StoredKv>, SessionError> {
            self.pool.import_rows(h, rows)
        }
        fn supports_replacements(&self) -> bool {
            true
        }
        fn check_exact_import(&self, h: KvHistory) -> Result<KvImport, SessionError> {
            if !self.exact.load(Ordering::Relaxed) || self.withdraw_on_export.exported_bytes() > 0 {
                return Err(SessionError::UnsupportedExecutionState {
                    reason: "exact import withdrawn, retry with a lossless store".into(),
                });
            }
            let offer = self.pool.check_exact_import(h)?;
            Ok(if self.blocks.load(Ordering::Relaxed) {
                offer
            } else {
                KvImport::Pair
            })
        }
        fn import_blocks(&self, source: KvBlocks<'_>) -> Result<Box<dyn StoredKv>, SessionError> {
            self.pool.import_blocks(source)
        }
        fn import(
            &self,
            h: KvHistory,
            pair: &[Tensor; 2],
        ) -> Result<Box<dyn StoredKv>, SessionError> {
            self.pool.import(h, pair)
        }
    }

    let (source, owner) = pages(4)?;
    let old = bank(None, owner, false)?.initial("bank", data(8, 0)?)?;
    let store = Arc::new(Switch {
        pool: pages(4)?.0,
        rows: AtomicBool::new(true),
        blocks: AtomicBool::new(true),
        exact: AtomicBool::new(true),
        withdraw_on_export: StoreCounts::chunks(),
    });
    let dest = KvOwner::with_store(8.try_into()?, store.clone());
    let target = bank(None, dest, false)?.shared_state_input("bank")?;
    let loan = target.plan_migration(&old)?.unwrap();
    assert_eq!(loan.kv_transfer(), Some(KvTransfer::BorrowRows));
    assert_eq!(loan.kv_staging_bytes(), 0);
    // Unknown import costs must never be forecast as zero. The caller
    // may still negotiate and install explicit transfers below.
    assert!(
        loan.host_footprint()
            .unwrap_err()
            .to_string()
            .contains("import_footprint")
    );
    store.rows.store(false, Ordering::Relaxed);
    let err = loan
        .stage(&nxrt_session::HostTensorAllocator::standalone())
        .err()
        .expect("withdrawn row import");
    assert!(err.to_string().contains("replan"), "{err}");
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    let plan = target.plan_migration(&old)?.unwrap();
    assert!(
        matches!(plan.kv_transfer(), Some(KvTransfer::Import(KvImport::Blocks(rows))) if rows.get() == 2)
    );
    assert_eq!(plan.kv_staging_bytes(), 48);
    store.blocks.store(false, Ordering::Relaxed);
    let allocator = nxrt_session::HostTensorAllocator::standalone();
    let err = plan
        .stage(&allocator)
        .err()
        .expect("changed route must fail");
    assert!(err.to_string().contains("replan"), "{err}");
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    assert_eq!(source.live_page_counts()?, (4, 0));
    let retry = target.plan_migration(&old)?.unwrap();
    assert_eq!(
        retry.kv_transfer(),
        Some(KvTransfer::Import(KvImport::Pair))
    );
    assert_eq!(retry.kv_staging_bytes(), 192);
    target.validate(&retry.stage(&allocator)?)?;

    // A pair-only receiver can lose its exact import offer while the
    // external reader is in control. Never pass that pair to ordinary import.
    struct Withdraw<'a>(&'a [u8], &'a AtomicBool);
    impl std::io::Read for Withdraw<'_> {
        fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
            self.1.store(false, Ordering::Relaxed);
            self.0.read(bytes)
        }
    }
    let mut wire = Vec::new();
    old.write_kv_rows(&allocator, &mut wire)?;
    let h = old.history()?;
    let err = target
        .read_kv_rows(h, &allocator, &mut Withdraw(&wire, &store.exact))
        .err()
        .unwrap();
    assert!(err.to_string().contains("exact import withdrawn"), "{err}");
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    store.exact.store(true, Ordering::Relaxed);
    let restored = target.read_kv_rows(h, &allocator, &mut wire.as_slice())?;
    target.validate(&restored)?;
    drop(restored);

    // A live export can change the receiver's guarantee just like file I/O.
    let observed =
        KvOwner::with_store(8.try_into()?, store.withdraw_on_export.observe(pages(4)?.0));
    let pin = bank(None, observed, false)?.initial("bank", data(8, 0)?)?;
    let transfer = target.plan_migration(&pin)?.unwrap();
    assert_eq!(
        transfer.kv_transfer(),
        Some(KvTransfer::Import(KvImport::Pair))
    );
    let err = transfer
        .stage(&allocator)
        .err()
        .expect("withdrawn after export");
    assert!(err.to_string().contains("exact import withdrawn"), "{err}");
    assert_eq!(store.withdraw_on_export.exported_bytes(), 192);
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    assert_eq!(pin.export()?[0].to_vec_f32()[3], 3.);
    Ok(())
}

#[test]
fn live_storage_rejects_unknown_backing_without_exporting_rows() -> anyhow::Result<()> {
    use nxrt_session::state::StateStorageUsage;
    let (pool, owner) = pages(8)?;
    let known = bank(None, owner, false)?.initial("bank", data(8, 0)?)?;
    let counts = StoreCounts::chunks();
    let opaque = KvOwner::with_store(8.try_into()?, counts.observe(pool));
    let unknown = bank(None, opaque, false)?.initial("bank", data(8, 0)?)?;
    assert_eq!(unknown.export_bytes()?, 192);
    for err in [
        StateStorageUsage::measure([&known, &unknown]).unwrap_err(),
        StateStorageUsage::measure_retention([&known], [&unknown]).unwrap_err(),
    ] {
        assert!(err.to_string().contains("record_storage"), "{err}");
    }
    assert_eq!(counts.calls(), (1, 0, 0));
    assert_eq!(counts.reads(), 0);
    Ok(())
}

#[test]
fn direct_migration_funds_the_bank_before_export_and_discards_partial_rows() -> anyhow::Result<()> {
    let (pool, _) = pages(4)?;
    let counts = StoreCounts::chunks();
    // The observer offers exact export but no range export.
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool.clone()));
    let mut pair = data(8, 20)?;
    pair[0] = Tensor::from_f32(
        &[1, 2, 8, 1],
        &std::array::from_fn::<_, 16, _>(|i| match i {
            1 => -0.,
            11 => f32::from_bits(0x7fc0_1234),
            _ => i as f32,
        }),
    )?;
    let old = bank(None, owner, false)?.initial("bank", pair.clone())?;
    let verify = |value: &StateValue| -> anyhow::Result<()> {
        for (got, want) in value.export()?.iter().zip(&pair) {
            assert_eq!(got.try_as_host_bytes()?, want.try_as_host_bytes()?);
        }
        Ok(())
    };
    // 192 live bytes. Each bank has a physical stride larger than 8.
    // No temporary tensor pair (or even one row) fits the staging grant.
    let (allocator, staging, _memory) = staging_allocator(1)?;
    let target = |store: ContiguousKvStore| -> anyhow::Result<_> {
        let owner = KvOwner::with_store(8.try_into()?, Arc::new(store));
        Ok(bank(None, owner, false)?.shared_state_input("bank")?)
    };
    let (tight, tight_books) = contiguous(11, 263);
    assert!(
        target(tight)?
            .plan_migration(&old)?
            .unwrap()
            .stage(&allocator)
            .is_err()
    );
    assert_eq!(tight_books.used(Tier::Host), 0);
    assert_eq!(counts.calls().1, 0);

    let (store, books) = contiguous(11, 264);
    let dest = target(store)?;
    counts.fail_on_export(1);
    let plan = dest.plan_migration(&old)?.unwrap();
    assert_eq!(plan.payload_bytes(), 192);
    assert_eq!(plan.kv_staging_bytes(), 0);
    let err = plan.stage(&allocator).err().expect("partial bank");
    assert!(
        format!("{err:#}").contains("first requested head"),
        "{err:#}"
    );
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(counts.calls().1, 1);
    verify(&old)?;
    let moved = dest.plan_migration(&old)?.unwrap().stage(&allocator)?;
    dest.validate(&moved)?;
    assert_eq!(books.used(Tier::Host), 264);
    assert_eq!(counts.calls().1, 3);
    drop(old);
    assert_eq!(pool.live_page_counts()?, (0, 0));
    verify(&moved)?;

    let (next, next_books) = contiguous(9, 216);
    let plan = target(next)?;
    let plan = plan.plan_migration(&moved)?.unwrap();
    assert_eq!(plan.kv_staging_bytes(), 0);
    let shifted = plan.stage(&allocator)?;
    drop(moved);
    assert_eq!(books.used(Tier::Host), 0);
    verify(&shifted)?;
    drop(shifted);
    assert_eq!(next_books.used(Tier::Host), 0);
    assert_eq!(staging.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn borrowed_import_retires_partial_pages_on_a_bad_head() -> anyhow::Result<()> {
    use nxrt_ep_api::state_region::KvRowReader;
    use nxrt_ir::state::KvHistory;
    use nxrt_session::state::KvRowStore;

    struct Truncated;
    impl KvRowReader for Truncated {
        fn key(&self, _: usize, _: usize) -> nxrt_ep_api::Result<&[f32]> {
            Ok(&[1.])
        }
        fn value(&self, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
            if (head, position) == (1, 3) {
                return Ok(&[2.]);
            }
            Ok(&[2., 3.])
        }
    }
    let (pool, _) = pages(2)?;
    let history = KvHistory {
        batch: 1,
        heads: 2,
        length: 4,
        key_width: 1,
        value_width: 2,
    };
    let err = pool
        .import_rows(history, &Truncated)
        .err()
        .expect("short second head");
    let err = anyhow::Error::new(err);
    assert!(format!("{err:#}").contains("row 3 head 1"), "{err:#}");
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn exact_migration_reuses_one_page_across_misaligned_banks() -> anyhow::Result<()> {
    let capacity = 8.try_into()?;
    let geometry = nxrt_kv::LayerTensorConfig::with_widths(2, 1, 2);
    let target = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        3,
        KvDType::F32,
        vec![geometry],
        6,
    ))?;
    let input = |pool: &PagedKvStore| -> anyhow::Result<_> {
        let owner = KvOwner::with_store(capacity, Arc::new(pool.clone()));
        Ok(bank(None, owner, false)?.shared_state_input("bank")?)
    };
    let destination = input(&target)?;
    let source = limited_pool(4, geometry)?;
    let (linear, _ledger) = contiguous(11, 264);
    let expected = [
        Tensor::from_f32(
            &[1, 2, 8, 1],
            &std::array::from_fn::<_, 16, _>(|i| match i {
                3 => -0.,
                14 => f32::from_bits(0x7fc0_1234),
                _ => i as f32,
            }),
        )?,
        data(8, 200)?[1].clone(),
    ];
    let verify = |value: &StateValue| -> anyhow::Result<()> {
        for (actual, reference) in value.export()?.iter().zip(&expected) {
            assert_eq!(actual.try_as_host_bytes()?, reference.try_as_host_bytes()?);
        }
        Ok(())
    };

    // Two heads, widths 1 and 2, three rows. The full pair needs 192 bytes.
    let (allocator, books, _memory) = staging_allocator(72)?;
    let (short, short_books, _short_memory) = staging_allocator(71)?;
    let (small, small_owner) = pages(1)?;
    let limited = bank(None, small_owner, false)?.shared_state_input("bank")?;
    let (tiny, tiny_books, _tiny_memory) = staging_allocator(1)?;
    for owner in [
        KvOwner::with_store(capacity, Arc::new(source.clone())),
        KvOwner::with_store(capacity, Arc::new(linear.clone())),
    ] {
        let old = bank(None, owner, false)?.initial("bank", expected.clone())?;
        // Exhaust the destination after one successful block.
        assert!(limited.plan_migration(&old)?.unwrap().stage(&tiny).is_err());
        assert_eq!(small.live_page_counts()?, (0, 0));
        assert_eq!(books.used(Tier::Host), 0);
        verify(&old)?;

        let plan = destination.plan_migration(&old)?.unwrap();
        assert_eq!(plan.payload_bytes(), 192);
        assert_eq!(plan.kv_staging_bytes(), 0);
        let cost = plan.host_footprint()?;
        // Nine physical rows for eight live rows and one reusable gather row.
        assert_eq!((cost.retained_bytes, cost.scratch_bytes), (216, 24));
        // The same logical rows on disk still need a three-row block.
        // Do not reuse the cheaper live-loan quote, even on the same input.
        let h = old.history()?;
        let disk = destination.kv_row_import_footprint(h)?;
        assert_eq!((disk.retained_bytes, disk.scratch_bytes), (216, 72 + 24));
        let mut bytes = &[7u8][..];
        let err = destination
            .read_kv_rows_with_limit(h, &tiny, &mut bytes, Some(cost))
            .err()
            .unwrap();
        assert!(err.to_string().contains("replan"), "{err}");
        assert_eq!(bytes, &[7]);
        assert_eq!(target.live_page_counts()?, (0, 0));
        let moved = plan.stage(&tiny)?;
        destination.validate(&moved)?;
        verify(&moved)?;
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(tiny_books.used(Tier::Host), 0);
        assert_eq!(linear.invocation_bytes_read(), 0);
        // Two owners over one pool must not nest read/write loans or alias.
        assert_eq!(source.invocation_bytes_read(), 0);
        let peer = input(&target)?;
        let same = peer.plan_migration(&moved)?.unwrap();
        assert_eq!(same.kv_staging_bytes(), 72);
        assert_eq!(same.host_footprint()?.scratch_bytes, 72 + 24);
        assert!(same.stage(&short).is_err());
        assert_eq!(short_books.used(Tier::Host), 0);
        assert_eq!(target.live_page_counts()?, (3, 0));
        verify(&moved)?;
        let sibling = peer.plan_migration(&moved)?.unwrap().stage(&allocator)?;
        assert_eq!(target.live_page_counts()?, (6, 0));
        drop(moved);
        verify(&sibling)?;
        drop(sibling);
        assert_eq!(target.live_page_counts()?, (0, 0));
    }
    // An exact exporter without range support still receives one full pair.
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(capacity, counts.observe(limited_pool(4, geometry)?));
    let old = bank(None, owner, false)?.initial("bank", expected.clone())?;
    assert!(
        destination
            .plan_migration(&old)?
            .unwrap()
            .stage(&allocator)
            .is_err()
    );
    assert_eq!(counts.calls().1, 0);
    let plan = destination.plan_migration(&old)?.unwrap();
    assert_eq!(plan.kv_staging_bytes(), 192);
    assert_eq!(plan.host_footprint()?.scratch_bytes, 192 + 24);
    let moved = plan.stage(&nxrt_session::HostTensorAllocator::standalone())?;
    assert_eq!(counts.calls().1, 1);
    verify(&moved)?;
    Ok(())
}

#[test]
fn split_position_broadcasts_write_only_the_selected_page() -> anyhow::Result<()> {
    let (pool, owner) = pages(5)?;
    let (mut graph, binding) = writer(None, owner, false)?;
    assert!(split_broadcasts(&mut graph) > 0);
    // Even an inner control cannot be a caller-overridable default.
    let inner = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "Unsqueeze" && n.inputs()[0] == graph.inputs().last().copied())
        .unwrap();
    let axis = inner.inputs()[1].unwrap();
    let mut ambiguous = graph.clone();
    ambiguous
        .value_mut(axis)
        .set_name(Some("inner_axis".into()));
    ambiguous.add_input(axis);
    assert!(open(ambiguous, binding.clone()).is_err());
    let mut paged = open(graph, binding)?;
    assert!(!paged.has_tensor_projection());
    let mut dense = bank(None, KvOwner::dense(8.try_into()?), false)?;
    let old = paged.initial("bank", data(8, 0)?)?;
    let reference = dense.initial("bank", data(8, 0)?)?;
    let [k, v] = data(2, 100)?;
    let run =
        |session: &mut InvocationSession, state: &StateValue, slots: &[i64]| -> anyhow::Result<_> {
            let slots = Tensor::from_i64(&[1, 2], slots)?;
            Ok(session.invoke(
                &[("k", &k), ("v", &v), ("slots", &slots)],
                &[("bank", state)],
            )?)
        };
    assert!(run(&mut paged, &old, &[-1, 7]).is_err());
    assert_eq!(pool.live_page_counts()?, (4, 0));
    let got = run(&mut paged, &old, &[-1, 6])?;
    let expected = run(&mut dense, &reference, &[-1, 6])?;
    assert_eq!(pool.live_page_counts()?, (5, 3));
    for (a, b) in got
        .state("next")?
        .export()?
        .into_iter()
        .zip(expected.state("next")?.export()?)
    {
        assert_eq!(a.to_vec_f32(), b.to_vec_f32());
    }
    Ok(())
}

#[test]
fn guarded_writes_match_dense_and_detach_each_page_once() -> anyhow::Result<()> {
    for (mode, slots, detached) in [
        (None, Tensor::from_i64(&[1, 2], &[-1, 6])?, 1),
        (Some(IndexedMode::Linear), Tensor::from_i64(&[1], &[3])?, 2),
        (
            Some(IndexedMode::Circular),
            Tensor::from_i64(&[1], &[i64::MAX])?,
            2,
        ),
    ] {
        let (pool, owner) = pages(4 + detached)?;
        let mut paged = bank(mode, owner, false)?;
        let mut dense = bank(mode, KvOwner::dense(8.try_into()?), false)?;
        assert!(!paged.has_tensor_projection());
        assert!(dense.has_tensor_projection());
        let old = paged.initial("bank", data(8, 0)?)?;
        let reference = dense.initial("bank", data(8, 0)?)?;
        let [k, v] = data(2, 100)?;
        let inputs = [("k", &k), ("v", &v), ("slots", &slots)];
        let actual = paged.invoke(
            nxrt_session::state::StateInputs::ScopedHost(&[
                ("k", k.borrow_host()?),
                ("v", v.borrow_host()?),
                ("slots", slots.borrow_host()?),
            ]),
            &[("bank", &old)],
        )?;
        let expected = dense.invoke(&inputs, &[("bank", &reference)])?;
        assert_eq!(pool.live_page_counts()?, (4 + detached, 4 - detached));
        let next = actual.state("next")?;
        let usage = nxrt_session::state::StateStorageUsage::measure([&old, next, next])?;
        assert_eq!(usage.cow_units, detached);
        // Two rows, two heads, widths one and two in FP32.
        assert_eq!(usage.cow_bytes, detached as u64 * 48);
        for (a, b) in [
            (actual.state("next")?, expected.state("next")?),
            (&old, &reference),
        ] {
            for (got, want) in a.export()?.into_iter().zip(b.export()?) {
                assert_eq!(got.shape, want.shape);
                assert_eq!(got.to_vec_f32(), want.to_vec_f32());
            }
        }
        drop((paged, old));
        assert_eq!(pool.live_page_counts()?, (4, 0));
        drop(actual);
        assert_eq!(pool.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn fixed_branch_releases_partial_writes_and_cancelled_candidates() -> anyhow::Result<()> {
    // The parent fills four pages. Only one page can detach at a time.
    let (pool, owner) = pages(5)?;
    let s = bank(None, owner, false)?;
    let original = s.initial("bank", data(8, 0)?)?;
    let root = StateSlots::start(&[("history", original)])?;
    let pin = root.pin()?;
    let branch = pin.fork();
    let version = branch.version()?;
    let mut bound = s.bind_slots(&[SlotBinding {
        slot: "history",
        input: "bank",
        successor: Some("next"),
    }])?;
    let [k, v] = data(2, 100)?;
    let mut stage = |indices: &[i64]| -> anyhow::Result<_> {
        let slots = Tensor::from_i64(&[1, 2], indices)?;
        Ok(bound.stage(
            branch.reserve(&version)?,
            &[("k", &k), ("v", &v), ("slots", &slots)],
        )?)
    };
    for (slots, reason) in [
        ([-1, 7], "repeats slot"),
        ([2, 8], "outside"),
        ([1, 2], "page"),
    ] {
        let err = stage(&slots).err().expect("invalid or over-budget write");
        assert!(format!("{err:#}").contains(reason), "{slots:?}: {err:#}");
        assert_eq!(pool.live_page_counts()?, (4, 0));
        assert_eq!(branch.version()?, version);
    }
    drop(stage(&[2, 3])?);
    assert_eq!(pool.live_page_counts()?, (4, 0));
    let slots = Tensor::from_i64(&[1, 2], &[2, 3])?;
    let feeds = [("k", &k), ("v", &v), ("slots", &slots)];
    let ticket = branch.reserve(&version)?;
    let cancel = ticket.cancellation();
    let pending = bound.stage(ticket, &feeds)?;
    assert_eq!(pool.live_page_counts()?, (5, 3));
    cancel.cancel();
    assert!(pending.publish().is_err());
    assert_eq!(pool.live_page_counts()?, (4, 0));
    let next = bound.stage(branch.reserve(&version)?, &feeds)?.publish()?;
    assert_eq!(pool.live_page_counts()?, (5, 3));
    let edited = next.state.get().get("history")?.export()?;
    assert_eq!(&edited[0].to_vec_f32()[..5], &[0., 1., 100., 101., 4.]);
    assert_eq!(root.version()?, *pin.version());
    for (got, want) in pin
        .get()
        .get("history")?
        .export()?
        .into_iter()
        .zip(data(8, 0)?)
    {
        assert_eq!(got.to_vec_f32(), want.to_vec_f32());
    }
    Ok(())
}

#[test]
fn an_observable_scatter_consumer_keeps_tensor_execution() -> anyhow::Result<()> {
    let (_, owner) = pages(8)?;
    let mut s = bank(None, owner, true)?;
    assert!(s.has_tensor_projection());
    let old = s.initial("bank", data(8, 0)?)?;
    let [k, v] = data(1, 100)?;
    let slots = Tensor::from_i64(&[1, 1], &[3])?;
    let out = s.invoke(
        &[("k", &k), ("v", &v), ("slots", &slots)],
        &[("bank", &old)],
    )?;
    assert_eq!(out.tensor("tap")?.to_vec_f32()[3], 100.);
    Ok(())
}

#[test]
fn failure_in_a_second_bank_releases_both_private_versions() -> anyhow::Result<()> {
    let (a, owner_a) = pages(5)?;
    let (b, owner_b) = pages(5)?;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [k, v] = [("k", 1), ("v", 2)].map(|(name, width)| {
        let id = g.create_named_value(name, DataType::Float32, static_shape([1, 2, 2, width]));
        g.add_input(id);
        id
    });
    let mut pair = |input: &'static str, output: &'static str, owner| {
        let start =
            g.create_named_value(format!("start_{input}"), DataType::Int64, static_shape([1]));
        g.add_input(start);
        let [(pk, nk), (pv, nv)] = [("key", 1, k), ("value", 2, v)].map(|(lane, width, step)| {
            let shape = static_shape([1, 2, 8, width]);
            let past =
                g.create_named_value(format!("{input}_{lane}"), DataType::Float32, shape.clone());
            let next = g.create_named_value(format!("{output}_{lane}"), DataType::Float32, shape);
            g.add_input(past);
            g.insert_node(Node::new(
                NodeId(0),
                "TensorScatter",
                vec![Some(past), Some(step), Some(start)],
                vec![next],
            ));
            (past, next)
        });
        (
            TensorKvBinding {
                input,
                past: [pk, pv],
                present: Some((output, [nk, nv])),
                owner,
            },
            [nk, nv],
        )
    };
    let (ba, [ak, av]) = pair("a", "next_a", owner_a);
    let (bb, [bk, bv]) = pair("b", "next_b", owner_b);
    g.set_outputs(vec![bk, av, ak, bv]);
    let s = InvocationSession::from_tensor_kv(
        g,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[ba, bb],
    )?;
    assert!(!s.has_tensor_projection());
    let root = StateSlots::start(&[
        ("a", s.initial("a", data(8, 0)?)?),
        ("b", s.initial("b", data(8, 50)?)?),
    ])?;
    let mut bound = s.bind_slots(&[
        SlotBinding {
            slot: "a",
            input: "a",
            successor: Some("next_a"),
        },
        SlotBinding {
            slot: "b",
            input: "b",
            successor: Some("next_b"),
        },
    ])?;
    let pin = root.pin()?;
    let [k, v] = data(2, 100)?;
    let second = Tensor::from_i64(&[1], &[2])?;
    let mut stage = |start: i64| -> anyhow::Result<_> {
        let first = Tensor::from_i64(&[1], &[start])?;
        Ok(bound.stage(
            root.reserve(pin.version())?,
            &[
                ("k", &k),
                ("v", &v),
                ("start_a", &first),
                ("start_b", &second),
            ],
        )?)
    };
    // Output b fits. Writing a across a page boundary must undo both.
    let err = stage(3).err().expect("second bank needs two pages");
    assert!(format!("{err:#}").contains("page"), "{err:#}");
    assert_eq!(root.version()?, *pin.version());
    for pool in [&a, &b] {
        assert_eq!(pool.live_page_counts()?, (4, 0));
    }
    let next = stage(0)?.publish()?;
    for pool in [&a, &b] {
        assert_eq!(pool.live_page_counts()?, (5, 3));
    }
    let key = |name: &str| -> anyhow::Result<_> {
        Ok(next.state.get().get(name)?.export()?[0].to_vec_f32())
    };
    assert_eq!(&key("a")?[..4], &[100., 101., 2., 3.]);
    assert_eq!(&key("b")?[..4], &[50., 51., 100., 101.]);
    Ok(())
}

fn readers(
    mode: Option<IndexedMode>,
    owner: KvOwner,
    tap: bool,
) -> anyhow::Result<InvocationSession> {
    let (g, b) = reader_graph(mode, owner, tap)?;
    open(g, b)
}

fn reader_graph(
    mode: Option<IndexedMode>,
    owner: KvOwner,
    tap: bool,
) -> anyhow::Result<(Graph, TensorKvBinding<'static>)> {
    let (mut g, b) = writer(mode, owner, tap)?;
    let n = Dim::Symbolic(g.intern_symbol("queries"));
    let q = g.create_named_value(
        "q",
        DataType::Float32,
        vec![1.into(), 4.into(), n, 1.into()],
    );
    let keep = g.create_named_value("keep", DataType::Bool, static_shape([8]));
    g.add_input(q);
    g.add_input(keep);
    let [nk, nv] = b.present.unwrap().1;
    let [pk, pv] = b.past;
    let mut read = |name: &str, k, v| {
        let out = g.create_named_value(
            name,
            DataType::Float32,
            vec![1.into(), 4.into(), n, 2.into()],
        );
        g.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), Some(keep)],
            vec![out],
        ));
        out
    };
    let old = read("old", pk, pv);
    let new = read("new", nk, nv);
    g.insert_output(0, new);
    g.add_output(old);
    Ok((g, b))
}

#[test]
fn fixed_attention_effects_observe_the_exact_old_and_new_versions() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvAlignment, KvBinding, KvOp, RecognizedKvGraph};
    let capacity = 8.try_into()?;
    for mode in [None, Some(IndexedMode::Linear), Some(IndexedMode::Circular)] {
        let (mut g, b) = reader_graph(mode, KvOwner::dense(capacity), false)?;
        let new = g.outputs()[0];
        let old = *g.outputs().last().unwrap();
        let reader = g.value(new).producer().unwrap();
        let valid = g.create_named_value("valid", DataType::Int64, static_shape([1]));
        g.add_input(valid);
        let mut node = g.node(reader).clone();
        node.extend_inputs([None, None, Some(valid)]);
        g.replace_node(reader, node);
        let binding = KvBinding {
            past: b.past,
            present: b.present.map(|(_, pair)| pair),
            capacity,
        };
        let graph = RecognizedKvGraph::new(g, &[binding]).unwrap();
        let ops = graph.plan().kv().unwrap().operations();
        let [
            KvOp::Import { state, .. },
            KvOp::Update { past, next, .. },
            reads @ ..,
        ] = ops
        else {
            panic!("missing indexed effect in {ops:?}")
        };
        assert_eq!(state, past);
        assert_ne!(past, next);
        assert_eq!(reads.len(), 2);
        for op in reads {
            let KvOp::Attention {
                state,
                alignment,
                output,
                ..
            } = op
            else {
                panic!("unexpected read {op:?}")
            };
            if *output == new {
                assert_eq!(state, next);
                assert_eq!(*alignment, KvAlignment::External(valid));
            } else {
                assert_eq!(*output, old);
                assert_eq!(state, past);
                assert_eq!(*alignment, KvAlignment::End);
            }
        }
        let split = graph.replacements().expect("whole-bank split");
        assert!(split.readers_bound_by_source);
        assert!(split.writes[0].observed);
    }
    Ok(())
}

#[test]
fn custom_mask_keeps_tensor_execution_and_the_other_reader_guard() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvBinding, KvOp, RecognizedKvGraph};
    let capacity = 8.try_into()?;
    let (mut g, b) = reader_graph(None, pages(8)?.1, false)?;
    let new = g.outputs()[0];
    let old = *g.outputs().last().unwrap();
    let reader = g.value(new).producer().unwrap();
    let mut inputs = g.node(reader).inputs().to_vec();
    let inverse = g.create_named_value("inverse", DataType::Bool, static_shape([8]));
    g.insert_node(Node::new(NodeId(0), "Not", vec![inputs[3]], vec![inverse]));
    inputs[3] = Some(inverse);
    g.set_node_inputs(reader, inputs);
    let binding = KvBinding {
        past: b.past,
        present: b.present.map(|(_, pair)| pair),
        capacity,
    };
    let graph = RecognizedKvGraph::new(g.clone(), &[binding]).unwrap();
    assert!(matches!(graph.plan().kv().unwrap().operations(), [
        KvOp::Import {state, ..}, KvOp::Update {..}, KvOp::Attention { state: read, output, .. }
    ] if state == read && *output == old));
    assert!(graph.replacements().is_none());
    let mut session = open(g, b)?;
    assert!(session.has_tensor_projection());
    let parent = session.initial("bank", data(8, 0)?)?;
    let [k, v] = data(2, 100)?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 4, 1, 1])?;
    let keep = Tensor::from_raw(DataType::Bool, vec![8], &[1, 1, 1, 1, 1, 1, 1, 0])?;
    let slots = Tensor::from_i64(&[1, 2], &[6, 7])?;
    let outputs = session.invoke(
        &[
            ("k", &k),
            ("v", &v),
            ("q", &q),
            ("keep", &keep),
            ("slots", &slots),
        ],
        &[("bank", &parent)],
    )?;
    // Only the new reader sees slot 7. The original bank averages slots 0..7.
    assert_eq!(outputs.tensor("new")?.to_vec_f32()[0], 102.);
    assert_eq!(outputs.tensor("old")?.to_vec_f32()[0], 6.);
    Ok(())
}

#[test]
fn read_both_versions_without_exporting_the_bank() -> anyhow::Result<()> {
    for (mode, slots) in [
        (None, Tensor::from_i64(&[1, 2], &[-1, 6])?),
        (Some(IndexedMode::Circular), Tensor::from_i64(&[1], &[15])?),
        (Some(IndexedMode::Linear), Tensor::from_i64(&[1], &[6])?),
    ] {
        let (pool, _) = pages(6)?;
        let counts = StoreCounts::chunks();
        let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool.clone()));
        let mut paged = readers(mode, owner, false)?;
        let mut dense = readers(mode, KvOwner::dense(8.try_into()?), false)?;
        assert!(paged.row_provider().is_some());
        assert!(!paged.has_tensor_projection());
        let old = paged.initial("bank", data(8, 0)?)?;
        let reference = dense.initial("bank", data(8, 0)?)?;
        let [k, v] = data(2, 100)?;
        let keep = Tensor::from_raw(DataType::Bool, vec![8], &[0, 0, 0, 0, 0, 0, 0, 1])?;
        for queries in [1, 3] {
            let q = Tensor::zeros(DataType::Float32, vec![1, 4, queries, 1])?;
            let inputs = [
                ("k", &k),
                ("v", &v),
                ("q", &q),
                ("slots", &slots),
                ("keep", &keep),
            ];
            let actual = paged.invoke(&inputs, &[("bank", &old)])?;
            let expected = dense.invoke(&inputs, &[("bank", &reference)])?;
            for name in ["old", "new"] {
                assert_eq!(
                    actual.tensor(name)?.to_vec_f32(),
                    expected.tensor(name)?.to_vec_f32()
                );
            }
            assert_ne!(
                actual.tensor("old")?.to_vec_f32(),
                actual.tensor("new")?.to_vec_f32()
            );
            assert_eq!(actual.state("next")?.history()?, old.history()?);
            assert!(!paged.has_tensor_projection());
        }
        assert_eq!(counts.reads(), 4);
        assert_eq!(counts.calls(), (1, 0, 0));
        assert_eq!(pool.live_page_counts()?, (4, 0));
    }
    Ok(())
}

fn mixed_banks(writer: KvOwner, reader: KvOwner) -> anyhow::Result<InvocationSession> {
    let (mut g, bank) = reader_graph(Some(IndexedMode::Linear), writer, false)?;
    let q = g
        .inputs()
        .iter()
        .copied()
        .find(|&id| g.value(id).name.as_deref() == Some("q"))
        .unwrap();
    let k = g.create_named_value("ek", DataType::Float32, static_shape([1, 2, 3, 1]));
    let v = g.create_named_value("ev", DataType::Float32, static_shape([1, 2, 3, 2]));
    g.add_input(k);
    g.add_input(v);
    let n = Dim::Symbolic(g.intern_symbol("queries"));
    let out = g.create_named_value(
        "cross",
        DataType::Float32,
        vec![1.into(), 4.into(), n, 2.into()],
    );
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![out],
    ));
    g.add_output(out);
    let encoder = TensorKvBinding {
        input: "encoder",
        past: [k, v],
        present: None,
        owner: reader,
    };
    InvocationSession::from_tensor_kv(
        g,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[encoder, bank],
    )
    .map_err(Into::into)
}

#[test]
fn fixed_write_and_independent_read_share_one_atomic_invocation() -> anyhow::Result<()> {
    let (pool, _) = pages(5)?;
    let (source, _) = pages(2)?;
    let writes = StoreCounts::chunks();
    let reads = StoreCounts::without_replacements();
    let session = mixed_banks(
        KvOwner::with_store(8.try_into()?, writes.observe(pool.clone())),
        KvOwner::with_store(3.try_into()?, reads.observe(source.clone())),
    )?;
    assert!(session.row_provider().is_some());
    assert!(!session.has_tensor_projection());
    let slots = StateSlots::start(&[
        ("history", session.initial("bank", data(8, 0)?)?),
        ("source", session.initial("encoder", data(3, 200)?)?),
    ])?;
    let pin = slots.pin()?;
    let mut bound = session.bind_slots(&[
        SlotBinding {
            slot: "history",
            input: "bank",
            successor: Some("next"),
        },
        SlotBinding {
            slot: "source",
            input: "encoder",
            successor: None,
        },
    ])?;
    let [k, v] = data(2, 100)?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 4, 1, 1])?;
    let keep = Tensor::from_raw(DataType::Bool, vec![8], &[0, 0, 0, 0, 0, 0, 0, 1])?;
    let start = Tensor::from_i64(&[1], &[6])?;
    let inputs = [
        ("k", &k),
        ("v", &v),
        ("q", &q),
        ("slots", &start),
        ("keep", &keep),
    ];
    reads.fail_on_read(1);
    let err = bound
        .stage(slots.reserve(pin.version())?, &inputs)
        .err()
        .expect("reader fault");
    assert!(
        format!("{err:#}").contains("injected failure after read 1"),
        "{err:#}"
    );
    assert_eq!(slots.version()?, *pin.version());
    assert_eq!(writes.replacements(), 1);
    assert_eq!(pool.live_page_counts()?, (4, 0));
    let result = bound
        .stage(slots.reserve(pin.version())?, &inputs)?
        .publish()?;
    let context = |name: &str| result.outputs[name].as_tensor().unwrap().to_vec_f32();
    assert_eq!(context("old")[0], 14.);
    assert_eq!(context("new")[0], 102.);
    assert_eq!(
        context("cross"),
        [202., 203., 202., 203., 208., 209., 208., 209.]
    );
    assert_eq!(pool.live_page_counts()?, (5, 3));
    assert_eq!(reads.reads(), 2);
    assert_eq!(reads.replacements(), 0);
    assert_eq!(writes.replacements(), 2);
    for counts in [reads, writes] {
        assert_eq!(counts.calls(), (1, 0, 0));
    }
    Ok(())
}

#[test]
fn mixed_banks_require_every_read_and_only_the_actual_write() -> anyhow::Result<()> {
    let (pool, writer) = pages(5)?;
    let reader = KvOwner::with_store(3.try_into()?, Arc::new(pool.clone()));
    let declined = KvOwner::with_store(
        8.try_into()?,
        StoreCounts::without_replacements().observe(pool),
    );
    for session in [
        mixed_banks(writer, KvOwner::dense(3.try_into()?))?,
        mixed_banks(declined, reader)?,
    ] {
        assert!(session.has_tensor_projection());
        assert!(session.row_provider().is_none());
    }
    Ok(())
}

#[test]
fn attention_does_not_hide_a_second_bank_consumer() -> anyhow::Result<()> {
    let (_, owner) = pages(8)?;
    let s = readers(None, owner, true)?;
    assert!(s.row_provider().is_none());
    assert!(s.has_tensor_projection());
    Ok(())
}

#[test]
fn failure_after_dispatch_discards_the_private_bank_without_replay() -> anyhow::Result<()> {
    let (pool, _) = pages(5)?;
    let counts = StoreCounts::chunks();
    counts.fail_on_read(2);
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool.clone()));
    let session = readers(None, owner, false)?;
    let parent = session.initial("bank", data(8, 0)?)?;
    let slots = StateSlots::start(&[("history", parent)])?;
    let pin = slots.pin()?;
    let mut bound = session.bind_slots(&[SlotBinding {
        slot: "history",
        input: "bank",
        successor: Some("next"),
    }])?;
    let [k, v] = data(2, 100)?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 4, 1, 1])?;
    let keep = Tensor::from_raw(DataType::Bool, vec![8], &[0, 0, 0, 0, 0, 0, 0, 1])?;
    let map = Tensor::from_i64(&[1, 2], &[6, 7])?;
    let inputs = [
        ("k", &k),
        ("v", &v),
        ("q", &q),
        ("slots", &map),
        ("keep", &keep),
    ];
    let err = bound
        .stage(slots.reserve(pin.version())?, &inputs)
        .err()
        .expect("reader fault");
    assert!(
        format!("{err:#}").contains("injected failure after read 2"),
        "{err:#}"
    );
    assert_eq!(slots.version()?, *pin.version());
    assert_eq!(pool.live_page_counts()?, (4, 0));
    assert_eq!(counts.replacements(), 1);
    assert_eq!(counts.calls(), (1, 0, 0));
    let result = bound
        .stage(slots.reserve(pin.version())?, &inputs)?
        .publish()?;
    assert_eq!(
        result.outputs["old"].as_tensor().unwrap().to_vec_f32()[0],
        14.
    );
    assert_eq!(
        result.outputs["new"].as_tensor().unwrap().to_vec_f32()[0],
        102.
    );
    assert_eq!(pool.live_page_counts()?, (5, 3));
    assert_eq!(counts.replacements(), 2);
    assert_eq!(counts.reads(), 4);
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn unsupported_read_width_falls_back_before_writes_then_resumes_rows() -> anyhow::Result<()> {
    let (pool, _) = pages(8)?;
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool.clone()));
    let mut s = readers(None, owner, false)?;
    let parent = s.initial("bank", data(8, 0)?)?;
    assert!(!s.has_tensor_projection());
    let [k, v] = data(2, 100)?;
    let keep = Tensor::from_raw(DataType::Bool, vec![8], &[0, 0, 0, 0, 0, 0, 0, 1])?;
    let map = Tensor::from_i64(&[1, 2], &[6, 7])?;
    for queries in [3, 1] {
        let q = Tensor::zeros(DataType::Float32, vec![1, 4, queries, 1])?;
        let inputs = [
            ("k", &k),
            ("v", &v),
            ("q", &q),
            ("slots", &map),
            ("keep", &keep),
        ];
        let result = s.invoke(&inputs, &[("bank", &parent)])?;
        assert_eq!(result.tensor("new")?.to_vec_f32()[0], 102.);
        assert_eq!(result.tensor("old")?.to_vec_f32()[0], 14.);
        assert!(s.has_tensor_projection());
        assert_eq!(counts.replacements(), usize::from(queries == 1));
        assert_eq!(counts.calls(), (2, 1, 0));
        assert_eq!(counts.reads(), if queries == 1 { 2 } else { 0 });
    }
    Ok(())
}

fn with_length(owner: KvOwner, causal: bool) -> anyhow::Result<InvocationSession> {
    let (mut g, b) = reader_graph(Some(IndexedMode::Linear), owner, false)?;
    let end = g.create_named_value("valid", DataType::Int64, static_shape([1]));
    g.add_input(end);
    let new = g.value(g.outputs()[0]).producer().unwrap();
    let mut reader = g.node(new).clone();
    reader.extend_inputs([None, None, Some(end)]);
    if causal {
        reader
            .attributes
            .insert("is_causal".into(), nxrt_ir::Attribute::Int(1));
        reader
            .attributes
            .insert("left_window_size".into(), nxrt_ir::Attribute::Int(2));
    }
    g.replace_node(new, reader);
    open(g, b)
}

#[test]
fn caller_supplied_prefix_is_not_a_full_physical_read() -> anyhow::Result<()> {
    let (_, owner) = pages(8)?;
    let mut session = with_length(owner, false)?;
    assert!(session.row_provider().is_some());
    assert!(!session.has_tensor_projection());
    let old = session.initial("bank", data(8, 0)?)?;
    let [k, v] = data(2, 100)?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 4, 1, 1])?;
    let keep = Tensor::from_raw(DataType::Bool, vec![8], &[1, 0, 0, 0, 0, 0, 0, 1])?;
    let start = Tensor::from_i64(&[1], &[6])?;
    let valid = Tensor::from_i64(&[1], &[7])?;
    let outputs = session.invoke(
        &[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("slots", &start),
            ("keep", &keep),
            ("valid", &valid),
        ],
        &[("bank", &old)],
    )?;
    // Only the new reader excludes slot 7, even though it was just written.
    assert_eq!(outputs.tensor("new")?.to_vec_f32()[0], 0.);
    assert_eq!(outputs.tensor("old")?.to_vec_f32()[0], 7.);
    Ok(())
}

#[test]
fn prefix_windows_intersect_physical_holes_without_export_or_truncation() -> anyhow::Result<()> {
    let (pool, _) = pages(8)?;
    let counts = StoreCounts::chunks();
    let mut paged = with_length(
        KvOwner::with_store(8.try_into()?, counts.observe(pool.clone())),
        true,
    )?;
    let mut dense = with_length(KvOwner::dense(8.try_into()?), true)?;
    assert!(paged.row_provider().is_some());
    assert!(dense.has_tensor_projection());
    let old = paged.initial("bank", data(8, 0)?)?;
    let reference = dense.initial("bank", data(8, 0)?)?;
    let [k, v] = data(2, 100)?;
    let keep = Tensor::from_raw(DataType::Bool, vec![8], &[1, 0, 1, 1, 0, 1, 1, 1])?;
    let start = Tensor::from_i64(&[1], &[6])?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 4, 3, 1])?;
    // Bad frontiers are binding failures even when the reader would run
    // as tensors. Reject before export, replacement or lazy fallback.
    for n in [-1, 9] {
        let valid = Tensor::from_i64(&[1], &[n])?;
        let feeds = [
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("slots", &start),
            ("keep", &keep),
            ("valid", &valid),
        ];
        for (session, bank) in [(&mut paged, &old), (&mut dense, &reference)] {
            let err = session
                .invoke(&feeds, &[("bank", bank)])
                .err()
                .expect("invalid prefix");
            assert!(err.to_string().contains("nonpad_kv_seqlen"), "{err}");
        }
        assert!(!paged.has_tensor_projection());
        assert_eq!(counts.calls(), (1, 0, 0));
        assert_eq!((counts.reads(), counts.replacements()), (0, 0));
    }
    for n in [0, 1, 3, 7, 8, 4] {
        let valid = Tensor::from_i64(&[1], &[n])?;
        let feeds = [
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("slots", &start),
            ("keep", &keep),
            ("valid", &valid),
        ];
        let actual = paged.invoke(&feeds, &[("bank", &old)])?;
        let expected = dense.invoke(&feeds, &[("bank", &reference)])?;
        for name in ["new", "old"] {
            assert_eq!(
                actual.tensor(name)?.to_vec_f32(),
                expected.tensor(name)?.to_vec_f32(),
                "{name} length {n}"
            );
        }
        assert_eq!(actual.state("next")?.history()?, old.history()?);
        assert!(!paged.has_tensor_projection());
    }
    assert_eq!(counts.reads(), 12);
    assert_eq!(counts.calls(), (1, 0, 0));
    assert_eq!(pool.live_page_counts()?, (4, 0));
    Ok(())
}

#[test]
fn public_history_keeps_indexed_writes_on_pages() -> anyhow::Result<()> {
    let (pool, owner) = pages(5)?;
    let (mut g, mut b) = writer(None, owner, false)?;
    expose(&mut g, &mut b, 1, "public_value");
    let mut session = open(g, b)?;
    let old = session.initial("bank", data(8, 0)?)?;
    let [k, v] = data(1, 100)?;
    let slots = Tensor::from_i64(&[1, 1], &[3])?;
    let out = session.invoke(
        &[("k", &k), ("v", &v), ("slots", &slots)],
        &[("bank", &old)],
    )?;
    assert!(!session.has_tensor_projection());
    assert_eq!(pool.live_page_counts()?, (5, 3));
    let [keys, values] = out.state("next")?.export()?;
    assert_eq!(keys.to_vec_f32()[3], 100.);
    assert_eq!(&values.to_vec_f32()[6..8], &[100., 101.]);
    assert_eq!(old.export()?[0].to_vec_f32()[3], 3.);
    Ok(())
}

fn appender(owner: &KvOwner) -> anyhow::Result<InvocationSession> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let rows = g.symbol("rows")?;
    let mut step = |name, width: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), 2.into(), rows, width.into()],
        )
    };
    let k = step("k", 1)?;
    let v = step("v", 2)?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    g.kv_state_output("next", &next)?;
    session(g.finish()?, cpu()?, owner)
}

#[test]
fn bank_admission_rejects_short_histories_before_import_or_migration() -> anyhow::Result<()> {
    let (pool, owner) = pages(8)?;
    let source = appender(&KvOwner::dense(8.try_into()?))?.shared_state_input("kv_tensor_0")?;
    let short = source.initial("source", data(7, 0)?)?;
    let h = short.history()?;
    let full = source.initial("source", data(8, 0)?)?;
    for mode in [None, Some(IndexedMode::Linear), Some(IndexedMode::Circular)] {
        let s = bank(mode, owner.clone(), false)?;
        let input = s.shared_state_input("bank")?;
        let err = s
            .initial("bank", data(7, 0)?)
            .err()
            .expect("cannot seed a partial bank");
        assert!(err.to_string().contains("full bank of 8 rows"), "{err}");
        assert!(input.plan_migration(&short).is_err());
        assert!(input.check_exact_kv_import(h).is_err());
        assert!(input.kv_row_import_footprint(h).is_err());
        let mut bytes = &[7u8][..];
        let allocator = nxrt_session::HostTensorAllocator::standalone();
        assert!(input.read_kv_rows(h, &allocator, &mut bytes).is_err());
        assert_eq!(bytes, &[7]);
        assert_eq!(pool.live_page_counts()?, (0, 0));
        let received = input.plan_migration(&full)?.unwrap().stage(&allocator)?;
        input.validate(&received)?;
        assert_eq!(received.history()?, full.history()?);
        assert_eq!(pool.live_page_counts()?, (4, 0));
    }
    Ok(())
}

#[test]
fn bank_admission_keeps_entrypoint_specific_constraints() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvBinding, recognize_kv};
    let owner = KvOwner::dense(8.try_into()?);
    // An old-version reader must not weaken a writer's full-bank precondition.
    let (g, b) = reader_graph(None, owner.clone(), false)?;
    let plan = recognize_kv(
        &g,
        &[KvBinding {
            past: b.past,
            present: Some(b.present.unwrap().1),
            capacity: owner.capacity(),
        }],
    )
    .unwrap();
    let key = b.past[0];
    let fixed = open(g, b)?.shared_state_input("bank")?;
    assert_eq!(plan.requirements(key), Some(fixed.kv_requirements()?));
    assert_eq!(
        fixed.kv_requirements()?.rows,
        nxrt_ir::state::KvInputRows::Full(owner.capacity())
    );
    assert_eq!(
        fixed.kv_requirements()?.empty_history(),
        Err(KvEmptyError::NeedsFullBank(owner.capacity()))
    );
    let other =
        bank(Some(IndexedMode::Linear), owner.clone(), false)?.shared_state_input("bank")?;
    let append = appender(&owner)?.shared_state_input("kv_tensor_0")?;
    let short = append.initial("bank", data(7, 0)?)?;
    let full = append.initial("bank", data(8, 0)?)?;
    assert!(fixed.validate(&short).is_err());
    assert!(fixed.plan_migration(&short).is_err());
    let fixed_pair = fixed.clone().intersect(other)?;
    assert!(fixed_pair.validate(&short).is_err());
    fixed_pair.validate(&full)?;
    for shared in [
        append.clone().intersect(fixed.clone())?,
        fixed.intersect(append)?,
    ] {
        assert_eq!(shared.empty()?.history()?.length, 0);
        shared.validate(&short)?;
        shared.validate(&full)?;
    }
    Ok(())
}

#[test]
fn bank_admission_hands_a_complete_append_to_an_indexed_writer() -> anyhow::Result<()> {
    let (pool, owner) = pages(5)?;
    let mut producer = appender(&owner)?;
    let mut consumer = bank(None, owner, false)?;
    let input = consumer.shared_state_input("bank")?;
    let shared = producer
        .shared_state_input("kv_tensor_0")?
        .intersect(input.clone())?;
    let empty = shared.empty()?;
    let [k, v] = data(8, 0)?;
    let produced = producer.invoke(&[("k", &k), ("v", &v)], &[("kv_tensor_0", &empty)])?;
    let bank = produced.state("next")?.clone();
    drop(producer);
    input.validate(&bank)?;
    assert_eq!(pool.live_page_counts()?, (4, 0));

    let [k, v] = data(1, 100)?;
    let slots = Tensor::from_i64(&[1, 1], &[3])?;
    let out = consumer.invoke(
        &[("k", &k), ("v", &v), ("slots", &slots)],
        &[("bank", &bank)],
    )?;
    let updated = out.state("next")?;
    assert_eq!(updated.history()?.length, 8);
    assert_eq!(pool.live_page_counts()?, (5, 3));
    assert_eq!(updated.export()?[0].to_vec_f32()[3], 100.);
    assert_eq!(bank.export()?[0].to_vec_f32()[3], 3.);
    Ok(())
}
