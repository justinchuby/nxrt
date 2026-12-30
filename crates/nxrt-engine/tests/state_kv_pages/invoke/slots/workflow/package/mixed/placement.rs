//! Placement forecasts use synthetic timings and actual package transfers.
use super::*;
use nxrt_engine::managed::{SwitchBudget, SwitchEstimate};

fn open(archive: &Path, owner: KvOwner) -> anyhow::Result<ManagedWorkflow> {
    let mut opts = options(Arc::default())?;
    opts.owners.insert("history".into(), owner.into());
    ManagedWorkflow::open_package(archive, None, opts)
}

#[test]
fn placement_weighs_the_live_cut_and_commits_only_a_verified_switch() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let archive = dir.path().join("placement.nxrtpackage");
    pack_resumable(tempfile::tempdir()?.path(), &archive)?;
    let pages = pool(8)?;
    let mut source = open(
        &archive,
        KvOwner::with_store(16.try_into()?, Arc::new(pages.clone())),
    )?;
    let mut dense = open(&archive, KvOwner::dense(16.try_into()?))?;
    let mut oracle = open(&archive, KvOwner::dense(16.try_into()?))?;
    let (bank, ledger) = contiguous(16, 256);
    let mut target = open(&archive, bank.owner())?;
    let seed = |p: &mut ManagedWorkflow| -> anyhow::Result<_> {
        let mut state = p.start(&[("carry", p.initial_fields("carry", initial()?)?)])?;
        p.run_tensors(&mut state, feeds([1., 2.])?)?;
        Ok(state)
    };
    let mut state = seed(&mut source)?;
    let mut reference = seed(&mut oracle)?;
    // Synthetic timings. The copy and staging sizes come from the actual plan.
    let mut budget = SwitchBudget {
        turns: 1.try_into()?,
        current_turn_ns: 100.try_into()?,
        min_savings_ns: 4,
        host_headroom: 280,
    };
    let estimate = SwitchEstimate {
        turn_ns: 60.try_into()?,
        setup_ns: 0,
        copy_bytes_per_second: 1_000_000_000.try_into()?,
        execution_host_bytes: 0,
    };
    let mut plan = source.placement(&mut state, budget)?;
    let short = plan.consider("bank", &mut target, estimate)?;
    assert_eq!((short.copy_bytes, short.savings_ns), (40, 0));
    assert_eq!(short.retained_bytes, 280); // 256-byte bank, carry and retained output.
    assert!(plan.selected().is_none());
    let x = [3., 4.];
    let (selected, _) = plan.run(feeds(x)?, GenerationControl::new())?;
    assert!(selected.is_none());
    assert_eq!(ledger.used(Tier::Host), 0);
    oracle.run_tensors(&mut reference, feeds(x)?)?;
    compare_mixed_cut(&state, &reference, 2)?;
    let pin = source.checkpoint(&state)?;
    let live = pages.live_page_counts()?;

    budget.turns = 4.try_into()?;
    let limited = SwitchBudget {
        host_headroom: 279,
        ..budget
    };
    let mut plan = source.placement(&mut state, limited)?;
    let refused = plan.consider("bank", &mut target, estimate)?;
    assert_eq!((refused.copy_bytes, refused.peak_host_bytes), (56, 280));
    assert!(refused.savings_ns > 0 && !refused.eligible);
    assert!(plan.selected().is_none());
    drop(plan);

    // A favorable forecast cannot override the actual storage grant.
    let (tight, _) = contiguous(16, 255);
    let mut blocked = open(&archive, tight.owner())?;
    let mut plan = source.placement(&mut state, budget)?;
    assert!(plan.consider("tight", &mut blocked, estimate)?.eligible);
    let next = [-4., 6.];
    assert!(plan.run(feeds(next)?, GenerationControl::new()).is_err());
    compare_mixed_cut(&state, &reference, 2)?;
    assert_eq!(pages.live_page_counts()?, live);

    let mut plan = source.placement(&mut state, budget)?;
    let slower = SwitchEstimate {
        setup_ns: 20,
        ..estimate
    };
    assert!(plan.consider("dense", &mut dense, slower)?.eligible);
    let best = plan.consider("bank", &mut target, estimate)?;
    assert_eq!((best.conversion_ns, best.savings_ns), (56, 104));
    assert_eq!(plan.selected(), Some((&"bank", best)));
    assert_eq!(ledger.used(Tier::Host), 0);
    let (chosen, got) = plan.run(feeds(next)?, GenerationControl::new())?;
    assert_eq!(chosen, Some("bank"));
    assert_eq!(ledger.used(Tier::Host), 256);
    let want = oracle.run_tensors(&mut reference, feeds(next)?)?;
    close(
        &got["result"].to_vec_f32()?,
        want["result"].to_vec_f32()?.try_into().unwrap(),
    );
    compare_mixed_cut(&state, &reference, 3)?;
    assert!(source.fork(&state).is_err());
    drop(target.fork(&state)?);
    assert_eq!(pages.live_page_counts()?, live);
    drop(pin);
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn placement_prices_padding_and_shared_storage() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let archive = dir.path().join("cost.nxrtpackage");
    pack_resumable(tempfile::tempdir()?.path(), &archive)?;
    let owner = KvOwner::dense(16.try_into()?);
    let mut source = open(&archive, owner.clone())?;
    let mut shared = open(&archive, owner)?;
    let mut dense = open(&archive, KvOwner::dense(16.try_into()?))?;
    let pages = pool(8)?;
    let mut paged = open(
        &archive,
        KvOwner::with_store(16.try_into()?, Arc::new(pages.clone())),
    )?;
    let mut state = source.start(&[("carry", source.initial_fields("carry", initial()?)?)])?;
    let (bank, ledger) = contiguous(16, 256);
    let target = open(&archive, bank.owner())?;
    // Empty KV moves no rows but a contiguous receiver needs the whole bank.
    let empty = target.plan_resume(&mut state, u64::MAX)?;
    assert_eq!(
        empty.host_footprint()?.retained_bytes,
        empty.host_copy_bytes() + 256
    );
    drop(empty);
    assert_eq!(ledger.used(Tier::Host), 0);
    source.run_tensors(&mut state, feeds([1., 2.])?)?;

    let budget = SwitchBudget {
        turns: 4.try_into()?,
        current_turn_ns: 100.try_into()?,
        min_savings_ns: 0,
        host_headroom: 48,
    };
    let estimate = SwitchEstimate {
        turn_ns: 60.try_into()?,
        setup_ns: 0,
        copy_bytes_per_second: 1_000_000_000.try_into()?,
        execution_host_bytes: 8,
    };
    let mut plan = source.placement(&mut state, budget)?;
    let first = plan.consider("dense", &mut dense, estimate)?;
    let padded = plan.consider("paged", &mut paged, estimate)?;
    assert_eq!(
        (
            first.copy_bytes,
            first.retained_bytes,
            first.peak_host_bytes
        ),
        (40, 40, 48)
    );
    assert_eq!(
        (
            padded.copy_bytes,
            padded.retained_bytes,
            padded.peak_host_bytes
        ),
        (40, 56, 64)
    );
    assert_eq!(first.conversion_ns, padded.conversion_ns);
    assert!(first.eligible && !padded.eligible);
    assert_eq!(plan.selected(), Some((&"dense", first)));
    let reused = plan.consider("shared", &mut shared, estimate)?;
    assert_eq!(
        (
            reused.copy_bytes,
            reused.retained_bytes,
            reused.peak_host_bytes
        ),
        (24, 24, 32)
    );
    assert_eq!(plan.selected(), Some((&"shared", reused)));
    drop(plan);
    assert_eq!(pages.live_page_counts()?, (0, 0));
    assert_eq!(state.turn(), 1);

    // Execute the two-store choice from WORKFLOW_CHECKPOINTS.md.
    let inputs = feeds([3., 4.])?;
    let mut plan = source.placement(&mut state, budget)?;
    let first = plan.consider("dense", &mut dense, estimate)?;
    let padded = plan.consider("paged", &mut paged, estimate)?;
    assert!(first.eligible && !padded.eligible);
    let (chosen, outputs) = plan.run(inputs, GenerationControl::new())?;
    assert_eq!(chosen, Some("dense"));
    assert!(outputs.contains_key("result"));
    assert_eq!(state.turn(), 2);
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn placement_rechecks_live_append_cost_when_a_sibling_moves() -> anyhow::Result<()> {
    use nxrt_engine::managed::SwitchWorkload;
    let dir = tempfile::tempdir()?;
    let archive = dir.path().join("tails.nxrtpackage");
    pack_resumable(tempfile::tempdir()?.path(), &archive)?;
    let budget = SwitchBudget {
        turns: 4.try_into()?,
        current_turn_ns: 100.try_into()?,
        min_savings_ns: 0,
        host_headroom: 64,
    };
    let estimate = SwitchEstimate {
        turn_ns: 60.try_into()?,
        setup_ns: 0,
        copy_bytes_per_second: 1_000_000_000.try_into()?,
        execution_host_bytes: 8,
    };
    let one = std::num::NonZeroUsize::MIN;
    let workload = SwitchWorkload {
        budget,
        kv_appends: &[("history", one)],
    };
    for paged in [true, false] {
        let (bank, _ledger) = contiguous(16, 512);
        let owner = if paged {
            KvOwner::with_store(16.try_into()?, Arc::new(pool(8)?))
        } else {
            bank.owner()
        };
        let mut source = open(&archive, owner.clone())?;
        let mut target = open(&archive, owner.clone())?;
        let mut peer = open(&archive, owner)?;
        let mut fresh = open(
            &archive,
            KvOwner::with_store(16.try_into()?, Arc::new(pool(8)?)),
        )?;
        let mut dense = open(&archive, KvOwner::dense(16.try_into()?))?;
        let mut state = source.start(&[("carry", source.initial_fields("carry", initial()?)?)])?;
        source.run_tensors(&mut state, feeds([1., 2.])?)?;
        let mut sibling = source.fork(&state)?;
        peer.plan_resume(&mut sibling, u64::MAX)?.install()?;

        for slots in [
            vec![("missing", one)],
            vec![("carry", one)],
            vec![("history", one), ("history", one)],
            vec![("history", usize::MAX.try_into()?)],
        ] {
            let mut invalid = source.placement(
                &mut state,
                SwitchWorkload {
                    budget,
                    kv_appends: &slots,
                },
            )?;
            let err = invalid.consider("bad", &mut target, estimate).unwrap_err();
            assert!(format!("{err:#}").contains(slots[0].0), "{err:#}");
            assert!(invalid.selected().is_none());
        }

        let mut plan = source.placement(&mut state, workload)?;
        let reused = plan.consider("shared", &mut target, estimate)?;
        assert!(reused.eligible);
        assert_eq!(reused.write_bytes, 0);
        // Same source cut and owner. A different session consumes the tail.
        peer.run_tensors(&mut sibling, feeds([7., 8.])?)?;
        let x = [3., 4.];
        let err = plan
            .run(feeds(x)?, GenerationControl::new())
            .err()
            .expect("stale append");
        let message = format!("{err:#}");
        assert!(
            message.contains("KV append") && message.contains("history"),
            "{message}"
        );
        assert_eq!(state.turn(), 1);
        assert_eq!(state.export_kv("history")?[1].to_vec_f32(), [1., 2.]);
        let mut plan = source.placement(&mut state, workload)?;
        let shared = plan.consider("shared", &mut target, estimate)?;
        assert_eq!(shared.write_bytes, if paged { 32 } else { 256 });
        assert_eq!(shared.eligible, paged);
        if paged {
            assert_eq!(plan.kv_appends().next().unwrap().2.cow_bytes, 32);
        }
        let plain = plan.consider("dense", &mut dense, estimate)?;
        assert_eq!((plain.write_bytes, plain.peak_host_bytes), (32, 80));
        assert!(!plain.eligible);
        let new = plan.consider("fresh", &mut fresh, estimate)?;
        assert_eq!((new.write_bytes, new.peak_host_bytes), (0, 64));
        assert!(new.eligible);
        let (selected, outputs) = plan.run(feeds(x)?, GenerationControl::new())?;
        assert_eq!(selected, Some(if paged { "shared" } else { "fresh" }));
        close(&outputs["result"].to_vec_f32()?, second(x));
        assert_eq!(state.turn(), 2);
        assert_eq!(
            sibling.export_kv("history")?[1].to_vec_f32(),
            [1., 2., 7., 8.]
        );
    }
    Ok(())
}

#[test]
fn placement_rechecks_staging_before_import() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let archive = dir.path().join("quote.nxrtpackage");
    pack_resumable(tempfile::tempdir()?.path(), &archive)?;
    let mut source = open(
        &archive,
        KvOwner::with_store(16.try_into()?, Arc::new(pool(8)?)),
    )?;
    let store = Arc::new(ChangingStore::new(pool(8)?));
    let mut target = open(&archive, KvOwner::with_store(16.try_into()?, store.clone()))?;
    let mut state = source.start(&[("carry", source.initial_fields("carry", initial()?)?)])?;
    for row in [[1., 2.], [3., 4.]] {
        source.run_tensors(&mut state, feeds(row)?)?;
    }
    let budget = SwitchBudget {
        turns: 4.try_into()?,
        current_turn_ns: 100.try_into()?,
        min_savings_ns: 0,
        host_headroom: 72,
    };
    let estimate = SwitchEstimate {
        turn_ns: 60.try_into()?,
        setup_ns: 0,
        copy_bytes_per_second: 1_000_000_000.try_into()?,
        execution_host_bytes: 0,
    };
    let mut plan = source.placement(&mut state, budget)?;
    let quote = plan.consider((), &mut target, estimate)?;
    assert_eq!(quote.retained_bytes, 56);
    store.grown.store(true, Ordering::Relaxed);
    let next = [-4., 6.];
    let err = plan
        .run(feeds(next)?, GenerationControl::new())
        .err()
        .expect("another page is required");
    assert!(err.to_string().contains("destination storage"), "{err:#}");
    assert_eq!(state.turn(), 2);
    assert_eq!(store.pool.live_page_counts()?, (0, 0));

    store.grown.store(false, Ordering::Relaxed);
    let mut plan = source.placement(&mut state, budget)?;
    let quote = plan.consider((), &mut target, estimate)?;
    assert_eq!((quote.staging_bytes, quote.peak_host_bytes), (16, 72));
    assert!(quote.eligible);
    store.block_rows.store(0, Ordering::Relaxed);
    let err = plan
        .run(feeds(next)?, GenerationControl::new())
        .err()
        .expect("pair needs 32 staging bytes");
    assert!(err.to_string().contains("KV staging"), "{err:#}");
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    assert_eq!(state.turn(), 2);
    // Switching from a pair to two one-row blocks would fit the old
    // bounds but invalidates the route used to price this candidate.
    let budget = SwitchBudget {
        host_headroom: 88,
        ..budget
    };
    let mut plan = source.placement(&mut state, budget)?;
    assert!(plan.consider((), &mut target, estimate)?.eligible);
    store.block_rows.store(1, Ordering::Relaxed);
    let err = plan
        .run(feeds(next)?, GenerationControl::new())
        .err()
        .expect("stale route");
    assert!(
        err.to_string()
            .contains("route changed for slot \"history\""),
        "{err:#}"
    );
    assert_eq!(state.turn(), 2);
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    assert_eq!(store.imports.load(Ordering::Relaxed), 0);
    let mut late = source.placement(&mut state, budget)?;
    assert!(late.consider((), &mut target, estimate)?.eligible);
    store.grow_after_forecast.store(true, Ordering::Relaxed);
    let err = late
        .run(feeds(next)?, GenerationControl::new())
        .err()
        .expect("growth between admission and import");
    assert!(format!("{err:#}").contains("replan"), "{err:#}");
    assert_eq!(store.imports.load(Ordering::Relaxed), 0);
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    assert_eq!(state.turn(), 2);
    store.grown.store(false, Ordering::Relaxed);
    let mut retry = source.placement(&mut state, budget)?;
    assert!(retry.consider((), &mut target, estimate)?.eligible);
    assert_eq!(
        retry.run(feeds(next)?, GenerationControl::new())?.0,
        Some(())
    );
    assert_eq!(store.imports.load(Ordering::Relaxed), 1);
    assert_eq!(state.turn(), 3);
    Ok(())
}
