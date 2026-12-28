use super::*;
use nxrt_engine::native_decode::{PagedHistory, PagedKvStore};
use nxrt_session::state::{StateConflict, StateHandle, WriteOutcome, WriteTicket};

pub(super) fn program() -> anyhow::Result<StateProgram<KvRowRegion>> {
    let graph = fixture()?;
    let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 16)).unwrap();
    Ok(
        StateProgram::select(proof, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    )
}

fn cache(pages: usize) -> PagedKvCache {
    PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 4,
            dtype: KvDType::F32,
        },
        pages,
    )
}

fn reserve(handle: &StateHandle<PagedHistory>) -> WriteTicket<PagedHistory> {
    handle.reserve(&handle.version().unwrap()).unwrap()
}

fn inputs(value: &[f32; 2]) -> [(&str, &[f32]); 4] {
    [
        ("q", &[0.; 4]),
        ("q2", &[0.; 4]),
        ("k", &[1., 2.]),
        ("v", value),
    ]
}

#[test]
fn exact_store_rejects_mixed_precision_before_sharing() -> anyhow::Result<()> {
    use nxrt_kv::{KvQuantConfig, LayerTensorConfig};
    for (key, value) in [
        (KvDType::F32, KvDType::Fp8E4M3FnUnit),
        (KvDType::Fp8E4M3Fn, KvDType::F32),
        (KvDType::BF16, KvDType::F16),
    ] {
        let cache = PagedKvCache::new_with_layer_quant_config(
            4,
            vec![LayerTensorConfig::new(1, 2)],
            KvQuantConfig::paired(key, value, 1),
            2,
        )?;
        let Err(error) = PagedKvStore::new(cache) else {
            anyhow::bail!("accepted key {key:?} and value {value:?} for exact FP32 state")
        };
        let message = error.to_string();
        for detail in [
            "layer 0",
            &format!("key: {key:?}"),
            &format!("value: {value:?}"),
            "FP32 pool",
        ] {
            assert!(message.contains(detail), "{message}");
        }
    }
    Ok(())
}

#[test]
fn sibling_programs_branch_from_one_page_and_retry_cancelled_stages() -> anyhow::Result<()> {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<StateHandle<PagedHistory>>();
    let store = PagedKvStore::new(cache(8))?;
    let a = store.bind(program()?);
    // The successor from a tensor-proven session remains usable by a
    // native graph after dropping its producer.
    let (graph, binding) = native::reload()?;
    let region = KvRowRegion::native(&graph, binding).unwrap().unwrap();
    let b = store.bind(
        StateProgram::select(region, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    );
    let head = store.start()?;
    for _ in 0..4 {
        a.stage(reserve(&head), KvRowInputs::unmasked(&inputs(&[1., 2.])))?
            .publish()?;
    }
    let prefix = head.pin()?;
    drop(a);
    let fork = prefix.fork();
    assert_eq!(store.live_page_counts()?, (1, 0));
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let late = b.stage(ticket, KvRowInputs::unmasked(&inputs(&[8., 9.])))?;
    assert_eq!(prefix.get().rows(), 4);
    assert_eq!(store.live_page_counts()?, (2, 1));
    let child = b.stage(reserve(&fork), KvRowInputs::unmasked(&inputs(&[6., 7.])))?;
    assert_eq!(child.contexts().len(), 2);
    assert_eq!(store.live_page_counts()?, (3, 1));
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = b.stage(reserve(&head), KvRowInputs::unmasked(&inputs(&[11., 12.])))?;
    assert_eq!(store.live_page_counts()?, (4, 1));
    assert!(matches!(late.publish(), Err(StateConflict::Cancelled)));
    assert_eq!(store.live_page_counts()?, (3, 1));
    let result = retry.publish()?;
    let sibling = child.publish()?;
    assert_eq!(result.bytes_read, 2 * 2 * 5 * 2 * 2 * 4);
    for (x, want) in result.contexts[0].iter().zip([3., 4., 3., 4.]) {
        assert!((x - want).abs() < 1e-5);
    }
    assert_eq!(
        &result.state.get().export()?.layers[0].value[8..],
        &[11., 12.]
    );
    assert_eq!(
        &sibling.state.get().export()?.layers[0].value[8..],
        &[6., 7.]
    );
    assert!(matches!(
        head.reserve(prefix.version()),
        Err(StateConflict::Stale { .. })
    ));
    let restored = reserve(&head).restore(&prefix)?;
    assert_eq!(restored.epoch(), 6);
    assert_eq!(head.pin()?.get().rows(), 4);
    drop((result, sibling, fork));
    assert_eq!(store.live_page_counts()?, (1, 0));
    drop((b, prefix, head));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn identical_pool_geometry_cannot_authorize_foreign_writes_or_resurrect_revoked_heads()
-> anyhow::Result<()> {
    let mut populated = cache(3);
    populated.create_sequence();
    assert!(PagedKvStore::new(populated).is_err());
    let group = PagedKvStore::new(cache(3))?;
    let other = PagedKvStore::new(cache(3))?;
    let a = group.bind(program()?);
    let head = other.start()?;
    let local = group.start()?;
    let err = a
        .stage(reserve(&head), KvRowInputs::unmasked(&inputs(&[3., 4.])))
        .err()
        .unwrap();
    assert_eq!(
        err.downcast_ref::<StateConflict>(),
        Some(&StateConflict::Foreign)
    );
    assert_eq!(head.version()?.epoch(), 0);
    let cancelled = reserve(&local);
    cancelled.cancellation().cancel();
    let err = a
        .stage(cancelled, KvRowInputs::unmasked(&[]))
        .err()
        .unwrap();
    assert_eq!(
        err.downcast_ref::<StateConflict>(),
        Some(&StateConflict::Cancelled)
    );
    drop(a.stage(reserve(&local), KvRowInputs::unmasked(&inputs(&[1., 2.])))?);
    assert_eq!(group.live_page_counts()?, (0, 0));
    let pending = a.stage(reserve(&local), KvRowInputs::unmasked(&inputs(&[3., 4.])))?;
    local.revoke();
    assert!(matches!(pending.publish(), Err(StateConflict::Revoked)));
    assert_eq!(group.live_page_counts()?, (0, 0));
    assert_eq!(other.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn last_snapshot_owns_the_governor_grant_after_source_teardown() -> anyhow::Result<()> {
    use nxrt_kv::{KvQuantConfig, LayerTensorConfig, PageTable};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
    let layers = vec![LayerTensorConfig::new(1, 2)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let bytes = PageTable::planned_pool_bytes(4, 1, &layers, Some(&quant));
    let governor = LedgerGovernor::new(LeaseLedger::new(0, bytes, 0));
    let pool = PagedKvStore::new(PagedKvCache::new_leased(
        4,
        KvDType::F32,
        layers,
        1,
        &governor,
        Tier::Host,
        HolderId::new(1),
    )?)?;
    let session = pool.bind(program()?);
    let head = pool.start()?;
    let saved = session
        .stage(reserve(&head), KvRowInputs::unmasked(&inputs(&[7., 8.])))?
        .publish()?
        .state;
    let failed = session
        .stage(reserve(&head), KvRowInputs::unmasked(&inputs(&[9., 10.])))
        .err()
        .unwrap();
    assert!(matches!(
        failed.downcast_ref::<nxrt_kv::KvError>(),
        Some(nxrt_kv::KvError::MigrationPressure(_))
    ));
    assert_eq!(head.version()?, *saved.version());
    drop((head, session, pool));
    assert_eq!(governor.used(Tier::Host), bytes);
    assert_eq!(saved.get().export()?.layers[0].value, [7., 8.]);
    drop(saved);
    assert_eq!(governor.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn prefix_forks_and_rewind_share_pages_until_the_first_divergent_write() -> anyhow::Result<()> {
    let store = PagedKvStore::new(cache(8))?;
    let session = store.bind(program()?);
    let head = store.start()?;
    let mut oracle = Vec::new();
    for i in 0..10 {
        let v = [i as f32, -(i as f32)];
        session
            .stage(reserve(&head), KvRowInputs::unmasked(&inputs(&v)))?
            .publish()?;
        oracle.extend(v);
    }
    let saved = head.pin()?;
    assert!(saved.get().fork_at(11).is_err());
    assert!(PagedHistory::rewind(reserve(&head), 11).is_err());
    assert_eq!(*saved.version(), head.version()?);
    for cut in [0usize, 3, 4, 5, 8, 9] {
        let branch = saved.get().fork_at(cut)?;
        assert_eq!(store.live_page_counts()?, (3, cut.div_ceil(4)));
        assert_eq!(
            branch.pin()?.get().export()?.layers[0].value,
            oracle[..2 * cut]
        );
        let divergent = [42., 43.];
        let child = session
            .stage(reserve(&branch), KvRowInputs::unmasked(&inputs(&divergent)))?
            .publish()?;
        assert_eq!(store.live_page_counts()?, (4, cut / 4));
        let mut expected = oracle[..2 * cut].to_vec();
        expected.extend(divergent);
        assert_eq!(child.state.get().export()?.layers[0].value, expected);
        assert_eq!(saved.get().export()?.layers[0].value, oracle);
        drop((branch, child));
        assert_eq!(store.live_page_counts()?, (3, 0));
    }
    let short = PagedHistory::rewind(reserve(&head), 5)?;
    assert_eq!(short.version().epoch(), 11);
    assert_eq!(short.get().rows(), 5);
    assert_eq!(short.get().export()?.layers[0].value, oracle[..10]);
    let resumed = session
        .stage(reserve(&head), KvRowInputs::unmasked(&inputs(&[44., 45.])))?
        .publish()?;
    assert_eq!(
        &resumed.state.get().export()?.layers[0].value[10..],
        &[44., 45.]
    );
    assert_eq!(saved.get().export()?.layers[0].value, oracle);
    drop((head, saved, short, resumed));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}
