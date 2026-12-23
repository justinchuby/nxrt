use super::*;
use nxrt_engine::native_decode::{PagedChunk, PagedHistory, PagedKvSession, PagedKvStore};
use nxrt_session::state::{StateConflict, StateHandle, StateVersion, WriteOutcome};

fn store(
    page_size: usize,
    pages: usize,
    extra: usize,
    value_width: usize,
) -> anyhow::Result<PagedKvStore> {
    use nxrt_kv::{KvQuantConfig, LayerTensorConfig, PageTable};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};
    let layers = vec![LayerTensorConfig::with_widths(1, 2, value_width)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let bytes = PageTable::planned_pool_bytes(page_size, pages, &layers, Some(&quant));
    assert_eq!(
        bytes as usize,
        pages * page_size * (2 + value_width) * size_of::<f32>()
    );
    // Provide headroom for transient COW or growth only where requested.
    let scratch = PageTable::planned_pool_bytes(page_size, extra, &layers, Some(&quant));
    let governor = LedgerGovernor::new(LeaseLedger::new(0, bytes + scratch, 0));
    PagedKvStore::new(PagedKvCache::new_leased(
        page_size,
        KvDType::F32,
        layers,
        pages,
        &governor,
        Tier::Host,
        HolderId::new(1),
    )?)
}

fn bind(
    store: &PagedKvStore,
    encoding: StateEncoding,
    value_width: usize,
) -> anyhow::Result<PagedKvSession> {
    let graph = fixture_with_geometry(encoding, 64, value_width)?;
    let feedback = graph
        .opset_import(nxrt_ir::state::DOMAIN)
        .is_none()
        .then(|| nxrt_ir::state::KvFeedback {
            past: graph.inputs()[..2].try_into().unwrap(),
            present: graph.outputs()[2..].try_into().unwrap(),
            capacity: 64.try_into().unwrap(),
        });
    let proof = KvRowRegion::probe(&graph, feedback)
        .map_err(anyhow::Error::msg)?
        .unwrap();
    Ok(store.bind(
        StateProgram::select(proof, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    ))
}

type Feeds<'a> = &'a [(&'a str, &'a [f32])];

fn chunk<'a>(
    handle: &'a StateHandle<PagedHistory>,
    expected: &'a StateVersion,
    steps: &'a [Feeds<'a>],
) -> PagedChunk<'a> {
    PagedChunk {
        handle,
        expected,
        steps,
    }
}

fn feeds(v: &[f32]) -> [(&str, &[f32]); 4] {
    [
        ("q", &[0.75, -1.25, 0.25, 0.5]),
        ("q2", &[0.125, 0., -0.75, 1.]),
        ("k", &[0.25, 0.5]),
        ("v", v),
    ]
}

#[test]
fn ragged_cuts_follow_versions_across_reordering_and_match_explicit_tensors() -> anyhow::Result<()>
{
    for value_width in [1, 2, 3] {
        compare_ragged(value_width)?;
    }
    Ok(())
}

fn compare_ragged(dv: usize) -> anyhow::Result<()> {
    let store = store(16, 8, 2, dv)?;
    let first = bind(&store, StateEncoding::Portable, dv)?;
    let next = bind(&store, StateEncoding::ExperimentalV1, dv)?;
    let mut oracle = InferenceSession::builder()
        .execution_provider(Arc::new(CpuExecutionProvider::for_ort_plugin()?))
        .build_state_graph(
            fixture_with_geometry(StateEncoding::ExperimentalV1, 64, dv)?,
            Arc::new(nxrt_loader::WeightStore::new()),
        )?;
    let a = store.start()?;
    let b = store.start()?;
    for (head, count, sign) in [(&a, 15, 1.), (&b, 32, -1.)] {
        for i in 0..count {
            let value = [sign * i as f32 / 16., sign, i as f32 / 8.];
            first
                .stage(head.reserve(&head.version()?)?, &feeds(&value[..dv]))?
                .publish()?;
        }
    }
    let pins = [a.pin()?, b.pin()?];
    let original = pins.each_ref().map(|p| p.get().export().unwrap());
    let mut reference = original
        .each_ref()
        .map(|x| (x.layers[0].key.clone(), x.layers[0].value.clone()));
    let flat = gqa_present_allocations();
    let mut f0 = feeds(&[0.5, -0.5, 0.125][..dv]);
    f0[2].1 = &[-0.25, 1.];
    let f1 = feeds(&[2., -2., -0.75][..dv]);
    let f2 = feeds(&[3., -3., 1.][..dv]);
    let f3 = feeds(&[-1., 1., 0.25][..dv]);
    let heads = [&a, &b];
    // [15,32] + [3,1] -> [16,33]. Next call swaps members and
    // overwrites rejected rows, including a cut within a partial page.
    for (session, order, inputs, cuts) in [
        (
            &first,
            [0, 1],
            [vec![&f0[..], &f1, &f2], vec![&f3[..]]],
            [1, 1],
        ),
        (
            &next,
            [1, 0],
            [vec![&f3[..], &f0], vec![&f1[..], &f2]],
            [2, 1],
        ),
        (&first, [0, 1], [vec![&f2[..]], vec![&f0[..]]], [1, 1]),
    ] {
        let before = [a.version()?, b.version()?];
        let batch = session.bind_batch(&order.map(|i| chunk(heads[i], &before[i], &inputs[i])))?;
        let staged = batch.stage()?;
        assert_eq!(staged.len(), 2);
        assert_eq!([a.version()?, b.version()?], before);
        for outcome in staged.into_iter().rev() {
            let i = before.iter().position(|v| v == &outcome.base).unwrap();
            let candidate = outcome.staged?;
            let start = reference[i].0.len() / 2;
            let n = inputs[i].len();
            assert_eq!(candidate.contexts().len(), n);
            assert_eq!(
                candidate.bytes_read(),
                (1..=n)
                    .map(|k| (start + k) * 2 * 2 * (2 + dv) * size_of::<f32>())
                    .sum::<usize>()
            );
            let (mut keys, mut values) = reference[i].clone();
            for (step, got) in inputs[i].iter().zip(candidate.contexts()) {
                let past_k = Tensor::from_f32(&[1, 1, keys.len() / 2, 2], &keys)?;
                let past_v = Tensor::from_f32(&[1, 1, values.len() / dv, dv], &values)?;
                let q = Tensor::from_f32(&[1, 2, 1, 2], step[0].1)?;
                let q2 = Tensor::from_f32(&[1, 2, 1, 2], step[1].1)?;
                let key = Tensor::from_f32(&[1, 1, 1, 2], step[2].1)?;
                let value = Tensor::from_f32(&[1, 1, 1, dv], step[3].1)?;
                let want = oracle.run(&[
                    ("past_key_values.0.key", &past_k),
                    ("past_key_values.0.value", &past_v),
                    ("q", &q),
                    ("q2", &q2),
                    ("k", &key),
                    ("v", &value),
                ])?;
                assert_eq!(got.len(), 2);
                for (actual, expected) in got.iter().zip(&want[..2]) {
                    assert_eq!(actual.len(), 2 * dv);
                    assert_eq!(expected.to_vec_f32().len(), actual.len());
                    for (x, y) in actual.iter().zip(expected.to_vec_f32()) {
                        assert!(
                            (x - y).abs() < 2e-5,
                            "member {i} at {}: {x} vs {y}",
                            values.len() / dv
                        );
                    }
                }
                keys = want[2].to_vec_f32();
                values = want[3].to_vec_f32();
            }
            keys.truncate((start + cuts[i]) * 2);
            values.truncate((start + cuts[i]) * dv);
            let committed = candidate.publish_prefix(NonZeroUsize::new(cuts[i]).unwrap())?;
            assert_eq!(committed.version(), &heads[i].version()?);
            assert_eq!(committed.version().epoch(), before[i].epoch() + 1);
            assert_eq!(committed.get().rows(), start + cuts[i]);
            let export = committed.get().export()?;
            assert_eq!(export.layers[0].value, values);
            assert_eq!(export.layers[0].key, keys);
            reference[i] = (keys, values);
        }
    }
    assert_eq!(gqa_present_allocations(), flat);
    for (p, initial) in pins.iter().zip(original) {
        assert_eq!(p.get().export()?.layers[0].value, initial.layers[0].value);
    }
    drop((pins, a, b));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn invalid_late_binding_or_alias_aborts_all_reservations_before_staging() -> anyhow::Result<()> {
    let pool = store(4, 4, 0, 2)?;
    let session = bind(&pool, StateEncoding::Portable, 2)?;
    let a = pool.start()?;
    let b = pool.start()?;
    let foreign = store(4, 1, 0, 2)?.start()?;
    let (av, bv, fv) = (a.version()?, b.version()?, foreign.version()?);
    let f = feeds(&[1., 2.]);
    let one = [&f[..]];
    let bad = [&f[..], &f[..3]];
    let alias = a.clone();
    let too_many = [&f[..]; 65];
    for other in [
        chunk(&b, &bv, &bad),
        chunk(&b, &bv, &[]),
        chunk(&b, &bv, &too_many),
        chunk(&alias, &av, &one),
        chunk(&foreign, &fv, &one),
        chunk(&b, &av, &one),
    ] {
        assert!(session.bind_batch(&[chunk(&a, &av, &one), other]).is_err());
        assert_eq!(pool.live_page_counts()?, (0, 0));
        drop(a.reserve(&av)?);
        drop(b.reserve(&bv)?);
    }
    let mut staged = session
        .bind_batch(&[chunk(&a, &av, &one), chunk(&b, &bv, &one)])?
        .stage()?;
    assert!(
        staged
            .pop()
            .unwrap()
            .staged?
            .publish_prefix(2.try_into()?)
            .is_err()
    );
    drop(staged);
    assert_eq!(pool.live_page_counts()?, (0, 0));
    assert_eq!([a.version()?, b.version()?], [av, bv]);
    Ok(())
}

#[test]
fn failed_late_append_frees_pages_for_sibling_and_cancelled_retry_cannot_publish()
-> anyhow::Result<()> {
    let pool = store(2, 1, 0, 2)?;
    let session = bind(&pool, StateEncoding::ExperimentalV1, 2)?;
    let a = pool.start()?;
    let b = a.pin()?.fork();
    let (av, bv) = (a.version()?, b.version()?);
    let f = feeds(&[1., 2.]);
    let three = [&f[..]; 3];
    let one = [&f[..]];
    let batch = session.bind_batch(&[chunk(&a, &av, &three), chunk(&b, &bv, &one)])?;
    let cancel = batch.cancellations().find(|(v, _)| *v == &bv).unwrap().1;
    let mut results = batch.stage()?.into_iter();
    let failure = results.next().unwrap();
    assert_eq!(failure.base, av);
    let error = failure
        .staged
        .err()
        .expect("third token should exceed the one-page grant");
    assert!(error.to_string().contains("position 2"), "{error:#}");
    assert!(
        matches!(
            error.downcast_ref::<nxrt_kv::KvError>(),
            Some(nxrt_kv::KvError::OutOfMemory {
                needed: 1,
                available: 0
            })
        ),
        "{error:#}"
    );
    let success = results.next().unwrap();
    assert_eq!(success.base, bv);
    let pending = success.staged?;
    assert_eq!(pool.live_page_counts()?, (1, 0));
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = b.reserve(&bv)?;
    assert_eq!(
        pending
            .publish_prefix(NonZeroUsize::MIN)
            .err()
            .unwrap()
            .downcast_ref(),
        Some(&StateConflict::Cancelled)
    );
    assert_eq!(pool.live_page_counts()?, (0, 0));
    session.stage(retry, &f)?.publish()?;
    assert_eq!(a.version()?, av);
    assert_eq!(b.pin()?.get().rows(), 1);
    Ok(())
}

#[test]
fn value_width_mismatch_rejects_before_fork_and_returns_the_writer() -> anyhow::Result<()> {
    let pool = store(4, 2, 0, 3)?;
    let head = pool.start()?;
    let base = head.version()?;
    let narrow = bind(&pool, StateEncoding::Portable, 2)?;
    let wide = bind(&pool, StateEncoding::ExperimentalV1, 3)?;
    let correct = feeds(&[1., 2., 3.]);
    let wrong = feeds(&[1., 2.]);
    assert!(narrow.stage(head.reserve(&base)?, &correct).is_err());
    assert!(wide.stage(head.reserve(&base)?, &wrong).is_err());
    assert!(
        wide.bind_batch(&[chunk(&head, &base, &[&correct, &wrong])])
            .is_err()
    );
    assert_eq!(pool.live_page_counts()?, (0, 0));
    let result = wide.stage(head.reserve(&base)?, &correct)?.publish()?;
    assert_eq!(result.contexts[0], [1., 2., 3., 1., 2., 3.]);
    Ok(())
}
