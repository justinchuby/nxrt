use super::*;
use nxrt_engine::native_decode::{PagedChunk, PagedHistory, PagedKvSession, PagedKvStore};
use nxrt_session::state::{StateConflict, StateHandle, StateVersion, WriteOutcome};

#[path = "batch/agents.rs"]
mod agents;

pub(super) fn reduction_graph(
    mode: nxrt_ir::state::KvScoreMode,
    axis: i64,
) -> anyhow::Result<nxrt_ir::Graph> {
    use nxrt_ir::state::KvAttentionOptions;
    use nxrt_mobius::builder::Input;
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 12,
        max_inline_bytes: 128,
    });
    let history = g.kv_state_input("history")?;
    let n = g.symbol("keys")?;
    let visible = g.input("keep", DataType::Bool, vec![n])?;
    let mut row = |name, heads: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), heads.into(), 1.into(), 2.into()],
        )
    };
    let k = row("k", 1)?;
    let v = row("v", 1)?;
    let q = row("q", 2)?;
    let next = history.append(&mut g.ops(), &k, &v)?;
    let opts = KvAttentionOptions {
        scale: Some(1.),
        ..Default::default()
    };
    for (name, mask) in [("masked", Some(&visible)), ("all", None)] {
        let [y, scores] = next.attention_with_scores(&mut g.ops(), &q, opts, mask, mode)?;
        let z = g.ops().onnx(
            "ReduceLogSumExp",
            &[(&scores).into(), Input::Ints(&[axis])],
            &[],
        )?;
        g.output(name, &y)?;
        g.output(&format!("{name}_z"), &z)?;
        if mask.is_some() {
            let y = next.attention(&mut g.ops(), &q, None)?;
            g.output("plain", &y)?;
        }
    }
    g.kv_state_output("next", &next)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn paged_reductions_follow_their_readers_across_partial_acceptance() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvScoreMode, NativeKvInput};
    let probe = |graph: &nxrt_ir::Graph| {
        KvRowRegion::native(
            graph,
            NativeKvInput {
                input: graph.inputs()[0],
                capacity: NonZeroUsize::new(8).unwrap(),
            },
        )
        .map_err(anyhow::Error::msg)
    };
    for (mode, axis) in [(KvScoreMode::Raw, -1), (KvScoreMode::Masked, 2)] {
        assert!(probe(&reduction_graph(mode, axis)?)?.is_none());
    }
    let mut graph = reduction_graph(KvScoreMode::Masked, -1)?;
    let region = probe(&graph)?.expect("closed score reductions");
    let mut ports = graph.outputs().to_vec();
    ports.swap(1, 2);
    graph.set_outputs(ports);
    assert!(probe(&graph)?.is_none());
    assert_eq!(
        region
            .reader_options()
            .map(|r| r.log_normalizer)
            .collect::<Vec<_>>(),
        [true, false, true]
    );
    let pool = store(2, 4, 1, 2)?;
    let head = pool.start()?;
    let session = pool.bind(
        StateProgram::select(region, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    );
    let rows = [[2., 4.], [4., 6.]];
    let feeds = rows.each_ref().map(|v| {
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
        rows: &feeds[i],
        masks: &masks[i],
    });
    let base = head.version()?;
    let staged = session
        .bind_batch(&[chunk(&head, &base, &steps)])?
        .stage()?
        .pop()
        .unwrap()
        .staged?;
    assert_eq!(staged.contexts()[0][0], [0.; 4]);
    assert_eq!(
        staged.log_normalizer(0, 0),
        Some(&[f32::NEG_INFINITY; 2][..])
    );
    assert_eq!(staged.log_normalizer(0, 1), None);
    assert_eq!(staged.log_normalizer(0, 2), Some(&[1000., -1000.][..]));
    let z = [1000. + 2f32.ln(), -1000. + 2f32.ln()];
    assert_eq!(staged.log_normalizer(1, 0), Some(&[1000., -1000.][..]));
    assert_eq!(staged.log_normalizer(1, 1), None);
    assert_eq!(staged.log_normalizer(1, 2), Some(&z[..]));
    assert_eq!(
        staged.contexts()[1],
        [
            vec![2., 4., 2., 4.],
            vec![3., 5., 3., 5.],
            vec![3., 5., 3., 5.]
        ]
    );
    let cut = staged.publish_prefix(NonZeroUsize::MIN)?;
    assert_eq!(cut.get().rows(), 1);
    let retry = session.stage(head.reserve(cut.version())?, steps[1])?;
    assert_eq!(retry.log_normalizer(2), Some(&z[..]));
    let result = retry.publish()?;
    assert_eq!(result.state.get().rows(), 2);
    assert_eq!(result.contexts.len(), 3);
    assert_eq!(result.log_normalizer(1), None);
    assert_eq!(result.log_normalizer(2), Some(&z[..]));
    // Five visible keys across readers per head. Reductions add no K/V reads.
    assert_eq!(result.bytes_read, 5 * 2 * (2 + 2) * 4);

    let region = probe(&reduction_graph(KvScoreMode::Masked, 3)?)?.unwrap();
    let program = StateProgram::select(region, &[&CpuExecutionProvider::new()?])?
        .program
        .unwrap();
    let layers = pool.bind_layers(vec![program])?;
    let owner = layers.start(())?;
    let pending = layers.stage(
        owner.reserve(&owner.version()?)?,
        &steps,
        |step, _, &input| Ok(((), step.run(0, input)?)),
    )?;
    let last = &pending.outputs()[1];
    assert_eq!(last.contexts, result.contexts);
    for reader in 0..3 {
        assert_eq!(last.log_normalizer(reader), result.log_normalizer(reader));
    }
    Ok(())
}

fn store(
    page_size: usize,
    pages: usize,
    extra: usize,
    value_width: usize,
) -> anyhow::Result<PagedKvStore> {
    PagedKvStore::new(cache(page_size, pages, extra, value_width)?)
}

fn cache(
    page_size: usize,
    pages: usize,
    extra: usize,
    value_width: usize,
) -> anyhow::Result<PagedKvCache> {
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
    Ok(PagedKvCache::new_leased(
        page_size,
        KvDType::F32,
        layers,
        pages,
        &governor,
        Tier::Host,
        HolderId::new(1),
    )?)
}

fn bind(store: &PagedKvStore, value_width: usize) -> anyhow::Result<PagedKvSession> {
    bind_visibility(store, value_width, [None, None])
}

fn bind_visibility(
    store: &PagedKvStore,
    value_width: usize,
    masks: [Option<&str>; 2],
) -> anyhow::Result<PagedKvSession> {
    let graph = fixture_with_masks(64, value_width, masks)?;
    let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 64)).unwrap();
    assert_eq!(
        proof.mask_inputs(),
        masks
            .into_iter()
            .flatten()
            .collect::<std::collections::HashSet<_>>()
            .len()
    );
    Ok(store.bind(
        StateProgram::select(proof, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    ))
}

fn chunk<'a>(
    handle: &'a StateHandle<PagedHistory>,
    expected: &'a StateVersion,
    steps: &'a [KvRowInputs<'a>],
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
fn fork_estimates_match_private_pages_through_full_staging_and_abort() -> anyhow::Result<()> {
    let traffic = Arc::new(nxrt_kv::KvTelemetry::default());
    let mut cache = cache(16, 8, 2, 3)?;
    cache.page_table.attach_telemetry(traffic.clone());
    let pool = PagedKvStore::new(cache)?;
    traffic.set_applicable();
    let session = bind(&pool, 3)?;
    let source = pool.start()?;
    let input = feeds(&[1., 2., 3.]);
    let steps = [KvRowInputs::unmasked(&input); 19];
    let pin = session
        .bind_batch(&[chunk(&source, &source.version()?, &steps)])?
        .stage()?
        .pop()
        .unwrap()
        .staged?
        .publish_prefix(steps.len().try_into()?)?;
    let history = pin.get();
    let original = history.export()?;
    let bytes = 16 * (2 + 3) * 4;
    for (cut, n, shared, tail, private) in [
        (0, 1, 0, 0, 1),
        (3, 14, 0, 3, 2),
        (16, 1, 1, 0, 1),
        (16, 17, 1, 0, 2),
        (19, 13, 1, 3, 1),
        (19, 14, 1, 3, 2),
    ] {
        let before = traffic.page_traffic();
        let cost = history.fork_cost(cut, n.try_into()?)?;
        assert_eq!(cost.shared_pages(), shared);
        assert_eq!(cost.tail_rows(), tail);
        assert_eq!(cost.cow_bytes(), if tail == 0 { 0 } else { bytes });
        assert_eq!(cost.private_pages(), private);
        assert_eq!(cost.private_bytes(), private as u64 * bytes);
        assert_eq!(cost.require_no_full_copy().is_err(), cut == 3);
        assert_eq!(pool.live_page_counts()?, (2, 0));
        let child = history.fork_at(cut)?;
        assert_eq!(pool.live_page_counts()?, (2, cut.div_ceil(16)));
        assert_eq!(traffic.page_traffic(), before);
        let pending = session
            .bind_batch(&[chunk(&child, &child.version()?, &steps[..n])])?
            .stage()?
            .pop()
            .unwrap()
            .staged?;
        let staged = traffic.page_traffic();
        assert_eq!(staged.cow_bytes - before.cow_bytes, cost.cow_bytes());
        assert_eq!(staged.cow_pages - before.cow_pages, u64::from(tail != 0));
        assert_eq!(staged.snapshot_bytes, 0);
        assert_eq!(staged.snapshot_pages, 0);
        assert_eq!(staged.migration_bytes, 0);
        assert_eq!(staged.store_bytes, 8 * bytes);
        assert_eq!(pool.live_page_counts()?.0, 2 + cost.private_pages());
        if cut == 19 && n == 14 {
            // Accept one row only. The second private page is retired and
            // only complete prefix pages remain shared with the source.
            pending.publish_prefix(NonZeroUsize::MIN)?;
            assert_eq!(pool.live_page_counts()?, (3, cost.shared_pages()));
        } else {
            drop(pending);
            assert_eq!(child.pin()?.get().rows(), cut);
            assert_eq!(pool.live_page_counts()?, (2, cut.div_ceil(16)));
        }
        assert_eq!(traffic.page_traffic(), staged);
    }
    assert_eq!(traffic.page_traffic().peak_store_bytes, 8 * bytes);
    assert!(history.fork_cost(20, NonZeroUsize::MIN).is_err());
    assert!(history.fork_cost(19, NonZeroUsize::MAX).is_err());
    #[cfg(target_pointer_width = "64")]
    assert!(history.fork_cost(0, NonZeroUsize::MAX).is_err());
    assert_eq!(pool.live_page_counts()?, (2, 0));
    assert_eq!(source.version()?, *pin.version());
    assert_eq!(history.export()?.layers[0].value, original.layers[0].value);
    Ok(())
}

#[test]
fn ragged_cuts_follow_versions_across_reordering_and_match_explicit_tensors() -> anyhow::Result<()>
{
    for value_width in [1, 2, 3] {
        compare_ragged(value_width, false)?;
    }
    Ok(())
}

#[test]
fn each_mask_tracks_its_reader_across_page_cuts_and_batch_reordering() -> anyhow::Result<()> {
    compare_ragged(3, true)
}

fn compare_ragged(dv: usize, masked: bool) -> anyhow::Result<()> {
    let masks = if masked {
        [Some("odd"), Some("ends")]
    } else {
        [None, None]
    };
    let store = store(16, 8, 2, dv)?;
    let seed = bind(&store, dv)?;
    let first = bind_visibility(&store, dv, masks)?;
    let next = bind_visibility(&store, dv, masks)?;
    let graph = fixture_with_masks(64, dv, masks)?;
    let binding = fixture_binding(&graph, 64);
    let mut oracle = InferenceSession::builder()
        .execution_provider(Arc::new(CpuExecutionProvider::for_ort_plugin()?))
        .build_kv_graph(graph, Arc::new(nxrt_loader::WeightStore::new()), &[binding])?;
    let a = store.start()?;
    let b = store.start()?;
    for (head, count, sign) in [(&a, 15, 1.), (&b, 32, -1.)] {
        for i in 0..count {
            let value = [sign * i as f32 / 16., sign, i as f32 / 8.];
            seed.stage(
                head.reserve(&head.version()?)?,
                KvRowInputs::unmasked(&feeds(&value[..dv])),
            )?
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
    // The first reader sees odd absolute positions only. The second
    // sees the sink and current token. Feed masks in reverse port order.
    let odd: [u8; 64] = std::array::from_fn(|i| (i % 2) as u8);
    let ends: [[u8; 64]; 64] = std::array::from_fn(|i| {
        let mut mask = [0; 64];
        mask[0] = 1;
        mask[i] = 1;
        mask
    });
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
        let bindings = [0, 1].map(|i| {
            let start = reference[i].0.len() / 2;
            (0..inputs[i].len())
                .map(|j| {
                    let n = start + j + 1;
                    [
                        ("ends", KvRowMask::padding(&ends[n - 1][..n])),
                        ("odd", KvRowMask::padding(&odd[..n])),
                    ]
                })
                .collect::<Vec<_>>()
        });
        let steps = [0, 1].map(|i| {
            inputs[i]
                .iter()
                .zip(&bindings[i])
                .map(|(rows, masks)| KvRowInputs {
                    rows,
                    masks: if masked { masks } else { &[] },
                })
                .collect::<Vec<_>>()
        });
        let batch = session.bind_batch(&order.map(|i| chunk(heads[i], &before[i], &steps[i])))?;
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
                    .map(|k| {
                        let len = start + k;
                        let visible = if masked { len / 2 + 2 } else { len * 2 };
                        visible * 2 * (2 + dv) * size_of::<f32>()
                    })
                    .sum::<usize>()
            );
            let (mut keys, mut values) = reference[i].clone();
            for (feed, got) in steps[i].iter().zip(candidate.contexts()) {
                let step = feed.rows;
                let past_k = Tensor::from_f32(&[1, 1, keys.len() / 2, 2], &keys)?;
                let past_v = Tensor::from_f32(&[1, 1, values.len() / dv, dv], &values)?;
                let q = Tensor::from_f32(&[1, 2, 1, 2], step[0].1)?;
                let q2 = Tensor::from_f32(&[1, 2, 1, 2], step[1].1)?;
                let key = Tensor::from_f32(&[1, 1, 1, 2], step[2].1)?;
                let value = Tensor::from_f32(&[1, 1, 1, dv], step[3].1)?;
                let mut arguments = vec![
                    ("past_key_values.0.key", &past_k),
                    ("past_key_values.0.value", &past_v),
                    ("q", &q),
                    ("q2", &q2),
                    ("k", &key),
                    ("v", &value),
                ];
                let masks = feed
                    .masks
                    .iter()
                    .map(|&(name, mask)| {
                        let KvRowMask::Boolean(_, bytes) = mask else {
                            unreachable!()
                        };
                        Ok((
                            name,
                            Tensor::from_raw(DataType::Bool, vec![1, 1, 1, bytes.len()], bytes)?,
                        ))
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                arguments.extend(masks.iter().map(|(name, tensor)| (*name, tensor)));
                let want = oracle.run(&arguments)?;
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
    let session = bind(&pool, 2)?;
    let a = pool.start()?;
    let b = pool.start()?;
    let foreign = store(4, 1, 0, 2)?.start()?;
    let (av, bv, fv) = (a.version()?, b.version()?, foreign.version()?);
    let f = feeds(&[1., 2.]);
    let one = [KvRowInputs::unmasked(&f)];
    let bad = [KvRowInputs::unmasked(&f), KvRowInputs::unmasked(&f[..3])];
    let alias = a.clone();
    let too_many = [KvRowInputs::unmasked(&f); 65];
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
    let session = bind(&pool, 2)?;
    let a = pool.start()?;
    let b = a.pin()?.fork();
    let (av, bv) = (a.version()?, b.version()?);
    let f = feeds(&[1., 2.]);
    let three = [KvRowInputs::unmasked(&f); 3];
    let one = [KvRowInputs::unmasked(&f)];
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
    session.stage(retry, KvRowInputs::unmasked(&f))?.publish()?;
    assert_eq!(a.version()?, av);
    assert_eq!(b.pin()?.get().rows(), 1);
    Ok(())
}

#[test]
fn value_width_mismatch_rejects_before_fork_and_returns_the_writer() -> anyhow::Result<()> {
    let pool = store(4, 2, 0, 3)?;
    let head = pool.start()?;
    let base = head.version()?;
    let narrow = bind(&pool, 2)?;
    let wide = bind(&pool, 3)?;
    let correct = feeds(&[1., 2., 3.]);
    let wrong = feeds(&[1., 2.]);
    assert!(
        narrow
            .stage(head.reserve(&base)?, KvRowInputs::unmasked(&correct))
            .is_err()
    );
    assert!(
        wide.stage(head.reserve(&base)?, KvRowInputs::unmasked(&wrong))
            .is_err()
    );
    assert!(
        wide.bind_batch(&[chunk(
            &head,
            &base,
            &[
                KvRowInputs::unmasked(&correct),
                KvRowInputs::unmasked(&wrong)
            ]
        )])
        .is_err()
    );
    assert_eq!(pool.live_page_counts()?, (0, 0));
    let result = wide
        .stage(head.reserve(&base)?, KvRowInputs::unmasked(&correct))?
        .publish()?;
    assert_eq!(result.contexts[0], [1., 2., 3., 1., 2., 3.]);
    Ok(())
}

#[test]
fn shared_and_optional_masks_hide_reads_without_truncating_history() -> anyhow::Result<()> {
    let pool = store(2, 5, 2, 2)?;
    let head = pool.start()?;
    let mask = Some("visible");
    let shared = bind_visibility(&pool, 2, [mask, mask])?;
    let mixed = bind_visibility(&pool, 2, [None, mask])?;
    let first = shared
        .stage(
            head.reserve(&head.version()?)?,
            KvRowInputs {
                rows: &feeds(&[2., 4.]),
                masks: &[("visible", KvRowMask::padding(&[1]))],
            },
        )?
        .publish()?;
    let rows = feeds(&[6., 8.]);
    let hidden_tail = KvRowInputs {
        rows: &rows,
        masks: &[("visible", KvRowMask::padding(&[1, 0]))],
    };
    let fork = first.state.fork();
    let child = shared
        .stage(fork.reserve(&fork.version()?)?, hidden_tail)?
        .publish()?;
    let parent = mixed
        .stage(head.reserve(first.state.version())?, hidden_tail)?
        .publish()?;
    // Each reader uses two query heads. Identical keys give a uniform mean.
    assert_eq!(child.contexts, [vec![2., 4., 2., 4.], vec![2., 4., 2., 4.]]);
    assert_eq!(
        parent.contexts,
        [vec![4., 6., 4., 6.], vec![2., 4., 2., 4.]]
    );
    let bytes_per_position = 2 * (2 + 2) * size_of::<f32>();
    assert_eq!(child.bytes_read, 2 * bytes_per_position);
    assert_eq!(parent.bytes_read, 3 * bytes_per_position);
    assert_eq!(child.state.get().export()?, parent.state.get().export()?);
    let reveal = shared
        .stage(
            head.reserve(parent.state.version())?,
            KvRowInputs {
                rows: &feeds(&[10., 12.]),
                masks: &[("visible", KvRowMask::padding(&[0, 1, 0]))],
            },
        )?
        .publish()?;
    assert_eq!(
        reveal.contexts,
        [vec![6., 8., 6., 8.], vec![6., 8., 6., 8.]]
    );
    assert_eq!(first.state.get().export()?.layers[0].value, [2., 4.]);
    Ok(())
}

#[test]
fn invalid_late_masks_release_all_writers_before_dispatch() -> anyhow::Result<()> {
    let pool = store(2, 4, 1, 2)?;
    let session = bind_visibility(&pool, 2, [Some("a"), Some("b")])?;
    let left = pool.start()?;
    let right = pool.start()?;
    let (lv, rv) = (left.version()?, right.version()?);
    let rows = feeds(&[1., 3.]);
    let first = KvRowInputs {
        rows: &rows,
        masks: &[
            ("a", KvRowMask::padding(&[1])),
            ("b", KvRowMask::padding(&[1])),
        ],
    };
    let valid = KvRowMask::padding(&[1, 0]);
    for masks in [
        &[][..],
        &[("a", valid), ("a", valid)],
        &[("a", valid), ("q", valid)],
        &[("a", valid), ("b", KvRowMask::padding(&[1]))],
        &[("a", valid), ("b", KvRowMask::padding(&[1, 0, 0]))],
        &[("a", valid), ("b", KvRowMask::padding(&[1, 2]))],
    ] {
        let bad = KvRowInputs { rows: &rows, masks };
        let error = session
            .bind_batch(&[
                chunk(&left, &lv, &[first]),
                chunk(&right, &rv, &[first, bad]),
            ])
            .err()
            .expect("invalid mask admitted");
        assert!(error.to_string().contains("chunk 1 token 1"), "{error:#}");
        if masks.get(1).is_some_and(|(name, _)| *name == "b") {
            let reason = format!("{error:#}");
            assert!(
                reason.contains("mask \"b\"") && reason.contains("L=2"),
                "{reason}"
            );
        }
        assert_eq!(
            (left.version()?, right.version()?),
            (lv.clone(), rv.clone())
        );
        assert_eq!(pool.live_page_counts()?, (0, 0));
    }
    assert!(
        session
            .stage(left.reserve(&lv)?, KvRowInputs::unmasked(&rows))
            .is_err()
    );
    let retry = session
        .bind_batch(&[chunk(&right, &rv, &[first]), chunk(&left, &lv, &[first])])?
        .stage()?;
    for outcome in retry {
        outcome.staged?.publish_prefix(NonZeroUsize::MIN)?;
    }
    assert_eq!(pool.live_page_counts()?, (2, 0));
    Ok(())
}
