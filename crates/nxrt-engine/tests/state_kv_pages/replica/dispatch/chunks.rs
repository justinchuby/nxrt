use super::*;

#[test]
fn ragged_cuts_match_sequential_attention() -> anyhow::Result<()> {
    exercise(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement and shared FP32 and INT32 storage"]
fn metal_ragged_cuts_match_sequential_attention() -> anyhow::Result<()> {
    exercise(Some(metal()?))
}

fn exercise(ep: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    for bound in [false, true] {
        check(ep.clone(), bound)?;
        shared_tail(ep.clone(), bound)?;
    }
    Ok(())
}

// Keep replacing a rejected suffix, then give two siblings the same
// partial last page. Only one sibling can inherit that replica slot.
fn shared_tail(ep: Option<Arc<PluginExecutionProvider>>, bound: bool) -> anyhow::Result<()> {
    let (store, _, mut reader) = setup_reader(ep, bound, 2)?;
    let head = store.start()?;
    let visible = [1; 17];
    let mut sum = 0.;
    for n in 0..=15 {
        let split = n == 15;
        let values = [[(n + 1) as f32; 6], [-100.; 6]];
        let inputs = values.each_ref().map(|v| {
            [
                ("q", &[0.; 8][..]),
                ("q2", &[0.; 8][..]),
                ("k", &[1.; 4][..]),
                ("v", &v[..]),
            ]
        });
        let masks = [n + 1, if split { n + 1 } else { n + 2 }]
            .map(|len| [("visible", KvRowMask::padding(&visible[..len]))]);
        let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
            rows: &inputs[i],
            masks: &masks[i],
        });
        let check_mean = |contexts: &[Vec<f32>], mean: f32| {
            assert_eq!(contexts.len(), 2);
            for ctx in contexts {
                assert_eq!(ctx.len(), 12);
                assert!(
                    ctx.iter().all(|x| (x - mean).abs() < 3e-5),
                    "step {n}, expected {mean}, got {ctx:?}"
                );
            }
        };
        let next = sum + values[0][0];
        let mean = next / (n + 1) as f32;
        if split {
            let sibling = head.pin()?.fork();
            let (steps, writes) = reader.stage(vec![
                (reserve(&sibling), feeds[1]),
                (reserve(&head), feeds[0]),
            ])?;
            assert_eq!(writes.kv_bytes, (1 + 16) * 40);
            check_mean(steps[0].contexts(), (sum - 100.) / 16.);
            check_mean(steps[1].contexts(), mean);
            // Discard both candidates and reverse the proposed values.
            // Each replica slot still holds the same 15 committed rows.
            drop(steps);
            let (steps, writes) = reader.stage(vec![
                (reserve(&head), feeds[0]),
                (reserve(&sibling), feeds[1]),
            ])?;
            assert_eq!(writes.kv_bytes, 2 * 40);
            check_mean(steps[0].contexts(), mean);
            check_mean(steps[1].contexts(), (sum - 100.) / 16.);
            let mut steps = steps.into_iter();
            steps.next().unwrap().publish()?;
            drop(steps);
            assert_eq!(sibling.pin()?.get().rows(), 15);
        } else {
            let (mut chunks, writes) = reader.stage_chunks([(reserve(&head), feeds)])?;
            assert_eq!(writes.kv_bytes, 2 * 40, "step {n}");
            let chunk = chunks.pop().unwrap();
            check_mean(&chunk.contexts()[0], mean);
            check_mean(&chunk.contexts()[1], (next - 100.) / (n + 2) as f32);
            chunk.publish_prefix(NonZeroUsize::MIN)?;
        }
        sum = next;
    }
    assert_eq!(head.pin()?.get().rows(), 16);
    Ok(())
}

fn check(ep: Option<Arc<PluginExecutionProvider>>, bound: bool) -> anyhow::Result<()> {
    let (store, cpu, mut reader) = setup_reader(ep, bound, 4)?;
    let a = store.start()?;
    let query = [1., 0., 0., 1., -1., 1., 0.5, -0.5];
    let other = [-1., 0., 1., 1., 0.5, 0., 0., -1.];
    let keys = [0., 1., -1., 0.5, 2., -2., 1.5, 3.].map(|x| [x, 1., -x, 0.]);
    let values = [1., 2., 3., 100., -5., -60., 70., -80.].map(|v| [v, 2., -v, -1., v, 4.]);
    let inputs: [_; 8] = std::array::from_fn(|i| {
        [
            ("q", &query[..]),
            ("q2", &other[..]),
            ("k", &keys[i][..]),
            ("v", &values[i][..]),
        ]
    });
    let visible = [1; 20];
    for n in 1..=16 {
        cpu.stage(
            reserve(&a),
            KvRowInputs {
                rows: &inputs[0],
                masks: &[("visible", KvRowMask::padding(&visible[..n]))],
            },
        )?
        .publish()?;
    }
    let prefix = a.pin()?;
    let b = prefix.fork();
    let original = [a.version()?, b.version()?];
    // Reader 0 sees only the current value. Reader 1 sees the entire causal prefix.
    let masks = [17, 18, 19, 17, 18, 19, 20].map(|n| {
        let mut mask = vec![0; n];
        mask[n - 1] = 1;
        mask
    });
    let named = masks
        .each_ref()
        .map(|m| [("visible", KvRowMask::padding(m.as_slice()))]);
    let feeds: [_; 7] = std::array::from_fn(|i| KvRowInputs {
        rows: &inputs[i + 1],
        masks: &named[i],
    });
    let serial =
        |head: &StateHandle<PagedHistory>, steps: &[KvRowInputs<'_>]| -> anyhow::Result<_> {
            let branch = head.pin()?.fork();
            let mut contexts = Vec::new();
            for &feed in steps {
                contexts.push(cpu.stage(reserve(&branch), feed)?.publish()?.contexts);
            }
            Ok((contexts, branch.pin()?.get().export()?))
        };
    let expected = [serial(&a, &feeds[..3])?.0, serial(&b, &feeds[3..4])?.0];
    let cancel = reserve(&b);
    let stop = cancel.cancellation();
    let (mut chunks, writes) =
        reader.stage_chunks([(reserve(&a), &feeds[..3]), (cancel, &feeds[3..4])])?;
    assert_eq!(writes.pages, 3);
    assert_eq!(writes.kv_bytes, (16 + 3 + 1) * 40);
    assert_eq!([a.version()?, b.version()?], original);
    assert_eq!(chunks.len(), 2);
    for (chunk, expected) in chunks.iter().zip(expected) {
        compare(chunk.contexts(), &expected);
        assert_eq!(chunk.bytes_read(), 0);
    }
    stop.cancel();
    let cancelled = chunks
        .pop()
        .unwrap()
        .publish_prefix(NonZeroUsize::MIN)
        .err()
        .unwrap();
    assert_eq!(cancelled.downcast_ref(), Some(&StateConflict::Cancelled));
    let committed = chunks.pop().unwrap().publish_prefix(2.try_into()?)?;
    assert_eq!(committed.get().rows(), 18);
    assert_eq!(b.version()?, original[1]);
    assert_eq!(prefix.get().rows(), 16);
    // Change the split and reverse the members. The rejected value 100 at
    // position 18 must never leak into this replacement or subsequent reads.
    let retry = [&feeds[3..5], &feeds[5..]];
    let expected = [serial(&b, retry[0])?, serial(&a, retry[1])?];
    let (chunks, writes) =
        reader.stage_chunks([(reserve(&b), retry[0]), (reserve(&a), retry[1])])?;
    // Only A's two accepted rows can be reused. Replace its rejected
    // third row and refresh the cancelled sibling independently.
    assert_eq!(writes.kv_bytes, (2 + 2) * 40);
    assert_eq!(writes.pages, 2);
    assert_eq!(chunks.len(), 2);
    drop((cpu, reader, store, prefix, committed));
    for (chunk, (contexts, full)) in chunks.into_iter().zip(expected) {
        compare(chunk.contexts(), &contexts);
        let actual = chunk.publish_prefix(2.try_into()?)?.get().export()?;
        assert_eq!(actual.sequence_len, full.sequence_len);
        assert_eq!(actual.layers[0].key, full.layers[0].key);
        assert_eq!(actual.layers[0].value, full.layers[0].value);
    }
    Ok(())
}

fn compare(actual: &[Vec<Vec<f32>>], expected: &[Vec<Vec<f32>>]) {
    assert_eq!(actual.len(), expected.len());
    for (row, reference) in actual.iter().zip(expected) {
        assert_eq!(row.len(), 2);
        assert_eq!(reference.len(), 2);
        for (got, want) in row.iter().zip(reference) {
            assert_eq!(got.len(), 12);
            assert_eq!(want.len(), 12);
            for (x, y) in got.iter().zip(want) {
                assert!((x - y).abs() < 3e-5, "context {x} vs {y}");
            }
        }
    }
}

#[test]
fn nineteen_rows_publish_only_the_chosen_prefix() -> anyhow::Result<()> {
    boundary(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement and shared FP32 and INT32 storage"]
fn metal_nineteen_rows_publish_only_the_chosen_prefix() -> anyhow::Result<()> {
    boundary(Some(metal()?))
}

fn boundary(ep: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu, mut reader) = setup_reader(ep, false, 19)?;
    let zero = store.start()?;
    let values: [_; 19] = std::array::from_fn(|i| [i as f32 + 1.; 6]);
    let inputs = values.each_ref().map(|v| {
        [
            ("q", &[0.; 8][..]),
            ("q2", &[0.; 8][..]),
            ("k", &[1.; 4][..]),
            ("v", &v[..]),
        ]
    });
    let masks: [_; 19] = std::array::from_fn(|i| [("visible", KvRowMask::padding(&[1; 19][..=i]))]);
    let feeds: [_; 19] = std::array::from_fn(|i| KvRowInputs {
        rows: &inputs[i],
        masks: &masks[i],
    });
    for cut in [0, 15, 16, 17, 19] {
        let head = zero.pin()?.fork();
        let (mut chunks, writes) = reader.stage_chunks([(reserve(&head), &feeds)])?;
        assert_eq!(writes.pages, 2);
        assert_eq!(writes.kv_bytes, 19 * 40);
        assert_eq!(store.live_page_counts()?, (2, 0));
        let candidate = chunks.pop().unwrap();
        assert_eq!(candidate.contexts().len(), 19);
        for (i, row) in candidate.contexts().iter().enumerate() {
            let mean = (i as f32 + 2.) / 2.;
            for &x in row.iter().flatten() {
                assert!(
                    (x - mean).abs() < 3e-5,
                    "position {i}, got {x}, expected {mean}"
                );
            }
        }
        if let Some(n) = NonZeroUsize::new(cut) {
            candidate.publish_prefix(n)?;
        } else {
            drop(candidate);
        }
        assert_eq!(head.pin()?.get().rows(), cut);
        assert_eq!(store.live_page_counts()?, (cut.div_ceil(16), 0));
        // Resume on a sibling CPU executor with a different value at the cut.
        let mut replacement = inputs[0];
        replacement[3].1 = &[-3.; 6];
        let resumed = cpu
            .stage(
                reserve(&head),
                KvRowInputs {
                    rows: &replacement,
                    masks: &[("visible", KvRowMask::padding(&[1; 20][..=cut]))],
                },
            )?
            .publish()?;
        let expected = ((cut * (cut + 1) / 2) as f32 - 3.) / (cut + 1) as f32;
        for x in resumed.contexts.iter().flatten() {
            assert!(
                (x - expected).abs() < 3e-5,
                "after {cut}, got {x}, expected {expected}"
            );
        }
        assert_eq!(zero.pin()?.get().rows(), 0);
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn reject_invalid_chunks_before_mutation_and_release_every_ticket() -> anyhow::Result<()> {
    let (store, _) = setup()?;
    let graph = fixture_with_geometry(64, 2)?;
    let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 64)).unwrap();
    let mut reader = store
        .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
        .compile_rows(
            proof,
            InferenceSession::builder().execution_provider(
                super::super::super::negotiation::fail_second_tensor_read("Attention")?,
            ),
        )?;
    let head = store.start()?;
    let version = head.version()?;
    assert_eq!(reader.runs_per_batch(), 1);
    let data = [
        ("q", &[0.; 4][..]),
        ("q2", &[0.; 4]),
        ("k", &[1.; 2]),
        ("v", &[2.; 2]),
    ];
    let mut invalid = data;
    invalid[3].1 = &[f32::NAN, 1.];
    let good = KvRowInputs::unmasked(&data);
    let nonfinite = KvRowInputs::unmasked(&invalid);
    for (feeds, reason) in [
        (vec![], "empty"),
        (vec![good], "supply exactly 2"),
        (vec![good; 3], "exceeds the 2"),
        (
            vec![good, KvRowInputs::unmasked(&[])],
            "token 1 at position 1",
        ),
        (vec![good, nonfinite], "nonfinite future KV"),
    ] {
        let err = reader
            .stage_chunks([(reserve(&head), feeds)])
            .err()
            .unwrap();
        assert!(format!("{err:#}").contains(reason), "{err:#}");
        assert_eq!(head.version()?, version);
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    // Only admitted chunks reach the kernel. Drop the first successful
    // batch and inject a fault in the second packed execution.
    drop(reader.stage_chunks([(reserve(&head), [good; 2])])?);
    let error = reader
        .stage_chunks([(reserve(&head), [good; 2])])
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("injected second reader failure"),
        "{error:#}"
    );
    assert_eq!(head.version()?, version);
    assert_eq!(store.live_page_counts()?, (0, 0));
    let (mut chunks, _) = reader.stage_chunks([(reserve(&head), [good; 2])])?;
    let pin = chunks.pop().unwrap().publish_prefix(NonZeroUsize::MIN)?;
    assert_eq!(pin.get().rows(), 1);
    Ok(())
}
