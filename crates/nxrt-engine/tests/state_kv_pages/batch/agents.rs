//! Compare eight independent prefix seeds with one pinned root. Run exactly
//! the same two-reader state program at every divergence. The trace models
//! KV lifetimes, without an agent policy, tokenizer or tool in the runtime.
use super::*;
use nxrt_kv::{KvTelemetry, SequenceId};

const AGENTS: usize = 8;
const PAGE: usize = 16;
const PAGE_BYTES: usize = PAGE * (2 + 3) * size_of::<f32>();
const PREFIX: usize = 32 * 1024;

fn seed(pool: &mut PagedKvCache, rows: usize) -> anyhow::Result<SequenceId> {
    let parent = pool.create_sequence();
    for i in 0..rows {
        let x = (i % 11) as f32 - 5.;
        pool.append_token_kv(
            parent,
            &[LayerKv {
                key: &[0.25, 0.5],
                value: &[x, 1., -x],
            }],
        )?;
    }
    Ok(parent)
}

fn run(step: &PagedKvStep, rows: usize, roots: usize) -> anyhow::Result<Vec<[f32; 12]>> {
    let pages = rows.div_ceil(PAGE);
    let capacity = pages * roots + AGENTS;
    let meter = Arc::new(KvTelemetry::default());
    let mut pool = cache(PAGE, capacity, 0, 3)?;
    pool.page_table.attach_telemetry(meter.clone());
    let parents = (0..roots)
        .map(|_| seed(&mut pool, rows))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let seed_kv = pool.materialize_sequence(parents[0])?;
    // Uniform softmax. Match the CPU kernel's FP32 reduction order, including
    // the 32K roundings that a single division of an FP64 sum would skip.
    let p = 1.0 / (rows + 1) as f32;
    let mut sums = [0f32; 3];
    for row in seed_kv.layers[0].value.chunks_exact(3) {
        for (sum, &x) in sums.iter_mut().zip(row) {
            *sum += p * x;
        }
    }
    let mut children = Vec::new();
    let mut results = Vec::new();
    let bytes = |n: usize| (n * PAGE_BYTES) as u64;
    let shared = rows / PAGE;
    assert_eq!(pool.resident_bytes(), bytes(pages * roots));
    assert_eq!(pool.leased_bytes(), Some(bytes(capacity)));
    for agent in 0..AGENTS {
        let parent = parents[agent % roots];
        let suffix = [(agent + 1) as f32, -2., agent as f32];
        let inputs = feeds(&suffix);
        let staged = step.stage(&mut pool, parent, KvRowInputs::unmasked(&inputs))?;
        assert_eq!(
            staged.bytes_read(),
            2 * 2 * (rows + 1) * 5 * size_of::<f32>()
        );
        let contexts = staged.contexts();
        assert_eq!(contexts.len(), 2);
        // All keys are equal. A single divergent row must be visible in both readers.
        for context in contexts {
            assert_eq!(context.len(), 6);
            for head in context.chunks_exact(3) {
                for (i, &x) in head.iter().enumerate() {
                    let expected = sums[i] + p * suffix[i];
                    assert!(
                        (x - expected).abs() < 1e-6,
                        "prefix={rows}, agent={agent}, lane={i}: {x} vs {expected}"
                    );
                }
            }
        }
        results.push(std::array::from_fn(|i| contexts[i / 6][i % 6]));
        children.push(staged.commit());
        assert_eq!(pool.resident_bytes(), bytes(pages * roots + agent + 1));
        let t = meter.page_traffic();
        let splits = if rows.is_multiple_of(PAGE) {
            0
        } else {
            agent + 1
        };
        assert_eq!(t.cow_pages, splits as u64);
        assert_eq!(t.cow_bytes, bytes(splits));
        assert_eq!(t.snapshot_pages, 0);
        assert_eq!(t.migration_pages, 0);
        assert_eq!(t.peak_store_bytes, bytes(capacity));
    }
    assert_eq!(
        pool.page_table.live_page_counts(),
        (capacity, roots * shared)
    );
    for parent in parents {
        assert_eq!(pool.materialize_sequence(parent)?, seed_kv);
        pool.remove(parent)?;
    }
    for &child in &children {
        assert_eq!(pool.sequence_bytes(child)?, bytes(shared + 1));
    }
    let unique = roots * shared + AGENTS;
    assert_eq!(pool.resident_bytes(), bytes(unique));
    assert_eq!(
        pool.page_table.live_page_counts(),
        (unique, if roots == 1 { shared } else { 0 })
    );
    // Redirect one branch into the last full page. Its private tail is
    // released before the rewrite. Siblings still need every original row.
    let redirected = children[0];
    let cut = PREFIX - 1;
    let sibling = pool.page_table.get_sequence(children[1]).unwrap()[shared - 1];
    pool.rewind_to(redirected, cut)?;
    assert_eq!(pool.page_table.pages()[&sibling].filled, PAGE);
    let before = meter.page_traffic();
    pool.append_token_kv(
        redirected,
        &[LayerKv {
            key: &[3., 4.],
            value: &[-99., 1., 2.],
        }],
    )?;
    assert_eq!(
        meter.page_traffic().cow_bytes - before.cow_bytes,
        if roots == 1 { bytes(1) } else { 0 }
    );
    assert_eq!(meter.page_traffic().snapshot_pages, 0);
    let edited = pool.materialize_sequence(redirected)?;
    assert_eq!(edited.sequence_len, PREFIX);
    assert_eq!(edited.layers[0].value[cut * 3..], [-99., 1., 2.]);
    pool.remove(redirected)?;
    // Observe all siblings after all writes and after retiring every parent.
    for (agent, &child) in children.iter().enumerate().skip(1).rev() {
        assert_eq!(pool.len(child)?, rows + 1);
        let exported = pool.materialize_sequence(child)?;
        let layer = &exported.layers[0];
        assert_eq!(layer.key[..rows * 2], seed_kv.layers[0].key);
        assert_eq!(layer.value[..rows * 3], seed_kv.layers[0].value);
        assert_eq!(layer.key[rows * 2..], [0.25, 0.5]);
        assert_eq!(
            layer.value[rows * 3..],
            [(agent + 1) as f32, -2., agent as f32]
        );
        pool.remove(child)?;
    }
    assert_eq!(pool.resident_bytes(), 0);
    drop(pool);
    assert_eq!(meter.page_traffic().store_bytes, 0);
    Ok(results)
}

#[test]
fn eight_agents_share_full_pages_and_split_only_partial_tails() -> anyhow::Result<()> {
    let graph = fixture_with_geometry(PREFIX + PAGE, 3)?;
    let region = KvRowRegion::probe(&graph, fixture_binding(&graph, PREFIX + PAGE)).unwrap();
    let cpu = CpuExecutionProvider::new()?;
    let step = PagedKvStep::new(StateProgram::select(region, &[&cpu])?.program.unwrap());
    for rows in [PREFIX, PREFIX + 3] {
        let independent = run(&step, rows, AGENTS)?;
        let forked = run(&step, rows, 1)?;
        assert_eq!(independent, forked);
    }
    Ok(())
}

/// Both tiers use Host storage. Evict a shared tail before the first
/// divergent append, then compare each decoder with an unshared prefix.
#[test]
fn cold_prefix_forks_survive_abort_rewind_and_parent_retirement() -> anyhow::Result<()> {
    let graph = fixture_with_geometry(64, 3)?;
    let cpu = CpuExecutionProvider::new()?;
    let decoder = || -> anyhow::Result<_> {
        let region = KvRowRegion::probe(&graph, fixture_binding(&graph, 64)).unwrap();
        Ok(PagedKvStep::new(
            StateProgram::select(region, &[&cpu])?.program.unwrap(),
        ))
    };
    let decoders = [decoder()?, decoder()?];
    let rows = 2 * PAGE + 3;
    for cut in [0, PAGE - 1, PAGE, PAGE + 1, PAGE + 3, 2 * PAGE, rows] {
        let mut pool = PagedKvCache::new_with_layer_tensor_configs(
            PAGE,
            KvDType::F32,
            vec![nxrt_kv::LayerTensorConfig::with_widths(1, 2, 3)],
            3,
        );
        let meter = Arc::new(KvTelemetry::default());
        pool.page_table.attach_telemetry(meter.clone());
        let root = seed(&mut pool, rows)?;
        let original = pool.materialize_sequence(root)?;
        let left = pool.fork(root, cut)?;
        let right = pool.fork(root, rows)?;
        pool.rewind_to(right, cut)?;
        let shared = cut.div_ceil(PAGE);
        assert_eq!(pool.page_table.live_page_counts(), (3, shared));
        assert_eq!(pool.evict(nxrt_kv::EvictionPolicy::Lru, 3), 3);
        assert_eq!(pool.page_table.sequence_hot_pages(root), 0);
        assert_eq!(
            meter.page_traffic().migration_bytes,
            (3 * PAGE_BYTES) as u64
        );
        assert_eq!(meter.page_traffic().cow_bytes, 0);

        let cancelled = feeds(&[-100., -100., -100.]);
        drop(decoders[0].stage(&mut pool, left, KvRowInputs::unmasked(&cancelled))?);
        assert_eq!(pool.page_table.live_page_counts(), (3, shared));
        assert_eq!(
            pool.materialize_sequence(root)?.layers[0].value,
            original.layers[0].value
        );
        pool.remove(root)?;
        let mut committed = Vec::new();
        for (branch, decoder) in [right, left].into_iter().zip(&decoders) {
            let suffix = [10. + committed.len() as f32, -3., 4.];
            let row = feeds(&suffix);
            let inputs = KvRowInputs::unmasked(&row);
            let mut control = cache(PAGE, 5, 1, 3)?;
            let own = seed(&mut control, cut)?;
            let expected = decoder.stage(&mut control, own, inputs)?;
            let before = meter.page_traffic();
            let candidate = decoder.stage(&mut pool, branch, inputs)?;
            assert_eq!(candidate.contexts(), expected.contexts(), "cut {cut}");
            let after = meter.page_traffic();
            let copied = u64::from(!cut.is_multiple_of(PAGE));
            assert_eq!(after.cow_pages - before.cow_pages, copied, "cut {cut}");
            assert_eq!(
                after.cow_bytes - before.cow_bytes,
                copied * PAGE_BYTES as u64,
                "cut {cut}"
            );
            committed.push((candidate.commit(), suffix));
        }
        pool.remove(left)?;
        pool.remove(right)?;
        for (child, suffix) in committed {
            pool.evict(nxrt_kv::EvictionPolicy::Lru, 3);
            assert_eq!(pool.prefetch(child, cut, cut + 1)?, 1);
            let actual = pool.materialize_sequence(child)?;
            assert_eq!(actual.sequence_len, cut + 1);
            assert_eq!(
                &actual.layers[0].value[..cut * 3],
                &original.layers[0].value[..cut * 3]
            );
            assert_eq!(actual.layers[0].value[cut * 3..], suffix);
            assert_eq!(actual.layers[0].key, [0.25, 0.5].repeat(cut + 1));
            pool.remove(child)?;
        }
        assert_eq!(pool.page_table.live_page_counts(), (0, 0));
        drop(pool);
        assert_eq!(meter.page_traffic().store_bytes, 0);
    }
    Ok(())
}
