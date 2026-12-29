//! Observe the whole synchronous invocation, including projections and logits.
use super::*;
use nxrt_kv::{KvTelemetry, LayerTensorConfig};

#[test]
fn projected_decode_borrows_rows_without_flat_history_allocations() -> anyhow::Result<()> {
    const PAGE: usize = 16;
    const EDGE: usize = 32 * 1024;
    const LANE: usize = 2 * size_of::<f32>();
    let mut cache = PagedKvCache::new_with_layer_tensor_configs(
        PAGE,
        KvDType::F32,
        vec![LayerTensorConfig::with_widths(1, 2, 2)],
        EDGE / PAGE + 2,
    );
    let meter = Arc::new(KvTelemetry::default());
    cache.page_table.attach_telemetry(meter.clone());
    let pool_bytes = meter.page_traffic().store_bytes;
    let store = PagedKvStore::new(cache)?;
    let counts = StoreCounts::chunks();
    let capacity = (EDGE + 2).try_into()?;
    let (graph, weights) = reload(Readout::Logits)?;
    let open = |owner| {
        InvocationSession::new(
            graph.clone(),
            weights.clone(),
            cpu()?,
            &[("history", owner)],
        )
        .map_err(anyhow::Error::from)
    };
    let mut paged = open(KvOwner::with_store(capacity, counts.observe(store.clone())))?;
    let fixed_bytes = ((EDGE + 2) * 2 * LANE) as u64;
    let (fixed_store, books) = contiguous(EDGE + 2, fixed_bytes);
    let fixed_counts = StoreCounts::chunks();
    let mut fixed = open(KvOwner::with_store(
        capacity,
        fixed_counts.observe(fixed_store.clone()),
    ))?;
    let mut flat = open(KvOwner::dense(capacity))?;
    let pair = [
        Tensor::zeros(DataType::Float32, vec![1, 1, EDGE - 1, 2])?,
        Tensor::from_f32(&[1, 1, EDGE - 1, 2], &vec![0.25; (EDGE - 1) * 2])?,
    ];
    let mut past = paged.initial("history", pair.clone())?;
    let mut linear = fixed.initial("history", pair.clone())?;
    let mut control = flat.initial("history", pair)?;
    for prefix in [EDGE - 1, EDGE, EDGE + 1] {
        let x = Tensor::from_f32(&[1, 1, 3], &[0.25, -0.5, 0.5])?;
        let mask = visible(1, prefix)?;
        let index = Tensor::from_i64(&[], &[1])?;
        let feeds = [("hidden", &x), ("visible", &mask), ("index", &index)];
        let before = meter.page_traffic();
        let pages = meter.snapshot().allocations;
        let reads = store.invocation_bytes_read();
        let (i, e, a) = counts.calls();
        // Exclude feed creation and explicit inspection. Count Rust allocator
        // requests on this thread, including zeroed allocations and reallocs.
        let (out, [bytes, largest]) = allocation_observer::requested_bytes(|| {
            paged
                .invoke(&feeds, &[("history", &past)])
                .map_err(anyhow::Error::from)
        });
        let out = out?;
        println!("prefix={prefix} requested={bytes} largest={largest}");
        let one_field = prefix * LANE;
        assert!(
            largest < one_field,
            "history-sized request at prefix {prefix}: {largest} bytes"
        );
        // The first invocation also initializes the tensor stages. On later
        // steps even fragmented requests together must fit below one field.
        if prefix >= EDGE {
            assert!(
                bytes < one_field,
                "{bytes} requested bytes at prefix {prefix}"
            );
        }
        assert!(!paged.has_tensor_projection());
        assert_eq!(counts.calls(), (i, e, a + 1));
        // Two heads borrow one whole bank and one visible pair each.
        assert_eq!(
            store.invocation_bytes_read() - reads,
            (2 * (prefix + 2) * 2 * LANE) as u64
        );
        let after = meter.page_traffic();
        let checkout = u64::from(prefix.is_multiple_of(PAGE));
        assert_eq!(meter.snapshot().allocations - pages, checkout);
        assert_eq!(after.cow_pages - before.cow_pages, 0);
        assert_eq!(after.cow_bytes - before.cow_bytes, 0);
        assert_eq!(after.snapshot_pages, 0);
        assert_eq!(after.migration_pages, 0);
        assert_eq!(after.peak_store_bytes, pool_bytes);
        assert_eq!(
            store.live_page_counts()?,
            ((prefix + 1).div_ceil(PAGE), prefix.div_ceil(PAGE))
        );

        let reads = fixed_store.invocation_bytes_read();
        let (i, e, a) = fixed_counts.calls();
        let (next, [total, largest]) = allocation_observer::requested_bytes(|| {
            fixed
                .invoke(&feeds, &[("history", &linear)])
                .map_err(anyhow::Error::from)
        });
        let next = next?;
        assert!(
            largest < one_field,
            "contiguous request {largest} at {prefix}"
        );
        if prefix >= EDGE {
            assert!(total < one_field, "contiguous total {total} at {prefix}");
        }
        assert_eq!(fixed_counts.calls(), (i, e, a + 1));
        assert_eq!(fixed_store.fork_bytes_copied(), 0);
        assert_eq!(
            fixed_store.invocation_bytes_read() - reads,
            (2 * (prefix + 2) * 2 * LANE) as u64
        );
        assert_eq!(books.used(Tier::Host), fixed_bytes);
        assert!(!fixed.has_tensor_projection());
        let want = flat.invoke(&feeds, &[("history", &control)])?;
        assert!(flat.has_tensor_projection());
        for name in ["global", "logits", "score"] {
            let (got, expected) = (out.tensor(name)?, want.tensor(name)?);
            let contiguous = next.tensor(name)?;
            assert_eq!(contiguous.shape, got.shape);
            assert_eq!(contiguous.as_bytes(), got.as_bytes());
            assert_eq!(got.shape, expected.shape);
            for (v, w) in got.to_vec_f32().iter().zip(expected.to_vec_f32()) {
                assert!((v - w).abs() < 3e-5, "{name} at {prefix}: {v} vs {w}");
            }
        }
        past = out.state("extended")?.clone();
        linear = next.state("extended")?.clone();
        control = want.state("extended")?.clone();
        // A process-wide standalone cache hit can hide both allocations.
        // Give this positive control its own cold pool for each extent.
        let final_field = (prefix + 1) * LANE;
        let payload = (2 * final_field) as u64;
        let (host, ledger, _memory) = staging_allocator(payload)?;
        let (pair, hits) = allocation_observer::watched([one_field, final_field], || {
            past.export_in(&host).map_err(anyhow::Error::from)
        });
        let pair = pair?;
        assert_eq!(ledger.used(Tier::Host), payload);
        assert_eq!(
            hits,
            [0, 2],
            "only the final K and V payloads should be allocated"
        );
        for ((got, expected), contiguous) in
            pair.iter().zip(control.export()?).zip(linear.export()?)
        {
            assert_eq!(got.as_bytes(), expected.as_bytes());
            assert_eq!(contiguous.as_bytes(), expected.as_bytes());
        }
    }
    drop((past, linear));
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn eight_branches_copy_a_partial_tail_only_on_conflict() -> anyhow::Result<()> {
    use nxrt_session::state::StateStorageUsage;

    const PAGE: usize = 16;
    const EDGE: usize = 32 * 1024;
    const BRANCHES: usize = 8;
    const PAGES: usize = EDGE / PAGE;
    const BYTES: usize = PAGE * 4 * size_of::<f32>();
    let mut cache = PagedKvCache::new_with_layer_tensor_configs(
        PAGE,
        KvDType::F32,
        vec![LayerTensorConfig::with_widths(1, 2, 2)],
        PAGES + BRANCHES - 1,
    );
    let meter = Arc::new(KvTelemetry::default());
    cache.page_table.attach_telemetry(meter.clone());
    let store = PagedKvStore::new(cache)?;
    let owner = KvOwner::with_store(EDGE.try_into()?, Arc::new(store.clone()));
    let mut s = session(native::reload()?.0, cpu()?, &owner)?;
    let prefix = s.initial(
        "kv_tensor_0",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, EDGE - 1, 2])?,
            Tensor::zeros(DataType::Float32, vec![1, 1, EDGE - 1, 2])?,
        ],
    )?;
    let before = meter.page_traffic();
    let mut children = Vec::new();
    for i in 0..BRANCHES {
        let out = step(&mut s, &prefix, (i + 1) as f32)?;
        children.push(out.state("next")?.clone());
        let after = meter.page_traffic();
        assert_eq!(after.cow_pages - before.cow_pages, i as u64);
        assert_eq!(after.cow_bytes - before.cow_bytes, (i * BYTES) as u64);
    }
    assert!(!s.has_tensor_projection());
    let usage = StateStorageUsage::measure(std::iter::once(&prefix).chain(&children))?;
    assert_eq!(usage.shared_units, PAGES);
    assert_eq!(usage.cow_units, BRANCHES - 1);
    assert_eq!(
        usage.cow_bytes,
        meter.page_traffic().cow_bytes - before.cow_bytes
    );
    assert_eq!(
        StateStorageUsage::measure([&prefix, &children[0]])?.cow_bytes,
        0
    );
    let selected = StateStorageUsage::measure([&children[1], &children[1], &children[7]])?;
    assert_eq!(
        (selected.cow_units, selected.cow_bytes),
        (2, 2 * BYTES as u64)
    );
    assert_eq!(usage.unique_units, PAGES + BRANCHES - 1);
    assert_eq!(usage.unique_bytes, (usage.unique_units * BYTES) as u64);
    assert_eq!(
        usage.referenced_bytes,
        ((1 + BRANCHES) * PAGES * BYTES) as u64
    );
    assert_eq!(prefix.history()?.length, EDGE - 1);
    for field in prefix.export()? {
        assert!(field.as_bytes().iter().all(|&b| b == 0));
    }
    for (i, branch) in children.iter().enumerate() {
        let x = (i + 1) as f32;
        let [k, v] = branch.export()?;
        assert_eq!(&k.to_vec_f32()[(EDGE - 1) * 2..], &[x, 1.]);
        assert_eq!(&v.to_vec_f32()[(EDGE - 1) * 2..], &[x, 2. * x]);
    }
    drop((prefix, children));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn tensor_fallback_keeps_all_full_pages_across_32k() -> anyhow::Result<()> {
    const PAGE: usize = 16;
    const EDGE: usize = 32 * 1024;
    let mut cache = PagedKvCache::new_with_layer_tensor_configs(
        PAGE,
        KvDType::F32,
        vec![LayerTensorConfig::with_widths(1, 2, 2)],
        EDGE / PAGE + 2,
    );
    let meter = Arc::new(KvTelemetry::default());
    cache.page_table.attach_telemetry(meter.clone());
    let store = PagedKvStore::new(cache)?;
    let owner = KvOwner::with_store((EDGE + 2).try_into()?, Arc::new(store.clone()));
    let tensor = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::for_ort_plugin()?));
    let mut s = session(native::reload()?.0, tensor, &owner)?;
    assert!(s.row_provider().is_none());
    let mut state = s.initial(
        "kv_tensor_0",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, EDGE - 1, 2])?,
            Tensor::zeros(DataType::Float32, vec![1, 1, EDGE - 1, 2])?,
        ],
    )?;
    for (i, prefix) in [EDGE - 1, EDGE, EDGE + 1].into_iter().enumerate() {
        let allocated = meter.snapshot().allocations;
        let x = (i + 1) as f32;
        let out = step(&mut s, &state, x)?;
        let next = out.state("next")?;
        assert_eq!(
            meter.snapshot().allocations - allocated,
            u64::from(prefix.is_multiple_of(PAGE))
        );
        assert_eq!(meter.page_traffic().cow_pages, 0);
        assert_eq!(
            store.live_page_counts()?,
            ((prefix + 1).div_ceil(PAGE), prefix.div_ceil(PAGE))
        );
        assert_eq!(state.history()?.length, prefix);
        assert_eq!(next.history()?.length, prefix + 1);
        let [k, v] = next.export()?;
        assert_eq!(&k.to_vec_f32()[prefix * 2..], &[x, 1.]);
        assert_eq!(&v.to_vec_f32()[prefix * 2..], &[x, 2. * x]);
        if !prefix.is_multiple_of(PAGE) {
            // The same row is now occupied. Keep the complete pages and
            // rebuild the conflicting tail from the projected tensors.
            let sibling = step(&mut s, &state, -x)?;
            let rebuilt = sibling.state("next")?;
            // The tensor result supplied every row in this new page.
            let usage = nxrt_session::state::StateStorageUsage::measure([next, rebuilt])?;
            assert_eq!((usage.cow_units, usage.cow_bytes), (0, 0));
            let [sk, sv] = rebuilt.export()?;
            assert_eq!(&sk.to_vec_f32()[prefix * 2..], &[-x, 1.]);
            assert_eq!(&sv.to_vec_f32()[prefix * 2..], &[-x, -2. * x]);
            assert_eq!(meter.snapshot().allocations - allocated, 1);
            assert_eq!(meter.page_traffic().cow_pages, 0);
            for (actual, pinned) in next.export()?.iter().zip([k, v]) {
                assert_eq!(actual.as_bytes(), pinned.as_bytes());
            }
        }
        state = next.clone();
    }
    drop(state);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}
