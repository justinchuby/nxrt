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
    let page_bytes = cache.page_table.bytes_per_page();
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
    let mut flat = open(KvOwner::dense(capacity))?;
    let pair = [
        Tensor::zeros(DataType::Float32, vec![1, 1, EDGE - 1, 2])?,
        Tensor::from_f32(&[1, 1, EDGE - 1, 2], &vec![0.25; (EDGE - 1) * 2])?,
    ];
    let mut past = paged.initial("history", pair.clone())?;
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
        let split = u64::from(!prefix.is_multiple_of(PAGE));
        assert_eq!(meter.snapshot().allocations - pages, 1);
        assert_eq!(after.cow_pages - before.cow_pages, split);
        assert_eq!(after.cow_bytes - before.cow_bytes, split * page_bytes);
        assert_eq!(after.snapshot_pages, 0);
        assert_eq!(after.migration_pages, 0);
        assert_eq!(after.peak_store_bytes, pool_bytes);
        assert_eq!(
            store.live_page_counts()?,
            (prefix.div_ceil(PAGE) + 1, prefix / PAGE)
        );

        let want = flat.invoke(&feeds, &[("history", &control)])?;
        for name in ["global", "logits", "score"] {
            let (got, expected) = (out.tensor(name)?, want.tensor(name)?);
            assert_eq!(got.shape, expected.shape);
            for (v, w) in got.to_vec_f32().iter().zip(expected.to_vec_f32()) {
                assert!((v - w).abs() < 3e-5, "{name} at {prefix}: {v} vs {w}");
            }
        }
        past = out.state("extended")?.clone();
        control = want.state("extended")?.clone();
        // Positive control using the same store and the actual K and V size.
        let (pair, hits) = allocation_observer::watched([one_field, (prefix + 1) * LANE], || {
            past.export().map_err(anyhow::Error::from)
        });
        let pair = pair?;
        assert!(hits[1] >= 2, "expected both flat payloads, saw {hits:?}");
        for (got, expected) in pair.iter().zip(control.export()?) {
            assert_eq!(got.as_bytes(), expected.as_bytes());
        }
    }
    drop(past);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}
