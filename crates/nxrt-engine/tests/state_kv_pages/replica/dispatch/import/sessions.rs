//! Alternate two independently compiled batch widths on a single committed history.
use super::*;
use nxrt_engine::{ProcessorAllocationRole, ProcessorAllocationScope};
use std::time::Instant;

enum Readers {
    Private,
    Shared,
    ReplaceDecoder,
}

#[test]
fn sibling_sessions_reuse_the_pool_across_batch_changes() -> anyhow::Result<()> {
    for readers in [Readers::Private, Readers::Shared] {
        alternate(None, 4 * PAGE, readers)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive Drift Metal placement with shared FP32 and INT32 storage"]
fn metal_private_replicas() -> anyhow::Result<()> {
    alternate(Some(metal()?), EDGE, Readers::Private)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement with shared FP32 and INT32 storage"]
fn metal_one_replica() -> anyhow::Result<()> {
    alternate(Some(metal()?), EDGE, Readers::Shared)
}

#[test]
fn replacement_decoder_inherits_the_live_table() -> anyhow::Result<()> {
    alternate(None, 4 * PAGE, Readers::ReplaceDecoder)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement with shared FP32 and INT32 storage"]
fn metal_replacement_decoder_inherits_the_live_table() -> anyhow::Result<()> {
    alternate(Some(metal()?), EDGE, Readers::ReplaceDecoder)
}

fn alternate(
    ep: Option<Arc<PluginExecutionProvider>>,
    edge: usize,
    readers: Readers,
) -> anyhow::Result<()> {
    let shared = !matches!(readers, Readers::Private);
    let replace = matches!(readers, Readers::ReplaceDecoder);
    let blocks = edge / PAGE + 1;
    let store = PagedKvStore::new(leased(LayerTensorConfig::new(1, WIDTH), blocks + 1)?)?;
    let rows = edge - LANES;
    let shape = vec![1, 1, rows, WIDTH];
    let head = StateHandle::new(store.import_history(
        KvHistory {
            batch: 1,
            heads: 1,
            length: rows,
            key_width: WIDTH,
            value_width: WIDTH,
        },
        &[
            Tensor::zeros(DataType::Float32, shape.clone())?,
            Tensor::from_f32(&shape, &vec![1.; rows * WIDTH])?,
        ],
    )?);
    let bytes = |batch| blocks * PAGE * ROW_BYTES + (batch * blocks + 3 * batch + 1) * 4;
    let budget = bytes(LANES) + if shared { blocks * 4 } else { bytes(1) };
    let scope = ProcessorAllocationScope::standalone(budget as u64);
    let allocate = |batch| -> anyhow::Result<_> {
        let layout = ReplicaLayout {
            blocks,
            blocks_per_sequence: blocks,
            batch,
            queries: batch,
        };
        let host = HostTensorAllocator::standalone();
        let replica = match &ep {
            None => store.host_replica(layout, &host)?,
            Some(plugin) => store.shared_replica(
                layout,
                &host,
                &plugin.shared_tensor_allocator()?.unwrap(),
                &scope,
            )?,
        };
        assert_eq!(replica.payload_bytes(), bytes(batch));
        Ok(replica.into_reader_group())
    };
    let builder = || match &ep {
        Some(plugin) => InferenceSession::builder().execution_provider(plugin.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let capacity = edge + PAGE;
    let group = allocate(LANES)?;
    let mut wide = group.compile_rows(LANES, LANES, region(capacity)?, builder())?;
    assert!(
        group
            .compile_rows(LANES + 1, LANES + 1, region(capacity)?, builder())
            .is_err()
    );
    let other = if shared {
        group
    } else {
        drop(group);
        allocate(1)?
    };
    let mut single = other.compile_rows(1, 1, region(capacity)?, builder())?;
    let replacement = replace
        .then(|| other.compile_rows(1, 1, region(capacity)?, builder()))
        .transpose()?;
    drop(other);
    let role = ProcessorAllocationRole::SemanticState;
    if ep.is_some() {
        assert!(scope.reserve_external(1, role).is_err());
        for reader in [&wide, &single].into_iter().chain(&replacement) {
            assert!(
                reader.graph().num_nodes() > 0
                    && reader.graph().nodes().values().all(is_plugin_fused_node)
            );
        }
    }
    let mut length = rows;
    let mut sum = rows as f32;
    let mut run = |reader: &mut nxrt_engine::native_decode::ReplicaRowSession,
                   count: usize,
                   copied: usize|
     -> anyhow::Result<()> {
        let values: Vec<_> = (1..=count)
            .map(|i| [((length + i) - rows) as f32 * edge as f32; WIDTH])
            .collect();
        let inputs: Vec<_> = values
            .iter()
            .map(|v| {
                [
                    ("q", &[0.; 2 * WIDTH][..]),
                    ("k", &[0.; WIDTH]),
                    ("v", &v[..]),
                ]
            })
            .collect();
        let feeds: Vec<_> = inputs
            .iter()
            .map(|row| KvRowInputs::unmasked(row))
            .collect();
        let start = Instant::now();
        let (mut steps, writes) = reader.stage_chunks([(reserve(&head), feeds)])?;
        let elapsed = start.elapsed();
        assert_eq!(writes.kv_bytes, copied * ROW_BYTES);
        if replace && length > edge && count == 1 {
            // The first decoder already installed the same page map.
            assert_eq!(writes.index_bytes, 0);
        }
        let chunk = steps.pop().unwrap();
        assert_eq!(chunk.contexts().len(), count);
        for (contexts, value) in chunk.contexts().iter().zip(values) {
            length += 1;
            sum += value[0];
            let expected = sum / length as f32;
            assert_eq!(contexts.len(), 1);
            assert_eq!(contexts[0].len(), 2 * WIDTH);
            assert!(
                contexts[0].iter().all(|x| (*x - expected).abs() < 0.001),
                "position {length} expected {expected}, got {contexts:?}"
            );
        }
        assert_eq!(
            chunk.publish_prefix(count.try_into()?)?.get().rows(),
            length
        );
        #[cfg(target_os = "macos")]
        if ep.is_some() {
            eprintln!(
                "shared={shared} rows={length} ns={} grant={budget} kv={} indices={} metal={}",
                elapsed.as_nanos(),
                writes.kv_bytes,
                writes.index_bytes,
                metal_bytes()
            );
        }
        let _ = elapsed;
        Ok(())
    };
    run(&mut wide, LANES, edge)?;
    run(&mut single, 1, if shared { 1 } else { edge + 1 })?;
    if let Some(next) = replacement {
        single = next;
    }
    run(&mut wide, LANES, if shared { LANES } else { LANES + 1 })?;
    drop(wide);
    run(&mut single, 1, if shared { 1 } else { LANES + 2 })?;
    drop(single);
    if ep.is_some() {
        scope.reserve_external(budget as u64, role)?;
    }
    drop(head);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
#[ignore = "requires exclusive Drift Metal placement with shared FP32 and INT32 storage"]
fn metal_sibling_table_budget_released_on_drop() -> anyhow::Result<()> {
    let ep = metal()?;
    let store = PagedKvStore::new(leased(LayerTensorConfig::new(1, WIDTH), 2)?)?;
    let layout = ReplicaLayout {
        blocks: 2,
        blocks_per_sequence: 2,
        batch: 3,
        queries: 3,
    };
    let bytes = 2 * PAGE * ROW_BYTES + (6 + 3 + 3 + 4) * 4;
    let scope = ProcessorAllocationScope::standalone((bytes + 16) as u64);
    let group = store
        .shared_replica(
            layout,
            &HostTensorAllocator::standalone(),
            &ep.shared_tensor_allocator()?.unwrap(),
            &scope,
        )?
        .into_reader_group();
    let compile = |n| {
        group.compile_rows(
            n,
            n,
            region(2 * PAGE)?,
            InferenceSession::builder().execution_provider(ep.clone()),
        )
    };
    // Invalid append geometry declines after reserving the small table.
    // Its credit must be available to the next compatible reader.
    let invalid = group
        .compile_rows(
            1,
            2,
            region(2 * PAGE)?,
            InferenceSession::builder().execution_provider(ep.clone()),
        )
        .err()
        .expect("an appending reader needs one table row per query");
    assert!(
        invalid.to_string().contains("one table row per query"),
        "{invalid:#}"
    );
    let first = compile(1)?;
    let same = compile(1)?;
    drop(first);
    let busy = compile(2)
        .err()
        .expect("two additional tables exceed the scope");
    assert!(
        busy.to_string().contains("reserve the sibling page table"),
        "{busy:#}"
    );
    // Another reader with the original width needs no extra table.
    let full = compile(3)?;
    drop(same);
    let retry = compile(2)?;
    drop((group, full, retry));
    scope.reserve_external((bytes + 16) as u64, ProcessorAllocationRole::SemanticState)?;
    Ok(())
}
