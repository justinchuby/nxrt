//! Resume a dense checkpoint on the paged reader, then reorder live branches.
use super::*;
use nxrt_ir::state::{KvHistory, NativeKvInput};
use nxrt_kv::{KvTelemetry, LayerTensorConfig, PageTable};

const PAGE: usize = 16;
const WIDTH: usize = 32;
const LANES: usize = 8;
const EDGE: usize = 32 * 1024;
const ROW_BYTES: usize = 2 * WIDTH * size_of::<f32>();

fn leased(layer: LayerTensorConfig, pages: usize) -> anyhow::Result<PagedKvCache> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};
    let layers = vec![layer];
    let quant = nxrt_kv::KvQuantConfig::homogeneous(KvDType::F32, 1);
    let bytes = PageTable::planned_pool_bytes(PAGE, pages, &layers, Some(&quant));
    let governor = LedgerGovernor::new(LeaseLedger::new(0, bytes, 0));
    Ok(PagedKvCache::new_leased(
        PAGE,
        KvDType::F32,
        layers,
        pages,
        &governor,
        Tier::Host,
        HolderId::new(1),
    )?)
}

fn region(rows: usize) -> anyhow::Result<KvRowRegion> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("history")?;
    let mut input = |name, heads: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), heads.into(), 1.into(), WIDTH.into()],
        )
    };
    let q = input("q", 2)?;
    let k = input("k", 1)?;
    let v = input("v", 1)?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    let context = next.attention(&mut g.ops(), &q, None)?;
    g.output("context", &context)?;
    g.kv_state_output("next", &next)?;
    let graph = g.finish()?;
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: rows.try_into()?,
    };
    Ok(KvRowRegion::native(&graph, input)
        .map_err(anyhow::Error::msg)?
        .unwrap())
}

#[test]
fn incomplete_import_retires_its_pages_and_preserves_the_live_history() -> anyhow::Result<()> {
    let store = PagedKvStore::new(leased(LayerTensorConfig::with_widths(2, 2, 3), 2)?)?;
    let history = KvHistory {
        batch: 1,
        heads: 2,
        length: PAGE,
        key_width: 2,
        value_width: 3,
    };
    let pair = |rows: usize| {
        [2, 3].map(|width| {
            let data = (0..2 * rows * width).map(|i| i as f32).collect::<Vec<_>>();
            Tensor::from_f32(&[1, 2, rows, width], &data).unwrap()
        })
    };
    let source = pair(PAGE);
    let live = store.import_history(history, &source)?;
    let too_long = KvHistory {
        length: PAGE + 1,
        ..history
    };
    let err = store.import_history(too_long, &source).err().unwrap();
    assert!(err.to_string().contains("component 0"), "{err:#}");
    // Enough free space for the first page only. Retire the incomplete
    // import before attempting another one on the same pool.
    assert!(store.import_history(too_long, &pair(PAGE + 1)).is_err());
    assert_eq!(store.live_page_counts()?, (1, 0));
    let retry = store.import_history(history, &source)?;
    for state in [&live, &retry] {
        let snapshot = state.export()?;
        assert_eq!(snapshot.layers[0].key, source[0].to_vec_f32());
        assert_eq!(snapshot.layers[0].value, source[1].to_vec_f32());
    }
    Ok(())
}

#[test]
fn resume_and_reorder_imported_branches() -> anyhow::Result<()> {
    for roots in [1, LANES] {
        run(roots, 4 * PAGE, Reader::Cpu)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive Drift Metal placement and a fresh process"]
fn metal_shared_prefix() -> anyhow::Result<()> {
    run(1, EDGE, Reader::Metal)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement and a fresh process"]
fn metal_independent_prefixes() -> anyhow::Result<()> {
    run(LANES, EDGE, Reader::Metal)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement with shared FP32 and INT32 storage"]
fn metal_independent_shared_storage() -> anyhow::Result<()> {
    run(LANES, EDGE, Reader::SharedMetal)
}

// Same default device as the Drift Metal backend. Observe only completed
// phases. These snapshots do not bound allocations within an invocation.
#[cfg(target_os = "macos")]
fn metal_bytes() -> usize {
    use std::ffi::{c_char, c_void};
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }
    #[link(name = "objc")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend(device: *mut c_void, selector: *mut c_void) -> usize;
        fn objc_release(object: *mut c_void);
    }
    // SAFETY: Create returns a retained MTLDevice. currentAllocatedSize
    // takes no arguments and returns NSUInteger. Balance the retain here.
    unsafe {
        let device = MTLCreateSystemDefaultDevice();
        assert!(!device.is_null());
        let bytes = objc_msgSend(device, sel_registerName(c"currentAllocatedSize".as_ptr()));
        objc_release(device);
        bytes
    }
}

enum Reader {
    Cpu,
    Metal,
    SharedMetal,
}

fn run(roots: usize, edge: usize, reader_kind: Reader) -> anyhow::Result<()> {
    let shared = matches!(reader_kind, Reader::SharedMetal);
    let plugin = match reader_kind {
        Reader::Cpu => None,
        _ => Some(metal()?),
    };
    let full = edge / PAGE;
    let capacity = roots * full + 2 * LANES;
    let mut pool = leased(LayerTensorConfig::with_widths(1, WIDTH, WIDTH), capacity)?;
    let meter = Arc::new(KvTelemetry::default());
    pool.page_table.attach_telemetry(meter.clone());
    let store = PagedKvStore::new(pool)?;
    let history = KvHistory {
        batch: 1,
        heads: 1,
        length: edge - 1,
        key_width: WIDTH,
        value_width: WIDTH,
    };
    let sample = |phase: &str| {
        #[cfg(target_os = "macos")]
        if plugin.is_some() {
            eprintln!("phase={phase} metal_bytes={}", metal_bytes());
        }
        #[cfg(not(target_os = "macos"))]
        let _ = phase;
    };
    let shape = [1, 1, edge - 1, WIDTH];
    let source = {
        let mut values = vec![0.; (edge - 1) * WIDTH];
        values[..WIDTH].fill(edge as f32);
        values[(edge - 2) * WIDTH..].fill(-(edge as f32) / 2.);
        [
            Tensor::zeros(DataType::Float32, shape.to_vec())?,
            Tensor::from_f32(&shape, &values)?,
        ]
    };
    let mut parents = Vec::new();
    for _ in 0..roots {
        let head = StateHandle::new(store.import_history(history, &source)?);
        parents.push(head.pin()?);
    }
    drop(source);
    sample("imported");
    let children = (0..LANES)
        .map(|i| parents[i % roots].fork())
        .collect::<Vec<_>>();
    // Every last partial page is replaced by a private full page. Reserve
    // one extra block per child for the following step across the boundary.
    let blocks = roots * (full - 1) + 2 * LANES;
    let layout = ReplicaLayout {
        blocks,
        blocks_per_sequence: full + 1,
        batch: LANES,
        queries: LANES,
    };
    let table = LANES * (full + 1) * 4;
    let pool_bytes = blocks * PAGE * ROW_BYTES + table;
    let (mut reader, budget) = if shared {
        let ep = plugin.as_ref().unwrap();
        let budget = pool_bytes + (3 * LANES + 1) * 4;
        let replica = store.shared_replica(
            layout,
            &HostTensorAllocator::standalone(),
            &ep.shared_tensor_allocator()?.unwrap(),
            &nxrt_engine::ProcessorAllocationScope::standalone(budget as u64),
        )?;
        assert_eq!(replica.payload_bytes(), budget);
        let reader = replica.compile_rows(
            region(edge + 1)?,
            InferenceSession::builder().execution_provider(ep.clone()),
        )?;
        assert!(
            reader.graph().num_nodes() > 0
                && reader.graph().nodes().values().all(is_plugin_fused_node)
        );
        (reader, budget)
    } else {
        let budget = pool_bytes + LANES * (8 + 4 * WIDTH * 4);
        (
            boundary_reader(&store, plugin.as_ref(), layout, region(edge + 1)?, budget)?,
            budget,
        )
    };
    sample("compiled");
    for step in 0..2 {
        let lanes =
            std::array::from_fn::<_, LANES, _>(|i| if step == 0 { i } else { LANES - 1 - i });
        // The first and last imported rows sum to edge / 2. Uniform
        // attention gives lane + 1.5, then lane + 2 after reordering.
        let values = lanes.map(|i| {
            let value = if step == 0 {
                (i + 1) as f32 * edge as f32
            } else {
                i as f32 + 2. + edge as f32 / 2.
            };
            [value; WIDTH]
        });
        let rows = values.each_ref().map(|v| {
            [
                ("q", &[0.; 2 * WIDTH][..]),
                ("k", &[0.; WIDTH]),
                ("v", &v[..]),
            ]
        });
        let batch = lanes
            .iter()
            .zip(&rows)
            .map(|(&i, row)| (reserve(&children[i]), KvRowInputs::unmasked(row)))
            .collect();
        let (steps, writes) = reader.stage(batch)?;
        assert_eq!(steps.len(), LANES);
        for (candidate, i) in steps.into_iter().zip(lanes) {
            assert_eq!(candidate.contexts().len(), 1);
            let ctx = &candidate.contexts()[0];
            assert_eq!(ctx.len(), 2 * WIDTH);
            let expected = i as f32 + 1.5 + 0.5 * step as f32;
            assert!(
                ctx.iter().all(|v| (v - expected).abs() < 1e-4),
                "lane {i} at step {step}: {ctx:?}"
            );
            assert_eq!(candidate.publish()?.state.get().rows(), edge + step);
        }
        let pages = if step == 0 { blocks - LANES } else { LANES };
        let copied = if step == 0 { pages * PAGE } else { LANES };
        let indices = if shared && step == 0 {
            // Shared tensors start zeroed. Skip the padding column
            // and occurrences of the first physical page.
            table - (LANES + LANES / roots) * 4
        } else if step == 1 && roots == 1 {
            LANES * 2 * 4
        } else {
            table
        };
        assert_eq!(
            writes,
            ReplicaWrites {
                pages,
                kv_bytes: copied * ROW_BYTES,
                cleared_bytes: if step == 0 && !shared {
                    LANES * PAGE * ROW_BYTES
                } else {
                    0
                },
                index_bytes: indices
            }
        );
        let traffic = meter.page_traffic();
        assert_eq!(
            traffic.peak_store_bytes,
            (capacity * PAGE * ROW_BYTES) as u64
        );
        assert_eq!(traffic.cow_pages, LANES as u64);
        assert_eq!(traffic.cow_bytes, (LANES * PAGE * ROW_BYTES) as u64);
        assert_eq!(
            store.live_page_counts()?,
            (roots * full + (step + 1) * LANES, roots * (full - 1))
        );
        eprintln!(
            "roots={roots} edge={edge} step={step} budget={budget} peak={} cow={} writes={writes:?}",
            traffic.peak_store_bytes, traffic.cow_bytes
        );
        sample(if step == 0 { "appended" } else { "reordered" });
    }
    drop((reader, parents, children));
    assert_eq!(store.live_page_counts()?, (0, 0));
    drop(store);
    assert_eq!(meter.page_traffic().store_bytes, 0);
    sample("released");
    Ok(())
}

#[path = "import/sessions.rs"]
mod sessions;
