//! Fork one immutable prefix, append a row, read twice and publish. Timings
//! end at synchronous publication. Validate every result outside the timer.
use super::*;
use nxrt_engine::{ProcessorAllocationScope, native_decode::PagedChunk};
use nxrt_kv::{KvTelemetry, LayerTensorConfig};
use nxrt_session::DevicePreference;
use std::time::{Duration, Instant};

const Q: [[f32; 8]; 2] = [
    [1., 0., 0., 1., -1., 1., 0.5, -0.5],
    [-1., 0., 1., 1., 0.5, 0., 0., -1.],
];

#[derive(Clone)]
struct Row {
    key: [f32; 4],
    value: [f32; 6],
}

impl Row {
    fn new(x: f32) -> Self {
        Self {
            key: [x, 1. - x, -0.5 * x, x + 0.5],
            value: [x, 1. + x, 0.25 * x, -2. * x, x - 1., 2. + x],
        }
    }

    fn ports(&self) -> [(&'static str, &[f32]); 4] {
        [
            ("q", &Q[0]),
            ("q2", &Q[1]),
            ("k", &self.key),
            ("v", &self.value),
        ]
    }
}

// Independent head-major present tensors and scalar FP64 softmax.
struct Oracle {
    key: Vec<f32>,
    value: Vec<f32>,
    contexts: [[f64; 12]; 2],
}

impl Oracle {
    fn new(rows: &[Row]) -> Self {
        let mut key = Vec::new();
        let mut value = Vec::new();
        for h in 0..2 {
            for row in rows {
                key.extend(&row.key[h * 2..h * 2 + 2]);
                value.extend(&row.value[h * 3..h * 3 + 3]);
            }
        }
        let contexts = Q.map(|q| {
            std::array::from_fn(|i| {
                let h = i / 3;
                let mut sum = 0.;
                let mut weighted = 0.;
                for row in rows {
                    let score = (0..2)
                        .map(|j| f64::from(q[2 * h + j]) * f64::from(row.key[2 * (h / 2) + j]))
                        .sum::<f64>();
                    let w = (score / 2f64.sqrt()).exp();
                    weighted += w * f64::from(row.value[3 * (h / 2) + i % 3]);
                    sum += w;
                }
                weighted / sum
            })
        });
        Self {
            key,
            value,
            contexts,
        }
    }

    fn check(&self, contexts: &[Vec<f32>], key: &[f32], value: &[f32]) {
        assert_eq!(key, self.key);
        assert_eq!(value, self.value);
        assert_eq!(contexts.len(), 2);
        for (actual, expected) in contexts.iter().zip(self.contexts) {
            assert_eq!(actual.len(), expected.len());
            for (&x, y) in actual.iter().zip(expected) {
                assert!((f64::from(x) - y).abs() < 3e-5, "{x} vs {y}");
            }
        }
    }
}

fn dense_graph(prefix: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let mut input = |name: &str, heads, rows, width| {
        let id = g.create_named_value(
            name,
            DataType::Float32,
            static_shape([1, heads, rows, width]),
        );
        g.add_input(id);
        id
    };
    let past = [input("past_k", 2, prefix, 2), input("past_v", 2, prefix, 3)];
    let inputs = [input("k", 2, 1, 2), input("v", 2, 1, 3)];
    let queries = [input("q", 4, 1, 2), input("q2", 4, 1, 2)];
    let [k, v] = [0, 1].map(|i| {
        let out = g.create_named_value(
            ["present_k", "present_v"][i],
            DataType::Float32,
            static_shape([1, 2, prefix + 1, 2 + i]),
        );
        let mut cat = Node::new(
            NodeId(0),
            "Concat",
            vec![Some(past[i]), Some(inputs[i])],
            vec![out],
        );
        cat.attributes.insert("axis".into(), Attribute::Int(2));
        g.insert_node(cat);
        out
    });
    for (q, name) in queries.into_iter().zip(["context", "second"]) {
        let y = g.create_named_value(name, DataType::Float32, static_shape([1, 4, 1, 3]));
        g.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v)],
            vec![y],
        ));
        g.add_output(y);
    }
    g.add_output(k);
    g.add_output(v);
    g
}

fn proof() -> anyhow::Result<KvRowRegion> {
    let graph = fixture_with_heads(64, 3, [None, None], 2, 4)?;
    let feedback = nxrt_ir::state::KvBinding {
        past: graph.inputs()[..2].try_into().unwrap(),
        present: Some(graph.outputs()[2..].try_into().unwrap()),
        capacity: 64.try_into()?,
    };
    Ok(KvRowRegion::probe(&graph, feedback).unwrap())
}

struct Work {
    prefix: Vec<Row>,
    tail: [Row; 2],
    expected: [Oracle; 2],
}

impl Work {
    fn new(n: usize) -> Self {
        let tail = [Row::new(-1.25), Row::new(2.5)];
        let mut prefix: Vec<_> = (0..n).map(|i| Row::new(i as f32 / 8.)).collect();
        let expected = tail.each_ref().map(|row| {
            prefix.push(row.clone());
            let result = Oracle::new(&prefix);
            prefix.pop();
            result
        });
        Self {
            prefix,
            tail,
            expected,
        }
    }
}

#[derive(Default)]
struct Samples {
    setup: Duration,
    seed: Duration,
    elapsed: Vec<Duration>,
    first: ReplicaWrites,
    repeat: ReplicaWrites,
    captured: usize,
    nodes: usize,
    replica: usize,
    present: usize,
}

#[cfg(target_os = "macos")]
#[path = "probe/prepared.rs"]
mod prepared;

fn dense(work: &Work, gpu: bool, count: usize) -> anyhow::Result<Samples> {
    let n = work.prefix.len();
    // Setup includes provider loading and graph preparation, excluding feeds.
    let start = Instant::now();
    let builder = InferenceSession::builder();
    let builder = if gpu {
        builder.execution_provider(metal()?)
    } else {
        builder.device(DevicePreference::Cpu)
    };
    let session = builder
        .model_graph(dense_graph(n), Arc::new(nxrt_loader::WeightStore::new()))
        .build()?;
    run_dense(work, gpu, count, session, start)
}

fn run_dense(
    work: &Work,
    gpu: bool,
    count: usize,
    mut session: InferenceSession,
    start: Instant,
) -> anyhow::Result<Samples> {
    let n = work.prefix.len();
    // Routed sessions retain the source graph for public port IDs. Only
    // the compiled graph can prove that no CPU operators remain.
    let graph = if gpu {
        session
            .whole_native_graph()
            .expect("one compiled Metal region")
    } else {
        session.graph()
    };
    let mut samples = Samples {
        setup: start.elapsed(),
        nodes: graph.num_nodes(),
        ..Default::default()
    };
    if gpu {
        assert!(samples.nodes > 0 && graph.nodes().values().all(is_plugin_fused_node));
    }
    let seed = Oracle::new(&work.prefix);
    // Construct the initial immutable state. No prefix inference is timed here.
    let start = Instant::now();
    let base = StateHandle::new([
        Tensor::from_f32(&[1, 2, n, 2], &seed.key)?,
        Tensor::from_f32(&[1, 2, n, 3], &seed.value)?,
    ])
    .pin()?;
    samples.seed = start.elapsed();
    let q = Tensor::from_f32(&[1, 4, 1, 2], &Q[0])?;
    let q2 = Tensor::from_f32(&[1, 4, 1, 2], &Q[1])?;
    let feeds = work
        .tail
        .iter()
        .map(|row| {
            Ok([
                Tensor::from_f32(&[1, 2, 1, 2], &row.key)?,
                Tensor::from_f32(&[1, 2, 1, 3], &row.value)?,
            ])
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    for i in 0..count {
        let [k, v] = &feeds[i % 2];
        // From fork through synchronous context completion and publication.
        let start = Instant::now();
        let child = base.fork();
        let ticket = child.reserve(&child.version()?)?;
        let [pk, pv] = ticket.base().get();
        let mut outputs = session.run(&[
            ("past_k", pk),
            ("past_v", pv),
            ("k", k),
            ("v", v),
            ("q", &q),
            ("q2", &q2),
        ])?;
        let value = outputs.pop().unwrap();
        let key = outputs.pop().unwrap();
        let next = ticket.publish_pinned([key, value])?;
        samples.elapsed.push(start.elapsed());
        let ctx = outputs.iter().map(Tensor::to_vec_f32).collect::<Vec<_>>();
        let [key, value] = next.get();
        samples.present = key.as_bytes().len() + value.as_bytes().len();
        assert_eq!(samples.present, (n + 1) * 40);
        work.expected[i % 2].check(&ctx, &key.to_vec_f32(), &value.to_vec_f32());
    }
    assert_eq!(base.get()[0].to_vec_f32(), seed.key);
    assert_eq!(base.get()[1].to_vec_f32(), seed.value);
    samples.captured = session.captured_graph_segment_count();
    Ok(samples)
}

fn paged(
    work: &Work,
    gpu: bool,
    count: usize,
) -> anyhow::Result<(Samples, nxrt_kv::KvPageTraffic)> {
    let n = work.prefix.len();
    // Include store allocation, CPU producer and optional Metal reader setup.
    let start = Instant::now();
    let meter = Arc::new(KvTelemetry::default());
    let mut cache = PagedKvCache::new_with_layer_tensor_configs(
        16,
        KvDType::F32,
        vec![LayerTensorConfig::with_widths(2, 2, 3)],
        3,
    );
    cache.page_table.attach_telemetry(meter.clone());
    let store = PagedKvStore::new(cache)?;
    meter.set_applicable();
    let cpu = store.bind(
        StateProgram::select(proof()?, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    );
    let mut samples = Samples::default();
    let mut reader = if gpu {
        let plugin = metal()?;
        let layout = ReplicaLayout {
            blocks: 2,
            batch: 1,
            blocks_per_sequence: 2,
            queries: 1,
        };
        let replica = store.shared_replica(
            layout,
            &HostTensorAllocator::standalone(),
            &plugin.shared_tensor_allocator()?.unwrap(),
            &ProcessorAllocationScope::standalone(1304),
        )?;
        samples.replica = replica.payload_bytes();
        let reader = replica.compile_rows(
            proof()?,
            InferenceSession::builder().execution_provider(plugin),
        )?;
        assert_eq!(reader.runs_per_batch(), 1);
        samples.nodes = reader.graph().num_nodes();
        assert!(samples.nodes > 0 && reader.graph().nodes().values().all(is_plugin_fused_node));
        Some(reader)
    } else {
        None
    };
    samples.setup = start.elapsed();
    let ports = work.prefix.iter().map(Row::ports).collect::<Vec<_>>();
    let feeds = ports
        .iter()
        .map(|r| KvRowInputs::unmasked(r))
        .collect::<Vec<_>>();
    // One CPU chunk builds the seed, separately from cold and warm fork calls.
    let start = Instant::now();
    let source = store.start()?;
    let base = cpu
        .bind_batch(&[PagedChunk {
            handle: &source,
            expected: &source.version()?,
            steps: &feeds,
        }])?
        .stage()?
        .pop()
        .unwrap()
        .staged?
        .publish_prefix(n.try_into()?)?;
    samples.seed = start.elapsed();
    let plan = base.get().fork_cost(n, NonZeroUsize::MIN)?;
    plan.require_no_full_copy()?;
    let before = meter.page_traffic();
    assert_eq!(before.cow_bytes, 0);
    let ports = work.tail.each_ref().map(Row::ports);
    for i in 0..count {
        let feed = KvRowInputs::unmasked(&ports[i % 2]);
        // From fork through synchronous context completion and publication.
        let start = Instant::now();
        let child = base.fork();
        let ticket = child.reserve(&child.version()?)?;
        let (candidate, writes) = if let Some(reader) = &mut reader {
            let (mut steps, writes) = reader.stage(vec![(ticket, feed)])?;
            (steps.pop().unwrap(), writes)
        } else {
            (cpu.stage(ticket, feed)?, ReplicaWrites::default())
        };
        let next = candidate.publish()?;
        samples.elapsed.push(start.elapsed());
        if i == 0 {
            samples.first = writes;
        } else if i == 1 {
            samples.repeat = writes;
        } else {
            assert_eq!(writes, samples.repeat);
        }
        let full = next.state.get().export()?;
        work.expected[i % 2].check(&next.contexts, &full.layers[0].key, &full.layers[0].value);
    }
    if let Some(reader) = reader {
        samples.captured = reader.captured_segments();
        assert_eq!(samples.first.kv_bytes, (n + 1) * 40);
        assert_eq!(samples.repeat.kv_bytes, 40);
    }
    let after = meter.page_traffic();
    assert_eq!(after.cow_bytes, plan.cow_bytes() * count as u64);
    assert_eq!(after.cow_pages, if n == 16 { 0 } else { count as u64 });
    assert_eq!(after.snapshot_bytes, 0);
    assert_eq!(after.snapshot_pages, 0);
    assert_eq!(after.migration_pages, 0);
    assert_eq!(after.store_bytes, 3 * 640);
    assert_eq!(after.peak_store_bytes, after.store_bytes);
    let seed = base.get().export()?;
    let expected = Oracle::new(&work.prefix);
    assert_eq!(seed.layers[0].key, expected.key);
    assert_eq!(seed.layers[0].value, expected.value);
    Ok((samples, after))
}

#[test]
fn cpu_forks_match_at_both_cuts() -> anyhow::Result<()> {
    for n in [16, 19] {
        let work = Work::new(n);
        dense(&work, false, 4)?;
        paged(&work, false, 4)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive Drift Metal placement and shared FP32 and INT32 storage"]
fn metal_forks_match_at_both_cuts() -> anyhow::Result<()> {
    for n in [16, 19] {
        paged(&Work::new(n), true, 4)?;
    }
    Ok(())
}

fn probe(n: usize, gpu: bool, pages: bool) -> anyhow::Result<()> {
    const WARM: usize = 128;
    const COUNT: usize = 1 + 8 + WARM;
    let work = Work::new(n);
    let (mut s, t) = if pages {
        paged(&work, gpu, COUNT)?
    } else {
        (dense(&work, gpu, COUNT)?, Default::default())
    };
    assert_eq!(s.elapsed.len(), COUNT);
    let first = s.elapsed[0].as_nanos();
    let warm = &mut s.elapsed[COUNT - WARM..];
    warm.sort_unstable();
    let quantile = |p: usize| warm[(WARM * p).div_ceil(100) - 1].as_nanos();
    println!(
        "kvfork prefix={n} gpu={gpu} pages={pages} checked={COUNT} setup_ns={} seed_ns={} first_ns={first} warm_p50_ns={} warm_p95_ns={} nodes={} captures={} present_bytes={} store_peak={} cow_pages={} cow_bytes={} snapshot_bytes={} replica_bytes={} first_kv={} warm_kv={} first_index={} warm_index={} first_clear={} warm_clear={}",
        s.setup.as_nanos(),
        s.seed.as_nanos(),
        quantile(50),
        quantile(95),
        s.nodes,
        s.captured,
        s.present,
        t.peak_store_bytes,
        t.cow_pages,
        t.cow_bytes,
        t.snapshot_bytes,
        s.replica,
        s.first.kv_bytes,
        s.repeat.kv_bytes,
        s.first.index_bytes,
        s.repeat.index_bytes,
        s.first.cleared_bytes,
        s.repeat.cleared_bytes
    );
    Ok(())
}

macro_rules! cases {
    ($($case:ident: $n:literal, $gpu:literal, $pages:literal;)*) => {
        $(
            #[test]
            #[ignore = "opt-in release fork comparison under the shared host lock"]
            fn $case() -> anyhow::Result<()> { probe($n,$gpu,$pages) }
        )*
    }
}
cases! {
    cpu_dense_16: 16,false,false;
    cpu_dense_19: 19,false,false;
    cpu_paged_16: 16,false,true;
    cpu_paged_19: 19,false,true;
    metal_dense_16: 16,true,false;
    metal_dense_19: 19,true,false;
    metal_paged_16: 16,true,true;
    metal_paged_19: 19,true,true;
}
