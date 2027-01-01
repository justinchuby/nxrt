use super::*;

/// Multi-routing / multi-budget sweep proving the prefetch pipeline is
/// observationally indistinguishable from the serial route-first loop.
///
/// The single-ahead pipeline holds expert `n`'s lease while admitting
/// `n+1`; the extra in-flight `Arc` protects entry `n` from eviction, so in
/// the partial-cache regime the pipeline and serial retain different experts
/// and diverge on hits/misses/evictions/bytes-read. The eviction-neutrality
/// guard engages the pipeline only where no eviction can occur while a
/// prefetch is in flight (`budget == 0` streaming, or `budget >= experts`
/// fully resident) and otherwise falls back to the serial loop, so the two
/// paths are byte- and stat-identical everywhere.
///
/// The router seeds were mined from a guard-less run and reproduce Gaff's
/// cited divergences on this fixture (e.g. seed `0x1000+3·131`/k=1/budget=3×
/// read +3072 mmap bytes; seed `0x1000+8·131`/k=2/budget=3× diverged on
/// misses). The sweep drives them across the engaged budgets (0× and the
/// fully-resident 6×/8×) and the partial budgets that must fall back, and
/// asserts for every combination:
///   * byte-identical output,
///   * identical hits/misses/evictions/bytes-read, and
///   * bytes-read is never a regression (`pipe <= serial`).
///
/// Removing the guard lets the pipeline engage under a partial budget and
/// reintroduces the divergences, failing this test.
#[test]
fn prefetch_matches_serial_across_routing_and_budget_sweep() {
    let _guard = hold_metrics_test_lock();
    // Dimensions chosen so the host-side working set exceeds a few-expert
    // budget, forcing real cross-step admission/eviction (the regime where
    // an extra in-flight lease can perturb victim selection).
    const EXPERTS: usize = 6;
    const HIDDEN: usize = 32;
    const INTER: usize = 64;
    const ROWS: usize = 6;
    const STEPS: usize = 16;
    let one_expert: u64 = ((INTER * HIDDEN + HIDDEN * INTER) * 4) as u64;

    // Router seeds whose guard-less single-ahead pipeline diverges from
    // serial on this fixture (mined offline); includes Gaff's cited
    // seed=3/k=1 and seed=8/k=2 regimes.
    let router_seeds: [u64; 8] = [
        0x1000 + 3 * 131,
        0x1000 + 7 * 131,
        0x1000 + 8 * 131,
        0x1000 + 13 * 131,
        0x1000 + 27 * 131,
        0x1000 + 33 * 131,
        0x1000 + 34 * 131,
        0x1000 + 39 * 131,
    ];
    let ks: [usize; 3] = [1, 2, 3];
    // 0× engages the streaming pipeline; 1×–4× are partial (serial
    // fallback); 6× (== EXPERTS) and 8× are fully resident (engaged, no
    // eviction). All must be indistinguishable from serial.
    let budget_experts: [u64; 6] = [0, 1, 3, 4, 6, 8];

    let mut saw_partial_eviction = false;
    let mut saw_engaged_streaming = false;
    for &seed in &router_seeds {
        for &k in &ks {
            let routers = bench_routers(EXPERTS, ROWS, STEPS, seed);
            for &mult in &budget_experts {
                let budget = mult * one_expert;
                let (serial_out, serial_stats, _) = run_route_first_bench(
                    EXPERTS, HIDDEN, INTER, 4, 16, ROWS, k, budget, &routers, false,
                );
                let (pipe_out, pipe_stats, _) = run_route_first_bench(
                    EXPERTS, HIDDEN, INTER, 4, 16, ROWS, k, budget, &routers, true,
                );
                let ctx = format!("seed={seed:#x} k={k} budget={mult}x");
                assert_eq!(
                    serial_out, pipe_out,
                    "output must be byte-identical ({ctx})"
                );
                assert_eq!(
                    serial_stats.host_cache_hits, pipe_stats.host_cache_hits,
                    "hits diverged ({ctx})"
                );
                assert_eq!(
                    serial_stats.host_cache_misses, pipe_stats.host_cache_misses,
                    "misses diverged ({ctx})"
                );
                assert_eq!(
                    serial_stats.host_cache_evictions, pipe_stats.host_cache_evictions,
                    "evictions diverged ({ctx})"
                );
                assert_eq!(
                    serial_stats.bytes_read_from_mmap, pipe_stats.bytes_read_from_mmap,
                    "bytes-read diverged ({ctx})"
                );
                // The feature's own intent: never read more than serial.
                assert!(
                    pipe_stats.bytes_read_from_mmap <= serial_stats.bytes_read_from_mmap,
                    "prefetch read more mmap bytes than serial ({ctx})"
                );
                // The partial budgets (which fall back to serial) must
                // actually exercise eviction, else the guard-removal
                // mutation would have nothing to diverge on.
                if (1..EXPERTS as u64).contains(&mult) && serial_stats.host_cache_evictions > 0 {
                    saw_partial_eviction = true;
                }
                // The streaming budget engages the pipeline with real leases.
                if mult == 0 && serial_stats.host_cache_misses > 0 {
                    saw_engaged_streaming = true;
                }
            }
        }
    }
    assert!(
        saw_partial_eviction,
        "sweep must exercise eviction in a partial-budget (fallback) regime"
    );
    assert!(
        saw_engaged_streaming,
        "sweep must exercise the engaged streaming pipeline (budget == 0)"
    );
}

/// Mutation probe pinned to the exact regimes Gaff cited: seed=3/k=1 (the
/// +3072-byte default-on regression) and seed=8/k=2 (evictions/misses
/// divergence). It exercises both the engaged pipeline and the fallback,
/// and fails if the eviction-neutrality guard is removed.
///
/// At the partial budget (3×) these fixtures evict, and the original
/// guard-less pipeline diverged from serial; the guard now forces serial
/// fallback, so the counters match exactly — deleting the guard re-engages
/// the pipeline here and reintroduces the divergence, failing the equality
/// assertions. At `budget == 0` the pipeline is engaged (streaming) and is
/// asserted byte- and stat-identical, proving the fix does not simply
/// disable prefetch.
#[test]
fn prefetch_guard_holds_stats_in_gaff_divergent_regime() {
    let _guard = hold_metrics_test_lock();
    const EXPERTS: usize = 6;
    const HIDDEN: usize = 32;
    const INTER: usize = 64;
    const ROWS: usize = 6;
    const STEPS: usize = 16;
    let one_expert: u64 = ((INTER * HIDDEN + HIDDEN * INTER) * 4) as u64;

    // (router seed, k) pairs Gaff's sweep flagged as divergent under the
    // original guard-less pipeline on this fixture.
    let cases: [(u64, usize); 2] = [(0x1000 + 3 * 131, 1), (0x1000 + 8 * 131, 2)];
    let mut fallback_evicted = false;
    let mut streaming_missed = false;
    for &(seed, k) in &cases {
        let routers = bench_routers(EXPERTS, ROWS, STEPS, seed);
        // 3× is a partial budget: the guard falls back to serial here.
        // 0× is streaming: the guard engages the pipeline here.
        for &budget in &[3 * one_expert, 0] {
            let (serial_out, serial_stats, _) = run_route_first_bench(
                EXPERTS, HIDDEN, INTER, 4, 16, ROWS, k, budget, &routers, false,
            );
            let (pipe_out, pipe_stats, _) = run_route_first_bench(
                EXPERTS, HIDDEN, INTER, 4, 16, ROWS, k, budget, &routers, true,
            );
            let ctx = format!("seed={seed:#x} k={k} budget={budget}");
            assert_eq!(
                serial_out, pipe_out,
                "output must be byte-identical ({ctx})"
            );
            assert_eq!(
                serial_stats.host_cache_misses, pipe_stats.host_cache_misses,
                "miss count must match serial ({ctx})"
            );
            assert_eq!(
                serial_stats.host_cache_evictions, pipe_stats.host_cache_evictions,
                "eviction count must match serial ({ctx})"
            );
            assert_eq!(
                serial_stats.bytes_read_from_mmap, pipe_stats.bytes_read_from_mmap,
                "bytes-read must match serial — no default-on regression ({ctx})"
            );
            assert!(
                pipe_stats.bytes_read_from_mmap <= serial_stats.bytes_read_from_mmap,
                "prefetch must never read more mmap bytes than serial ({ctx})"
            );
            if budget > 0 {
                fallback_evicted |= serial_stats.host_cache_evictions > 0;
            } else {
                streaming_missed |= serial_stats.host_cache_misses > 0;
            }
        }
    }
    assert!(
        fallback_evicted,
        "the cited partial-budget regimes must evict for the guard-removal probe to bite"
    );
    assert!(
        streaming_missed,
        "the streaming regime must issue real leases so the engaged path is exercised"
    );
}

/// A/B micro-benchmark. Ignored by default (timing-sensitive); run with:
/// `cargo test -p nxrt-ep-cpu prefetch_ab_benchmark -- --ignored --nocapture`.
#[test]
#[ignore = "timing benchmark; run explicitly with --ignored --nocapture"]
fn prefetch_ab_benchmark() {
    let _guard = hold_metrics_test_lock();
    const EXPERTS: usize = 16;
    const HIDDEN: usize = 256;
    const INTER: usize = 512;
    const ROWS: usize = 8;
    const STEPS: usize = 64;
    const K: usize = 4;
    let routers = bench_routers(EXPERTS, ROWS, STEPS, 0x5eed_c0de);
    // Streaming host budget (0 = no host cache): every routed expert is
    // dequantized from mmap each step, so the pipeline overlaps the full
    // transfer with compute. This is the regime the eviction-neutrality
    // guard engages (no admission/eviction state to perturb), so the A/B is
    // both representative of the win and byte-/stat-identical.
    let budget: u64 = 0;

    // Warm both configurations once (JIT of page faults) then time.
    let mut serial = None;
    let mut pipe = None;
    for _ in 0..3 {
        serial = Some(run_route_first_bench(
            EXPERTS, HIDDEN, INTER, 4, 32, ROWS, K, budget, &routers, false,
        ));
        pipe = Some(run_route_first_bench(
            EXPERTS, HIDDEN, INTER, 4, 32, ROWS, K, budget, &routers, true,
        ));
    }
    let (serial_out, serial_stats, serial_elapsed) = serial.unwrap();
    let (pipe_out, pipe_stats, pipe_elapsed) = pipe.unwrap();
    assert_eq!(serial_out, pipe_out, "A/B outputs must be byte-identical");

    let tokens = (ROWS * STEPS) as f64;
    let serial_tps = tokens / serial_elapsed.as_secs_f64();
    let pipe_tps = tokens / pipe_elapsed.as_secs_f64();
    let hit_rate = |s: &WeightOffloadStats| {
        let total = s.host_cache_hits + s.host_cache_misses;
        if total == 0 {
            0.0
        } else {
            s.host_cache_hits as f64 / total as f64
        }
    };
    println!(
        "=== route-first QMoE prefetch A/B (experts={EXPERTS} hidden={HIDDEN} inter={INTER} rows={ROWS} steps={STEPS} k={K}) ==="
    );
    println!(
        "BEFORE (serial):    {:>8.1} tok/s | {:>7.2} ms | hits={} misses={} evictions={} hit-rate={:.1}%",
        serial_tps,
        serial_elapsed.as_secs_f64() * 1e3,
        serial_stats.host_cache_hits,
        serial_stats.host_cache_misses,
        serial_stats.host_cache_evictions,
        hit_rate(&serial_stats) * 100.0
    );
    println!(
        "AFTER  (prefetch):  {:>8.1} tok/s | {:>7.2} ms | hits={} misses={} evictions={} hit-rate={:.1}%",
        pipe_tps,
        pipe_elapsed.as_secs_f64() * 1e3,
        pipe_stats.host_cache_hits,
        pipe_stats.host_cache_misses,
        pipe_stats.host_cache_evictions,
        hit_rate(&pipe_stats) * 100.0
    );
    println!(
        "speedup: {:.2}x ({:+.1}%)",
        pipe_tps / serial_tps,
        (pipe_tps / serial_tps - 1.0) * 100.0
    );
}

#[test]
fn transient_expert_grants_cover_complete_sets_and_stream_all_gates() {
    let _guard = hold_metrics_test_lock();
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    const H: usize = 48;
    const I: usize = 48;
    const E: usize = 2;
    for bits in [2, 4, 8] {
        for affine in [false, true] {
            for (activation, fusion, separate) in [
                ("identity", 0, false),
                ("relu", 0, false),
                ("gelu", 0, false),
                ("silu", 0, false),
                ("silu", 0, true),
                ("swiglu", 0, true),
                ("swiglu", 1, false),
                ("swiglu", 2, false),
            ] {
                let mut attrs = attributes(bits, 16, 2, true);
                attrs
                    .iter_mut()
                    .find(|(key, _)| *key == "activation_type")
                    .unwrap()
                    .1 = Attribute::String(activation.as_bytes().to_vec());
                attrs.push(("swiglu_fusion", Attribute::Int(fusion)));
                let (graph, node) = model_node("SelectedQuantizedExperts", &[], &[2, H], &attrs);
                let attrs = quantized_moe_attributes(graph.node(node)).unwrap().0;
                let fc1_size = attrs.checked_fc1_size(I, "test QMoE").unwrap();
                let dims = [(fc1_size, H), (H, I), (I, H)];
                let mut q: [_; 3] =
                    std::array::from_fn(|i| quantize(E, dims[i].0, dims[i].1, bits, 16, affine));
                for bank in &mut q {
                    for scale in &mut bank.scales {
                        *scale *= 0.73145;
                    }
                }
                let p: [_; 3] = std::array::from_fn(|i| {
                    Owned::u8(&[E, dims[i].0, dims[i].1 / (8 / bits)], &q[i].packed)
                });
                let sc: [_; 3] = std::array::from_fn(|i| {
                    Owned::f32(&[E, dims[i].0, dims[i].1 / 16], &q[i].scales)
                });
                let zp: [_; 3] = std::array::from_fn(|i| {
                    let shape = [E, dims[i].0, (dims[i].1 / 16).div_ceil(8 / bits)];
                    let fallback = vec![0; shape.iter().product()];
                    Owned::u8(&shape, q[i].zero_points.as_deref().unwrap_or(&fallback))
                });
                let pv: [_; 3] = std::array::from_fn(|i| p[i].view());
                let sv: [_; 3] = std::array::from_fn(|i| sc[i].view());
                let zv: [_; 3] = std::array::from_fn(|i| zp[i].view());
                let metadata: [_; 3] = std::array::from_fn(|i| {
                    QuantizedExpertMetadata::new(
                        "test projection",
                        &pv[i],
                        &sv[i],
                        affine.then_some(&zv[i]),
                        E,
                        dims[i].0,
                        dims[i].1,
                        bits,
                        16,
                        false,
                    )
                    .unwrap()
                });
                let views: [_; 3] = std::array::from_fn(|i| {
                    bank_snapshot_views(pv[i], sv[i], affine.then_some(zv[i]))
                });
                let snapshots: [_; 3] =
                    std::array::from_fn(|i| InputSnapshots::new(&views[i]).unwrap());
                let mut storage = snapshots.each_ref().map(bank_snapshot_storage);
                let mut lanes = storage.each_mut().map(|storage| {
                    storage
                        .each_mut()
                        .map(|values| ProjectionScratch::test_binding(values))
                });
                let [a, b, c] = &mut lanes;
                let values = [
                    snapshots[0].read(a).unwrap(),
                    snapshots[1].read(b).unwrap(),
                    snapshots[2].read(c).unwrap(),
                ];
                let sources: [_; 3] = std::array::from_fn(|i| {
                    metadata[i].bind(values[i].bank(input_workspace::Bank::First).unwrap())
                });
                let (fc1, fc2) = (&sources[0], &sources[1]);
                let fc3 = separate.then_some(&sources[2]);
                let bytes = QuantizedExpertMetadata::expanded_bytes(
                    fc1.metadata,
                    fc2.metadata,
                    fc3.map(|weights| weights.metadata),
                )
                .unwrap();
                let input = pseudo_random_values(2 * H, 0xdeadbeef);
                let decisions = [
                    nxrt_ep_api::routed_experts::RouteDecision {
                        expert: 1,
                        weight: 0.25,
                    },
                    nxrt_ep_api::routed_experts::RouteDecision {
                        expert: 0,
                        weight: 1.0,
                    },
                    nxrt_ep_api::routed_experts::RouteDecision {
                        expert: 1,
                        weight: 0.75,
                    },
                    nxrt_ep_api::routed_experts::RouteDecision {
                        expert: 1,
                        weight: -0.5,
                    },
                ];
                let mut order = [std::mem::MaybeUninit::uninit(); 4];
                let mut counts = [0; E];
                let mut starts = [0; E + 1];
                let mut active = [0; E];
                let routes = ExpertRoutes::group(
                    &decisions,
                    &mut order,
                    &mut counts,
                    &mut starts,
                    &mut active,
                    std::num::NonZeroUsize::new(2).unwrap(),
                )
                .unwrap();
                let group = routes.groups().find(|group| group.expert() == 1).unwrap();
                let tasks = group
                    .iter()
                    .map(|task| (task.row, task.slot, task.weight))
                    .collect::<Vec<_>>();
                let biases: [Vec<f32>; 3] = std::array::from_fn(|i| {
                    (0..E * dims[i].0).map(|j| (j % 3) as f32 * 0.125).collect()
                });
                let run = |execution: ExpertExecutionView<'_>| {
                    let mut out = vec![0.; routes.route_count() * H];
                    let plan = fixed_plan(2);
                    let [bank_a, bank_b] =
                        MoeWorkspace::bank_layouts(tasks.len(), H, I, &attrs, separate).unwrap();
                    let decode = plan
                        .maximum_layout(
                            tasks.len(),
                            [(H, fc1_size), (I, H)]
                                .into_iter()
                                .chain(separate.then_some((H, I))),
                        )
                        .unwrap();
                    let layout = WorkspaceLayout::new([bank_a, bank_b, decode]).unwrap();
                    let count = layout.bytes() / 4;
                    let mut storage = vec![f32::NAN; count + 7];
                    storage[count..].fill(91.0);
                    let view = WorkspaceView::new(
                        nxrt_ep_api::DevicePtrMut(storage.as_mut_ptr().cast()),
                        layout.bytes(),
                    );
                    // SAFETY: this test exclusively owns live Host f32 backing.
                    let [input_bank, projection, decoder] = unsafe {
                        ProjectionScratch::bind_layout("QMoE test banks", layout, Some(view))
                    }
                    .unwrap();
                    let mut scratch = QMoEWorkspace {
                        experts: MoeWorkspace {
                            input: input_bank,
                            projection,
                        },
                        decoder,
                        plan,
                    };
                    let body = ExpertBody {
                        input: &input,
                        fc1,
                        fc2,
                        fc3,
                        fc1_bias: Some(&biases[0]),
                        fc2_bias: Some(&biases[1]),
                        fc3_bias: separate.then_some(biases[2].as_slice()),
                        fc1_size,
                        hidden: H,
                        inter: I,
                        attributes: &attrs,
                    };
                    if bits == 4 && !affine && activation == "identity" {
                        let mut a = [];
                        let mut b = [];
                        let mut c = [];
                        let mut refused = QMoEWorkspace {
                            experts: MoeWorkspace {
                                input: ProjectionScratch::test_binding(&mut a),
                                projection: ProjectionScratch::test_binding(&mut b),
                            },
                            decoder: ProjectionScratch::test_binding(&mut c),
                            plan,
                        };
                        let error = match body.run(group, execution, &mut refused) {
                            Ok(_) => panic!("body ran without complete workspace"),
                            Err(error) => error.to_string(),
                        };
                        assert!(
                            error.contains("QMoE expert first/activation/down"),
                            "{error}"
                        );
                        assert!(error.contains("expert 1"), "{error}");
                        assert!(
                            out.iter().all(|&v| v == 0.0),
                            "failed body must not scatter"
                        );
                        let other_group = routes.groups().find(|g| g.expert() == 0).unwrap();
                        let error = match body.run(other_group, execution, &mut scratch) {
                            Ok(_) => panic!("loaded expert 1 weights accepted for group 0"),
                            Err(error) => error.to_string(),
                        };
                        assert!(
                            error.contains("expert body group 0 received weights for expert 1"),
                            "{error}"
                        );
                        assert!(out.iter().all(|&v| v == 0.0));
                        let malformed = ExpertBody {
                            fc1_bias: Some(&[]),
                            ..body
                        };
                        let error = match malformed.run(group, execution, &mut scratch) {
                            Ok(_) => panic!("short expert bias accepted"),
                            Err(error) => error.to_string(),
                        };
                        assert!(error.contains("expert 1 fc1 bias range"), "{error}");
                        assert!(out.iter().all(|&v| v == 0.0));
                        let wrong = [nxrt_ep_api::routed_experts::RouteDecision {
                            expert: E,
                            weight: 1.0,
                        }];
                        let mut wrong_order = [std::mem::MaybeUninit::uninit(); 1];
                        let mut wrong_counts = [0; E + 1];
                        let mut wrong_starts = [0; E + 2];
                        let mut wrong_active = [0; E + 1];
                        let wrong_routes = ExpertRoutes::group(
                            &wrong,
                            &mut wrong_order,
                            &mut wrong_counts,
                            &mut wrong_starts,
                            &mut wrong_active,
                            std::num::NonZeroUsize::new(1).unwrap(),
                        )
                        .unwrap();
                        let wrong_group = wrong_routes.groups().next().unwrap();
                        let error = match body.run(
                            wrong_group,
                            ExpertExecutionView::Dense {
                                expert: E,
                                fc1: &[],
                                fc2: &[],
                                fc3: None,
                            },
                            &mut scratch,
                        ) {
                            Ok(_) => panic!("expert outside the body bank accepted"),
                            Err(error) => error.to_string(),
                        };
                        assert!(
                            error.contains(
                                "expert body group selects expert 2, outside bank range 0..2"
                            ),
                            "{error}"
                        );
                        assert!(out.iter().all(|&v| v == 0.0));
                    }
                    let result = body.run(group, execution, &mut scratch).unwrap();
                    let unweighted = result.values().to_vec();
                    assert_eq!(result.values().len(), group.len() * H);
                    assert!(
                        out.iter().all(|&value| value == 0.0),
                        "body cannot scatter before its result is consumed"
                    );
                    result.write_weighted(&mut out).unwrap();
                    assert!(storage[count..].iter().all(|x| *x == 91.0));
                    if let ExpertExecutionView::Dense { fc1, fc2, fc3, .. } = execution {
                        let gathered = tasks
                            .iter()
                            .flat_map(|&(row, _, _)| input[row * H..(row + 1) * H].iter().copied())
                            .collect::<Vec<_>>();
                        let old = super::super::super::moe::run_expert_grouped(
                            &gathered,
                            tasks.len(),
                            fc1,
                            Some(&biases[0][fc1_size..2 * fc1_size]),
                            fc2,
                            Some(&biases[1][H..2 * H]),
                            fc3,
                            separate.then_some(&biases[2][I..2 * I]),
                            fc1_size,
                            H,
                            I,
                            &attrs,
                        )
                        .unwrap();
                        assert_eq!(
                            unweighted.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            old.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "the expert body must return unweighted values"
                        );
                        for (r, &(_, slot, weight)) in tasks.iter().enumerate() {
                            for feature in 0..H {
                                assert_eq!(
                                    out[slot * H + feature].to_bits(),
                                    (weight * old[r * H + feature]).to_bits()
                                );
                            }
                        }
                    }
                    out
                };
                let governor = MemoryLedger::new(LeaseLedger::new(0, bytes as u64, 0));
                let memory = DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap();
                let dense = load_transient_expert(1, fc1, fc2, fc3, &memory, false).unwrap();
                assert_eq!(governor.used(Tier::Host), bytes as u64);
                let expected = run(dense.view());
                assert!(
                    matches!(
                        load_transient_expert(1, fc1, fc2, fc3, &memory, false).unwrap(),
                        ExpertExecution::RowStreamed { .. }
                    ),
                    "an active full-set owner must keep the quota occupied"
                );
                for limit in [0, bytes - 1] {
                    let denied = MemoryLedger::new(LeaseLedger::new(0, limit as u64, 0));
                    let source = DerivedWeightMemory::governed(&denied, HolderId::new(13)).unwrap();
                    let streamed = load_transient_expert(1, fc1, fc2, fc3, &source, false).unwrap();
                    assert!(matches!(streamed, ExpertExecution::RowStreamed { .. }));
                    let actual = run(streamed.view());
                    assert_close(&actual, &expected);
                    assert_eq!(denied.used(Tier::Host), 0);
                }
                // A serial window lends only compute slices and holds
                // exactly one complete payload allowance between groups.
                {
                    use crate::kernels::testutil::RecordingGovernor;
                    for inline in [false, true] {
                        let books = RecordingGovernor::new_host(bytes as u64);
                        let cache =
                            WeightOffloadHostCache::new(0, books.weight_memory(HolderId::new(13)))
                                .unwrap();
                        let operation = cache.begin_operation(cache_key(0), E, bytes).unwrap();
                        let make_window = || {
                            if inline {
                                SerialStreamingWindow::for_transient(
                                    E,
                                    cache.memory(),
                                    fc1,
                                    fc2,
                                    fc3,
                                )
                                .unwrap()
                                .unwrap()
                            } else {
                                operation.serial_streaming_window(E, fc1, fc2, fc3).unwrap()
                            }
                        };
                        assert!(
                            SerialStreamingWindow::for_transient(1, cache.memory(), fc1, fc2, fc3)
                                .unwrap()
                                .is_none()
                        );
                        assert!(
                            SerialStreamingWindow::for_transient(
                                E,
                                &DerivedWeightMemory::default(),
                                fc1,
                                fc2,
                                fc3
                            )
                            .unwrap()
                            .is_none()
                        );
                        assert!(
                            operation
                                .serial_streaming_window(1, fc1, fc2, fc3)
                                .is_none()
                        );
                        let mut window = make_window();
                        // A failed full-payload construction cannot establish
                        // a window or strand its initially granted allowance.
                        assert!(window.with_expert(E, |_| Ok(())).is_err());
                        assert!(window.payload.is_none());
                        assert_eq!(books.used(Tier::Host), 0);
                        let blocker = match cache.memory().try_grant(bytes).unwrap() {
                            WeightAdmission::Granted(grant) => grant,
                            WeightAdmission::Declined(reason) => panic!("{reason}"),
                        };
                        for _ in 0..2 {
                            let original_before = books.claims();
                            assert!(matches!(
                                ExpertMemoryScope::OnDemand(cache.memory())
                                    .load(1, fc1, fc2, fc3)
                                    .unwrap(),
                                ExpertExecution::RowStreamed { .. }
                            ));
                            let original_attempts = books.claims() - original_before;
                            let window_before = books.claims();
                            window
                                .with_expert(1, |view| {
                                    assert!(matches!(
                                        view,
                                        ExpertExecutionView::RowStreamed { .. }
                                    ));
                                    assert_close(&run(view), &expected);
                                    Ok(())
                                })
                                .unwrap();
                            assert!(window.payload.is_none());
                            assert_eq!(
                                books.claims() - window_before,
                                original_attempts,
                                "a refused window must preserve the original issuer retry count"
                            );
                        }
                        drop(blocker);
                        let before = (books.claims(), books.releases());
                        let expected_banks = (0..E)
                            .map(|expert| {
                                (
                                    fc1.dequantize_expert(expert).unwrap(),
                                    fc2.dequantize_expert(expert).unwrap(),
                                    fc3.map(|source| source.dequantize_expert(expert).unwrap()),
                                )
                            })
                            .collect::<Vec<_>>();
                        assert_ne!(expected_banks[0].0, expected_banks[1].0);
                        let mut first_backing = None;
                        for expert in [1, 0, 1] {
                            window
                                .with_expert(expert, |view| {
                                    assert_eq!(view.expert(), expert);
                                    let ExpertExecutionView::Dense { fc1, fc2, fc3, .. } = view
                                    else {
                                        panic!("full payload quota must stay dense")
                                    };
                                    let wanted = &expected_banks[expert];
                                    assert_eq!(fc1, wanted.0);
                                    assert_eq!(fc2, wanted.1);
                                    assert_eq!(fc3, wanted.2.as_deref());
                                    let backing = [
                                        fc1.as_ptr() as usize,
                                        fc2.as_ptr() as usize,
                                        fc3.map_or(0, |v| v.as_ptr() as usize),
                                    ];
                                    if let Some(first) = first_backing {
                                        assert_eq!(backing, first);
                                    } else {
                                        first_backing = Some(backing);
                                    }
                                    if expert == 1 {
                                        let actual = run(view);
                                        assert!(
                                            actual
                                                .iter()
                                                .zip(&expected)
                                                .all(|(a, b)| a.to_bits() == b.to_bits())
                                        );
                                    }
                                    Ok(())
                                })
                                .unwrap();
                            assert_eq!(books.used(Tier::Host), bytes as u64);
                        }
                        assert_eq!((books.claims(), books.releases()), (before.0 + 1, before.1));
                        // This intentionally excludes competing requests even
                        // between groups; the allowance belongs to this op.
                        assert!(matches!(
                            cache.memory().try_grant(bytes).unwrap(),
                            WeightAdmission::Declined(_)
                        ));
                        let error = window
                            .with_expert(1, |_| -> Result<()> {
                                Err(error("injected serial compute failure"))
                            })
                            .unwrap_err();
                        assert!(
                            error
                                .to_string()
                                .contains("injected serial compute failure")
                        );
                        drop(window);
                        assert_eq!(books.used(Tier::Host), 0);
                        assert_eq!(books.releases(), before.1 + 1);
                        // Fault a later projection after earlier FCs have been
                        // overwritten. No mixed payload may reach compute, and
                        // the failed slot must return its capacity before retry.
                        for broken in 2..=if fc3.is_some() { 3 } else { 2 } {
                            let mut window = make_window();
                            window.with_expert(1, |_| Ok(())).unwrap();
                            if broken == 2 {
                                window.fc2.scales = &[];
                            } else {
                                window.fc3.as_mut().unwrap().scales = &[];
                            }
                            let called = std::cell::Cell::new(false);
                            let failure = window
                                .with_expert(0, |_| {
                                    called.set(true);
                                    Ok(())
                                })
                                .unwrap_err();
                            assert!(failure.to_string().contains("scales span"), "{failure}");
                            assert!(
                                failure.to_string().contains(&format!("FC{broken}")),
                                "{failure}"
                            );
                            assert!(!called.get());
                            assert!(window.payload.is_none());
                            assert_eq!(books.used(Tier::Host), 0);
                            window.fc2 = *fc2;
                            window.fc3 = fc3.copied();
                            window
                                .with_expert(1, |view| {
                                    assert_eq!(run(view), expected);
                                    Ok(())
                                })
                                .unwrap();
                            drop(window);
                            assert_eq!(books.used(Tier::Host), 0);
                        }
                        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let mut window = make_window();
                            let _ = window.with_expert(1, |_| -> Result<()> {
                                panic!("injected serial compute unwind")
                            });
                        }));
                        assert!(unwind.is_err());
                        assert_eq!(books.used(Tier::Host), 0);
                        let retained = WeightOffloadHostCache::new(
                            bytes as u64,
                            books.weight_memory(HolderId::new(14)),
                        )
                        .unwrap();
                        let retaining_operation =
                            retained.begin_operation(cache_key(0), E, bytes).unwrap();
                        assert!(
                            retaining_operation
                                .serial_streaming_window(E, fc1, fc2, fc3)
                                .is_none()
                        );
                    }
                }
                let ExpertExecution::Dense(payload) = &dense else {
                    panic!("exact quota must admit a dense set")
                };
                let active = payload.clone();
                drop(dense);
                assert_eq!(governor.used(Tier::Host), bytes as u64);
                drop(active);
                assert_eq!(governor.used(Tier::Host), 0);
            }
        }
    }
}

#[test]
fn transient_mmap_grants_preserve_prefetch_outputs_and_cache_policy() {
    use nxrt_memory_api::{MemoryError, MemoryRole, Tier};
    use nxrt_memory_governor::{
        HolderId, LeaseAccounting, LeaseLedger, MemoryAuthority, MemoryAuthorityId, MemoryLease,
    };
    #[derive(Debug)]
    struct ObservedBooks {
        ledger: Arc<LeaseLedger>,
        peak: AtomicU64,
        grants: Mutex<Vec<u64>>,
    }
    impl LeaseAccounting for ObservedBooks {
        fn authority_id(&self) -> Option<MemoryAuthorityId> {
            self.ledger.authority_id()
        }
        fn release(&self, tier: Tier, bytes: u64) {
            self.ledger.release(tier, bytes);
        }
        fn try_claim(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
        ) -> std::result::Result<(), MemoryError> {
            self.ledger.try_claim(tier, bytes, role)?;
            self.peak
                .fetch_max(self.ledger.used(tier), Ordering::Relaxed);
            self.grants.lock().unwrap().push(bytes);
            Ok(())
        }
    }
    struct ObservedGovernor(Arc<ObservedBooks>);
    impl MemoryAuthority for ObservedGovernor {
        fn authority_id(&self, _tier: Tier) -> MemoryAuthorityId {
            self.0.authority_id().unwrap()
        }
        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<MemoryLease, MemoryError> {
            self.0.try_claim(tier, bytes, role)?;
            Ok(MemoryLease::new(tier, bytes, role, holder, self.0.clone()))
        }
        fn available(&self, tier: Tier) -> u64 {
            self.0.ledger.available(tier)
        }
        fn used(&self, tier: Tier) -> u64 {
            self.0.ledger.used(tier)
        }
    }
    let _guard = hold_metrics_test_lock();
    let input = pseudo_random_values(4 * 16, 0xcafe);
    let router = pseudo_random_values(4 * 4, 0xfeed);
    const BYTES: u64 = 2 * 16 * 16 * 4;
    reset_offload_test_state(0);
    let baseline = run_mmap_qmoe_sequence_prefetch(
        false,
        false,
        &input,
        &[&router],
        3,
        false,
        test_resources(),
        0.73145,
    );
    for cache_bytes in [0, 4 * BYTES] {
        for transient_bytes in [0, BYTES - 1, BYTES, 2 * BYTES] {
            let mut previous = None;
            let mut previous_output = None;
            for prefetch in [false, true] {
                metrics().reset();
                let books = Arc::new(ObservedBooks {
                    ledger: LeaseLedger::new(0, cache_bytes + transient_bytes, 0),
                    peak: AtomicU64::new(0),
                    grants: Mutex::new(Vec::new()),
                });
                let governor = ObservedGovernor(books.clone());
                let resources = crate::CpuMemoryResources::new(
                    DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
                    crate::CpuWeightCacheLimits {
                        expert_bytes: cache_bytes,
                        ..Default::default()
                    },
                )
                .unwrap();
                let cache = resources.expert_cache().clone();
                let result = run_mmap_qmoe_sequence_prefetch(
                    true,
                    false,
                    &input,
                    &[&router, &router, &router],
                    3,
                    prefetch,
                    resources,
                    0.73145,
                );
                assert_close(&result.output, &baseline.output);
                assert_eq!(
                    governor.used(Tier::Host),
                    cache_bytes,
                    "every transient grant must be returned after workers and compute finish"
                );
                if let Some(previous) = &previous_output {
                    assert_eq!(
                        &result.output, previous,
                        "prefetch must preserve exact output under the same Host capacity"
                    );
                }
                previous_output = Some(result.output.clone());
                let transient_peak = if cache_bytes != 0 {
                    0
                } else if prefetch && transient_bytes >= 2 * BYTES {
                    2 * BYTES
                } else if transient_bytes >= BYTES {
                    BYTES
                } else {
                    0
                };
                assert_eq!(
                    books.peak.load(Ordering::Relaxed),
                    cache_bytes + transient_peak,
                    "unexpected working-set grant peak for prefetch={prefetch}"
                );
                if !prefetch && cache_bytes == 0 && transient_bytes >= BYTES {
                    assert_eq!(
                        books
                            .grants
                            .lock()
                            .unwrap()
                            .iter()
                            .copied()
                            .filter(|&bytes| bytes != 0)
                            .collect::<Vec<_>>(),
                        vec![BYTES; 3],
                        "each serial invocation must fund one payload window, independent of selected expert count"
                    );
                }
                if prefetch && cache_bytes != 0 {
                    assert_eq!(
                        books
                            .grants
                            .lock()
                            .unwrap()
                            .iter()
                            .filter(|&&bytes| bytes == cache_bytes)
                            .count(),
                        2,
                        "the first two cold steps split complete selected-expert grants; the third warm step must bypass the issuer"
                    );
                }
                let stats = crate::weight_offload_stats();
                let policy = (
                    stats.host_cache_hits,
                    stats.host_cache_misses,
                    stats.host_cache_evictions,
                    stats.owned_host_cache_bytes,
                );
                if let Some(previous) = previous {
                    assert_eq!(
                        policy, previous,
                        "prefetch must preserve cache admission and eviction counters"
                    );
                }
                previous = Some(policy);
                drop(cache);
                assert_eq!(governor.used(Tier::Host), 0);
            }
        }
    }
}
