use super::*;

/// The KV-group-fused decode path must be *bit-identical* to the
/// per-query-head path and must actually be reached.
///
/// The path is opt-in, so the test forces it on for its own duration. The
/// A/B is then driven through the reachability gate: the same inputs run on
/// a decode pool the fused schedule saturates (`batch * kv_num_heads >=
/// workers`) and on one it does not. The first must take the fused branch —
/// asserted against [`group_fused_count`], so the test cannot pass
/// vacuously — and both must agree to the last bit.
#[test]
fn group_fused_decode_is_bit_identical_to_per_head_decode() {
    let _fusion = GroupFusionOverride::forced_on();
    // Long enough that `group_fusion_pays_for_traffic` opens the gate
    // (8 MiB of attended K+V per KV head at f32 width).
    const PAST_SEQUENCE_LENGTH: usize = 8_192;
    const TOTAL_SEQUENCE_LENGTH: usize = PAST_SEQUENCE_LENGTH + 1;
    const QUERY_HEAD_COUNT: usize = 4;
    const KEY_VALUE_HEAD_COUNT: usize = 2;
    const HEAD_WIDTH: usize = 128;

    let query: Vec<f32> = (0..QUERY_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0x7f01))
        .collect();
    let current_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0x7f02))
        .collect();
    let current_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0x7f03))
        .collect();
    let past_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0x7f04))
        .collect();
    let past_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0x7f05))
        .collect();

    // `local_window_size` and `softcap` are set so the fused path's masking
    // and softcap branches are covered too, not just the plain causal case.
    let run = |workers: usize| -> Vec<f32> {
        let mut output = Owned::zeros_f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH]);
        let mut present_key =
            Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
        let mut present_value =
            Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
        let kernel_attrs = [
            ("local_window_size", Attribute::Int(8_192)),
            ("softcap", Attribute::Float(30.0)),
        ];
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("test decode pool")
            .install(|| {
                let kernel = gqa_kernel_with_heads(
                    QUERY_HEAD_COUNT as i64,
                    KEY_VALUE_HEAD_COUNT as i64,
                    &kernel_attrs,
                );
                kernel
                    .execute(
                        &[
                            Owned::f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH], &query).view(),
                            Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_key)
                                .view(),
                            Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_value)
                                .view(),
                            Owned::f32(
                                &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                                &past_key,
                            )
                            .view(),
                            Owned::f32(
                                &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                                &past_value,
                            )
                            .view(),
                            Owned::i32(&[1], &[PAST_SEQUENCE_LENGTH as i32]).view(),
                            Owned::i32(&[], &[TOTAL_SEQUENCE_LENGTH as i32]).view(),
                        ],
                        &mut [
                            output.view_mut(),
                            present_key.view_mut(),
                            present_value.view_mut(),
                        ],
                    )
                    .unwrap();
            });
        output.to_f32()
    };

    // `KEY_VALUE_HEAD_COUNT` fused tasks against 2 workers: gate open.
    let before = group_fused_count();
    let fused = run(2);
    assert!(
        group_fused_count() > before,
        "fused decode path was never reached — the A/B would be vacuous"
    );
    // Same tasks against more workers than the fused schedule can fill:
    // gate closed, per-query-head schedule.
    let per_head = run(KEY_VALUE_HEAD_COUNT * 2);

    assert_eq!(
        fused.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        per_head.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "KV-group fusion must not change a single bit of the decode output"
    );
}

/// `head_sink` must be threaded through the KV-group-fused path
/// (`compute_group` -> `sdpa_decode_group`) identically to the per-head
/// path, mirroring `group_fused_decode_is_bit_identical_to_per_head_decode`
/// but with a per-head sink present.
#[test]
fn head_sink_group_fused_matches_per_head_decode() {
    let _fusion = GroupFusionOverride::forced_on();
    const PAST_SEQUENCE_LENGTH: usize = 8_192;
    const TOTAL_SEQUENCE_LENGTH: usize = PAST_SEQUENCE_LENGTH + 1;
    const QUERY_HEAD_COUNT: usize = 4;
    const KEY_VALUE_HEAD_COUNT: usize = 2;
    const HEAD_WIDTH: usize = 128;

    let query: Vec<f32> = (0..QUERY_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xc001))
        .collect();
    let current_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xc002))
        .collect();
    let current_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xc003))
        .collect();
    let past_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xc004))
        .collect();
    let past_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xc005))
        .collect();
    let head_sink: Vec<f32> = vec![-2.0, 0.75, 1.5, -0.25];

    let run = |workers: usize| -> Vec<f32> {
        let mut output = Owned::zeros_f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH]);
        let mut present_key =
            Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
        let mut present_value =
            Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("test decode pool")
            .install(|| {
                gqa_kernel_with_heads(QUERY_HEAD_COUNT as i64, KEY_VALUE_HEAD_COUNT as i64, &[])
                    .execute(
                        &[
                            Owned::f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH], &query).view(),
                            Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_key)
                                .view(),
                            Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_value)
                                .view(),
                            Owned::f32(
                                &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                                &past_key,
                            )
                            .view(),
                            Owned::f32(
                                &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                                &past_value,
                            )
                            .view(),
                            Owned::i32(&[1], &[PAST_SEQUENCE_LENGTH as i32]).view(),
                            Owned::i32(&[], &[TOTAL_SEQUENCE_LENGTH as i32]).view(),
                            absent(),
                            absent(),
                            absent(),
                            absent(),
                            Owned::f32(&[QUERY_HEAD_COUNT], &head_sink).view(),
                        ],
                        &mut [
                            output.view_mut(),
                            present_key.view_mut(),
                            present_value.view_mut(),
                        ],
                    )
                    .unwrap();
            });
        output.to_f32()
    };

    let before = group_fused_count();
    let fused = run(2);
    assert!(
        group_fused_count() > before,
        "fused decode path was never reached — the A/B would be vacuous"
    );
    let per_head = run(KEY_VALUE_HEAD_COUNT * 2);

    assert_eq!(
        fused.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        per_head.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "KV-group fusion with head_sink present must not change a single bit of the decode output"
    );
}

/// The fused schedule is calibrated on one host's LLC and has no
/// model-level evidence for the batch >= 2 regime its gate admits, so it
/// must stay opt-in. Guards against someone flipping the default back.
#[test]
fn group_fusion_is_opt_in_by_default() {
    if std::env::var("NXRT_GQA_GROUP_FUSED").is_ok() {
        // The caller opted in for this process; nothing to assert.
        return;
    }
    let _serialise = GROUP_FUSION_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert!(
        !group_fusion_enabled(),
        "KV-group-fused decode must stay opt-in (NXRT_GQA_GROUP_FUSED=1)"
    );
}

/// The fusion trades parallel tasks for KV traffic, so it must only engage
/// while the collapsed schedule still covers every decode worker.
#[test]
fn group_fusion_gate_requires_a_saturated_decode_pool() {
    // Qwen2.5-0.5B (2 KV heads) and Qwen2.5-7B (4) starve an 8-wide pool.
    assert!(!group_fusion_saturates_pool(2, 8));
    assert!(!group_fusion_saturates_pool(4, 8));
    // Llama-3.1-8B / Qwen3-0.6B (8 KV heads) fill it exactly.
    assert!(group_fusion_saturates_pool(8, 8));
    // Batching restores saturation for a narrow-KV model.
    assert!(group_fusion_saturates_pool(4 * 2, 8));
    // A single-worker scope has no parallelism to lose.
    assert!(group_fusion_saturates_pool(2, 1));
}

/// Below the last-level-cache crossover the repeat KV reads the fusion
/// removes are served from cache, so the fusion must stay off. The
/// threshold is `llc / fused_tasks`, so it is stated here relative to the
/// host's own reported cache rather than as a hard-coded byte count.
#[test]
fn group_fusion_gate_requires_out_of_cache_kv() {
    const TASKS: usize = 8;
    let _unpinned = FusedTrafficThresholdPin::bytes_per_head(0);
    let per_head = group_fused_min_kv_bytes(TASKS);
    // head_size 128 streams 1 KiB of K+V per attended token.
    // Round the two sides independently so the assertions stay exact even
    // if a host reports a cache size that is not a whole number of KiB per
    // fused task.
    let open_tokens = per_head.div_ceil(1024);
    let closed_tokens = per_head.saturating_sub(1) / 1024;
    assert!(!group_fusion_pays_for_traffic(
        closed_tokens,
        128,
        128,
        TASKS
    ));
    assert!(group_fusion_pays_for_traffic(open_tokens, 128, 128, TASKS));
    // head_size 64 needs twice the window for the same bytes.
    assert!(!group_fusion_pays_for_traffic(closed_tokens, 64, 64, TASKS));
    assert!(group_fusion_pays_for_traffic(
        2 * open_tokens,
        64,
        64,
        TASKS
    ));
    // Asymmetric K/V head widths count both.
    assert!(group_fusion_pays_for_traffic(open_tokens, 128, 192, TASKS));
    // Degenerate inputs must not overflow into a spurious open gate.
    assert!(!group_fusion_pays_for_traffic(0, 128, 128, TASKS));
    assert!(group_fusion_pays_for_traffic(usize::MAX, 128, 128, TASKS));
    assert!(group_fusion_pays_for_traffic(usize::MAX, 128, 128, 0));
}

/// The topology term may only ever *tighten* the calibrated threshold. This
/// is the safety property the whole change rests on: an unreadable cache,
/// an absurd cache, a zero task count - none of them may produce a gate
/// looser than the 8 MiB that was actually measured.
#[test]
fn topology_term_can_only_tighten_the_calibrated_threshold() {
    let _unpinned = FusedTrafficThresholdPin::bytes_per_head(0);
    for tasks in [0usize, 1, 2, 3, 8, 16, 64, 1024, usize::MAX] {
        let threshold = group_fused_min_kv_bytes(tasks);
        assert!(
            threshold >= GROUP_FUSED_CALIBRATED_MIN_KV_BYTES,
            "tasks={tasks} produced {threshold}, looser than the calibration"
        );
        // ...independent of whatever this host reports, including caches
        // far larger and far smaller than any real part.
        for llc in [0usize, 1, 16 << 10, 32 << 20, 256 << 20, usize::MAX] {
            let threshold = min_kv_bytes_for(llc, tasks);
            assert!(
                threshold >= GROUP_FUSED_CALIBRATED_MIN_KV_BYTES,
                "llc={llc} tasks={tasks} produced {threshold}"
            );
        }
    }
    // Monotone in the task count: more concurrent heads never demands a
    // *larger* per-head working set.
    let mut previous = usize::MAX;
    for tasks in [1usize, 2, 4, 8, 16, 32] {
        let threshold = group_fused_min_kv_bytes(tasks);
        assert!(threshold <= previous, "threshold grew at tasks={tasks}");
        previous = threshold;
    }
}

/// Falsifier for the losing side, driven through the real computation
/// rather than only the test pin. On a large last-level cache the fixed
/// 8 MiB constant opened the gate while the aggregate KV still fit cache -
/// the regime the kernel sweep measures at 0.64x - 0.9x - and the topology
/// term exists to keep it shut there.
///
/// The calibration host's own term is inert (32 MiB / 8 tasks = 4 MiB,
/// below the floor), so a synthetic cache size is the only way to exercise
/// it. Deleting the topology term makes this test fail.
#[test]
fn a_large_last_level_cache_keeps_the_gate_shut_inside_cache() {
    const HUGE_LLC: usize = 256 << 20;
    // 256 MiB LLC / 8 fused tasks = 32 MiB per head, four times the floor.
    assert_eq!(min_kv_bytes_for(HUGE_LLC, 8), 32 << 20);
    // 16 MiB per head still fits that cache in aggregate, so the fusion
    // must be declined even though it clears the calibrated 8 MiB...
    assert!(16 << 20 >= min_kv_bytes_for(0, 8));
    assert!(16 << 20 < min_kv_bytes_for(HUGE_LLC, 8));
    // ...and 32 MiB per head no longer fits, so it is admitted.
    assert!(32 << 20 >= min_kv_bytes_for(HUGE_LLC, 8));

    // The same statement end to end through the gate.
    let _pin = FusedTrafficThresholdPin::bytes_per_head(min_kv_bytes_for(HUGE_LLC, 8));
    // 16 MiB per head (16384 tokens at head_size 128) still fits that
    // cache in aggregate, so the fusion must decline even though it clears
    // the calibrated 8 MiB.
    assert!(!group_fusion_pays_for_traffic(16_384, 128, 128, 8));
    // 32 MiB per head no longer fits, so it opens.
    assert!(group_fusion_pays_for_traffic(32_768, 128, 128, 8));
}

/// The topology term must halve when the concurrent task count doubles and
/// must be inert whenever it lands below the measured floor. Checked
/// against synthetic cache sizes so the result does not depend on the
/// runner's own topology.
#[test]
fn the_topology_term_scales_with_tasks_and_never_goes_below_the_floor() {
    const HUGE_LLC: usize = 256 << 20;
    assert_eq!(min_kv_bytes_for(HUGE_LLC, 4), 64 << 20);
    assert_eq!(min_kv_bytes_for(HUGE_LLC, 8), 32 << 20);
    assert_eq!(min_kv_bytes_for(HUGE_LLC, 16), 16 << 20);
    // 256 / 32 = 8 MiB, exactly the floor; beyond that the floor wins.
    assert_eq!(
        min_kv_bytes_for(HUGE_LLC, 32),
        GROUP_FUSED_CALIBRATED_MIN_KV_BYTES
    );
    assert_eq!(
        min_kv_bytes_for(HUGE_LLC, 64),
        GROUP_FUSED_CALIBRATED_MIN_KV_BYTES
    );
    // The calibration host: 32 MiB shared per CCX, 8 fused tasks for a
    // batch-1 8-KV-head decode. The term is 4 MiB, so the floor holds and
    // the measured behaviour is unchanged - the claim this PR rests on.
    assert_eq!(
        min_kv_bytes_for(32 << 20, 8),
        GROUP_FUSED_CALIBRATED_MIN_KV_BYTES
    );
    // Degenerate inputs must not divide by zero or wrap.
    assert_eq!(min_kv_bytes_for(HUGE_LLC, 0), HUGE_LLC);
    assert_eq!(
        min_kv_bytes_for(usize::MAX, usize::MAX),
        GROUP_FUSED_CALIBRATED_MIN_KV_BYTES
    );
}

/// The threshold has to be reproducible from the host's reported topology,
/// not from whatever a benchmark happened to leave in the environment.
#[test]
fn last_level_cache_probe_is_sane_and_parses_sysfs_units() {
    let _unpinned = FusedTrafficThresholdPin::bytes_per_head(0);
    assert_eq!(parse_cache_size("32768K"), Some(32 << 20));
    assert_eq!(parse_cache_size("1024K"), Some(1 << 20));
    assert_eq!(parse_cache_size("8M"), Some(8 << 20));
    assert_eq!(parse_cache_size("1G"), Some(1 << 30));
    assert_eq!(parse_cache_size("4096"), Some(4096));
    assert_eq!(parse_cache_size(""), None);
    assert_eq!(parse_cache_size("K"), None);
    assert_eq!(parse_cache_size("12X"), None);
    assert_eq!(parse_cache_size("99999999999999999999K"), None);
    // Whatever the host reports, it must either be the documented
    // "unreadable" sentinel - macOS, Windows and restricted containers have
    // no `/sys/devices/system/cpu` at all - or a plausible cache size
    // between an L1 and a terabyte. Asserting only the latter would fail
    // CI on every non-Linux runner.
    let llc = last_level_cache_bytes();
    assert!(
        llc == DEFAULT_LAST_LEVEL_CACHE_BYTES || (16 << 10..=1 << 40).contains(&llc),
        "implausible last-level cache {llc}"
    );
    // The sentinel must be zero, so that it collapses to exactly the
    // calibrated constant at *every* task count. Anchoring only the
    // collapse at one task count would admit a non-zero sentinel that
    // silently changes the fallback for small task counts.
    assert_eq!(DEFAULT_LAST_LEVEL_CACHE_BYTES, 0);
    for tasks in [0usize, 1, 2, 8, usize::MAX] {
        assert_eq!(
            min_kv_bytes_for(DEFAULT_LAST_LEVEL_CACHE_BYTES, tasks),
            GROUP_FUSED_CALIBRATED_MIN_KV_BYTES,
            "sentinel must not depend on the task count"
        );
    }
}

/// A sliding-window model streams its window, not its cache, so the traffic
/// gate must be fed the attended window — otherwise a long cache opens the
/// gate for a short window that is well below the crossover.
#[test]
fn fused_traffic_gate_sees_the_local_window_not_the_cache_length() {
    // No local window: the whole cache is attended.
    assert_eq!(fused_attended_window(8_192, 0), 8_192);
    assert_eq!(fused_attended_window(8_192, -1), 8_192);
    // A short sliding window over a long cache caps the attended tokens...
    assert_eq!(fused_attended_window(32_768, 4_096), 4_096);
    // ...and that is what closes the gate. Pin the threshold so the
    // assertion does not depend on the runner's last-level cache.
    let _pin = FusedTrafficThresholdPin::bytes_per_head(8 << 20);
    assert!(group_fusion_pays_for_traffic(
        fused_attended_window(32_768, 0),
        128,
        128,
        8
    ));
    assert!(!group_fusion_pays_for_traffic(
        fused_attended_window(32_768, 4_096),
        128,
        128,
        8
    ));
    // A window longer than the cache cannot attend past the cache.
    assert_eq!(fused_attended_window(512, 4_096), 512);
}

#[test]
fn decode_bf16_kv_state_matches_widened_f32_reference() {
    let q = vec![1., 0., 1., 0., 0., 1., 0., 1.];
    let past_k = vec![1., 0., 0., 1., 10., 0., 0., 10.];
    let past_v = vec![1., 2., 3., 4., 10., 20., 30., 40.];
    let cur_k = vec![1., 1., 10., 10.];
    let cur_v = vec![5., 6., 50., 60.];
    let q = Owned::bf16(&[1, 1, 8], &q);
    let cur_k = Owned::bf16(&[1, 1, 4], &cur_k);
    let cur_v = Owned::bf16(&[1, 1, 4], &cur_v);
    let past_k = Owned::bf16(&[1, 2, 2, 2], &past_k);
    let past_v = Owned::bf16(&[1, 2, 2, 2], &past_v);
    let mut out = Owned::zeros(DataType::BFloat16, &[1, 1, 8]);
    let mut present_k = Owned::zeros(DataType::BFloat16, &[1, 2, 3, 2]);
    let mut present_v = Owned::zeros(DataType::BFloat16, &[1, 2, 3, 2]);
    gqa_kernel(&[])
        .execute(
            &[
                q.view(),
                cur_k.view(),
                cur_v.view(),
                past_k.view(),
                past_v.view(),
                Owned::i32(&[1], &[2]).view(),
                Owned::i32(&[], &[3]).view(),
            ],
            &mut [out.view_mut(), present_k.view_mut(), present_v.view_mut()],
        )
        .unwrap();
    let expected_k = vec![1., 0., 0., 1., 1., 1., 10., 0., 0., 10., 10., 10.];
    let expected_v = vec![1., 2., 3., 4., 5., 6., 10., 20., 30., 40., 50., 60.];
    let expected = reference(&q.to_bf16_as_f32(), &expected_k, &expected_v, 1, 3, 2);
    let expected: Vec<_> = expected
        .into_iter()
        .map(half::bf16::from_f32)
        .map(half::bf16::to_f32)
        .collect();
    assert_eq!(out.to_bf16_as_f32(), expected);
    assert_eq!(
        present_k.to_u16_bits(),
        expected_k
            .into_iter()
            .map(half::bf16::from_f32)
            .map(half::bf16::to_bits)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        present_v.to_u16_bits(),
        expected_v
            .into_iter()
            .map(half::bf16::from_f32)
            .map(half::bf16::to_bits)
            .collect::<Vec<_>>()
    );
}

#[test]
fn inplace_decode_matches_copy_path_with_spare_capacity() {
    let kernel = gqa_kernel(&[]);
    let past = 2usize;
    let total = 3usize;
    let capacity = 6usize; // capacity strictly greater than total
    let query = vec![1., 0., 1., 0., 0., 1., 0., 1.];
    // Past cache laid out [1, KV, past, DIM].
    let past_k = vec![1., 0., 0., 1., 10., 0., 0., 10.];
    let past_v = vec![1., 2., 3., 4., 10., 20., 30., 40.];
    let cur_k = vec![1., 1., 10., 10.];
    let cur_v = vec![5., 6., 50., 60.];

    let (copy_out, copy_pk, copy_pv) = run_copy_step(
        kernel.as_ref(),
        past,
        total,
        1,
        &query,
        &cur_k,
        &cur_v,
        &past_k,
        &past_v,
    );

    // The tail sentinel proves the kernel never rewrites capacity beyond the
    // live length: rows [total, capacity) must survive untouched.
    const TAIL: f32 = -999.0;
    let mut kbuf = build_capacity_buffer(capacity, past, &past_k, TAIL);
    let mut vbuf = build_capacity_buffer(capacity, past, &past_v, TAIL);
    let inplace_out = run_inplace_step(
        kernel.as_ref(),
        capacity,
        total,
        1,
        &query,
        &cur_k,
        &cur_v,
        &mut kbuf,
        &mut vbuf,
    );

    assert_eq!(
        inplace_out, copy_out,
        "attention output must be byte-identical"
    );
    assert_eq!(
        head_prefix(&kbuf, capacity, total),
        copy_pk,
        "present_key prefix mismatch"
    );
    assert_eq!(
        head_prefix(&vbuf, capacity, total),
        copy_pv,
        "present_value prefix mismatch"
    );
    // Tail untouched: append-only, no capacity rewrite.
    for h in 0..IP_KV_HEADS {
        for s in total..capacity {
            for x in 0..IP_DIM {
                assert_eq!(
                    kbuf[(h * capacity + s) * IP_DIM + x],
                    TAIL,
                    "key tail rewritten"
                );
                assert_eq!(
                    vbuf[(h * capacity + s) * IP_DIM + x],
                    TAIL,
                    "value tail rewritten"
                );
            }
        }
    }
}
