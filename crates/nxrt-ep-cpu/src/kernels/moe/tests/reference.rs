use super::*;

/// A collapsed router - one expert taking most of the rows while the rest
/// take one each - still has one large GEMM to hide the elementwise stages
/// behind, so the gate must look at the **largest** group and not the mean.
///
/// This is the case the balanced-router calibration test cannot see: with
/// an even distribution every summary statistic agrees.
#[test]
fn the_gate_reads_the_largest_group_not_the_average() {
    const EXPERTS: usize = 16;
    const HIDDEN: usize = 2048;
    const INTER: usize = 6400;
    let rows = EXPERTS;
    // Row 0 alone would be one row per expert; instead the first 16 rows all
    // pick expert 0, and rows 1..16 each add one distinct second expert.
    let mut router = vec![0.0f32; rows * EXPERTS];
    for row in 0..rows {
        router[row * EXPERTS] = 9.0;
        router[row * EXPERTS + row] = 8.0;
    }
    let plan = RoutingPlan::build(&router, rows, EXPERTS, 2, true).unwrap();
    let largest = plan.groups.iter().map(|g| g.len).max().unwrap();
    let mean = plan.slots() / plan.groups.len();
    assert!(
        largest >= 4 * mean.max(1),
        "the fixture must be skewed: largest={largest} mean={mean}"
    );
    let fc1_size = 2 * INTER;
    assert_eq!(
        grouped_work_units(&plan, fc1_size, HIDDEN, INTER),
        largest as u64 * HIDDEN as u64 * (fc1_size + INTER) as u64
    );
    assert!(
        grouped_work_units(&plan, fc1_size, HIDDEN, INTER) >= MOE_GROUPED_MIN_WORK,
        "the dominant group is large enough for the grouped driver"
    );
    // The same shape summarised by the mean would fall below the floor, so
    // this test fails if the statistic is ever changed back.
    let mean_work = (mean as u64) * (HIDDEN as u64) * ((fc1_size + INTER) as u64);
    assert!(mean_work < MOE_GROUPED_MIN_WORK);
}

/// The grouped/batched driver must be **bit-identical** to the per-expert
/// loop it replaced. Batching only changes how MLAS partitions threads and
/// the slot layout only changes where rows live, so any difference here is
/// a bug rather than a rounding artefact.
///
/// The two row counts are the two regimes: `rows == 1` puts every group at
/// exactly one row, which is the uniform-length case that becomes a single
/// batched GEMM, while `rows == 37` with `k == 3` over 5 experts produces
/// groups of several different lengths, exercising the length bucketing,
/// the per-expert bias lookup and the multi-contribution scatter.
#[test]
fn grouped_driver_is_bit_identical_to_the_per_expert_loop() {
    const HIDDEN: usize = 24;
    const INTER: usize = 20;
    const EXPERTS: usize = 5;
    for &(rows, k) in &[(1usize, 3usize), (37, 3), (512, 2)] {
        for &(activation, fusion, with_fc3) in &[
            (Activation::Relu, 0usize, false),
            (Activation::Gelu, 0, false),
            (Activation::Silu, 0, true),
            (Activation::Swiglu, 0, true),
            (Activation::Swiglu, 1, false),
            (Activation::Swiglu, 2, false),
        ] {
            for with_bias in [false, true] {
                let attributes = MoeAttributes {
                    k,
                    activation,
                    normalize_routing_weights: true,
                    swiglu_fusion: fusion,
                    activation_alpha: 1.702,
                    activation_beta: 1.0,
                    swiglu_limit: 7.0,
                };
                let fc1_size = attributes.checked_fc1_size(INTER, "MoE").unwrap();
                let input = ramp(rows * HIDDEN, 23, 0.5, 0.031);
                let router = ramp(rows * EXPERTS, 17, 0.4, 0.11);
                let fc1 = ramp(EXPERTS * fc1_size * HIDDEN, 29, 0.5, 0.017);
                let fc2 = ramp(EXPERTS * HIDDEN * INTER, 31, 0.5, 0.013);
                let fc3 = with_fc3.then(|| ramp(EXPERTS * INTER * HIDDEN, 19, 0.5, 0.021));
                let fc1_bias = with_bias.then(|| ramp(EXPERTS * fc1_size, 11, 0.5, 0.07));
                let fc2_bias = with_bias.then(|| ramp(EXPERTS * HIDDEN, 13, 0.5, 0.05));
                let fc3_bias = (with_bias && with_fc3).then(|| ramp(EXPERTS * INTER, 7, 0.5, 0.03));

                let want = per_expert_loop_reference(
                    rows,
                    HIDDEN,
                    INTER,
                    EXPERTS,
                    fc1_size,
                    &input,
                    &router,
                    &fc1,
                    &fc2,
                    fc3.as_deref(),
                    fc1_bias.as_deref(),
                    fc2_bias.as_deref(),
                    fc3_bias.as_deref(),
                    &attributes,
                );
                let mut plan = RoutingPlan::build(&router, rows, EXPERTS, k, true).unwrap();
                plan.build_row_slots();
                let mut backing = vec![0f32; plan.slots() * (HIDDEN + 3 * INTER) * 2];
                let mut scratch = test_scratch(&mut backing);
                let mut result_backing = vec![f32::NAN; rows * HIDDEN];
                let mut result_accumulator = test_accumulator(&mut result_backing);
                let got = run_moe_grouped(
                    &plan,
                    &input,
                    &fc1,
                    fc1_bias.as_deref(),
                    &fc2,
                    fc2_bias.as_deref(),
                    fc3.as_deref(),
                    fc3_bias.as_deref(),
                    fc1_size,
                    HIDDEN,
                    INTER,
                    &attributes,
                    &mut scratch,
                    &mut result_accumulator,
                )
                .unwrap();
                assert_eq!(
                    got, want,
                    "rows={rows} k={k} activation={activation:?} fusion={fusion} \
                         fc3={with_fc3} bias={with_bias}"
                );
            }
        }
    }
}

/// The slot layout has to survive experts that are never selected and rows
/// whose top-k lands on a single expert repeatedly: `row_slots` is sized
/// `rows * k` and the scatter must skip the entries that stay unfilled.
#[test]
fn routing_plan_groups_are_contiguous_ascending_and_cover_every_slot() {
    const ROWS: usize = 11;
    const EXPERTS: usize = 6;
    const K: usize = 2;
    // Row `r` prefers experts `r % 3` - experts 3..6 are never routed to.
    let mut router = vec![0.0f32; ROWS * EXPERTS];
    for row in 0..ROWS {
        router[row * EXPERTS + (row % 3)] = 5.0;
        router[row * EXPERTS + ((row + 1) % 3)] = 4.0;
    }
    let mut plan = RoutingPlan::build(&router, ROWS, EXPERTS, K, true).unwrap();
    assert_eq!(plan.slots(), ROWS * K);
    assert_eq!(plan.groups.len(), 3, "only three experts are ever selected");
    let mut expected_start = 0;
    let mut previous_expert = None;
    for group in &plan.groups {
        assert_eq!(group.start, expected_start);
        assert!(previous_expert.is_none_or(|e| e < group.expert));
        for &expert in &plan.slot_expert[group.start..group.start + group.len] {
            assert_eq!(expert as usize, group.expert);
        }
        previous_expert = Some(group.expert);
        expected_start += group.len;
    }
    assert_eq!(expected_start, plan.slots());
    assert!(
        plan.row_slots.is_empty(),
        "the inversion is only built for the driver that reads it"
    );
    plan.build_row_slots();
    // Every slot is reachable from exactly one `row_slots` entry.
    let mut seen = vec![0usize; plan.slots()];
    for &slot in &plan.row_slots {
        if slot != u32::MAX {
            seen[slot as usize] += 1;
        }
    }
    assert!(seen.iter().all(|&count| count == 1));
}

/// `rows == 1` used to short-circuit into the scalar `run_expert` path.
/// Decode is exactly that shape, so the grouped GEMM now serves it and has
/// to stay numerically indistinguishable from the reference.
#[test]
fn single_token_decode_matches_the_scalar_reference() {
    const ROWS: usize = 1;
    const HIDDEN: usize = 8;
    const INTER: usize = 12;
    const EXPERTS: usize = 4;
    let shapes = [
        Some(&[ROWS, HIDDEN][..]),
        Some(&[ROWS, EXPERTS]),
        Some(&[EXPERTS, INTER, HIDDEN]),
        None,
        Some(&[EXPERTS, HIDDEN, INTER]),
    ];
    let attrs = [
        ("k", Attribute::Int(2)),
        ("activation_type", Attribute::String(b"silu".to_vec())),
        ("normalize_routing_weights", Attribute::Int(1)),
    ];
    let (graph, node) = model_node(&shapes, &[ROWS, HIDDEN], &attrs);
    let input = ramp(ROWS * HIDDEN, 23, 0.4, 0.05);
    let router = ramp(ROWS * EXPERTS, 13, 5.0, 1.0);
    let fc1 = ramp(EXPERTS * INTER * HIDDEN, 29, 0.3, 0.02);
    let fc2 = ramp(EXPERTS * HIDDEN * INTER, 31, 0.3, 0.02);

    let x = Owned::f32(&[ROWS, HIDDEN], &input);
    let router_tensor = Owned::f32(&[ROWS, EXPERTS], &router);
    let fc1_tensor = Owned::f32(&[EXPERTS, INTER, HIDDEN], &fc1);
    let fc2_tensor = Owned::f32(&[EXPERTS, HIDDEN, INTER], &fc2);
    let mut got = Owned::zeros_f32(&[ROWS, HIDDEN]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router_tensor.view(),
                fc1_tensor.view(),
                TensorView::absent(DataType::Float32),
                fc2_tensor.view(),
            ],
            &mut [got.view_mut()],
        )
        .unwrap();

    let attributes = MoeAttributes::from_node(graph.node(node)).unwrap();
    let want = reference_moe(
        ROWS,
        HIDDEN,
        INTER,
        EXPERTS,
        2,
        INTER,
        &input,
        &router,
        &fc1,
        &fc2,
        None,
        None,
        None,
        None,
        &attributes,
    );
    assert_close(&got.to_f32(), &want);
}

/// All three swiglu layouts (unfused fc3, interleaved, split) go through
/// the same grouped GEMM, with and without biases, and at both a decode
/// row count and a prefill row count. Each combination has to match the
/// scalar reference.
#[test]
fn every_swiglu_fusion_mode_matches_the_scalar_reference() {
    const HIDDEN: usize = 6;
    const INTER: usize = 4;
    const EXPERTS: usize = 4;
    for rows in [1usize, 5] {
        for fusion in [0i64, 1, 2] {
            for biased in [false, true] {
                let fc1_size = if fusion == 0 { INTER } else { 2 * INTER };
                let mut shapes = vec![
                    Some(vec![rows, HIDDEN]),
                    Some(vec![rows, EXPERTS]),
                    Some(vec![EXPERTS, fc1_size, HIDDEN]),
                    biased.then(|| vec![EXPERTS, fc1_size]),
                    Some(vec![EXPERTS, HIDDEN, INTER]),
                ];
                if fusion == 0 || biased {
                    shapes.push(biased.then(|| vec![EXPERTS, HIDDEN]));
                }
                if fusion == 0 {
                    shapes.push(Some(vec![EXPERTS, INTER, HIDDEN]));
                    shapes.push(biased.then(|| vec![EXPERTS, INTER]));
                }
                let shape_refs: Vec<Option<&[usize]>> =
                    shapes.iter().map(|s| s.as_deref()).collect();
                let attrs = [
                    ("k", Attribute::Int(2)),
                    ("activation_type", Attribute::String(b"swiglu".to_vec())),
                    ("normalize_routing_weights", Attribute::Int(1)),
                    ("swiglu_fusion", Attribute::Int(fusion)),
                ];
                let (graph, node) = model_node(&shape_refs, &[rows, HIDDEN], &attrs);
                let input = ramp(rows * HIDDEN, 19, 0.3, 0.04);
                let router = ramp(rows * EXPERTS, 17, 6.0, 1.0);
                let fc1 = ramp(EXPERTS * fc1_size * HIDDEN, 23, 0.25, 0.02);
                let fc2 = ramp(EXPERTS * HIDDEN * INTER, 29, 0.25, 0.02);
                let fc3 = ramp(EXPERTS * INTER * HIDDEN, 31, 0.25, 0.02);
                let fc1_bias = ramp(EXPERTS * fc1_size, 13, 0.2, 0.05);
                let fc2_bias = ramp(EXPERTS * HIDDEN, 11, 0.2, 0.05);
                let fc3_bias = ramp(EXPERTS * INTER, 7, 0.2, 0.05);

                let x = Owned::f32(&[rows, HIDDEN], &input);
                let router_tensor = Owned::f32(&[rows, EXPERTS], &router);
                let fc1_tensor = Owned::f32(&[EXPERTS, fc1_size, HIDDEN], &fc1);
                let fc2_tensor = Owned::f32(&[EXPERTS, HIDDEN, INTER], &fc2);
                let fc3_tensor = Owned::f32(&[EXPERTS, INTER, HIDDEN], &fc3);
                let fc1_bias_tensor = Owned::f32(&[EXPERTS, fc1_size], &fc1_bias);
                let fc2_bias_tensor = Owned::f32(&[EXPERTS, HIDDEN], &fc2_bias);
                let fc3_bias_tensor = Owned::f32(&[EXPERTS, INTER], &fc3_bias);
                let absent = TensorView::absent(DataType::Float32);
                let mut got = Owned::zeros_f32(&[rows, HIDDEN]);
                let mut views = vec![
                    x.view(),
                    router_tensor.view(),
                    fc1_tensor.view(),
                    if biased {
                        fc1_bias_tensor.view()
                    } else {
                        absent
                    },
                    fc2_tensor.view(),
                ];
                if fusion == 0 || biased {
                    views.push(if biased {
                        fc2_bias_tensor.view()
                    } else {
                        absent
                    });
                }
                if fusion == 0 {
                    views.push(fc3_tensor.view());
                    views.push(if biased {
                        fc3_bias_tensor.view()
                    } else {
                        absent
                    });
                }
                kernel(&graph, node)
                    .execute_prepared(&views, &mut [got.view_mut()])
                    .unwrap();

                let attributes = MoeAttributes::from_node(graph.node(node)).unwrap();
                let want = reference_moe(
                    rows,
                    HIDDEN,
                    INTER,
                    EXPERTS,
                    2,
                    fc1_size,
                    &input,
                    &router,
                    &fc1,
                    &fc2,
                    (fusion == 0).then_some(&fc3[..]),
                    biased.then_some(&fc1_bias[..]),
                    biased.then_some(&fc2_bias[..]),
                    (fusion == 0 && biased).then_some(&fc3_bias[..]),
                    &attributes,
                );
                let got = got.to_f32();
                assert_eq!(got.len(), want.len());
                for (index, (&got, &want)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (got - want).abs() <= 1e-5,
                        "rows={rows} swiglu_fusion={fusion} biased={biased} \
                             index {index}: got {got}, want {want}"
                    );
                }
            }
        }
    }
}

/// Expert weights are borrowed when they are contiguous and copied
/// otherwise. A strided view takes the copying branch, and both branches
/// have to produce bit-identical results.
#[test]
fn borrowed_and_copied_expert_weights_agree() {
    const ROWS: usize = 3;
    const HIDDEN: usize = 4;
    const INTER: usize = 6;
    const EXPERTS: usize = 4;
    let shapes = [
        Some(&[ROWS, HIDDEN][..]),
        Some(&[ROWS, EXPERTS]),
        Some(&[EXPERTS, INTER, HIDDEN]),
        None,
        Some(&[EXPERTS, HIDDEN, INTER]),
    ];
    let attrs = [
        ("k", Attribute::Int(2)),
        ("activation_type", Attribute::String(b"silu".to_vec())),
        ("normalize_routing_weights", Attribute::Int(1)),
    ];
    let (graph, node) = model_node(&shapes, &[ROWS, HIDDEN], &attrs);
    let input = ramp(ROWS * HIDDEN, 19, 0.3, 0.0625);
    let router = ramp(ROWS * EXPERTS, 13, 5.0, 1.0);
    let fc1 = ramp(EXPERTS * INTER * HIDDEN, 23, 0.25, 0.0625);
    let fc2 = ramp(EXPERTS * HIDDEN * INTER, 29, 0.25, 0.0625);

    // The same values laid out with a gap after every element, exposed
    // through a stride-2 view. Identical logical tensor, non-contiguous
    // storage, so the admitted conversion region must snapshot it.
    let spread = |values: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; values.len() * 2];
        for (index, &value) in values.iter().enumerate() {
            out[index * 2] = value;
        }
        out
    };

    let x = Owned::f32(&[ROWS, HIDDEN], &input);
    let router_tensor = Owned::f32(&[ROWS, EXPERTS], &router);
    let fc1_contiguous = Owned::f32(&[EXPERTS, INTER, HIDDEN], &fc1);
    let fc2_contiguous = Owned::f32(&[EXPERTS, HIDDEN, INTER], &fc2);
    let fc1_strided = Owned::f32(&[EXPERTS * INTER * HIDDEN * 2], &spread(&fc1)).with_view(
        &[EXPERTS, INTER, HIDDEN],
        &[(INTER * HIDDEN * 2) as i64, (HIDDEN * 2) as i64, 2],
    );
    let fc2_strided = Owned::f32(&[EXPERTS * HIDDEN * INTER * 2], &spread(&fc2)).with_view(
        &[EXPERTS, HIDDEN, INTER],
        &[(HIDDEN * INTER * 2) as i64, (INTER * 2) as i64, 2],
    );

    let mut borrowed = Owned::zeros_f32(&[ROWS, HIDDEN]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router_tensor.view(),
                fc1_contiguous.view(),
                TensorView::absent(DataType::Float32),
                fc2_contiguous.view(),
            ],
            &mut [borrowed.view_mut()],
        )
        .unwrap();
    let mut copied = Owned::zeros_f32(&[ROWS, HIDDEN]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router_tensor.view(),
                fc1_strided.view(),
                TensorView::absent(DataType::Float32),
                fc2_strided.view(),
            ],
            &mut [copied.view_mut()],
        )
        .unwrap();
    assert_eq!(borrowed.to_f32(), copied.to_f32());
}

/// `linear_grouped` hands MLAS a `transB` GEMM instead of materializing
/// `[in, out]`. Pin it against a hand-rolled transposed multiply.
#[test]
fn linear_grouped_matches_a_hand_rolled_transposed_gemm() {
    const ROWS: usize = 5;
    const IN: usize = 7;
    const OUT: usize = 9;
    let input = ramp(ROWS * IN, 23, 0.3, 0.05);
    let weights_nk = ramp(OUT * IN, 29, 0.3, 0.05);
    let bias = ramp(OUT, 11, 0.2, 0.1);
    for bias in [None, Some(&bias[..])] {
        let got = linear_grouped(&input, ROWS, &weights_nk, bias, OUT, IN).unwrap();
        let mut want = vec![0.0f32; ROWS * OUT];
        for row in 0..ROWS {
            for out in 0..OUT {
                let mut acc = bias.map_or(0.0, |bias| bias[out]);
                for k in 0..IN {
                    acc += input[row * IN + k] * weights_nk[out * IN + k];
                }
                want[row * OUT + out] = acc;
            }
        }
        assert_close(&got, &want);
    }
}

/// The zero-extent guard in front of the GEMM has to leave a correctly
/// sized (empty) result rather than, say, panicking on the slice maths.
/// MLAS itself also tolerates `M == 0`, so this pins the wrapper's
/// contract, not MLAS's.
#[test]
fn linear_grouped_returns_an_empty_result_for_zero_rows() {
    let weights_nk = ramp(4 * 3, 13, 0.2, 0.05);
    let got = linear_grouped(&[], 0, &weights_nk, None, 4, 3).unwrap();
    assert!(got.is_empty());
}

/// Pin the grouped driver's linear stage - the decode-critical path that
/// now feeds expert weights straight into `gemm_bt` in their native
/// `[out][in]` layout - against a hand-rolled transposed multiply computed
/// the old way (dot each slot's input with the expert's `[out][in]` rows).
/// This runs for both the MLAS and non-MLAS arms.
#[test]
#[allow(clippy::needless_range_loop)]
fn grouped_linear_matches_a_hand_rolled_transposed_gemm() {
    const EXPERTS: usize = 3;
    const IN: usize = 10;
    const OUT: usize = 7;
    const ROWS: usize = 6;
    // k = 1 routing in a mixed pattern so the three experts interleave.
    let mut router = vec![0.0f32; ROWS * EXPERTS];
    for row in 0..ROWS {
        router[row * EXPERTS + (row % EXPERTS)] = 5.0;
    }
    let plan = RoutingPlan::build(&router, ROWS, EXPERTS, 1, true).unwrap();
    let slots = plan.slots();
    let input = ramp(slots * IN, 31, 0.3, 0.05);
    // Expert weights in ORT canonical `[experts][out][in]` layout.
    let weights = ramp(EXPERTS * OUT * IN, 29, 0.2, 0.04);

    let mut output = vec![0.0f32; slots * OUT];
    grouped_linear(&input, &plan, &weights, OUT, IN, &mut output).unwrap();

    let stride = OUT * IN;
    let mut want = vec![0.0f32; slots * OUT];
    for group in &plan.groups {
        let expert = &weights[group.expert * stride..(group.expert + 1) * stride];
        for slot in group.start..group.start + group.len {
            for o in 0..OUT {
                let mut acc = 0.0f32;
                for i in 0..IN {
                    acc += input[slot * IN + i] * expert[o * IN + i];
                }
                want[slot * OUT + o] = acc;
            }
        }
    }
    assert_close(&output, &want);
}
