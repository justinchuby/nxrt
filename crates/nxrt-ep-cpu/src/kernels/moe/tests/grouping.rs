use super::*;

#[test]
#[ignore = "performance characterization; run with --release --ignored --nocapture"]
fn grouped_moe_measures_benefit_over_dense_fallback_decode_and_prefill() {
    for (name, rows, iterations) in [("decode", 1, 50), ("prefill", 64, 2)] {
        let (dense, grouped) = measure_grouped_vs_dense(rows, iterations);
        eprintln!(
            "{name} M={rows}: dense={dense:?}, grouped={grouped:?}, speedup={:.2}x",
            dense.as_secs_f64() / grouped.as_secs_f64()
        );
        assert!(
            grouped < dense,
            "{name} grouped path did not beat dense fallback: grouped={grouped:?}, dense={dense:?}"
        );
    }
}

#[test]
fn moe_gelu_top1_biases_selects_different_experts_per_row() {
    let shapes = [
        Some(&[2, 2][..]),
        Some(&[2, 2]),
        Some(&[2, 2, 2]),
        Some(&[2, 2]),
        Some(&[2, 2, 2]),
        Some(&[2, 2]),
    ];
    let (graph, node) = model_node(
        &shapes,
        &[2, 2],
        &[
            ("k", Attribute::Int(1)),
            ("activation_type", Attribute::String(b"gelu".to_vec())),
            ("normalize_routing_weights", Attribute::Int(0)),
        ],
    );
    let x = Owned::f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let router = Owned::f32(&[2, 2], &[4.0, 0.0, 0.0, 4.0]);
    let fc1 = Owned::f32(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]);
    let fc1_bias = Owned::f32(&[2, 2], &[0.5, -0.5, 1.0, 1.0]);
    let fc2 = Owned::f32(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
    let fc2_bias = Owned::f32(&[2, 2], &[0.25, -0.25, 0.5, 0.5]);
    let mut y = Owned::zeros_f32(&[2, 2]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router.view(),
                fc1.view(),
                fc1_bias.view(),
                fc2.view(),
                fc2_bias.view(),
            ],
            &mut [y.view_mut()],
        )
        .unwrap();
    assert_close(
        &y.to_f32(),
        &[1.619_902, 1.128_895_2, 7.365_103_2, 9.329_131],
    );
}

#[test]
fn moe_defaults_to_top1_relu_when_attributes_are_omitted() {
    let shapes = [
        Some(&[1, 2][..]),
        Some(&[1, 2]),
        Some(&[2, 2, 2]),
        None,
        Some(&[2, 2, 2]),
    ];
    let (graph, node) = model_node(&shapes, &[1, 2], &[]);
    let x = Owned::f32(&[1, 2], &[1.0, -2.0]);
    let router = Owned::f32(&[1, 2], &[0.0, 0.0]);
    let fc1 = Owned::f32(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
    let fc2 = Owned::f32(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
    let mut y = Owned::zeros_f32(&[1, 2]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router.view(),
                fc1.view(),
                TensorView::absent(DataType::Float32),
                fc2.view(),
            ],
            &mut [y.view_mut()],
        )
        .unwrap();
    assert_close(&y.to_f32(), &[0.5, 0.0]);
}

#[test]
fn moe_top1_relu_runs_natively_in_bf16_matching_f32() {
    // Same node as the top1/relu default test, but Q/router/weights and the
    // output are bf16. MoE computes in f32 (widen on read, narrow on write),
    // so the bf16 result must match the f32 reference within bf16 tolerance.
    let shapes = [
        Some(&[1, 2][..]),
        Some(&[1, 2]),
        Some(&[2, 2, 2]),
        None,
        Some(&[2, 2, 2]),
    ];
    let (graph, node) = model_node(&shapes, &[1, 2], &[]);
    let x = Owned::bf16(&[1, 2], &[1.0, -2.0]);
    let router = Owned::bf16(&[1, 2], &[0.0, 0.0]);
    let fc1 = Owned::bf16(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
    let fc2 = Owned::bf16(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
    let mut y = Owned::zeros(DataType::BFloat16, &[1, 2]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router.view(),
                fc1.view(),
                TensorView::absent(DataType::Undefined),
                fc2.view(),
            ],
            &mut [y.view_mut()],
        )
        .unwrap();
    let got = y.to_bf16_as_f32();
    for (i, (&g, &w)) in got.iter().zip(&[0.5, 0.0]).enumerate() {
        assert!((g - w).abs() <= 0.05, "index {i}: got {g}, want {w}");
    }
}

#[test]
fn moe_silu_top2_normalized_without_biases_preserves_3d_shape() {
    let shapes = [
        Some(&[1, 2, 2][..]),
        Some(&[2, 2]),
        Some(&[2, 2, 2]),
        None,
        Some(&[2, 2, 2]),
    ];
    let (graph, node) = model_node(
        &shapes,
        &[1, 2, 2],
        &[
            ("k", Attribute::Int(2)),
            ("activation_type", Attribute::String(b"silu".to_vec())),
            ("normalize_routing_weights", Attribute::Int(1)),
        ],
    );
    let x = Owned::f32(&[1, 2, 2], &[1.0, -1.0, 2.0, 1.0]);
    let router = Owned::f32(&[2, 2], &[0.0, 0.0, 2.0, 1.0]);
    let fc1 = Owned::f32(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]);
    let fc2 = Owned::f32(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5]);
    let mut y = Owned::zeros_f32(&[1, 2, 2]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router.view(),
                fc1.view(),
                TensorView::absent(DataType::Float32),
                fc2.view(),
            ],
            &mut [y.view_mut()],
        )
        .unwrap();
    let p0 = 2.0f32.exp() / (2.0f32.exp() + 1.0f32.exp());
    let p1 = 1.0 - p0;
    assert_close(
        &y.to_f32(),
        &[
            0.5 * activate(Activation::Silu, 1.0) + 0.5 * 0.5 * activate(Activation::Silu, 2.0),
            0.5 * activate(Activation::Silu, -1.0) + 0.5 * 0.5 * activate(Activation::Silu, -2.0),
            p0 * activate(Activation::Silu, 2.0) + p1 * 0.5 * activate(Activation::Silu, 4.0),
            p0 * activate(Activation::Silu, 1.0) + p1 * 0.5 * activate(Activation::Silu, 2.0),
        ],
    );
}

#[test]
fn moe_swiglu_unfused_fc3_with_biases() {
    let shapes = [
        Some(&[1, 2][..]),
        Some(&[1, 2]),
        Some(&[2, 1, 2]),
        Some(&[2, 1]),
        Some(&[2, 2, 1]),
        None,
        Some(&[2, 1, 2]),
        Some(&[2, 1]),
    ];
    let (graph, node) = model_node(
        &shapes,
        &[1, 2],
        &[
            ("k", Attribute::Int(1)),
            ("activation_type", Attribute::String(b"swiglu".to_vec())),
            ("swiglu_fusion", Attribute::Int(0)),
            ("normalize_routing_weights", Attribute::Int(1)),
        ],
    );
    let x = Owned::f32(&[1, 2], &[2.0, 1.0]);
    let router = Owned::f32(&[1, 2], &[0.0, 3.0]);
    let fc1 = Owned::f32(&[2, 1, 2], &[1.0, 0.0, 0.0, 1.0]);
    let fc1_bias = Owned::f32(&[2, 1], &[0.0, 1.0]);
    let fc2 = Owned::f32(&[2, 2, 1], &[1.0, 2.0, 3.0, 4.0]);
    let fc3 = Owned::f32(&[2, 1, 2], &[0.0, 1.0, 1.0, 1.0]);
    let fc3_bias = Owned::f32(&[2, 1], &[0.0, 0.5]);
    let mut y = Owned::zeros_f32(&[1, 2]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router.view(),
                fc1.view(),
                fc1_bias.view(),
                fc2.view(),
                TensorView::absent(DataType::Float32),
                fc3.view(),
                fc3_bias.view(),
            ],
            &mut [y.view_mut()],
        )
        .unwrap();
    let expert = 2.0 * sigmoid(2.0) * 3.5;
    assert_close(&y.to_f32(), &[3.0 * expert, 4.0 * expert]);
}

#[test]
fn moe_swiglu_fused_interleaved() {
    let shapes = [
        Some(&[1, 1][..]),
        Some(&[1, 1]),
        Some(&[1, 4, 1]),
        None,
        Some(&[1, 1, 2]),
    ];
    let (graph, node) = model_node(
        &shapes,
        &[1, 1],
        &[
            ("k", Attribute::Int(1)),
            ("activation_type", Attribute::String(b"swiglu".to_vec())),
            ("swiglu_fusion", Attribute::Int(1)),
        ],
    );
    let x = Owned::f32(&[1, 1], &[2.0]);
    let router = Owned::f32(&[1, 1], &[0.0]);
    let fc1 = Owned::f32(&[1, 4, 1], &[1.0, 3.0, 2.0, 4.0]);
    let fc2 = Owned::f32(&[1, 1, 2], &[1.0, 0.5]);
    let mut y = Owned::zeros_f32(&[1, 1]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router.view(),
                fc1.view(),
                TensorView::absent(DataType::Float32),
                fc2.view(),
            ],
            &mut [y.view_mut()],
        )
        .unwrap();
    let expected = 2.0 * sigmoid(2.0) * 6.0 + 0.5 * (4.0 * sigmoid(4.0) * 8.0);
    assert_close(&y.to_f32(), &[expected]);
}

#[test]
fn moe_silu_with_fc3_uses_ort_mixtral_gated_form() {
    let shapes = [
        Some(&[1, 1][..]),
        Some(&[1, 1]),
        Some(&[1, 1, 1]),
        None,
        Some(&[1, 1, 1]),
        None,
        Some(&[1, 1, 1]),
    ];
    let (graph, node) = model_node(
        &shapes,
        &[1, 1],
        &[
            ("k", Attribute::Int(1)),
            ("activation_type", Attribute::String(b"silu".to_vec())),
        ],
    );
    let x = Owned::f32(&[1, 1], &[2.0]);
    let router = Owned::f32(&[1, 1], &[0.0]);
    let fc1 = Owned::f32(&[1, 1, 1], &[3.0]);
    let fc2 = Owned::f32(&[1, 1, 1], &[0.5]);
    let fc3 = Owned::f32(&[1, 1, 1], &[4.0]);
    let mut y = Owned::zeros_f32(&[1, 1]);
    kernel(&graph, node)
        .execute_prepared(
            &[
                x.view(),
                router.view(),
                fc1.view(),
                TensorView::absent(DataType::Float32),
                fc2.view(),
                TensorView::absent(DataType::Float32),
                fc3.view(),
            ],
            &mut [y.view_mut()],
        )
        .unwrap();
    assert_close(&y.to_f32(), &[0.5 * (6.0 * sigmoid(6.0) * 8.0)]);
}

/// Both production drivers must agree **bit-for-bit**, because the choice
/// between them is a pure performance gate: a shape that crosses the
/// threshold must not change its numerics.
///
/// The row counts cover both regimes - `rows == 1` puts every group at one
/// row (the batched-GEMM case), `rows == 37` with `k == 3` over 5 experts
/// produces groups of several different lengths.
#[test]
fn the_two_drivers_are_bit_identical() {
    const HIDDEN: usize = 6;
    const INTER: usize = 5;
    const EXPERTS: usize = 5;
    for &(rows, k) in &[(1usize, 2usize), (7, 1), (37, 3), (64, 5)] {
        for &(activation, fusion) in &[
            (Activation::Swiglu, 1),
            (Activation::Swiglu, 0),
            (Activation::Silu, 0),
            (Activation::Gelu, 0),
            (Activation::Relu, 0),
        ] {
            for &bias in &[false, true] {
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
                let uses_fc3 = attributes.uses_separate_gate(true);
                let x = ramp(rows * HIDDEN, 11, 0.5, 0.13);
                let router = ramp(rows * EXPERTS, 13, 0.4, 0.31);
                let fc1 = ramp(EXPERTS * fc1_size * HIDDEN, 17, 0.3, 0.017);
                let fc2 = ramp(EXPERTS * HIDDEN * INTER, 19, 0.2, 0.023);
                let fc3 = uses_fc3.then(|| ramp(EXPERTS * INTER * HIDDEN, 23, 0.25, 0.029));
                let fc1_bias = bias.then(|| ramp(EXPERTS * fc1_size, 7, 0.15, 0.11));
                let fc2_bias = bias.then(|| ramp(EXPERTS * HIDDEN, 5, 0.1, 0.07));
                let fc3_bias = (bias && uses_fc3).then(|| ramp(EXPERTS * INTER, 3, 0.05, 0.05));
                let mut plan = RoutingPlan::build(&router, rows, EXPERTS, k, true).unwrap();
                let args = (
                    fc1_bias.as_deref(),
                    fc2_bias.as_deref(),
                    fc3.as_deref(),
                    fc3_bias.as_deref(),
                );
                plan.build_row_slots();
                let mut backing = vec![0f32; plan.slots() * (HIDDEN + 3 * INTER) * 2];
                let mut scratch = test_scratch(&mut backing);
                let mut grouped_backing = vec![f32::NAN; rows * HIDDEN];
                let mut grouped_accumulator = test_accumulator(&mut grouped_backing);
                let mut expert_backing = vec![f32::NAN; rows * HIDDEN];
                let mut expert_accumulator = test_accumulator(&mut expert_backing);
                let grouped = run_moe_grouped(
                    &plan,
                    &x,
                    &fc1,
                    args.0,
                    &fc2,
                    args.1,
                    args.2,
                    args.3,
                    fc1_size,
                    HIDDEN,
                    INTER,
                    &attributes,
                    &mut scratch,
                    &mut grouped_accumulator,
                )
                .unwrap();
                let per_expert = run_moe_per_expert(
                    &plan,
                    &x,
                    &fc1,
                    args.0,
                    &fc2,
                    args.1,
                    args.2,
                    args.3,
                    fc1_size,
                    HIDDEN,
                    INTER,
                    &attributes,
                    &mut scratch,
                    &mut expert_accumulator,
                )
                .unwrap();
                assert_eq!(
                    grouped, per_expert,
                    "rows={rows} k={k} activation={activation:?} fusion={fusion} bias={bias}"
                );
            }
        }
    }
}

/// The gate must pick the grouped driver exactly where it was measured to
/// win. These are the calibration points from the 27-cell ORT A/B: the
/// 512-token prefill shapes won by 1.35x-1.57x, the 1- and 32-token decode
/// shapes lost by 5-16%.
#[test]
fn the_driver_gate_matches_the_measured_crossover() {
    // (hidden, inter, experts, k, tokens, expect_grouped)
    let cells = [
        (1024usize, 3584usize, 8usize, 2usize, 512usize, true),
        (2048, 768, 16, 8, 512, true),
        (2048, 6400, 4, 2, 512, true),
        (2048, 6400, 4, 2, 32, true),
        (1024, 3584, 8, 2, 32, false),
        (2048, 768, 16, 8, 32, false),
        (1024, 3584, 8, 2, 1, false),
        (2048, 768, 16, 8, 1, false),
        (2048, 6400, 4, 2, 1, false),
    ];
    for &(hidden, inter, experts, k, tokens, expect) in &cells {
        // A uniform router spreads the tokens evenly over the experts,
        // which is what the synthetic benchmark graphs do.
        let mut router = vec![0.0f32; tokens * experts];
        for row in 0..tokens {
            for expert in 0..experts {
                router[row * experts + expert] = ((row + expert) % experts) as f32;
            }
        }
        let plan = RoutingPlan::build(&router, tokens, experts, k, true).unwrap();
        let fc1_size = 2 * inter;
        // Asserted on the work estimate rather than on `use_grouped_driver`
        // so the test still means something on a single-core runner, where
        // the driver always answers "per-expert" regardless of shape.
        assert_eq!(
            grouped_work_units(&plan, fc1_size, hidden, inter) >= MOE_GROUPED_MIN_WORK,
            expect,
            "hidden={hidden} inter={inter} experts={experts} k={k} tokens={tokens}"
        );
        if moe_worker_budget() >= 2 {
            assert_eq!(
                use_grouped_driver(&plan, fc1_size, hidden, inter, MOE_GROUPED_MIN_WORK),
                expect,
                "driver disagrees with the work estimate"
            );
        }
    }
}
