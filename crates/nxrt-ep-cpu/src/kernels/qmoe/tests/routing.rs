use super::*;

#[test]
fn routed_output_preserves_strides_and_input_output_aliases() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    const ROWS: usize = 3;
    const H: usize = 16;
    const E: usize = 4;
    let shapes = [
        Some((DataType::Float32, &[ROWS, H][..])),
        Some((DataType::Float32, &[ROWS, E])),
        Some((DataType::Uint8, &[E, H, H])),
        Some((DataType::Float32, &[E, H, 1])),
        None,
        Some((DataType::Uint8, &[E, H, H])),
        Some((DataType::Float32, &[E, H, 1])),
    ];
    let (graph, node) = model_node(
        "SelectedQuantizedExperts",
        &shapes,
        &[ROWS, H],
        &attributes(8, 16, 2, true),
    );
    let kernel = kernel(&graph, node).unwrap();
    let values = pseudo_random_values(ROWS * H, 71);
    let input = Owned::f32(&[ROWS, H], &values);
    let router = Owned::f32(
        &[ROWS, E],
        &[4., 3., 0., -1., 0., -1., 4., 3., 4., 0., -1., 3.],
    );
    let w1 = quantize(E, H, H, 8, 16, false);
    let w2 = quantize(E, H, H, 8, 16, false);
    let p1 = Owned::u8(&[E, H, H], &w1.packed);
    let p2 = Owned::u8(&[E, H, H], &w2.packed);
    let sc1 = Owned::f32(&[E, H, 1], &w1.scales);
    let sc2 = Owned::f32(&[E, H, 1], &w2.scales);
    let inputs = [
        input.view(),
        router.view(),
        p1.view(),
        sc1.view(),
        TensorView::absent(DataType::Float32),
        p2.view(),
        sc2.view(),
    ];
    let mut expected = Owned::zeros_f32(&[ROWS, H]);
    kernel
        .execute_prepared(&inputs, &mut [expected.view_mut()])
        .unwrap();
    let expected = expected.to_f32();
    let shape = [ROWS, H];
    let strides = [(2 * H + 1) as i64, 2];
    let mut padded = vec![-123f32; ROWS * (2 * H + 1)];
    let out = TensorMut::new(
        DevicePtrMut(padded.as_mut_ptr().cast()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    )
    .with_byte_offset(4);
    kernel.execute_prepared(&inputs, &mut [out]).unwrap();
    for (i, value) in padded.iter().enumerate() {
        let row = i / (2 * H + 1);
        let col = i % (2 * H + 1);
        let target = if col % 2 == 1 {
            expected[row * H + col / 2]
        } else {
            -123.
        };
        assert_eq!(
            value.to_bits(),
            target.to_bits(),
            "physical output element {i}"
        );
    }
    let mut aliased = values;
    let pointer = aliased.as_mut_ptr();
    let strides = [H as i64, 1];
    let mut alias_inputs = inputs;
    alias_inputs[0] = TensorView::new(
        DevicePtr(pointer.cast()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    let out = TensorMut::new(
        DevicePtrMut(pointer.cast()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    kernel.execute_prepared(&alias_inputs, &mut [out]).unwrap();
    assert_eq!(
        aliased.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn contribution_and_composite_bounds_reject_overflow_without_allocating() {
    let (graph, node) = model_node(
        "SelectedQuantizedExperts",
        &[],
        &[1, 16],
        &attributes(4, 16, 1, false),
    );
    let mut kernel = QMoEKernel {
        layer_id: 0,
        attributes: quantized_moe_attributes(graph.node(node)).unwrap().0,
        bits: 4,
        block_size: 16,
        weight_offload: WeightOffloadMode { enabled: false },
        host_cache: crate::CpuMemoryResources::default().expert_cache().clone(),
        prefetch_experts: false,
        prepared_projection: std::cell::Cell::new(None),
    };
    let dims = Dimensions {
        experts: 1,
        rows: 1,
        hidden: 16,
        inter: 16,
        fc1_size: 16,
    };
    kernel.attributes.k = usize::MAX;
    let err = kernel
        .execution_workspace_layout(
            &dims,
            false,
            fixed_plan(1),
            false,
            [std::alloc::Layout::new::<()>(); input_workspace::COUNT],
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("routed contribution element count"), "{err}");
    kernel.attributes.k = 1;
    let width = (isize::MAX as usize / 8 / 16) * 16;
    let dims = Dimensions {
        experts: 1,
        rows: 1,
        hidden: width,
        inter: width,
        fc1_size: width,
    };
    let err = kernel
        .execution_workspace_layout(
            &dims,
            false,
            fixed_plan(1),
            false,
            [std::alloc::Layout::new::<()>(); input_workspace::COUNT],
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("workspace region") && err.contains("addressable"),
        "{err}"
    );
}

#[test]
fn routed_accumulator_starts_at_positive_zero_and_keeps_ieee_route_order() {
    const R: usize = 4;
    const H: usize = 16;
    const E: usize = 4;
    let x = Owned::f32(&[R, H], &[1.; R * H]);
    let logits = [1f32, 3., 2., 0.]; // order 1,2,0 differs from expert order
    let router = Owned::f32(&[R, E], &logits.repeat(R));
    let packed = Owned::u8(&[E, H, H / 2], &[0x99; E * H * H / 2]);
    let scales = Owned::f32(&[E, H, 1], &[1.; E * H]);
    let weights = [
        -0.0,
        -0.0,
        -0.0,
        -0.0,
        1.,
        16777216.,
        -16777216.,
        0.,
        f32::from_bits(0x7fc12345),
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.,
        f32::INFINITY,
        0.,
        0.,
        0.,
    ];
    let aggregation = Owned::f32(&[R, E], &weights);
    for k in [1, 3] {
        let shapes = [
            Some((DataType::Float32, &[R, H][..])),
            Some((DataType::Float32, &[R, E])),
            Some((DataType::Uint8, &[E, H, H / 2])),
            Some((DataType::Float32, &[E, H, 1])),
            None,
            Some((DataType::Uint8, &[E, H, H / 2])),
            Some((DataType::Float32, &[E, H, 1])),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some((DataType::Float32, &[R, E])),
        ];
        let (graph, node) = model_node(
            "SelectedQuantizedExperts",
            &shapes,
            &[R, H],
            &attributes(4, 16, k, false),
        );
        let kernel = kernel(&graph, node).unwrap();
        let mut inputs = vec![TensorView::absent(DataType::Float32); 15];
        for (i, v) in [
            (0, x.view()),
            (1, router.view()),
            (2, packed.view()),
            (3, scales.view()),
            (5, packed.view()),
            (6, scales.view()),
            (14, aggregation.view()),
        ] {
            inputs[i] = v;
        }
        let mut output = Owned::f32(&[R, H], &[91.; R * H]);
        kernel
            .execute_prepared(&inputs, &mut [output.view_mut()])
            .unwrap();
        for (row, values) in output.to_f32().chunks_exact(H).enumerate() {
            let mut expected = 0f32;
            for (_, weight) in
                reference_routing_weights(&logits, Some(&weights[row * E..(row + 1) * E]), k, false)
            {
                expected += weight * (H * H) as f32;
            }
            for &actual in values {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "row {row}, k={k}");
                }
            }
        }
        // A rejected dispatch must not publish scratch or overwrite output.
        inputs[6] = TensorView::absent(DataType::Float32);
        let previous = output.bytes.clone();
        assert!(
            kernel
                .execute_prepared(&inputs, &mut [output.view_mut()])
                .is_err()
        );
        assert_eq!(output.bytes, previous);
    }
}

#[test]
fn explicit_decoder_plan_matches_dynamic_across_selection_and_execution_pools() {
    for (construction, execution) in [(1, 4), (4, 1)] {
        let constructor = rayon::ThreadPoolBuilder::new()
            .num_threads(construction)
            .build()
            .unwrap();
        let runner = rayon::ThreadPoolBuilder::new()
            .num_threads(execution)
            .build()
            .unwrap();
        let plan = constructor.install(|| {
            DecodedProjectionPlan::for_current_pool(std::num::NonZeroUsize::new(1).unwrap())
        });
        for bits in [1, 2, 4, 8] {
            for affine in [false, true] {
                for k in [0, 16, 32] {
                    for n in [0, 1, 16, 32] {
                        let q = quantize(1, n, k, bits, 16, affine);
                        let packed = Owned::u8(&[1, n, k / (8 / bits)], &q.packed);
                        let scales = Owned::f32(&[1, n, k / 16], &q.scales);
                        let point_shape = [1, n, (k / 16).div_ceil(8 / bits)];
                        let unused_points = vec![0; point_shape.iter().product()];
                        let points = Owned::u8(
                            &point_shape,
                            q.zero_points.as_deref().unwrap_or(&unused_points),
                        );
                        let pv = packed.view();
                        let sv = scales.view();
                        let zv = points.view();
                        let metadata = QuantizedExpertMetadata::new(
                            "decoder comparison",
                            &pv,
                            &sv,
                            affine.then_some(&zv),
                            1,
                            n,
                            k,
                            bits,
                            16,
                            false,
                        )
                        .unwrap();
                        let views = bank_snapshot_views(pv, sv, affine.then_some(zv));
                        let snapshots = InputSnapshots::new(&views).unwrap();
                        let mut storage = bank_snapshot_storage(&snapshots);
                        let mut lanes = storage
                            .each_mut()
                            .map(|values| ProjectionScratch::test_binding(values));
                        let values = snapshots.read(&mut lanes).unwrap();
                        let source =
                            metadata.bind(values.bank(input_workspace::Bank::First).unwrap());
                        let projection = QuantizedExpertProjection {
                            source: &source,
                            expert: 0,
                        };
                        let bias = (0..n).map(|v| (v % 5) as f32 * 0.125).collect::<Vec<_>>();
                        for rows in [0, 1, 3] {
                            let x = pseudo_random_values(rows * k, 0x731456);
                            let mut expected = vec![0.; rows * n];
                            runner
                                .install(|| {
                                    projection.apply_dynamic_reference(
                                        &x,
                                        rows,
                                        Some(&bias),
                                        &mut expected,
                                    )
                                })
                                .unwrap();
                            let bytes = plan.layout(rows, k, n).unwrap().bytes();
                            let count = bytes / 4;
                            let mut scratch = vec![f32::NAN; count + 7];
                            scratch[count..].fill(91.);
                            let mut actual = vec![0.; rows * n + 7];
                            actual[rows * n..].fill(73.);
                            for _ in 0..2 {
                                scratch[..count].fill(f32::NAN);
                                runner
                                    .install(|| {
                                        projection.apply_prepared(
                                            &x,
                                            rows,
                                            Some(&bias),
                                            &mut actual[..rows * n],
                                            plan,
                                            &mut ProjectionScratch::test_binding(
                                                &mut scratch[..count],
                                            ),
                                        )
                                    })
                                    .unwrap();
                                assert_eq!(
                                    actual[..rows * n]
                                        .iter()
                                        .map(|x| x.to_bits())
                                        .collect::<Vec<_>>(),
                                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                    "pools={construction}->{execution}, bits={bits}, affine={affine}, rows={rows}, K={k}, N={n}"
                                );
                                assert!(scratch[count..].iter().all(|x| *x == 91.));
                                assert!(actual[rows * n..].iter().all(|x| *x == 73.));
                            }
                            if count > 0 {
                                actual[..rows * n].fill(67.);
                                assert!(
                                    projection
                                        .apply_prepared(
                                            &x,
                                            rows,
                                            Some(&bias),
                                            &mut actual[..rows * n],
                                            plan,
                                            &mut ProjectionScratch::test_binding(
                                                &mut scratch[..count - 1]
                                            )
                                        )
                                        .is_err()
                                );
                                assert!(actual[..rows * n].iter().all(|x| *x == 67.));
                            }
                        }
                    }
                }
            }
        }
    }
}
