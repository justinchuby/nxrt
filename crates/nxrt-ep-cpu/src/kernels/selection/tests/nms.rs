use super::*;

#[test]
fn nms_center_point_and_threshold_semantics_are_distinct() {
    let center_boxes = [
        0.0, 0.0, 4.0, 2.0, //
        1.5, 0.0, 4.0, 2.0, //
        10.0, 10.0, 2.0, 2.0,
    ];
    let selected = non_max_suppression(
        &center_boxes,
        &[1, 3, 4],
        &[0.9, 0.8, 0.7],
        &[1, 1, 3],
        nms_parameters(3, 0.4, 0.75, 1),
    )
    .unwrap();
    assert_eq!(selected, [[0, 0, 0]]);

    let selected = non_max_suppression(
        &center_boxes,
        &[1, 3, 4],
        &[0.9, 0.8, 0.7],
        &[1, 1, 3],
        nms_parameters(3, 0.4, 0.65, 1),
    )
    .unwrap();
    assert_eq!(selected, [[0, 0, 0], [0, 0, 2]]);
}

#[test]
fn nms_multi_batch_class_order_zero_and_empty_edges() {
    let boxes = [
        0., 0., 1., 1., 2., 2., 3., 3., // batch 0
        0., 0., 1., 1., 2., 2., 3., 3., // batch 1
    ];
    let scores = [
        0.4, 0.9, 0.8, 0.1, // batch 0 classes 0,1
        0.7, 0.6, 0.2, 0.95, // batch 1 classes 0,1
    ];
    assert_eq!(
        non_max_suppression(
            &boxes,
            &[2, 2, 4],
            &scores,
            &[2, 2, 2],
            nms_parameters(1, 0.5, 0.0, 0)
        )
        .unwrap(),
        [[0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 1, 1]]
    );
    assert!(
        non_max_suppression(
            &boxes,
            &[2, 2, 4],
            &scores,
            &[2, 2, 2],
            nms_parameters(0, 0.5, 0.0, 0)
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        non_max_suppression(
            &[],
            &[1, 0, 4],
            &[],
            &[1, 2, 0],
            nms_parameters(3, 0.5, 0.0, 0)
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        non_max_suppression(
            &boxes,
            &[2, 2, 4],
            &scores,
            &[2, 2, 2],
            nms_parameters(2, 0.5, 2.0, 0)
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn nms_nan_scores_and_threshold_boundaries_follow_strict_score_filter() {
    let boxes = [0., 0., 1., 1., 2., 2., 3., 3., 4., 4., 5., 5.];
    let scores = [f32::NAN, 0.5, 0.500_001];
    assert_eq!(
        non_max_suppression(
            &boxes,
            &[1, 3, 4],
            &scores,
            &[1, 1, 3],
            nms_parameters(3, 0.5, 0.5, 0)
        )
        .unwrap(),
        [[0, 0, 2]]
    );
}

#[test]
fn nms_equal_scores_keep_lower_box_indices_first() {
    let boxes = [
        0., 0., 1., 1., //
        2., 2., 3., 3., //
        4., 4., 5., 5.,
    ];
    assert_eq!(
        non_max_suppression(
            &boxes,
            &[1, 3, 4],
            &[0.5, 0.5, 0.5],
            &[1, 1, 3],
            nms_parameters(3, 0.5, 0.0, 0),
        )
        .unwrap(),
        [[0, 0, 0], [0, 0, 1], [0, 0, 2]]
    );
}

#[test]
fn nms_optional_inputs_and_strided_host_tensors_work() {
    let boxes = Owned::f32(
        &[1, 6, 4],
        &[
            0., 0., 1., 1., 99., 99., 99., 99., //
            0., 0., 0.9, 0.9, 99., 99., 99., 99., //
            2., 2., 3., 3., 99., 99., 99., 99.,
        ],
    )
    .with_view(&[1, 3, 4], &[24, 8, 1]);
    let scores =
        Owned::f32(&[1, 1, 6], &[0.9, 99., 0.8, 99., 0.7, 99.]).with_view(&[1, 1, 3], &[6, 6, 2]);
    let output = NonMaxSuppressionKernel {
        center_point_box: 0,
    }
    .execute_kernel_sized(
        &[boxes.view(), scores.view()],
        &[true],
        nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
    )
    .unwrap();
    assert_eq!(output[0].as_ref().unwrap().shape, [0, 3]);

    let max_output = Owned::i64(&[], &[2]);
    let output = NonMaxSuppressionKernel {
        center_point_box: 0,
    }
    .execute_kernel_sized(
        &[
            boxes.view(),
            scores.view(),
            max_output.view(),
            TensorView::absent(DataType::Float32),
            TensorView::absent(DataType::Float32),
        ],
        &[true],
        nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
    )
    .unwrap();
    assert_eq!(output[0].as_ref().unwrap().shape, [2, 3]);
}

#[test]
fn nms_device_gate_precedes_selection() {
    use nxrt_ep_api::{DeviceId, DevicePtr};
    use nxrt_ir::compute_contiguous_strides;

    NMS_SELECTION_RUNS.with(|runs| runs.set(0));
    let shape = [1, 1, 4];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let view = TensorView::new(
        DevicePtr(std::ptr::dangling()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cuda(0),
    );
    let scores = Owned::f32(&[1, 1, 1], &[0.9]);
    let error = NonMaxSuppressionKernel {
        center_point_box: 0,
    }
    .execute_kernel_sized(
        &[view, scores.view()],
        &[true],
        nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
    )
    .unwrap_err();
    assert!(error.to_string().contains("host-only"));
    assert_eq!(NMS_SELECTION_RUNS.with(std::cell::Cell::get), 0);
}

/// Proves the fast path fires on contiguous f32 input.
///
#[test]
fn clip_f32_fast_path_fires_on_contiguous_input() {
    let before = CLIP_F32_FAST_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
    // 1×3×8×8 mimics a small spatial feature map (contiguous f32).
    let data: Vec<f32> = (0..192).map(|i| (i as f32) * 0.1 - 5.0).collect();
    let x = Owned::f32(&[1, 3, 8, 8], &data);
    let lo = Owned::f32(&[], &[0.0]);
    let hi = Owned::f32(&[], &[6.0]);
    let mut y = Owned::zeros_f32(&[1, 3, 8, 8]);
    let kernel = ClipKernel {
        min: None,
        max: None,
    };
    let inputs = [x.view(), lo.view(), hi.view()];
    validate_clip_storage::<f32>(&inputs, &y.view_mut()).unwrap();
    let handled = clip_dense(&kernel, &inputs, &mut y.view_mut()).unwrap();
    assert!(handled, "fast path declined contiguous f32 input");
    let after = CLIP_F32_FAST_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        after > before,
        "CLIP_F32_FAST_TEST_HITS did not increment: before={before} after={after}"
    );
}

#[test]
fn clip_f32_fast_path_matches_scalar_reference() {
    // Verify NEON SIMD path produces identical results to scalar clamp.
    let data: Vec<f32> = (0..300)
        .map(|i| ((i as f32) * 0.037 - 4.5).sin() * 10.0)
        .collect();
    let min_val = -2.5f32;
    let max_val = 3.7f32;
    let x = Owned::f32(&[300], &data);
    let lo = Owned::f32(&[], &[min_val]);
    let hi = Owned::f32(&[], &[max_val]);
    let mut y = Owned::zeros_f32(&[300]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
    .unwrap();
    let result = y.to_f32();
    for (i, (&src, &out)) in data.iter().zip(result.iter()).enumerate() {
        let expected = src.max(min_val).min(max_val);
        assert_eq!(
            out, expected,
            "mismatch at index {i}: src={src}, got={out}, expected={expected}"
        );
    }
}

/// Documents the NaN semantics of the fast Clip path.
///
/// NaN propagates on all platforms, matching the old `clip_typed<T>` behaviour
/// which used `PartialOrd` comparisons (NaN < x and NaN > x are both false,
/// so both clamp arms are skipped and NaN passes through).
///
/// On aarch64 the NEON bulk uses `FMAX`/`FMIN` (NaN-propagating). The scalar
/// tail and non-aarch64 fallback use explicit PartialOrd comparisons via
/// `clamp_nan_propagating`. This guarantees identical NaN semantics across
/// all targets and is a no-behaviour-change from the old path on every
/// supported platform.
#[test]
fn clip_f32_fast_path_nan_semantics() {
    let before = CLIP_F32_FAST_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
    let data = [f32::NAN, 1.0, f32::NAN, -f32::NAN, 3.0];
    let x = Owned::f32(&[5], &data);
    let lo = Owned::f32(&[], &[0.0]);
    let hi = Owned::f32(&[], &[6.0]);
    let mut y = Owned::zeros_f32(&[5]);
    let kernel = ClipKernel {
        min: None,
        max: None,
    };
    let inputs = [x.view(), lo.view(), hi.view()];
    validate_clip_storage::<f32>(&inputs, &y.view_mut()).unwrap();
    let handled = clip_dense(&kernel, &inputs, &mut y.view_mut()).unwrap();
    assert!(handled, "fast path declined contiguous f32 input");
    let after = CLIP_F32_FAST_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        after > before,
        "fast path did not fire for NaN test: before={before} after={after}"
    );
    let result = y.to_f32();
    // NaN propagates on all platforms — no behaviour change from old path.
    assert!(result[0].is_nan(), "NaN must propagate (index 0)");
    assert_eq!(result[1], 1.0);
    assert!(result[2].is_nan(), "NaN must propagate (index 2)");
    assert!(result[3].is_nan(), "-NaN must propagate (index 3)");
    assert_eq!(result[4], 3.0);
}

#[test]
fn arg_reduce_simd_tiled_parallel_uninit_and_edge_cases_match_scalar() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;

    // 1. SIMD row path (inner==1) across lengths spanning 1..=99 with ties,
    //    NaN at index 0, NaN mid-row, -0.0/+0.0, and ±Inf.
    for op in [ArgOp::Max, ArgOp::Min] {
        for select_last in [false, true] {
            for len in [1usize, 7, 16, 17, 31, 32, 33, 64, 73, 99] {
                let mut row: Vec<f32> = (0..len).map(|i| ((i % 13) as f32 - 6.0) * 0.5).collect();
                if len >= 20 {
                    row[len / 3] = f32::NAN;
                    row[len / 2] = -0.0;
                    row[len / 2 + 1] = 0.0;
                }
                let want = arg_row_scalar(&row, op, select_last);
                let got = arg_row_typed(&row, op, select_last, true);
                assert_eq!(
                    got, want,
                    "len={len} select_last={select_last} row mismatch"
                );

                // First-element NaN must return 0 on both scalar and SIMD.
                row[0] = f32::NAN;
                assert_eq!(arg_row_typed(&row, op, select_last, true), 0);

                // ±Inf handling.
                row[0] = 0.0;
                if len >= 18 {
                    row[len - 2] = f32::INFINITY;
                    row[len - 1] = f32::NEG_INFINITY;
                    assert_eq!(
                        arg_row_typed(&row, op, select_last, true),
                        arg_row_scalar(&row, op, select_last)
                    );
                }
            }
        }
    }

    // 2. Parallel multi-row inner==1 (> 16K elements) and parallel tiled inner>128.
    let shapes = if cfg!(miri) {
        [
            (&[4usize, 18][..], 1i64, &[4usize][..]),
            (&[2usize, 4, 132][..], 1i64, &[2usize, 132][..]),
        ]
    } else {
        [
            (&[64usize, 300][..], 1i64, &[64usize][..]),
            (&[4usize, 16, 300][..], 1i64, &[4usize, 300][..]),
        ]
    };
    for (shape, ax, expected_out_shape) in shapes {
        let total: usize = shape.iter().product();
        let out_len: usize = expected_out_shape.iter().product();
        let data: Vec<f32> = (0..total)
            .map(|i| ((i * 37 % 193) as f32 - 96.0) * 0.125)
            .collect();
        let x = Owned::f32(shape, &data);
        for op in [ArgOp::Max, ArgOp::Min] {
            for select_last in [false, true] {
                let mut y = Owned::zeros(DataType::Int64, expected_out_shape);
                ArgKernel {
                    op,
                    axis: ax,
                    keepdims: false,
                    select_last_index: select_last,
                }
                .execute(&[x.view()], &mut [y.view_mut()])
                .unwrap();
                let got = y.to_i64();
                assert_eq!(got.len(), out_len);
                let width = shape[ax as usize];
                let outer: usize = shape[..ax as usize].iter().product();
                let inner: usize = shape[ax as usize + 1..].iter().product();
                for o in 0..outer {
                    for i in 0..inner {
                        let mut best = 0usize;
                        let mut best_val = data[o * width * inner + i];
                        for d in 1..width {
                            let c = data[(o * width + d) * inner + i];
                            let better = match op {
                                ArgOp::Max => c > best_val,
                                ArgOp::Min => c < best_val,
                            };
                            if better || (select_last && c == best_val) {
                                best = d;
                                best_val = c;
                            }
                        }
                        assert_eq!(
                            got[o * inner + i],
                            best as i64,
                            "shape={shape:?} select_last={select_last} o={o} i={i}"
                        );
                    }
                }
            }
        }
    }

    // 3. Direct write into uninitialized Int64 output (Miri-sound) & i64::MIN axis rejection.
    let src = [1.0f32, 4.0, 4.0, -5.0, -2.0, -2.0];
    let mut uninit = [MaybeUninit::<i64>::uninit(); 2];
    let iv = TensorView::new(
        DevicePtr(src.as_ptr().cast()),
        DataType::Float32,
        &[2, 3],
        &[3, 1],
        DeviceId::cpu(),
    );
    let ov = TensorMut::new(
        DevicePtrMut(uninit.as_mut_ptr().cast()),
        DataType::Int64,
        &[2],
        &[1],
        DeviceId::cpu(),
    );
    ArgKernel {
        op: ArgOp::Max,
        axis: -1,
        keepdims: false,
        select_last_index: true,
    }
    .execute(&[iv], &mut [ov])
    .unwrap();
    let got: Vec<i64> = uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    assert_eq!(got, vec![2, 2]);

    let mut dummy = Owned::zeros(DataType::Int64, &[2]);
    let err = ArgKernel {
        op: ArgOp::Max,
        axis: i64::MIN,
        keepdims: false,
        select_last_index: false,
    }
    .execute(&[iv], &mut [dummy.view_mut()])
    .unwrap_err();
    assert!(err.to_string().contains("out of range"), "{err}");

    let mut wrong_out = Owned::zeros(DataType::Int64, &[3]);
    let shape_err = ArgKernel {
        op: ArgOp::Max,
        axis: -1,
        keepdims: false,
        select_last_index: false,
    }
    .execute(&[iv], &mut [wrong_out.view_mut()])
    .unwrap_err();
    assert!(
        shape_err.to_string().contains("output shape"),
        "{shape_err}"
    );

    // 4. Valid empty tensor whose non-empty side would overflow if multiplied eagerly.
    let huge = (1usize << 32) + 1;
    let huge_shape = [huge, huge, 1, 0];
    let huge_strides = [0i64, 0, 0, 1];
    let huge_out_shape = [huge, huge, 0];
    let huge_out_strides = [0i64, 0, 1];
    let huge_in = TensorView::new(
        DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
        DataType::Float32,
        &huge_shape,
        &huge_strides,
        DeviceId::cpu(),
    );
    let mut huge_out = TensorMut::new(
        DevicePtrMut(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
        DataType::Int64,
        &huge_out_shape,
        &huge_out_strides,
        DeviceId::cpu(),
    );
    ArgKernel {
        op: ArgOp::Max,
        axis: 2,
        keepdims: false,
        select_last_index: false,
    }
    .execute(&[huge_in], std::slice::from_mut(&mut huge_out))
    .unwrap();
}
