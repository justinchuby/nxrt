use super::*;
use crate::CpuExecutionProvider;
use crate::kernels::testutil::Owned;
use nxrt_ep_api::ExecutionProvider;
use nxrt_ir::{Attribute, NodeId, ValueId, static_shape};

#[test]
fn topk_all_selection_strategies_validation_and_parallel_aliasing() {
    use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
    use std::sync::atomic::Ordering as AtomicOrdering;

    let pool_width = crate::task_runtime::testing::pool_width();
    if cfg!(miri) {
        assert!(
            pool_width >= 2,
            "parallel TopK Miri test requires at least 2 task workers (got {pool_width})"
        );
    }
    let expect_native = pool_width >= 2;

    // 1. Reject non-host devices and mismatched output shapes before writing.
    let ok_in = Owned::f32(&[2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let ok_k = Owned::i64(&[1], &[2]);
    let mut ok_v = Owned::zeros_f32(&[2, 2]);
    let mut ok_i = Owned::zeros(DataType::Int64, &[2, 2]);
    let gpu_in = TensorView::new(
        DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
        DataType::Float32,
        &[2, 4],
        &[4, 1],
        DeviceId::cuda(0),
    );
    let mut bad_shape_v = Owned::zeros_f32(&[4]);
    let kernel = TopKKernel {
        axis: -1,
        largest: true,
    };
    assert!(
        kernel
            .execute(
                &[gpu_in, ok_k.view()],
                &mut [ok_v.view_mut(), ok_i.view_mut()]
            )
            .unwrap_err()
            .to_string()
            .contains("non-host")
    );
    assert!(
        kernel
            .execute(
                &[ok_in.view(), ok_k.view()],
                &mut [bad_shape_v.view_mut(), ok_i.view_mut()]
            )
            .unwrap_err()
            .to_string()
            .contains("shape")
    );

    // 1b. Empty TopK (k == 0) must still reject unsupported input dtypes.
    {
        let bool_in = Owned::zeros(DataType::Bool, &[4]);
        let k0 = Owned::i64(&[1], &[0]);
        let mut empty_v = Owned::zeros(DataType::Bool, &[0]);
        let mut empty_i = Owned::zeros(DataType::Int64, &[0]);
        assert!(
            kernel
                .execute(
                    &[bool_in.view(), k0.view()],
                    &mut [empty_v.view_mut(), empty_i.view_mut()]
                )
                .unwrap_err()
                .to_string()
                .contains("unsupported input dtype")
        );
    }

    // 2. Reference parity across all 4 selection paths (k=1, stack k<=16,
    //    bounded heap k<=width/8, general select_nth k>width/8) with ties,
    //    signed zeros, +/-Inf, and NaNs.
    let width = 200usize;
    let lane: Vec<f32> = (0..width)
        .map(|j| match j {
            3 => f32::NAN,
            19 => -0.0,
            42 => 0.0,
            77 => f32::INFINITY,
            111 => f32::NEG_INFINITY,
            150 => f32::NAN,
            _ => ((j * 37) % 19) as f32 - 9.0,
        })
        .collect();
    let x_lane = Owned::f32(&[1, width], &lane);
    for largest in [true, false] {
        let mut ref_pairs: Vec<(f32, usize)> = lane
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (v, i))
            .collect();
        ref_pairs.sort_by(|&(va, ia), &(vb, ib)| topk_order(va, vb, ia, ib, largest));
        for k in [0usize, 1, 8, 16, 20, 64, width] {
            let k_t = Owned::i64(&[1], &[k as i64]);
            let mut v = Owned::zeros_f32(&[1, k]);
            let mut idx = Owned::zeros(DataType::Int64, &[1, k]);
            TopKKernel { axis: -1, largest }
                .execute(
                    &[x_lane.view(), k_t.view()],
                    &mut [v.view_mut(), idx.view_mut()],
                )
                .unwrap();
            let exp_v: Vec<u32> = ref_pairs[..k]
                .iter()
                .map(|&(val, _)| val.to_bits())
                .collect();
            let got_v: Vec<u32> = v.to_f32().iter().map(|val| val.to_bits()).collect();
            let exp_i: Vec<i64> = ref_pairs[..k].iter().map(|&(_, i)| i as i64).collect();
            assert_eq!(
                got_v, exp_v,
                "TopK values mismatch for k={k} largest={largest}"
            );
            assert_eq!(
                idx.to_i64(),
                exp_i,
                "TopK indices mismatch for k={k} largest={largest}"
            );
        }
    }

    // 3. Conflicting output bindings (both contiguous overlap and mixed
    //    strided+contiguous overlap) must be rejected before writing, while
    //    input/output aliasing stages safely and preserves exact results.
    {
        let mut raw = [0i64; 4];
        let base = raw.as_mut_ptr();
        let src = Owned::i64(&[4], &[30, 10, 40, 20]);
        let k2 = Owned::i64(&[1], &[2]);
        let v_contig = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        let i_contig = TensorMut::new(
            DevicePtrMut(unsafe { base.add(1).cast() }),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        assert!(
            TopKKernel {
                axis: 0,
                largest: true,
            }
            .execute(&[src.view(), k2.view()], &mut [v_contig, i_contig])
            .unwrap_err()
            .to_string()
            .contains("overlapping")
        );

        // Mixed strided values [1, 3] overlapping contiguous indices [0, 1].
        let v_strided = TensorMut::new(
            DevicePtrMut(unsafe { base.add(1).cast() }),
            DataType::Int64,
            &[2],
            &[2],
            DeviceId::cpu(),
        );
        let i_direct = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        assert!(
            TopKKernel {
                axis: 0,
                largest: true,
            }
            .execute(&[src.view(), k2.view()], &mut [v_strided, i_direct])
            .unwrap_err()
            .to_string()
            .contains("overlapping")
        );
        assert_eq!(
            raw,
            [0, 0, 0, 0],
            "rejected overlap must not mutate outputs"
        );

        // Disjoint interleaved strided outputs inside one shared allocation
        // (values at {0, 3}, indices at {1, 2}) must succeed cleanly.
        let v_interleaved = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Int64,
            &[2],
            &[3],
            DeviceId::cpu(),
        );
        let i_interleaved = TensorMut::new(
            DevicePtrMut(unsafe { base.add(1).cast() }),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        TopKKernel {
            axis: 0,
            largest: true,
        }
        .execute(
            &[src.view(), k2.view()],
            &mut [v_interleaved, i_interleaved],
        )
        .unwrap();
        assert_eq!(raw, [40, 2, 0, 30]);

        // Input/output aliasing (values output overlaps input 0) stages safely.
        let mut aliased = [30i64, 10, 40, 20];
        let a_base = aliased.as_mut_ptr();
        let in_view = TensorView::new(
            DevicePtr(a_base.cast_const().cast()),
            DataType::Int64,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let v_alias = TensorMut::new(
            DevicePtrMut(a_base.cast()),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        let mut idx_out = Owned::zeros(DataType::Int64, &[2]);
        TopKKernel {
            axis: 0,
            largest: true,
        }
        .execute(&[in_view, k2.view()], &mut [v_alias, idx_out.view_mut()])
        .unwrap();
        assert_eq!(&aliased[..2], &[40, 30]);
        assert_eq!(idx_out.to_i64(), vec![2, 0]);
    }

    // 4. Parallel dispatch (inner == 1 and inner > 1) under real native pool
    //    and Miri strict provenance.
    let (p_outer, p_width, p_inner, p_k) = if cfg!(miri) {
        (4usize, 12usize, 3usize, 4usize)
    } else {
        (32usize, 128usize, 8usize, 6usize)
    };
    for (shape, axis_val) in [
        (vec![p_outer * p_inner, p_width], 1i64),
        (vec![p_outer, p_width, p_inner], 1i64),
    ] {
        let total: usize = shape.iter().product();
        let data: Vec<f32> = (0..total)
            .map(|j| ((j * 53 + 11) % 97) as f32 - 48.0)
            .collect();
        let x = Owned::f32(&shape, &data);
        let k_t = Owned::i64(&[1], &[p_k as i64]);
        let mut out_shape = shape.clone();
        out_shape[axis_val as usize] = p_k;
        let mut v = Owned::zeros_f32(&out_shape);
        let mut idx = Owned::zeros(DataType::Int64, &out_shape);

        let before = PARALLEL_TOPK_NATIVE_DISPATCHES.load(AtomicOrdering::Relaxed);
        TopKKernel {
            axis: axis_val,
            largest: true,
        }
        .execute(&[x.view(), k_t.view()], &mut [v.view_mut(), idx.view_mut()])
        .unwrap();
        let after = PARALLEL_TOPK_NATIVE_DISPATCHES.load(AtomicOrdering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "TopK shape={shape:?} expected Backend::Native parallel dispatch"
            );
        }

        let ax = axis_val as usize;
        let o_dim: usize = shape[..ax].iter().product();
        let i_dim: usize = shape[ax + 1..].iter().product();
        let got_v = v.to_f32();
        let got_i = idx.to_i64();
        for o in 0..o_dim {
            for i in 0..i_dim {
                let mut lane_ref: Vec<(f32, usize)> = (0..p_width)
                    .map(|j| (data[(o * p_width + j) * i_dim + i], j))
                    .collect();
                lane_ref.sort_by(|&(va, ia), &(vb, ib)| topk_order(va, vb, ia, ib, true));
                for (rank, &(ev, ei)) in lane_ref[..p_k].iter().enumerate() {
                    let dst = (o * p_k + rank) * i_dim + i;
                    assert_eq!(got_v[dst].to_bits(), ev.to_bits());
                    assert_eq!(got_i[dst], ei as i64);
                }
            }
        }
    }
}

fn nms_parameters(
    max_output_boxes_per_class: i64,
    iou_threshold: f32,
    score_threshold: f32,
    center_point_box: i64,
) -> NmsParameters {
    NmsParameters {
        max_output_boxes_per_class,
        iou_threshold,
        score_threshold,
        center_point_box,
    }
}

#[test]
fn clip_f64_int_parallel_inplace_and_nonzero_f64_direct_miri() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;

    // 1. Clip Float64 & Int32: parallel direct uninit write, exact in-place,
    //    and NaN propagation.
    let n = if cfg!(miri) { 80usize } else { 70_000usize };
    let f64_in: Vec<f64> = (0..n)
        .map(|i| match i {
            0 => f64::NAN,
            1 => -1.0e100,
            2 => 1.0e100,
            _ => ((i % 25) as f64 - 12.0) * 1.25,
        })
        .collect();
    let lo = -5.0f64;
    let hi = 7.5f64;
    let shape = [n];
    let strides = [1i64];
    let mut uninit = vec![MaybeUninit::<f64>::uninit(); n];
    let iv = TensorView::new(
        DevicePtr(f64_in.as_ptr().cast()),
        DataType::Float64,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    let lo_v = TensorView::new(
        DevicePtr((&lo as *const f64).cast()),
        DataType::Float64,
        &[],
        &[],
        DeviceId::cpu(),
    );
    let hi_v = TensorView::new(
        DevicePtr((&hi as *const f64).cast()),
        DataType::Float64,
        &[],
        &[],
        DeviceId::cpu(),
    );
    let ov = TensorMut::new(
        DevicePtrMut(uninit.as_mut_ptr().cast()),
        DataType::Float64,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    let clip = ClipKernel {
        min: None,
        max: None,
    };
    clip.execute(&[iv, lo_v, hi_v], &mut [ov]).unwrap();
    let got: Vec<f64> = uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    assert!(got[0].is_nan());
    assert_eq!(got[1], lo);
    assert_eq!(got[2], hi);
    assert_eq!(got[3], -5.0);

    // Exact same-origin in-place Int32 Clip with scalar bound aliasing output.
    let mut i32_buf: Vec<i32> = (0..n).map(|i| (i as i32 % 17) - 8).collect();
    let i32_ptr = i32_buf.as_mut_ptr();
    let iv_i = TensorView::new(
        DevicePtr(i32_ptr.cast_const().cast()),
        DataType::Int32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    let ov_i = TensorMut::new(
        DevicePtrMut(i32_ptr.cast()),
        DataType::Int32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    // Scalar min points into element 4 (value -4) of the aliased output buffer.
    let min_alias = TensorView::new(
        DevicePtr(unsafe { i32_ptr.add(4) }.cast_const().cast()),
        DataType::Int32,
        &[],
        &[],
        DeviceId::cpu(),
    );
    let max_val = 3i32;
    let max_v = TensorView::new(
        DevicePtr((&max_val as *const i32).cast()),
        DataType::Int32,
        &[],
        &[],
        DeviceId::cpu(),
    );
    clip.execute(&[iv_i, min_alias, max_v], &mut [ov_i])
        .unwrap();
    assert_eq!(i32_buf[0], -4);
    assert_eq!(i32_buf[16], 3);

    // 2. NonZero: Float64 subnormal/1e-100 must NOT underflow to zero, ±0.0 are zero,
    //    NaN is nonzero, direct MaybeUninit<i64> writes, and host/shape guards.
    assert!(!NonZeroKernel::default().uses_workspace());
    assert!(
        !ArgKernel {
            op: ArgOp::Max,
            axis: 0,
            keepdims: false,
            select_last_index: false,
        }
        .uses_workspace()
    );
    assert!(
        !NonMaxSuppressionKernel {
            center_point_box: 0,
        }
        .uses_workspace()
    );

    let nz_f64 = [
        0.0f64,
        1.0e-100,
        -0.0,
        f64::from_bits(1), // smallest positive subnormal
        f64::NAN,
        0.0,
    ];
    let nz_in = TensorView::new(
        DevicePtr(nz_f64.as_ptr().cast()),
        DataType::Float64,
        &[2, 3],
        &[3, 1],
        DeviceId::cpu(),
    );
    let mut nz_uninit = [MaybeUninit::<i64>::uninit(); 6];
    let nz_out = TensorMut::new(
        DevicePtrMut(nz_uninit.as_mut_ptr().cast()),
        DataType::Int64,
        &[2, 3],
        &[3, 1],
        DeviceId::cpu(),
    );
    NonZeroKernel::default()
        .execute(&[nz_in], &mut [nz_out])
        .unwrap();
    let coords: Vec<i64> = nz_uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    // Nonzero positions: (0, 1), (1, 0), (1, 1)
    assert_eq!(coords, [0, 1, 1, 1, 0, 1]);

    // Shape mismatch rejected cleanly.
    let mut bad_shape = Owned::zeros(DataType::Int64, &[2, 2]);
    assert!(
        NonZeroKernel::default()
            .execute(&[nz_in], &mut [bad_shape.view_mut()])
            .is_err()
    );

    // Non-host output rejected cleanly.
    let mut gpu_out = TensorMut::new(
        DevicePtrMut(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
        DataType::Int64,
        &[2, 3],
        &[3, 1],
        DeviceId::cuda(0),
    );
    assert!(
        NonZeroKernel::default()
            .execute(&[nz_in], std::slice::from_mut(&mut gpu_out))
            .is_err()
    );
}

mod argmax;
mod clip;
mod nms;
mod topk;
