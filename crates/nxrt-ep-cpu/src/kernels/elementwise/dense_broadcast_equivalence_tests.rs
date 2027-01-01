use super::*;
use crate::kernels::testutil::Owned;

/// Interleave `data` with padding and expose it through stride 2, so the
/// view holds exactly `data` but is not contiguous.
fn strided_f32(shape: &[usize], data: &[f32]) -> Owned {
    let mut padded = Vec::with_capacity(data.len() * 2);
    for &v in data {
        padded.push(v);
        padded.push(f32::NAN);
    }
    let strides: Vec<i64> = {
        let mut s = nxrt_ir::compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        for v in &mut s {
            *v *= 2;
        }
        s
    };
    Owned::f32(&[data.len() * 2], &padded).with_view(shape, &strides)
}

fn strided_f16(shape: &[usize], data: &[f32]) -> Owned {
    let mut padded = Vec::with_capacity(data.len() * 2);
    for &v in data {
        padded.push(v);
        padded.push(f32::NAN);
    }
    let strides: Vec<i64> = {
        let mut s = nxrt_ir::compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        for v in &mut s {
            *v *= 2;
        }
        s
    };
    Owned::f16(&[data.len() * 2], &padded).with_view(shape, &strides)
}

fn run(op: BinOp, l: &Owned, r: &Owned, out_shape: &[usize], dtype: DataType) -> Vec<u8> {
    let mut out = Owned::zeros(dtype, out_shape);
    BinaryKernel { op, flops: None }
        .execute(&[l.view(), r.view()], &mut [out.view_mut()])
        .unwrap();
    out.bytes
}

/// Adversarial values: signed zeros, infinities, a NaN, subnormals and
/// magnitudes that make `Div` overflow and underflow.
fn payload(n: usize) -> Vec<f32> {
    let special = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        1e-30,
        -1e-30,
    ];
    (0..n)
        .map(|i| {
            if i < special.len() {
                special[i]
            } else {
                (i as f32 - (n as f32) / 2.0) * 0.75
            }
        })
        .collect()
}

#[test]
fn f32_suffix_and_scalar_broadcast_match_the_strided_path_bitwise() {
    for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
        for (out_shape, rhs_shape) in [
            (vec![64usize], vec![] as Vec<usize>),
            (vec![513, 129], vec![129]),
            (vec![65537], vec![1]),
            (vec![64], vec![1]),
            (vec![8, 8], vec![8]),
            (vec![4, 2, 8], vec![8]),
            (vec![4, 2, 8], vec![2, 8]),
            (vec![4, 2, 8], vec![1, 1, 8]),
            (vec![3, 5], vec![3, 5]),
        ] {
            let n: usize = out_shape.iter().product();
            let m: usize = rhs_shape.iter().product();
            let lhs = payload(n);
            let rhs = payload(m.max(1));
            let l = Owned::f32(&out_shape, &lhs);
            let fast = run(
                op,
                &l,
                &Owned::f32(&rhs_shape, &rhs),
                &out_shape,
                DataType::Float32,
            );
            let slow = run(
                op,
                &l,
                &strided_f32(&rhs_shape, &rhs),
                &out_shape,
                DataType::Float32,
            );
            assert_eq!(
                fast,
                slow,
                "{:?} out={out_shape:?} rhs={rhs_shape:?}",
                op.name()
            );

            // ... and with the broadcast operand on the left, which matters
            // because Sub and Div are not commutative.
            let fast = run(
                op,
                &Owned::f32(&rhs_shape, &rhs),
                &l,
                &out_shape,
                DataType::Float32,
            );
            let slow = run(
                op,
                &strided_f32(&rhs_shape, &rhs),
                &l,
                &out_shape,
                DataType::Float32,
            );
            assert_eq!(
                fast,
                slow,
                "{:?} (lhs broadcast) out={out_shape:?} lhs={rhs_shape:?}",
                op.name()
            );
        }
    }
}

/// f16 goes through `to_acc`/`from_acc`, so this pins that the fast path
/// rounds through f32 exactly like the general walk, comparing raw bits.
#[test]
fn f16_broadcast_matches_the_strided_path_bitwise() {
    for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
        for (out_shape, rhs_shape) in [
            (vec![64usize], vec![] as Vec<usize>),
            (vec![8, 8], vec![8]),
            (vec![4, 2, 8], vec![2, 8]),
        ] {
            let n: usize = out_shape.iter().product();
            let m: usize = rhs_shape.iter().product();
            let lhs = payload(n);
            let rhs = payload(m.max(1));
            let l = Owned::f16(&out_shape, &lhs);
            let fast = run(
                op,
                &l,
                &Owned::f16(&rhs_shape, &rhs),
                &out_shape,
                DataType::Float16,
            );
            let slow = run(
                op,
                &l,
                &strided_f16(&rhs_shape, &rhs),
                &out_shape,
                DataType::Float16,
            );
            assert_eq!(fast, slow, "f16 {:?} out={out_shape:?}", op.name());
        }
    }
}

/// A single interior size-1 axis (`[2, 1, 3]` against `[2, 4, 3]`, or
/// `[1, S, 1, 4, C]` against `[1, S, 4, 4, C]`) maps to `BatchRepeat` and
/// matches the general strided walk bit-for-bit; non-contiguous multi-gap
/// broadcasts (`[2, 1, 3, 1]` against `[2, 4, 3, 5]`) decline to the
/// general walk. Trailing-unit row broadcasts (`[2, 1]` against `[2, 3]`)
/// take `RowBroadcast` and match bit-for-bit.
#[test]
fn interior_unit_axis_is_declined_and_still_broadcasts_correctly() {
    let multi_gap = Owned::f32(&[2, 1, 3, 1], &[1., 2., 3., 4., 5., 6.]);
    assert!(dense_operand(&multi_gap.view(), &[2, 4, 3, 5]).is_none());

    let interior = Owned::f32(&[2, 1, 3], &[1., 2., 3., 4., 5., 6.]);
    assert_eq!(
        dense_operand(&interior.view(), &[2, 4, 3]),
        Some(DenseOperand::BatchRepeat {
            batch: 2,
            repeat: 4,
            block: 3,
        })
    );
    // Hyper-connection prefill Mul shape: [1, 8, 4, 4, 1] * [1, 8, 1, 4, 16].
    let hc_row = Owned::f32(
        &[1, 8, 4, 4, 1],
        &(0..128)
            .map(|i| (i as f32 - 64.0) * 0.05)
            .collect::<Vec<_>>(),
    );
    let hc_rep = Owned::f32(
        &[1, 8, 1, 4, 16],
        &(0..512)
            .map(|i| (i as f32) * 0.01 - 2.0)
            .collect::<Vec<_>>(),
    );
    for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
        let fast = run(op, &hc_row, &hc_rep, &[1, 8, 4, 4, 16], DataType::Float32);
        let slow = run(
            op,
            &hc_row,
            &strided_f32(&[1, 8, 1, 4, 16], &hc_rep.to_f32()),
            &[1, 8, 4, 4, 16],
            DataType::Float32,
        );
        assert_eq!(fast, slow, "BatchedOuterBroadcast {:?}", op.name());
    }

    let l = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let r = Owned::f32(&[2, 1], &[10., 20.]);
    assert_eq!(
        dense_operand(&r.view(), &[2, 3]),
        Some(DenseOperand::RowBroadcast { rows: 2, inner: 3 })
    );
    for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
        let fast = run(op, &l, &r, &[2, 3], DataType::Float32);
        let slow = run(
            op,
            &l,
            &strided_f32(&[2, 1], &[10., 20.]),
            &[2, 3],
            DataType::Float32,
        );
        assert_eq!(fast, slow, "rhs RowBroadcast {:?}", op.name());

        let fast_rev = run(op, &r, &l, &[2, 3], DataType::Float32);
        let slow_rev = run(
            op,
            &strided_f32(&[2, 1], &[10., 20.]),
            &l,
            &[2, 3],
            DataType::Float32,
        );
        assert_eq!(fast_rev, slow_rev, "lhs RowBroadcast {:?}", op.name());
    }
}

#[test]
fn outer_product_repeat_and_row_broadcast_match_strided_bitwise() {
    let vec_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
    let row_vals = [0.5f32, -1.25, 2.0, 0.125];
    let v = Owned::f32(&[1, 1, 1, 16], &vec_vals);
    let r = Owned::f32(&[1, 1, 4, 1], &row_vals);
    let out_shape = [1, 1, 4, 16];
    for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
        let fast = run(op, &v, &r, &out_shape, DataType::Float32);
        let slow = run(
            op,
            &strided_f32(&[1, 1, 1, 16], &vec_vals),
            &r,
            &out_shape,
            DataType::Float32,
        );
        assert_eq!(fast, slow, "Repeat x RowBroadcast {:?}", op.name());

        let fast_rev = run(op, &r, &v, &out_shape, DataType::Float32);
        let slow_rev = run(
            op,
            &r,
            &strided_f32(&[1, 1, 1, 16], &vec_vals),
            &out_shape,
            DataType::Float32,
        );
        assert_eq!(fast_rev, slow_rev, "RowBroadcast x Repeat {:?}", op.name());
    }
}

/// A mismatched trailing extent must not be mistaken for a repeat.
#[test]
fn non_suffix_shapes_are_declined() {
    let r = Owned::f32(&[4], &[1., 2., 3., 4.]);
    assert!(dense_operand(&r.view(), &[2, 3]).is_none());
    let r = Owned::f32(&[2, 3, 4], &[0.; 24]);
    assert!(dense_operand(&r.view(), &[3, 4]).is_none());
}

#[test]
fn dense_binary_fast_paths_reject_reversed_unaligned_device_and_handle_uninit_outputs() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;

    // 1. Reversed dense views (negative strides) must decline `binary_contiguous`
    //    and still compute exact logical results via the general strided path.
    let mut lhs_buf = [10.0f32, 20.0, 30.0, 40.0];
    let mut rhs_buf = [1.0f32, 2.0, 3.0, 4.0];
    let mut out_buf = [0.0f32; 4];
    let shape = [4usize];
    let rev_strides = [-1i64];
    let lhs_rev = TensorView::new(
        DevicePtr(unsafe { lhs_buf.as_ptr().add(3).cast() }),
        DataType::Float32,
        &shape,
        &rev_strides,
        DeviceId::cpu(),
    );
    let rhs_rev = TensorView::new(
        DevicePtr(unsafe { rhs_buf.as_ptr().add(3).cast() }),
        DataType::Float32,
        &shape,
        &rev_strides,
        DeviceId::cpu(),
    );
    let mut out_rev = TensorMut::new(
        DevicePtrMut(unsafe { out_buf.as_mut_ptr().add(3).cast() }),
        DataType::Float32,
        &shape,
        &rev_strides,
        DeviceId::cpu(),
    );
    assert!(
        !binary_contiguous(BinOp::Mul, &[lhs_rev, rhs_rev], &mut out_rev),
        "negative strides must decline binary_contiguous"
    );
    BinaryKernel {
        op: BinOp::Mul,
        flops: None,
    }
    .execute(&[lhs_rev, rhs_rev], std::slice::from_mut(&mut out_rev))
    .unwrap();
    assert_eq!(out_buf, [10.0, 40.0, 90.0, 160.0]);

    // 2. Non-host device and unaligned pointers must decline fast paths cleanly.
    let cuda_in = TensorView::new(
        DevicePtr(lhs_buf.as_ptr().cast()),
        DataType::Float32,
        &shape,
        &[1],
        DeviceId::cuda(0),
    );
    let cpu_in = TensorView::new(
        DevicePtr(rhs_buf.as_ptr().cast()),
        DataType::Float32,
        &shape,
        &[1],
        DeviceId::cpu(),
    );
    let mut cpu_out = TensorMut::new(
        DevicePtrMut(out_buf.as_mut_ptr().cast()),
        DataType::Float32,
        &shape,
        &[1],
        DeviceId::cpu(),
    );
    assert!(!binary_contiguous(
        BinOp::Mul,
        &[cuda_in, cpu_in],
        &mut cpu_out
    ));
    let mut unaligned_storage = [0u32; 8];
    let unaligned_ptr = unsafe { unaligned_storage.as_mut_ptr().cast::<u8>().add(1) };
    let mut unaligned_out = TensorMut::new(
        DevicePtrMut(unaligned_ptr.cast()),
        DataType::Float32,
        &shape,
        &[1],
        DeviceId::cpu(),
    );
    assert!(!binary_contiguous(
        BinOp::Mul,
        &[
            TensorView::new(
                DevicePtr(lhs_buf.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &[1],
                DeviceId::cpu()
            ),
            cpu_in
        ],
        &mut unaligned_out
    ));

    // 3. Empty tensor: null pointers must decline (so general validation
    //    reports InvalidTensorView), while valid dangling empty views and
    //    huge-prefix empty broadcasts no-op without multiplying overflowing dims.
    let empty_shape = [0usize, 4];
    let empty_strides = [4i64, 1];
    let null_in = TensorView::new(
        DevicePtr(std::ptr::null()),
        DataType::Float32,
        &empty_shape,
        &empty_strides,
        DeviceId::cpu(),
    );
    let mut null_out = TensorMut::new(
        DevicePtrMut(std::ptr::null_mut()),
        DataType::Float32,
        &empty_shape,
        &empty_strides,
        DeviceId::cpu(),
    );
    assert!(!binary_contiguous(
        BinOp::Mul,
        &[null_in, null_in],
        &mut null_out
    ));
    let dangling_in = TensorView::new(
        DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
        DataType::Float32,
        &empty_shape,
        &empty_strides,
        DeviceId::cpu(),
    );
    let mut dangling_out = TensorMut::new(
        DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
        DataType::Float32,
        &empty_shape,
        &empty_strides,
        DeviceId::cpu(),
    );
    assert!(binary_contiguous(
        BinOp::Mul,
        &[dangling_in, dangling_in],
        &mut dangling_out
    ));
    let big = 1usize << 32;
    let big_empty_a = [big, big, 0];
    let big_empty_a_st = [0i64, 0, 1];
    let big_b = [2usize, 1, 1, 1];
    let big_b_st = [1i64, 1, 1, 1];
    let big_out = [2usize, big, big, 0];
    let big_out_st = [0i64, 0, 0, 1];
    let b_vals = [1.0f32, 2.0];
    let av_big = TensorView::new(
        DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
        DataType::Float32,
        &big_empty_a,
        &big_empty_a_st,
        DeviceId::cpu(),
    );
    let bv_big = TensorView::new(
        DevicePtr(b_vals.as_ptr().cast()),
        DataType::Float32,
        &big_b,
        &big_b_st,
        DeviceId::cpu(),
    );
    let mut ov_big = TensorMut::new(
        DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
        DataType::Float32,
        &big_out,
        &big_out_st,
        DeviceId::cpu(),
    );
    assert!(binary_broadcast_contiguous(
        BinOp::Mul,
        &[av_big, bv_big],
        &mut ov_big
    ));

    // 4. Uninitialized `MaybeUninit<f32>` outputs across every dense binary route
    //    (same-shape, scalar broadcast, row broadcast, outer broadcast, full-batch-repeat,
    //    and batched-outer-broadcast).
    let run_uninit_f32 = |op: BinOp,
                          a: &[f32],
                          a_shape: &[usize],
                          b: &[f32],
                          b_shape: &[usize],
                          out_shape: &[usize]|
     -> Vec<f32> {
        let n: usize = out_shape.iter().product();
        let a_st = nxrt_ir::compute_contiguous_strides(a_shape).unwrap();
        let b_st = nxrt_ir::compute_contiguous_strides(b_shape).unwrap();
        let o_st = nxrt_ir::compute_contiguous_strides(out_shape).unwrap();
        let av = TensorView::new(
            DevicePtr(a.as_ptr().cast()),
            DataType::Float32,
            a_shape,
            &a_st,
            DeviceId::cpu(),
        );
        let bv = TensorView::new(
            DevicePtr(b.as_ptr().cast()),
            DataType::Float32,
            b_shape,
            &b_st,
            DeviceId::cpu(),
        );
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            out_shape,
            &o_st,
            DeviceId::cpu(),
        );
        assert!(
            binary_contiguous(op, &[av, bv], &mut ov)
                || binary_broadcast_contiguous(op, &[av, bv], &mut ov),
            "expected dense fast path for {a_shape:?} op {b_shape:?} -> {out_shape:?}"
        );
        uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect()
    };

    // Same-shape
    assert_eq!(
        run_uninit_f32(
            BinOp::Mul,
            &[1., 2., 3., 4.],
            &[4],
            &[2., 3., 4., 5.],
            &[4],
            &[4]
        ),
        vec![2., 6., 12., 20.]
    );
    // Scalar broadcast
    assert_eq!(
        run_uninit_f32(BinOp::Sub, &[1., 2., 3., 4.], &[4], &[0.5], &[], &[4]),
        vec![0.5, 1.5, 2.5, 3.5]
    );
    // Row broadcast
    assert_eq!(
        run_uninit_f32(
            BinOp::Mul,
            &[1., 2., 3., 4., 5., 6.],
            &[2, 3],
            &[10., 20.],
            &[2, 1],
            &[2, 3]
        ),
        vec![10., 20., 30., 80., 100., 120.]
    );
    // Outer broadcast (`[2, 1] * [3]`)
    assert_eq!(
        run_uninit_f32(
            BinOp::Mul,
            &[2., 3.],
            &[2, 1],
            &[10., 20., 30.],
            &[3],
            &[2, 3]
        ),
        vec![20., 40., 60., 30., 60., 90.]
    );
    // Full x BatchRepeat (`[2, 2, 2] * [2, 1, 2]`)
    assert_eq!(
        run_uninit_f32(
            BinOp::Mul,
            &[1., 2., 3., 4., 5., 6., 7., 8.],
            &[2, 2, 2],
            &[10., 20., 30., 40.],
            &[2, 1, 2],
            &[2, 2, 2]
        ),
        vec![10., 40., 30., 80., 150., 240., 210., 320.]
    );
    // RowBroadcast x BatchRepeat (`[2, 2, 1] * [2, 1, 2]`)
    assert_eq!(
        run_uninit_f32(
            BinOp::Mul,
            &[1., 2., 3., 4.],
            &[2, 2, 1],
            &[10., 20., 30., 40.],
            &[2, 1, 2],
            &[2, 2, 2]
        ),
        vec![10., 20., 20., 40., 90., 120., 120., 160.]
    );

    // 5. Uninitialized `MaybeUninit<u16>` (BF16) output through staged half paths
    //    (both same-shape and row-broadcast, width 19 >= 17 to exercise NEON 8-wide,
    //    AVX2 16-wide vector stores, and scalar tails).
    let cols = 19usize;
    let bf_a: Vec<u16> = (0..2 * cols)
        .map(|i| half::bf16::from_f32((i as f32 - 19.0) * 0.5).to_bits())
        .collect();
    let bf_b: Vec<u16> = (0..2 * cols)
        .map(|i| half::bf16::from_f32(1.0 + (i % 5) as f32 * 0.5).to_bits())
        .collect();
    let bf_row: Vec<u16> = [2.0f32, -0.5]
        .into_iter()
        .map(|v| half::bf16::from_f32(v).to_bits())
        .collect();
    let mat_shape = [2usize, cols];
    let mat_strides = [cols as i64, 1];
    let av = TensorView::new(
        DevicePtr(bf_a.as_ptr().cast()),
        DataType::BFloat16,
        &mat_shape,
        &mat_strides,
        DeviceId::cpu(),
    );
    let bv = TensorView::new(
        DevicePtr(bf_b.as_ptr().cast()),
        DataType::BFloat16,
        &mat_shape,
        &mat_strides,
        DeviceId::cpu(),
    );
    let mut bf_same_uninit = vec![MaybeUninit::<u16>::uninit(); 2 * cols];
    let mut ov_same = TensorMut::new(
        DevicePtrMut(bf_same_uninit.as_mut_ptr().cast()),
        DataType::BFloat16,
        &mat_shape,
        &mat_strides,
        DeviceId::cpu(),
    );
    assert!(binary_contiguous(BinOp::Mul, &[av, bv], &mut ov_same));
    for (i, slot) in bf_same_uninit.into_iter().enumerate() {
        let got = unsafe { slot.assume_init() };
        let want = half::bf16::from_f32(
            half::bf16::from_bits(bf_a[i]).to_f32() * half::bf16::from_bits(bf_b[i]).to_f32(),
        )
        .to_bits();
        assert_eq!(got, want, "same-shape bf16 uninit mismatch at {i}");
    }

    let rv = TensorView::new(
        DevicePtr(bf_row.as_ptr().cast()),
        DataType::BFloat16,
        &[2, 1],
        &[1, 1],
        DeviceId::cpu(),
    );
    let mut bf_row_uninit = vec![MaybeUninit::<u16>::uninit(); 2 * cols];
    let mut ov_row = TensorMut::new(
        DevicePtrMut(bf_row_uninit.as_mut_ptr().cast()),
        DataType::BFloat16,
        &mat_shape,
        &mat_strides,
        DeviceId::cpu(),
    );
    assert!(binary_broadcast_contiguous(
        BinOp::Mul,
        &[av, rv],
        &mut ov_row
    ));
    for (i, slot) in bf_row_uninit.into_iter().enumerate() {
        let got = unsafe { slot.assume_init() };
        let row_scale = half::bf16::from_bits(bf_row[i / cols]).to_f32();
        let want =
            half::bf16::from_f32(half::bf16::from_bits(bf_a[i]).to_f32() * row_scale).to_bits();
        assert_eq!(got, want, "row-broadcast bf16 uninit mismatch at {i}");
    }

    let _ = (&mut lhs_buf, &mut rhs_buf);
}
