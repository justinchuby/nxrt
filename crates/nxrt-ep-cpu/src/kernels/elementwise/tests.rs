use super::*;
use crate::kernels::testutil::Owned;

#[test]
fn ort_mod_keeps_legacy_claim_and_factory_past_opset_27() {
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::{Attribute, NodeId, ValueId, static_shape};

    let mut node = Node::new(
        NodeId(0),
        "Mod",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    let ort = crate::CpuExecutionProvider::for_ort_plugin().unwrap();
    let native = crate::CpuExecutionProvider::new().unwrap();
    let shapes = [static_shape([1]), static_shape([1])];
    let dtypes = [DataType::Float32; 2];
    let a = Owned::f32(&[1], &[-5.5]);
    let b = Owned::f32(&[1], &[3.0]);
    let mut out = Owned::zeros_f32(&[1]);
    let inputs = [a.view(), b.view()];
    let concrete = [vec![1], vec![1]];
    for opset in [13, 28, 29] {
        assert!(
            ort.supports_op(&node, opset, &shapes, &dtypes, &[])
                .is_supported()
        );
        assert!(
            ort.get_kernel(&node, &concrete, opset)
                .unwrap()
                .execute(&inputs, &mut [out.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("fmod=0 requires an integer dtype")
        );
    }
    native
        .get_kernel(&node, &concrete, 29)
        .unwrap()
        .execute(&inputs, &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), vec![0.5]);

    node.attributes.insert("fmod".into(), Attribute::Int(1));
    ort.get_kernel(&node, &concrete, 29)
        .unwrap()
        .execute(&inputs, &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), vec![-2.5]);
}

fn run_bin(f: BinOp, a: &Owned, b: &Owned, out: &mut Owned) {
    BinaryKernel { op: f, flops: None }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
}

#[test]
fn sub_same_shape() {
    let a = Owned::f32(&[2, 2], &[10., 20., 30., 40.]);
    let b = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    run_bin(BinOp::Sub, &a, &b, &mut out);
    assert_eq!(out.to_f32(), vec![9., 18., 27., 36.]);
}

#[test]
fn sqrt_erf_tanh_preserve_float64_precision() {
    let x_sqrt = Owned::f64(&[2], &[1.0e100, 1.0e-100]);
    let mut y_sqrt = Owned::zeros(DataType::Float64, &[2]);
    UnaryKernel {
        op: UnOp::Sqrt,
        flops: None,
    }
    .execute(&[x_sqrt.view()], &mut [y_sqrt.view_mut()])
    .unwrap();
    let ys = y_sqrt.to_f64();
    assert!((ys[0] - 1.0e50).abs() <= 1.0e35);
    assert!((ys[1] - 1.0e-50).abs() <= 1.0e-65);

    let x_erf = Owned::f64(&[1], &[1.0e-100]);
    let mut y_erf = Owned::zeros(DataType::Float64, &[1]);
    UnaryKernel {
        op: UnOp::Erf,
        flops: None,
    }
    .execute(&[x_erf.view()], &mut [y_erf.view_mut()])
    .unwrap();
    let expected_erf = 2.0 / std::f64::consts::PI.sqrt() * 1.0e-100;
    assert!((y_erf.to_f64()[0] - expected_erf).abs() <= 1.0e-114);

    let x_tanh = Owned::f64(&[1], &[1.0e-20]);
    let mut y_tanh = Owned::zeros(DataType::Float64, &[1]);
    UnaryKernel {
        op: UnOp::Tanh,
        flops: None,
    }
    .execute(&[x_tanh.view()], &mut [y_tanh.view_mut()])
    .unwrap();
    assert!((y_tanh.to_f64()[0] - 1.0e-20).abs() <= 1.0e-34);
}

#[test]
fn mul_broadcasts_2d_with_2d() {
    // [3,1] * [1,4] -> [3,4] full outer product.
    let a = Owned::f32(&[3, 1], &[1., 2., 3.]);
    let b = Owned::f32(&[1, 4], &[10., 20., 30., 40.]);
    let mut out = Owned::zeros_f32(&[3, 4]);
    run_bin(BinOp::Mul, &a, &b, &mut out);
    assert_eq!(
        out.to_f32(),
        vec![
            10., 20., 30., 40., // 1 * row
            20., 40., 60., 80., // 2 * row
            30., 60., 90., 120., // 3 * row
        ]
    );
}

#[test]
fn mul_same_shape_contiguous() {
    let a = Owned::f32(&[2, 3], &[1., -2., 3., 4., 0., f32::NAN]);
    let b = Owned::f32(&[2, 3], &[5., 6., -7., 0.5, 8., 9.]);
    let mut out = Owned::zeros_f32(&[2, 3]);
    run_bin(BinOp::Mul, &a, &b, &mut out);
    let values = out.to_f32();
    assert_eq!(&values[..5], &[5., -12., -21., 2., 0.]);
    assert!(values[5].is_nan());
}

#[test]
fn broadcast_permuted_rows_skips_gaps_and_preserves_operand_order() {
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::DeviceId;
    let data: Vec<f32> = (1..=60).map(|x| x as f32).collect();
    let table = Owned::f32(&[1, 3, 2], &[2., 3., 4., 5., 6., 7.]);
    let shape = [2, 2, 3, 2];
    for op in [BinOp::Sum, BinOp::Mul, BinOp::Sub, BinOp::Div] {
        for reverse in [false, true] {
            let x = TensorView::new(
                DevicePtr(data[1..].as_ptr().cast()),
                DataType::Float32,
                &shape,
                &[30, 4, 10, 1],
                DeviceId::cpu(),
            );
            let inputs = if reverse {
                [table.view(), x]
            } else {
                [x, table.view()]
            };
            let mut dst = Owned::zeros_f32(&shape);
            assert!(binary_broadcast_contiguous(
                op,
                &inputs,
                &mut dst.view_mut()
            ));
            for (i, actual) in dst.to_f32().into_iter().enumerate() {
                let a = data[1 + i / 12 * 30 + i / 6 % 2 * 4 + i / 2 % 3 * 10 + i % 2];
                let b = (i % 6 + 2) as f32;
                let expected = if reverse {
                    op.apply(b, a)
                } else {
                    op.apply(a, b)
                };
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}

#[test]
fn broadcast_rows_reject_overlap_in_last_padded_row() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    let mut storage = [1f32; 24];
    let ptr = storage.as_mut_ptr();
    let x = TensorView::new(
        DevicePtr(ptr.cast()),
        DataType::Float32,
        &[3, 2],
        &[8, 1],
        DeviceId::cpu(),
    );
    let table = Owned::f32(&[2], &[2., 3.]);
    let mut dst = TensorMut::new(
        DevicePtrMut(ptr.wrapping_add(17).cast()),
        DataType::Float32,
        &[3, 2],
        &[2, 1],
        DeviceId::cpu(),
    );
    assert!(!binary_broadcast_contiguous(
        BinOp::Mul,
        &[x, table.view()],
        &mut dst
    ));
    assert_eq!(storage, [1.; 24]);
}

#[test]
fn mul_unit_dim_and_row_strided_slices_hit_fast_path() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    for (rows, cols) in [(1usize, 64usize), (64, 1088)] {
        let row_stride = cols * 2;
        let lhs: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13) % 37) as f32 - 18.0) * 0.25)
            .collect();
        let rhs_backing: Vec<f32> = (0..rows * row_stride)
            .map(|i| (((i * 29) % 43) as f32 - 21.0) * 0.25)
            .collect();
        let shape = [1usize, rows, cols];
        let contig_strides = [(rows * cols) as i64, cols as i64, 1];
        let strided_strides = [(rows * row_stride) as i64, row_stride as i64, 1];
        let lhs_view = TensorView::new(
            DevicePtr(lhs.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &contig_strides,
            DeviceId::cpu(),
        );
        let rhs_view = TensorView::new(
            DevicePtr(rhs_backing.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strided_strides,
            DeviceId::cpu(),
        );
        let mut out_data = vec![f32::NAN; rows * cols];
        let mut out_view = TensorMut::new(
            DevicePtrMut(out_data.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &contig_strides,
            DeviceId::cpu(),
        );
        assert!(binary_contiguous(
            BinOp::Mul,
            &[lhs_view, rhs_view],
            &mut out_view
        ));
        for r in 0..rows {
            for c in 0..cols {
                let want = lhs[r * cols + c] * rhs_backing[r * row_stride + c];
                assert_eq!(
                    out_data[r * cols + c].to_bits(),
                    want.to_bits(),
                    "rows={rows} r={r} c={c}"
                );
            }
        }
    }
}

#[test]
fn binary_dense_transpose_with_offset_and_padded_rows_preserves_order() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    for (rows, cols) in [(3usize, 5usize), (65, 1025)] {
        if cfg!(miri) && rows > 3 {
            continue;
        }
        let n = rows * cols;
        let shape = [1, rows, cols];
        let dense = [n as i64, cols as i64, 1];
        let transposed = [n as i64, 1, rows as i64];
        let matrix: Vec<_> = (0..=n).map(|i| i as f32).collect();
        let a = TensorView::new(
            DevicePtr(matrix.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &transposed,
            DeviceId::cpu(),
        )
        .with_byte_offset(4);
        for pitch in [cols, cols + 3] {
            let strides = [(rows * pitch) as i64, pitch as i64, 1];
            let data: Vec<_> = (0..rows * pitch).map(|i| 1.5 + i as f32).collect();
            let b = TensorView::new(
                DevicePtr(data.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
                for flip in [false, true] {
                    let mut values = vec![f32::NAN; n + 2];
                    let mut out = TensorMut::new(
                        DevicePtrMut(values.as_mut_ptr().cast()),
                        DataType::Float32,
                        &shape,
                        &dense,
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(4);
                    let inputs = if flip { [b, a] } else { [a, b] };
                    assert!(binary_contiguous(op, &inputs, &mut out));
                    for (i, got) in values[1..=n].iter().enumerate() {
                        let (r, c) = (i / cols, i % cols);
                        let x = matrix[1 + c * rows + r];
                        let y = data[r * pitch + c];
                        let expected = if flip { op.apply(y, x) } else { op.apply(x, y) };
                        assert_eq!(got.to_bits(), expected.to_bits());
                    }
                    assert!(values[0].is_nan() && values[n + 1].is_nan());
                }
            }
        }
    }
}

#[test]
fn binary_transpose_declines_aliases_and_independent_batches() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    let mut storage = [2f32; 25];
    let ptr = storage.as_mut_ptr();
    let other = [3f32; 24];
    for (shape, aliases) in [([1, 3, 4], true), ([2, 3, 4], false)] {
        let mut dst = [0f32; 24];
        let a = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Float32,
            &shape,
            &[12, 1, 3],
            DeviceId::cpu(),
        );
        let b = TensorView::new(
            DevicePtr(other.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &[12, 4, 1],
            DeviceId::cpu(),
        );
        let out_ptr = if aliases {
            ptr.wrapping_add(1)
        } else {
            dst.as_mut_ptr()
        };
        let mut out = TensorMut::new(
            DevicePtrMut(out_ptr.cast()),
            DataType::Float32,
            &shape,
            &[12, 4, 1],
            DeviceId::cpu(),
        );
        assert!(!binary_contiguous(BinOp::Mul, &[a, b], &mut out));
        assert_eq!(dst, [0.; 24]);
    }
    assert_eq!(storage, [2.; 25]);
}

#[test]
fn div_broadcasts_scalar() {
    let a = Owned::f32(&[2, 2], &[2., 4., 6., 8.]);
    let b = Owned::f32(&[], &[2.]); // scalar
    let mut out = Owned::zeros_f32(&[2, 2]);
    run_bin(BinOp::Div, &a, &b, &mut out);
    assert_eq!(out.to_f32(), vec![1., 2., 3., 4.]);
}

#[test]
fn div_by_zero_is_inf_and_nan() {
    let a = Owned::f32(&[2], &[1., 0.]);
    let b = Owned::f32(&[2], &[0., 0.]);
    let mut out = Owned::zeros_f32(&[2]);
    run_bin(BinOp::Div, &a, &b, &mut out);
    let r = out.to_f32();
    assert!(r[0].is_infinite() && r[0] > 0.0);
    assert!(r[1].is_nan());
}

#[test]
fn mod_integer_floor_semantics_follow_divisor_sign_i32() {
    let a = Owned::i32(&[4], &[-5, 5, -5, 5]);
    let b = Owned::i32(&[4], &[3, 3, -3, -3]);
    let mut out = Owned::zeros(DataType::Int32, &[4]);
    ModKernel {
        mode: ModMode::Floor,
        since_version: 10,
    }
    .execute(&[a.view(), b.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_i32(), vec![1, 2, -2, -1]);
}

#[test]
fn mod_integer_floor_semantics_broadcast_i64() {
    let a = Owned::i64(&[3, 1], &[5, -5, 8]);
    let b = Owned::i64(&[1, 4], &[3, -3, 4, -4]);
    let mut out = Owned::zeros(DataType::Int64, &[3, 4]);
    ModKernel {
        mode: ModMode::Floor,
        since_version: 10,
    }
    .execute(&[a.view(), b.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_i64(), vec![2, -1, 1, -3, 1, -2, 3, -1, 2, -1, 0, 0]);
}

#[test]
fn mod_fmod_float_follows_dividend_sign() {
    let a = Owned::f32(&[4], &[-5.5, 5.5, -5.5, 5.5]);
    let b = Owned::f32(&[4], &[3.0, 3.0, -3.0, -3.0]);
    let mut out = Owned::zeros_f32(&[4]);
    let mut node = Node::new(nxrt_ir::NodeId(0), "Mod", vec![], vec![]);
    node.attributes
        .insert("fmod".into(), nxrt_ir::Attribute::Int(1));
    ModFactory { since_version: 10 }
        .create(&node, &[])
        .unwrap()
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), vec![-2.5, 2.5, -2.5, 2.5]);
}

#[test]
fn mod_fmod_bf16_computes_in_f32_and_preserves_dividend_sign() {
    let dividends = [-5.5, 7.3];
    let divisors = [3.0, 2.2];
    let a = Owned::bf16(&[2], &dividends);
    let b = Owned::bf16(&[2], &divisors);
    let mut out = Owned::zeros(DataType::BFloat16, &[2]);

    ModKernel {
        mode: ModMode::Trunc,
        since_version: 10,
    }
    .execute(&[a.view(), b.view()], &mut [out.view_mut()])
    .unwrap();

    let expected = dividends
        .into_iter()
        .zip(divisors)
        .map(|(dividend, divisor)| {
            let dividend = half::bf16::from_f32(dividend).to_f32();
            let divisor = half::bf16::from_f32(divisor).to_f32();
            half::bf16::from_f32(dividend % divisor).to_f32()
        })
        .collect::<Vec<_>>();
    assert_eq!(out.to_bf16_as_f32(), expected);
    assert!(out.to_bf16_as_f32()[0].is_sign_negative());
}

#[test]
fn mod_integer_zero_divisor_matches_div_convention() {
    let a = Owned::i32(&[2], &[5, -5]);
    let b = Owned::i32(&[2], &[0, 0]);
    let mut out = Owned::zeros(DataType::Int32, &[2]);
    ModKernel {
        mode: ModMode::Floor,
        since_version: 10,
    }
    .execute(&[a.view(), b.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_i32(), vec![0, 0]);
}

#[test]
fn mod_default_mode_rejects_float() {
    let a = Owned::f32(&[1], &[5.5]);
    let b = Owned::f32(&[1], &[3.0]);
    let mut out = Owned::zeros_f32(&[1]);
    let error = ModKernel {
        mode: ModMode::Floor,
        since_version: 10,
    }
    .execute(&[a.view(), b.view()], &mut [out.view_mut()])
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("fmod=0 requires an integer dtype")
    );
}

#[test]
fn mod_28_floor_float_edges() {
    let a = Owned::f32(
        &[11],
        &[
            -5.5,
            5.5,
            0.0,
            -0.0,
            6.0,
            -3.0,
            3.0,
            f32::INFINITY,
            1.0,
            f32::NAN,
            1.0,
        ],
    );
    let b = Owned::f32(
        &[11],
        &[
            3.0,
            -3.0,
            -2.0,
            2.0,
            -3.0,
            f32::INFINITY,
            f32::INFINITY,
            2.0,
            -0.0,
            2.0,
            f32::NAN,
        ],
    );
    let mut out = Owned::zeros_f32(&[11]);
    let node = Node::new(nxrt_ir::NodeId(0), "Mod", vec![], vec![]);
    ModFactory { since_version: 28 }
        .create(&node, &[])
        .unwrap()
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    let result = out.to_f32();
    for (&got, want) in result
        .iter()
        .zip([0.5_f32, -0.5, -0.0, 0.0, -0.0, f32::INFINITY, 3.0])
    {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    assert!(result[7..].iter().all(|v| v.is_nan()));
}

#[test]
fn pow_square() {
    let a = Owned::f32(&[3], &[2., 3., 4.]);
    let b = Owned::f32(&[], &[2.]);
    let mut out = Owned::zeros_f32(&[3]);
    run_bin(BinOp::Pow, &a, &b, &mut out);
    assert_eq!(out.to_f32(), vec![4., 9., 16.]);
}

#[test]
fn pow_accepts_mixed_base_and_exponent_types() {
    let base = Owned::f32(&[2], &[2., 3.]);
    let exponent = Owned::i64(&[2], &[3, 2]);
    let mut out = Owned::zeros_f32(&[2]);
    BinaryKernel {
        op: BinOp::Pow,
        flops: None,
    }
    .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_f32(), vec![8., 9.]);

    let base = Owned::i32(&[2], &[2, 3]);
    let exponent = Owned::f32(&[2], &[3., 2.]);
    let mut out = Owned::zeros(DataType::Int32, &[2]);
    BinaryKernel {
        op: BinOp::Pow,
        flops: None,
    }
    .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_i32(), vec![8, 9]);
}

#[test]
fn pow_covers_integer_base_and_exponent_combinations() {
    let base = Owned::i32(&[2], &[2, 3]);
    let exponent = Owned::i32(&[2], &[3, 2]);
    let mut out = Owned::zeros(DataType::Int32, &[2]);
    BinaryKernel {
        op: BinOp::Pow,
        flops: None,
    }
    .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_i32(), vec![8, 9]);

    let base = Owned::i64(&[3], &[2, -3, 4]);
    let exponent = Owned::i64(&[3], &[3, 2, 0]);
    let mut out = Owned::zeros(DataType::Int64, &[3]);
    BinaryKernel {
        op: BinOp::Pow,
        flops: None,
    }
    .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_i64(), vec![8, 9, 1]);
}

#[test]
fn pow_accepts_float_exponents_for_i64_base() {
    let base = Owned::i64(&[2], &[2, 3]);
    let exponent = Owned::f32(&[2], &[3., 2.]);
    let mut out = Owned::zeros(DataType::Int64, &[2]);
    BinaryKernel {
        op: BinOp::Pow,
        flops: None,
    }
    .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_i64(), vec![8, 9]);
}

#[test]
fn pow_integer_exponents_are_exact_and_wrap_at_storage_width() {
    fn pow(base: &Owned, exponent: &Owned, dtype: DataType) -> Owned {
        let mut out = Owned::zeros(dtype, base.shape.as_slice());
        BinaryKernel {
            op: BinOp::Pow,
            flops: None,
        }
        .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
        .unwrap();
        out
    }
    // 3^39 needs 62 bits, which an f64 round trip cannot represent.
    let base = Owned::i64(&[5], &[3, 2, -3, 2, -1]);
    let exponent = Owned::i64(&[5], &[39, 64, 3, -1, -3]);
    assert_eq!(
        pow(&base, &exponent, DataType::Int64).to_i64(),
        [3_i64.pow(39), 0, -27, 0, -1]
    );
    let base = Owned::i32(&[2], &[2, 46_341]);
    assert_eq!(
        pow(&base, &Owned::i32(&[1], &[31]), DataType::Int32).to_i32(),
        [i32::MIN, 46_341_i32.wrapping_pow(31)]
    );

    let u64_tensor = |values: &[u64]| Owned {
        bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        shape: vec![values.len()],
        strides: vec![1],
        dtype: DataType::Uint64,
    };
    let large_odd = (1_u64 << 32) + 1;
    let base = Owned::i64(&[3], &[-1, 1, 0]);
    assert_eq!(
        pow(&base, &u64_tensor(&[large_odd; 3]), DataType::Int64).to_i64(),
        [-1, 1, 0]
    );
    let base = Owned::u8(&[3], &[3, 2, 255]);
    assert_eq!(
        pow(&base, &Owned::u8(&[3], &[5, 8, 2]), DataType::Uint8).to_u8(),
        [243, 0, 1]
    );
}

#[test]
fn pow_integer_runs_natively_at_opset_29() {
    use crate::CpuExecutionProvider;
    use nxrt_ep_api::ExecutionProvider;

    let ep = CpuExecutionProvider::new().unwrap();
    let node = Node::new(nxrt_ir::NodeId(0), "Pow", vec![], vec![]);
    let shapes = [nxrt_ir::static_shape([1]), nxrt_ir::static_shape([1])];
    let claim = ep.supports_op(&node, 29, &shapes, &[DataType::Int64; 2], &[]);
    assert!(claim.is_supported(), "{claim:?}");
    let kernel = ep.get_kernel(&node, &[vec![1], vec![1]], 29).unwrap();
    let base = Owned::i64(&[1], &[3]);
    let exponent = Owned::i64(&[1], &[39]);
    let mut out = Owned::zeros(DataType::Int64, &[1]);
    kernel
        .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_i64(), [3_i64.pow(39)]);
}

#[test]
fn min_variadic_three_inputs_with_broadcast() {
    let a = Owned::f32(&[2, 2], &[5., 1., 8., 2.]);
    let b = Owned::f32(&[2, 2], &[3., 3., 3., 3.]);
    let c = Owned::f32(&[1], &[4.]); // broadcast scalar-ish
    let mut out = Owned::zeros_f32(&[2, 2]);
    BinaryKernel {
        op: BinOp::Min,
        flops: None,
    }
    .execute(&[a.view(), b.view(), c.view()], &mut [out.view_mut()])
    .unwrap();
    // min(a,3,4) elementwise: min(5,3,4)=3, min(1,3,4)=1, min(8,3,4)=3, min(2,3,4)=2
    assert_eq!(out.to_f32(), vec![3., 1., 3., 2.]);
}

#[test]
fn min_propagates_nan() {
    // ONNX Min propagates NaN (numpy semantics) — unlike Rust's f32::min
    // which would return the non-NaN operand. NaN in ANY position wins.
    let a = Owned::f32(&[3], &[f32::NAN, 2.0, 5.0]);
    let b = Owned::f32(&[3], &[1.0, f32::NAN, 3.0]);
    let mut out = Owned::zeros_f32(&[3]);
    run_bin(BinOp::Min, &a, &b, &mut out);
    let r = out.to_f32();
    assert!(r[0].is_nan(), "NaN in lhs must propagate");
    assert!(r[1].is_nan(), "NaN in rhs must propagate");
    assert_eq!(r[2], 3.0);
}

#[test]
fn max_propagates_nan_and_reduces() {
    // Max mirrors Min: elementwise maximum, NaN-propagating, variadic.
    let a = Owned::f32(&[3], &[f32::NAN, 2.0, 5.0]);
    let b = Owned::f32(&[3], &[1.0, f32::NAN, 3.0]);
    let mut out = Owned::zeros_f32(&[3]);
    run_bin(BinOp::Max, &a, &b, &mut out);
    let r = out.to_f32();
    assert!(r[0].is_nan(), "NaN in lhs must propagate");
    assert!(r[1].is_nan(), "NaN in rhs must propagate");
    assert_eq!(r[2], 5.0);
}

#[test]
fn max_variadic_three_inputs() {
    let a = Owned::f32(&[2, 2], &[5., 1., 8., 2.]);
    let b = Owned::f32(&[2, 2], &[3., 3., 3., 3.]);
    let c = Owned::f32(&[1], &[4.]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    BinaryKernel {
        op: BinOp::Max,
        flops: None,
    }
    .execute(&[a.view(), b.view(), c.view()], &mut [out.view_mut()])
    .unwrap();
    // max(a,3,4): max(5,3,4)=5, max(1,3,4)=4, max(8,3,4)=8, max(2,3,4)=4
    assert_eq!(out.to_f32(), vec![5., 4., 8., 4.]);
}

#[test]
fn sum_variadic_broadcasts_matrix_vector_and_scalar() {
    let matrix = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let vector = Owned::f32(&[3], &[10., 20., 30.]);
    let scalar = Owned::f32(&[], &[100.]);
    let mut out = Owned::zeros_f32(&[2, 3]);
    BinaryKernel {
        op: BinOp::Sum,
        flops: None,
    }
    .execute(
        &[matrix.view(), vector.view(), scalar.view()],
        &mut [out.view_mut()],
    )
    .unwrap();
    assert_eq!(out.to_f32(), vec![111., 122., 133., 114., 125., 136.]);
}

#[test]
fn mean_variadic_broadcasts_matrix_vector_and_scalar() {
    let matrix = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let vector = Owned::f32(&[3], &[10., 20., 30.]);
    let scalar = Owned::f32(&[], &[100.]);
    let mut out = Owned::zeros_f32(&[2, 3]);
    BinaryKernel {
        op: BinOp::Mean,
        flops: None,
    }
    .execute(
        &[matrix.view(), vector.view(), scalar.view()],
        &mut [out.view_mut()],
    )
    .unwrap();
    assert_eq!(
        out.to_f32(),
        vec![37., 40.666_668, 44.333_332, 38., 41.666_668, 45.333_332]
    );
}

#[test]
fn binary_contiguous_f32_parallel_matches_scalar_including_in_place_alias() {
    let n = 70_013usize; // > 65_536 parallel threshold, non-multiple of chunk/SIMD width
    let a_vals: Vec<f32> = (0..n).map(|i| (i as f32 * 0.125) - 4000.0).collect();
    let b_vals: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) + 1.5).collect();
    for (op, name) in [
        (BinOp::Sum, "Add"),
        (BinOp::Sub, "Sub"),
        (BinOp::Mul, "Mul"),
        (BinOp::Div, "Div"),
    ] {
        let a = Owned::f32(&[n], &a_vals);
        let b = Owned::f32(&[n], &b_vals);
        let mut out = Owned::zeros_f32(&[n]);
        run_bin(op, &a, &b, &mut out);
        let got = out.to_f32();
        for i in 0..n {
            let want = match op {
                BinOp::Sum => a_vals[i] + b_vals[i],
                BinOp::Sub => a_vals[i] - b_vals[i],
                BinOp::Mul => a_vals[i] * b_vals[i],
                BinOp::Div => a_vals[i] / b_vals[i],
                _ => unreachable!(),
            };
            assert_eq!(got[i].to_bits(), want.to_bits(), "{name} mismatch at {i}");
        }
        // In-place exact alias (`output` shares backing with `a`).
        let mut aliased = a_vals.clone();
        let shape = [n];
        let strides = [1i64];
        let a_view = TensorView::new(
            nxrt_ep_api::DevicePtr(aliased.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            a.view().device,
        );
        let out_view = TensorMut::new(
            nxrt_ep_api::DevicePtrMut(aliased.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            a.view().device,
        );
        BinaryKernel { op, flops: None }
            .execute(&[a_view, b.view()], &mut [out_view])
            .unwrap();
        assert_eq!(aliased, got, "{name} in-place exact alias mismatch");
    }
}

#[test]
fn sum_rejects_integer_input() {
    let input = Owned::i32(&[2], &[1, 2]);
    let mut out = Owned::zeros(DataType::Int32, &[2]);
    let error = BinaryKernel {
        op: BinOp::Sum,
        flops: None,
    }
    .execute(&[input.view()], &mut [out.view_mut()])
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Sum: unsupported element type Int32")
    );
}

#[test]
fn sqrt_unary() {
    let a = Owned::f32(&[3], &[4., 9., 16.]);
    let mut out = Owned::zeros_f32(&[3]);
    UnaryKernel {
        op: UnOp::Sqrt,
        flops: None,
    }
    .execute(&[a.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_f32(), vec![2., 3., 4.]);
}

#[test]
fn unary_advertises_safe_in_place_input() {
    let kernel = UnaryKernel {
        op: UnOp::Tanh,
        flops: None,
    };
    assert!(kernel.can_run_in_place(0));
    assert!(!kernel.can_run_in_place(1));
}

#[test]
fn tanh_known_values() {
    let a = Owned::f32(&[3], &[0., 1., -1.]);
    let mut out = Owned::zeros_f32(&[3]);
    UnaryKernel {
        op: UnOp::Tanh,
        flops: None,
    }
    .execute(&[a.view()], &mut [out.view_mut()])
    .unwrap();
    let r = out.to_f32();
    assert!((r[0] - 0.0).abs() < 1e-6);
    assert!((r[1] - 0.761_594_2).abs() < 1e-6);
    assert!((r[2] + 0.761_594_2).abs() < 1e-6);
}

#[test]
fn erf_known_values() {
    // erf(0)=0, erf(1)=0.8427007929, erf(-1)=-0.8427007929, erf(2)=0.9953222650
    let a = Owned::f32(&[4], &[0., 1., -1., 2.]);
    let mut out = Owned::zeros_f32(&[4]);
    UnaryKernel {
        op: UnOp::Erf,
        flops: None,
    }
    .execute(&[a.view()], &mut [out.view_mut()])
    .unwrap();
    let r = out.to_f32();
    assert!((r[0] - 0.0).abs() < 1e-6);
    assert!((r[1] - 0.842_700_8).abs() < 1e-6);
    assert!((r[2] + 0.842_700_8).abs() < 1e-6);
    assert!((r[3] - 0.995_322_3).abs() < 1e-6);
}

#[test]
fn erf_odd_symmetry_and_limits() {
    assert!((erf(0.0)).abs() < 1e-6);
    assert!((erf(6.0) - 1.0).abs() < 1e-6);
    assert!((erf(-6.0) + 1.0).abs() < 1e-6);
    assert!(erf(f64::NAN).is_nan());
}

#[test]
fn erf_near_zero_high_accuracy() {
    // The A&S 7.1.26 approximation was ~1e-9 off near zero; libm::erf is
    // correctly rounded. Check tight agreement against reference values
    // (erf(x) ≈ 2/√π · x for tiny x).
    let two_over_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI;
    for &x in &[1e-3_f64, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9] {
        let expected = two_over_sqrt_pi * x - two_over_sqrt_pi * x * x * x / 3.0;
        assert!(
            (erf(x) - expected).abs() < 1e-15,
            "erf({x}) = {}, expected ≈ {expected}",
            erf(x)
        );
    }
    // A few tabulated exact values to full f64 precision.
    assert!((erf(0.5) - 0.520_499_877_813_046_5).abs() < 1e-12);
    assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-12);
    assert!((erf(2.0) - 0.995_322_265_018_952_7).abs() < 1e-12);
}

// --- dtype coverage ----------------------------------------------------

use nxrt_ir::DataType;

#[test]
fn mul_f16_computes_in_f32() {
    let a = Owned::f16(&[3, 1], &[1., 2., 3.]);
    let b = Owned::f16(&[1, 4], &[10., 20., 30., 40.]);
    let mut out = Owned::zeros(DataType::Float16, &[3, 4]);
    BinaryKernel {
        op: BinOp::Mul,
        flops: None,
    }
    .execute(&[a.view(), b.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(
        out.to_f16_as_f32(),
        vec![10., 20., 30., 40., 20., 40., 60., 80., 30., 60., 90., 120.]
    );
}

#[test]
fn sub_bf16() {
    let a = Owned::bf16(&[2, 2], &[10., 20., 30., 40.]);
    let b = Owned::bf16(&[2, 2], &[1., 2., 3., 4.]);
    let mut out = Owned::zeros(DataType::BFloat16, &[2, 2]);
    BinaryKernel {
        op: BinOp::Sub,
        flops: None,
    }
    .execute(&[a.view(), b.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_bf16_as_f32(), vec![9., 18., 27., 36.]);
}

#[test]
fn mul_f16_contiguous_matches_broadcast_path() {
    // Same-shape contiguous inputs take the `binary_contiguous` fast path,
    // which must be byte-identical to the general broadcast_apply path (same
    // to_acc/from_acc f16->f32->f16 rounding). Values with non-trivial f16
    // rounding exercise the round-trip.
    // 61 deliberately leaves a remainder for any common SIMD lane width.
    let lhs: Vec<f32> = (0..61).map(|i| (i as f32) * 0.3 - 5.0).collect();
    let rhs: Vec<f32> = (0..61).map(|i| 1.0 / (i as f32 + 1.7)).collect();
    let a = Owned::f16(&[61], &lhs);
    let b = Owned::f16(&[61], &rhs);
    let mut fast = Owned::zeros(DataType::Float16, &[61]);
    BinaryKernel {
        op: BinOp::Mul,
        flops: None,
    }
    .execute(&[a.view(), b.view()], &mut [fast.view_mut()])
    .unwrap();
    // Reference: reproduce the general per-element f16 compute directly.
    let want: Vec<f32> = lhs
        .iter()
        .zip(&rhs)
        .map(|(&x, &y)| {
            half::f16::from_f32(half::f16::from_f32(x).to_f32() * half::f16::from_f32(y).to_f32())
                .to_f32()
        })
        .collect();
    assert_eq!(fast.to_f16_as_f32(), want);

    // Force the general broadcast fallback by reshaping one operand so the
    // contiguous fast path is bypassed (shape [61,1] x [1,1] broadcasts a
    // scalar over the column). The fast path and broadcast path must agree
    // bit-for-bit on the equal-shape region, so compare RAW f16 bits.
    let a_col = Owned::f16(&[61, 1], &lhs);
    let b_scalar = Owned::f16(&[1, 1], &[rhs[0]]);
    let mut broadcast = Owned::zeros(DataType::Float16, &[61, 1]);
    BinaryKernel {
        op: BinOp::Mul,
        flops: None,
    }
    .execute(
        &[a_col.view(), b_scalar.view()],
        &mut [broadcast.view_mut()],
    )
    .unwrap();
    // Recompute the fast path with the same scalar multiplier as a full
    // [61] contiguous op, then compare raw bits against the broadcast result.
    let rhs_scalar = vec![rhs[0]; 61];
    let a_flat = Owned::f16(&[61], &lhs);
    let b_flat = Owned::f16(&[61], &rhs_scalar);
    let mut fast_scalar = Owned::zeros(DataType::Float16, &[61]);
    BinaryKernel {
        op: BinOp::Mul,
        flops: None,
    }
    .execute(
        &[a_flat.view(), b_flat.view()],
        &mut [fast_scalar.view_mut()],
    )
    .unwrap();
    assert_eq!(
        fast_scalar.to_u16_bits(),
        broadcast.to_u16_bits(),
        "contiguous fast path and broadcast fallback must be bit-identical"
    );
}

#[test]
fn sub_div_f16_contiguous_matches_broadcast_path() {
    // Cover the generalized contiguous fast path for Sub and Div in f16,
    // asserting bit-identity with the broadcast fallback (Gaff nit).
    // 53 exercises the contiguous loop's remainder path.
    let lhs: Vec<f32> = (0..53).map(|i| (i as f32) * 0.25 - 6.0).collect();
    let rhs: Vec<f32> = (0..53).map(|i| (i as f32) * 0.1 + 1.3).collect();
    for op in [BinOp::Sub, BinOp::Div] {
        let a = Owned::f16(&[53], &lhs);
        let b = Owned::f16(&[53], &rhs);
        let mut fast = Owned::zeros(DataType::Float16, &[53]);
        BinaryKernel { op, flops: None }
            .execute(&[a.view(), b.view()], &mut [fast.view_mut()])
            .unwrap();

        // Broadcast fallback over [53,1] x [1,1] with the first rhs value.
        let a_col = Owned::f16(&[53, 1], &lhs);
        let b_scalar = Owned::f16(&[1, 1], &[rhs[0]]);
        let mut broadcast = Owned::zeros(DataType::Float16, &[53, 1]);
        BinaryKernel { op, flops: None }
            .execute(
                &[a_col.view(), b_scalar.view()],
                &mut [broadcast.view_mut()],
            )
            .unwrap();
        let rhs_scalar = vec![rhs[0]; 53];
        let b_flat = Owned::f16(&[53], &rhs_scalar);
        let a_flat = Owned::f16(&[53], &lhs);
        let mut fast_scalar = Owned::zeros(DataType::Float16, &[53]);
        BinaryKernel { op, flops: None }
            .execute(
                &[a_flat.view(), b_flat.view()],
                &mut [fast_scalar.view_mut()],
            )
            .unwrap();
        assert_eq!(
            fast_scalar.to_u16_bits(),
            broadcast.to_u16_bits(),
            "contiguous and broadcast f16 paths must be bit-identical"
        );
    }
}

#[test]
fn div_int32_truncates_and_guards_zero() {
    // Integer Div is truncating; divide-by-zero yields 0 (not a panic).
    let a = Owned::i32(&[3], &[7, -7, 5]);
    let b = Owned::i32(&[3], &[2, 2, 0]);
    let mut out = Owned::zeros(DataType::Int32, &[3]);
    BinaryKernel {
        op: BinOp::Div,
        flops: None,
    }
    .execute(&[a.view(), b.view()], &mut [out.view_mut()])
    .unwrap();
    assert_eq!(out.to_i32(), vec![3, -3, 0]);
}

#[test]
fn min_max_f16_propagate_nan() {
    // NaN pattern 0x7E00 in f16; Min/Max must propagate it.
    let a = Owned::f16_bits(&[2], &[0x7E00, 0x4000 /* 2.0 */]);
    let b = Owned::f16(&[2], &[1.0, 5.0]);
    let mut mn = Owned::zeros(DataType::Float16, &[2]);
    let mut mx = Owned::zeros(DataType::Float16, &[2]);
    BinaryKernel {
        op: BinOp::Min,
        flops: None,
    }
    .execute(&[a.view(), b.view()], &mut [mn.view_mut()])
    .unwrap();
    BinaryKernel {
        op: BinOp::Max,
        flops: None,
    }
    .execute(&[a.view(), b.view()], &mut [mx.view_mut()])
    .unwrap();
    // Position 0 is NaN in both.
    assert_eq!(mn.to_u16_bits()[0] & 0x7C00, 0x7C00);
    assert_ne!(mn.to_u16_bits()[0] & 0x03FF, 0);
    assert_eq!(mn.to_f16_as_f32()[1], 2.0);
    assert_eq!(mx.to_f16_as_f32()[1], 5.0);
}

#[test]
fn sqrt_f16_and_bf16() {
    let a16 = Owned::f16(&[3], &[4., 9., 16.]);
    let mut o16 = Owned::zeros(DataType::Float16, &[3]);
    UnaryKernel {
        op: UnOp::Sqrt,
        flops: None,
    }
    .execute(&[a16.view()], &mut [o16.view_mut()])
    .unwrap();
    assert_eq!(o16.to_f16_as_f32(), vec![2., 3., 4.]);

    let ab = Owned::bf16(&[3], &[4., 9., 16.]);
    let mut ob = Owned::zeros(DataType::BFloat16, &[3]);
    UnaryKernel {
        op: UnOp::Sqrt,
        flops: None,
    }
    .execute(&[ab.view()], &mut [ob.view_mut()])
    .unwrap();
    assert_eq!(ob.to_bf16_as_f32(), vec![2., 3., 4.]);
}

#[test]
fn tanh_f16_matches_f32_within_tolerance() {
    let a = Owned::f16(&[3], &[0., 1., -1.]);
    let mut out = Owned::zeros(DataType::Float16, &[3]);
    UnaryKernel {
        op: UnOp::Tanh,
        flops: None,
    }
    .execute(&[a.view()], &mut [out.view_mut()])
    .unwrap();
    let r = out.to_f16_as_f32();
    assert!(r[0].abs() < 1e-2);
    assert!((r[1] - 0.7616).abs() < 1e-2);
    assert!((r[2] + 0.7616).abs() < 1e-2);
}

#[test]
fn erf_bf16_reaches_dtype_without_touching_formula() {
    // Erf's numeric formula is unchanged; the dtype dispatch simply widens.
    let a = Owned::bf16(&[2], &[0., 1.]);
    let mut out = Owned::zeros(DataType::BFloat16, &[2]);
    UnaryKernel {
        op: UnOp::Erf,
        flops: None,
    }
    .execute(&[a.view()], &mut [out.view_mut()])
    .unwrap();
    let r = out.to_bf16_as_f32();
    assert!(r[0].abs() < 1e-2);
    assert!((r[1] - 0.8427).abs() < 5e-2); // bf16 has ~3 significant digits
}

#[test]
fn sqrt_rejects_integer_dtype_with_rule1() {
    let a = Owned::i32(&[2], &[4, 9]);
    let mut out = Owned::zeros(DataType::Int32, &[2]);
    let err = UnaryKernel {
        op: UnOp::Sqrt,
        flops: None,
    }
    .execute(&[a.view()], &mut [out.view_mut()])
    .unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("WHAT") && msg.contains("HOW"));
}
