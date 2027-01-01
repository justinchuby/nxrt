use super::*;

#[test]
fn argmax_contiguous_f32_borrows_logits() {
    let values = [1f32, 4., 2., 5., 0., 3.];
    let x = TensorView::new(
        nxrt_ep_api::DevicePtr(values.as_ptr().cast()),
        DataType::Float32,
        &[2, 3],
        &[3, 1],
        nxrt_ir::DeviceId::cpu(),
    );
    let mut y = Owned::zeros(DataType::Int64, &[2]);
    let kernel = ArgKernel {
        op: ArgOp::Max,
        axis: -1,
        keepdims: false,
        select_last_index: false,
    };

    assert!(
        arg_reduce_contiguous_f32(&kernel, "ArgMax", &x, &mut y.view_mut()).unwrap(),
        "contiguous Float32 logits must use the borrowed-slice path"
    );
    assert_eq!(y.to_i64(), vec![1, 0]);
}

#[test]
fn argmax_accepts_int64_token_sampler_logits() {
    let x = Owned::i64(&[2, 3], &[1, 4, 4, 3, 2, 1]);
    let mut y = Owned::zeros(DataType::Int64, &[2]);
    ArgKernel {
        op: ArgOp::Max,
        axis: -1,
        keepdims: false,
        select_last_index: true,
    }
    .execute(&[x.view()], &mut [y.view_mut()])
    .unwrap();
    assert_eq!(y.to_i64(), vec![2, 0]);
}

#[test]
fn argmin_strided_int64_preserves_logical_layout() {
    // Strides [1, 2] transpose the physical [1, 5, 4, 0, 2, 3] storage
    // into logical rows [1, 4, 2] and [5, 0, 3].
    let mut x = Owned::i64(&[2, 3], &[1, 5, 4, 0, 2, 3]);
    x.strides = vec![1, 2];
    let mut y = Owned::zeros(DataType::Int64, &[2]);
    ArgKernel {
        op: ArgOp::Min,
        axis: -1,
        keepdims: false,
        select_last_index: false,
    }
    .execute(&[x.view()], &mut [y.view_mut()])
    .unwrap();
    assert_eq!(y.to_i64(), vec![0, 1]);
}

#[test]
fn argmin_keepdims_selects_last_tie() {
    let x = Owned::f32(&[2, 3], &[3., 1., 1., 2., 0., 0.]);
    let mut y = Owned::zeros(DataType::Int64, &[2, 1]);
    ArgKernel {
        op: ArgOp::Min,
        axis: 1,
        keepdims: true,
        select_last_index: true,
    }
    .execute(&[x.view()], &mut [y.view_mut()])
    .unwrap();
    assert_eq!(y.to_i64(), vec![2, 2]);
}

#[test]
fn argmax_and_argmin_accept_bfloat16() {
    let input = Owned::bf16(&[2, 4], &[1.25, 4.5, 4.0, -2.0, -3.0, -1.0, -2.0, -1.5]);
    let mut maximum = Owned::zeros(DataType::Int64, &[2]);
    ArgKernel {
        op: ArgOp::Max,
        axis: -1,
        keepdims: false,
        select_last_index: false,
    }
    .execute(&[input.view()], &mut [maximum.view_mut()])
    .unwrap();
    assert_eq!(maximum.to_i64(), vec![1, 1]);

    let mut minimum = Owned::zeros(DataType::Int64, &[2]);
    ArgKernel {
        op: ArgOp::Min,
        axis: -1,
        keepdims: false,
        select_last_index: false,
    }
    .execute(&[input.view()], &mut [minimum.view_mut()])
    .unwrap();
    assert_eq!(minimum.to_i64(), vec![3, 0]);
}

#[test]
fn topk_int32_orders_adjacent_integers_above_float_precision() {
    let input = [16_777_217i32, 16_777_216, -16_777_216, -16_777_217];
    let input = Owned::i32(&[4], &input);
    let count = Owned::i64(&[1], &[4]);
    let mut values = Owned::zeros(DataType::Int32, &[4]);
    let mut indices = Owned::zeros(DataType::Int64, &[4]);
    TopKKernel {
        axis: -1,
        largest: false,
    }
    .execute(
        &[input.view(), count.view()],
        &mut [values.view_mut(), indices.view_mut()],
    )
    .unwrap();
    assert_eq!(indices.to_i64(), [3, 2, 1, 0]);
}

#[test]
fn topk_int64_orders_values_beyond_f64_mantissa_with_stable_ties() {
    let base = 1_i64 << 53;
    // Both base+1 and base round to the exact same f64/f32; exact i64
    // ordering must distinguish them and preserve smaller-index ties.
    let data = [
        base,
        base + 1,
        base + 1,
        i64::MAX,
        i64::MIN,
        i64::MIN + 1,
        base,
    ];
    let input = Owned::i64(&[7], &data);
    let k = Owned::i64(&[1], &[4]);

    let mut values = Owned::zeros(DataType::Int64, &[4]);
    let mut indices = Owned::zeros(DataType::Int64, &[4]);
    TopKKernel {
        axis: -1,
        largest: true,
    }
    .execute(
        &[input.view(), k.view()],
        &mut [values.view_mut(), indices.view_mut()],
    )
    .unwrap();
    assert_eq!(values.to_i64(), [i64::MAX, base + 1, base + 1, base]);
    assert_eq!(indices.to_i64(), [3, 1, 2, 0]);

    let mut min_values = Owned::zeros(DataType::Int64, &[4]);
    let mut min_indices = Owned::zeros(DataType::Int64, &[4]);
    TopKKernel {
        axis: -1,
        largest: false,
    }
    .execute(
        &[input.view(), k.view()],
        &mut [min_values.view_mut(), min_indices.view_mut()],
    )
    .unwrap();
    assert_eq!(min_values.to_i64(), [i64::MIN, i64::MIN + 1, base, base]);
    assert_eq!(min_indices.to_i64(), [4, 5, 0, 6]);
}

#[test]
fn topk_uint64_narrow_ints_and_float64_are_exact() {
    let k = Owned::i64(&[1], &[2]);

    // Uint64 above 2^53.
    let u64_vals = [u64::MAX - 2, u64::MAX, u64::MAX - 1, u64::MAX];
    let u64_in = Owned {
        bytes: u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        shape: vec![4],
        strides: vec![1],
        dtype: DataType::Uint64,
    };
    let mut u64_out = Owned::zeros(DataType::Uint64, &[2]);
    let mut u64_idx = Owned::zeros(DataType::Int64, &[2]);
    TopKKernel {
        axis: -1,
        largest: true,
    }
    .execute(
        &[u64_in.view(), k.view()],
        &mut [u64_out.view_mut(), u64_idx.view_mut()],
    )
    .unwrap();
    assert_eq!(
        to_dense::<u64>(&u64_out.view()).unwrap(),
        [u64::MAX, u64::MAX]
    );
    assert_eq!(u64_idx.to_i64(), [1, 3]);

    // Int8 & Uint8 & Int16 & Uint16.
    let i8_in = Owned {
        bytes: [-128_i8, 127, 127, -1].map(|v| v as u8).to_vec(),
        shape: vec![4],
        strides: vec![1],
        dtype: DataType::Int8,
    };
    let mut i8_out = Owned::zeros(DataType::Int8, &[2]);
    let mut i8_idx = Owned::zeros(DataType::Int64, &[2]);
    TopKKernel {
        axis: -1,
        largest: false,
    }
    .execute(
        &[i8_in.view(), k.view()],
        &mut [i8_out.view_mut(), i8_idx.view_mut()],
    )
    .unwrap();
    assert_eq!(to_dense::<i8>(&i8_out.view()).unwrap(), [-128, -1]);
    assert_eq!(i8_idx.to_i64(), [0, 3]);

    let u16_in = Owned {
        bytes: [65535_u16, 10, 65534, 65535]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        shape: vec![4],
        strides: vec![1],
        dtype: DataType::Uint16,
    };
    let mut u16_out = Owned::zeros(DataType::Uint16, &[2]);
    let mut u16_idx = Owned::zeros(DataType::Int64, &[2]);
    TopKKernel {
        axis: -1,
        largest: true,
    }
    .execute(
        &[u16_in.view(), k.view()],
        &mut [u16_out.view_mut(), u16_idx.view_mut()],
    )
    .unwrap();
    assert_eq!(to_dense::<u16>(&u16_out.view()).unwrap(), [65535, 65535]);
    assert_eq!(u16_idx.to_i64(), [0, 3]);

    // Float64 values that collapse in f32 (1e10 + 1.0 == 1e10 in f32).
    let f64_vals = [1e10_f64, 1e10_f64 + 1.0, 1e10_f64 + 2.0, 1e10_f64 + 1.0];
    let f64_in = Owned {
        bytes: f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        shape: vec![4],
        strides: vec![1],
        dtype: DataType::Float64,
    };
    let mut f64_out = Owned::zeros(DataType::Float64, &[2]);
    let mut f64_idx = Owned::zeros(DataType::Int64, &[2]);
    TopKKernel {
        axis: -1,
        largest: true,
    }
    .execute(
        &[f64_in.view(), k.view()],
        &mut [f64_out.view_mut(), f64_idx.view_mut()],
    )
    .unwrap();
    assert_eq!(
        to_dense::<f64>(&f64_out.view()).unwrap(),
        [1e10_f64 + 2.0, 1e10_f64 + 1.0]
    );
    assert_eq!(f64_idx.to_i64(), [2, 1]);
}

#[test]
fn topk_float_treats_signed_zeros_as_ties_and_ranks_all_nans_above_numbers() {
    let k2 = Owned::i64(&[1], &[2]);
    let k5 = Owned::i64(&[1], &[5]);
    let neg_nan_f32 = f32::from_bits(0xffc0_0001);
    let pos_nan_f32 = f32::from_bits(0x7fc0_0002);
    let neg_nan_f64 = f64::from_bits(0xfff8_0000_0000_0001);
    let pos_nan_f64 = f64::from_bits(0x7ff8_0000_0000_0002);

    // Signed-zero ties: [-0.0, +0.0] must select index 0 first for both largest=1 and largest=0.
    let zeros_f32 = Owned::f32(&[2], &[-0.0, 0.0]);
    for largest in [true, false] {
        let mut v = Owned::zeros_f32(&[2]);
        let mut idx = Owned::zeros(DataType::Int64, &[2]);
        TopKKernel { axis: -1, largest }
            .execute(
                &[zeros_f32.view(), k2.view()],
                &mut [v.view_mut(), idx.view_mut()],
            )
            .unwrap();
        assert_eq!(idx.to_i64(), [0, 1], "f32 signed zero largest={largest}");
    }

    let zeros_f64 = Owned {
        bytes: [-0.0_f64, 0.0_f64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        shape: vec![2],
        strides: vec![1],
        dtype: DataType::Float64,
    };
    for largest in [true, false] {
        let mut v = Owned::zeros(DataType::Float64, &[2]);
        let mut idx = Owned::zeros(DataType::Int64, &[2]);
        TopKKernel { axis: -1, largest }
            .execute(
                &[zeros_f64.view(), k2.view()],
                &mut [v.view_mut(), idx.view_mut()],
            )
            .unwrap();
        assert_eq!(idx.to_i64(), [0, 1], "f64 signed zero largest={largest}");
    }

    // Negative and positive NaNs rank above all numbers (including +/-inf)
    // and tie-break by ascending index in both largest=true and largest=false.
    let nans_f32 = Owned::f32(
        &[5],
        &[
            1.0,
            neg_nan_f32,
            pos_nan_f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
    );
    let mut v_max = Owned::zeros_f32(&[5]);
    let mut idx_max = Owned::zeros(DataType::Int64, &[5]);
    TopKKernel {
        axis: -1,
        largest: true,
    }
    .execute(
        &[nans_f32.view(), k5.view()],
        &mut [v_max.view_mut(), idx_max.view_mut()],
    )
    .unwrap();
    assert_eq!(idx_max.to_i64(), [1, 2, 3, 0, 4]);

    let mut v_min = Owned::zeros_f32(&[5]);
    let mut idx_min = Owned::zeros(DataType::Int64, &[5]);
    TopKKernel {
        axis: -1,
        largest: false,
    }
    .execute(
        &[nans_f32.view(), k5.view()],
        &mut [v_min.view_mut(), idx_min.view_mut()],
    )
    .unwrap();
    assert_eq!(idx_min.to_i64(), [4, 0, 3, 1, 2]);

    let nans_f64 = Owned {
        bytes: [
            1.0_f64,
            neg_nan_f64,
            pos_nan_f64,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect(),
        shape: vec![5],
        strides: vec![1],
        dtype: DataType::Float64,
    };
    let mut v64_max = Owned::zeros(DataType::Float64, &[5]);
    let mut idx64_max = Owned::zeros(DataType::Int64, &[5]);
    TopKKernel {
        axis: -1,
        largest: true,
    }
    .execute(
        &[nans_f64.view(), k5.view()],
        &mut [v64_max.view_mut(), idx64_max.view_mut()],
    )
    .unwrap();
    assert_eq!(idx64_max.to_i64(), [1, 2, 3, 0, 4]);

    let mut v64_min = Owned::zeros(DataType::Float64, &[5]);
    let mut idx64_min = Owned::zeros(DataType::Int64, &[5]);
    TopKKernel {
        axis: -1,
        largest: false,
    }
    .execute(
        &[nans_f64.view(), k5.view()],
        &mut [v64_min.view_mut(), idx64_min.view_mut()],
    )
    .unwrap();
    assert_eq!(idx64_min.to_i64(), [4, 0, 3, 1, 2]);
}

#[test]
fn topk_bfloat16_values_match_widened_reference() {
    let input = Owned::bf16(
        &[2, 5],
        &[2.25, 5.5, 1.0, 4.25, -1.0, -3.0, 0.5, 7.0, 6.5, 2.0],
    );
    let count = Owned::i64(&[], &[3]);
    let mut values = Owned::zeros(DataType::BFloat16, &[2, 3]);
    let mut indices = Owned::zeros(DataType::Int64, &[2, 3]);
    TopKKernel {
        axis: -1,
        largest: true,
    }
    .execute(
        &[input.view(), count.view()],
        &mut [values.view_mut(), indices.view_mut()],
    )
    .unwrap();
    assert_eq!(
        values.to_bf16_as_f32(),
        vec![5.5, 4.25, 2.25, 7.0, 6.5, 2.0]
    );
    assert_eq!(indices.to_i64(), vec![1, 3, 0, 2, 3, 4]);
}

#[test]
fn topk_current_bfloat16_values_and_indices() {
    let ep = CpuExecutionProvider::new().unwrap();
    let mut node = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2), ValueId(3)],
    );
    let shapes = [static_shape([6_usize]), static_shape([1_usize])];
    let claim = |node: &Node, opset, dtype| {
        ep.supports_op(node, opset, &shapes, &[dtype, DataType::Int64], &[])
    };
    let input = Owned::bf16(&[6], &[4.5, 4.5, 0.25, -2.5, -2.5, -2.5]);
    let count = Owned::i64(&[1], &[2]);
    for (largest, expected_values, expected_indices) in
        [(1, [4.5, 4.5], [0, 1]), (0, [-2.5, -2.5], [3, 4])]
    {
        node.attributes
            .insert("largest".into(), Attribute::Int(largest));
        assert!(claim(&node, 29, DataType::BFloat16).is_supported());
        let kernel = ep.get_kernel(&node, &[vec![6], vec![1]], 29).unwrap();
        let mut values = Owned::zeros(DataType::BFloat16, &[2]);
        let mut indices = Owned::zeros(DataType::Int64, &[2]);
        kernel
            .execute(
                &[input.view(), count.view()],
                &mut [values.view_mut(), indices.view_mut()],
            )
            .unwrap();
        assert_eq!(
            values.to_bf16_as_f32(),
            expected_values,
            "largest={largest}"
        );
        assert_eq!(indices.to_i64(), expected_indices, "largest={largest}");
    }
}

#[test]
fn nonzero_accepts_bfloat16() {
    let input = Owned::bf16(&[2, 3], &[0.0, -0.0, 2.5, -1.0, 0.0, 3.0]);
    let mut output = Owned::zeros(DataType::Int64, &[2, 3]);
    NonZeroKernel::default()
        .execute(&[input.view()], &mut [output.view_mut()])
        .unwrap();
    assert_eq!(output.to_i64(), vec![0, 1, 1, 2, 0, 2]);
}

#[test]
fn nonzero_accepts_bool() {
    // Same true positions as the bf16 case above: (0,1), (0,2), (1,2).
    let input = Owned::bool_(&[2, 3], &[false, true, true, false, false, true]);
    let mut output = Owned::zeros(DataType::Int64, &[2, 3]);
    NonZeroKernel::default()
        .execute(&[input.view()], &mut [output.view_mut()])
        .unwrap();
    assert_eq!(output.to_i64(), vec![0, 0, 1, 1, 2, 2]);
}

#[test]
fn native_nonzero_owns_exact_coordinates_without_changing_foreign_registration() {
    let native = CpuExecutionProvider::new().unwrap();
    let foreign = CpuExecutionProvider::for_ort_plugin_with_backend(crate::CpuBackend::Generic);
    let node = Node::new(NodeId(0), "NonZero", vec![], vec![]);
    let native = native.get_kernel(&node, &[], 29).unwrap();
    let foreign = foreign.get_kernel(&node, &[], 29).unwrap();
    assert!(native.has_kernel_sized_outputs());
    assert!(!foreign.has_kernel_sized_outputs());

    let compare = |input: TensorView<'_>, shape: &[usize], coordinates: &[i64]| {
        let context = nxrt_ep_api::resources::KernelExecutionContext::new(None, None);
        let outputs = native
            .execute_kernel_sized(std::slice::from_ref(&input), &[true], context)
            .unwrap();
        let [Some(owned)] = outputs.as_slice() else {
            panic!("Native NonZero must publish one owned Host tensor");
        };
        assert_eq!(owned.dtype, DataType::Int64);
        assert_eq!(owned.shape, shape);
        assert_eq!(
            nxrt_ir::read_vec_le::<i64>(&owned.bytes).unwrap(),
            coordinates
        );
        let mut caller = Owned::i64(shape, &vec![i64::MAX; coordinates.len()]);
        foreign.execute(&[input], &mut [caller.view_mut()]).unwrap();
        assert_eq!(caller.to_i64(), coordinates);
    };
    for (input, shape, coordinates) in [
        (
            Owned::f64(&[2, 3], &[0., -0., f64::from_bits(1), f64::NAN, 0., -5.]),
            &[2, 3][..],
            &[0, 1, 1, 2, 0, 2][..],
        ),
        (Owned::f64(&[2, 0], &[]), &[2, 0][..], &[][..]),
        (Owned::f64(&[], &[-1.]), &[0, 1][..], &[][..]),
        (Owned::f64(&[], &[0.]), &[0, 0][..], &[][..]),
    ] {
        compare(input.view(), shape, coordinates);
    }
    let backing = Owned::f64(
        &[12],
        &[1., 0., 0., 0., 0., 2., 0., -3., 0., f64::NAN, 0., 0.],
    );
    let strided = TensorView::new(
        backing.view().data,
        DataType::Float64,
        &[2, 3, 2],
        &[6, 1, -3],
        nxrt_ir::DeviceId::cpu(),
    )
    .with_byte_offset(3 * size_of::<f64>());
    compare(strided, &[3, 4], &[0, 0, 1, 1, 0, 2, 0, 1, 1, 0, 0, 1]);
    let overflow = TensorView::new(
        backing.view().data,
        DataType::Float64,
        &[usize::MAX, 2],
        &[2, 1],
        nxrt_ir::DeviceId::cpu(),
    );
    let error = native
        .execute_kernel_sized(
            &[overflow],
            &[true],
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap_err();
    assert!(error.to_string().contains("overflow"));
}
