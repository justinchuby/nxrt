use super::*;

#[test]
fn clip_rejects_mixed_types_and_output_shapes_before_writing() {
    let kernel = ClipKernel {
        min: None,
        max: None,
    };
    let input = Owned::f32(&[3], &[-2., 0.5, 3.]);
    let bound = Owned::i64(&[], &[1]);
    let mut output = Owned::f32(&[3], &[77.; 3]);
    for inputs in [
        vec![input.view(), bound.view()],
        vec![
            input.view(),
            TensorView::absent(DataType::Float32),
            bound.view(),
        ],
    ] {
        let error = kernel
            .execute(&inputs, &mut [output.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Clip")
                && error.contains("input")
                && error.contains("Int64")
                && error.contains("Float32"),
            "{error}"
        );
        assert_eq!(output.to_f32(), [77.; 3]);
    }
    let mut wrong_type = Owned::zeros(DataType::Float16, &[3]);
    let before = wrong_type.bytes.clone();
    let error = kernel
        .execute(&[input.view()], &mut [wrong_type.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(error.contains("output must match input dtype"), "{error}");
    assert_eq!(wrong_type.bytes, before);
    let mut wrong_shape = Owned::f32(&[1, 3], &[77.; 3]);
    let error = kernel
        .execute(&[input.view()], &mut [wrong_shape.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("shape [3]") && error.contains("[1, 3]"),
        "{error}"
    );
    assert_eq!(wrong_shape.to_f32(), [77.; 3]);
    let bounds = Owned::f32(&[2], &[0., 1.]);
    let error = kernel
        .execute(&[input.view(), bounds.view()], &mut [output.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("min input 1") && error.contains("one scalar"),
        "{error}"
    );
    assert_eq!(output.to_f32(), [77.; 3]);
}

#[test]
fn clip_rejects_unreadable_views_before_any_payload_access() {
    use nxrt_ep_api::DevicePtr;
    let kernel = ClipKernel {
        min: None,
        max: None,
    };
    let input = Owned::f32(&[3], &[-2., 0.5, 3.]);
    let bound = Owned::f32(&[], &[1.]);
    let mut output = Owned::f32(&[3], &[77.; 3]);
    for index in 0..3 {
        let mut inputs = [input.view(), bound.view(), bound.view()];
        inputs[index].device = nxrt_ir::DeviceId::cuda(0);
        inputs[index].data = DevicePtr(4usize as *const std::ffi::c_void);
        let error = kernel
            .execute(&inputs, &mut [output.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Clip")
                && error.contains("Host-accessible")
                && error.contains(&format!("input {index}")),
            "{error}"
        );
        assert_eq!(output.to_f32(), [77.; 3]);
    }
    let mut unreadable = output.view_mut();
    unreadable.device = nxrt_ir::DeviceId::cuda(0);
    unreadable.data = nxrt_ep_api::DevicePtrMut(4usize as *mut std::ffi::c_void);
    let error = kernel
        .execute(&[input.view()], &mut [unreadable])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("output 0") && error.contains("Host-accessible"),
        "{error}"
    );
    assert_eq!(output.to_f32(), [77.; 3]);
    // Metadata-only rejections must happen before even a valid descriptor's
    // unreadable data pointer is accessed.
    let mut poison = input.view();
    poison.data = DevicePtr(4usize as *const std::ffi::c_void);
    let mut malformed = bound.view();
    malformed.strides = &[1];
    let error = kernel
        .execute(&[poison, malformed], &mut [output.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("min input 1") && error.contains("rank mismatch"),
        "{error}"
    );
    let mut wrapped = input.view();
    wrapped.data = DevicePtr((usize::MAX - 3) as *const std::ffi::c_void);
    let error = kernel
        .execute(&[wrapped], &mut [output.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("input 0") && error.contains("unaddressable span"),
        "{error}"
    );
    assert_eq!(output.to_f32(), [77.; 3]);
}

#[test]
fn clip_half_overlap_preserves_values_and_empty_validation() {
    let kernel = ClipKernel {
        min: Some(0.),
        max: Some(1.),
    };
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let original = if dtype == DataType::Float16 {
            Owned::f16(&[5], &[-2., 0.5, 3., -1., 77.])
        } else {
            Owned::bf16(&[5], &[-2., 0.5, 3., -1., 77.])
        };
        for offset in [0, 2] {
            let mut backing = original.bytes.clone();
            let ptr = backing.as_mut_ptr();
            let shape = [4];
            let strides = [1];
            let input = TensorView::new(
                nxrt_ep_api::DevicePtr(ptr.cast()),
                dtype,
                &shape,
                &strides,
                nxrt_ir::DeviceId::cpu(),
            );
            let output = TensorMut::new(
                nxrt_ep_api::DevicePtrMut(ptr.cast()),
                dtype,
                &shape,
                &strides,
                nxrt_ir::DeviceId::cpu(),
            )
            .with_byte_offset(offset);
            kernel.execute(&[input], &mut [output]).unwrap();
            let actual = Owned {
                bytes: backing[offset..offset + 8].to_vec(),
                shape: vec![4],
                strides: vec![1],
                dtype,
            };
            let values = if dtype == DataType::Float16 {
                actual.to_f16_as_f32()
            } else {
                actual.to_bf16_as_f32()
            };
            assert_eq!(values, [0., 0.5, 1., 0.]);
        }
        let empty = Owned::zeros(dtype, &[0]);
        let mut out = Owned::zeros(dtype, &[0]);
        kernel
            .execute(&[empty.view()], &mut [out.view_mut()])
            .unwrap();
        let mismatch = Owned::f32(&[], &[0.]);
        let error = kernel
            .execute(&[empty.view(), mismatch.view()], &mut [out.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("min input 1") && error.contains("Float32"),
            "{error}"
        );
    }
}

#[test]
fn clip_unaligned_float_storage_uses_the_typed_snapshot() {
    let kernel = ClipKernel {
        min: Some(0.),
        max: Some(1.),
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let original = match dtype {
            DataType::Float32 => Owned::f32(&[4], &[-2., 0.5, 3., -1.]),
            DataType::Float16 => Owned::f16(&[4], &[-2., 0.5, 3., -1.]),
            _ => Owned::bf16(&[4], &[-2., 0.5, 3., -1.]),
        };
        let mut source = vec![0u8; original.bytes.len() + 1];
        source[1..].copy_from_slice(&original.bytes);
        let mut target = vec![77u8; original.bytes.len() + 1];
        let shape = [4];
        let strides = [1];
        let input = TensorView::new(
            nxrt_ep_api::DevicePtr(source.as_ptr().wrapping_add(1).cast()),
            dtype,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        );
        let output = TensorMut::new(
            nxrt_ep_api::DevicePtrMut(target.as_mut_ptr().wrapping_add(1).cast()),
            dtype,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        );
        kernel.execute(&[input], &mut [output]).unwrap();
        assert_eq!(target[0], 77);
        let actual = Owned {
            bytes: target[1..].to_vec(),
            shape: vec![4],
            strides: vec![1],
            dtype,
        };
        let values = match dtype {
            DataType::Float32 => actual.to_f32(),
            DataType::Float16 => actual.to_f16_as_f32(),
            _ => actual.to_bf16_as_f32(),
        };
        assert_eq!(values, [0., 0.5, 1., 0.]);
    }
}

#[test]
fn clip_negative_strides_preserve_the_logical_view_and_backing() {
    let kernel = ClipKernel {
        min: Some(0.),
        max: Some(1.),
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let values = [-2., 0.5, 3., -1., 99., 99., 99., 99.];
        let (input, mut output) = match dtype {
            DataType::Float32 => (Owned::f32(&[8], &values), Owned::f32(&[8], &[77.; 8])),
            DataType::Float16 => (Owned::f16(&[8], &values), Owned::f16(&[8], &[77.; 8])),
            _ => (Owned::bf16(&[8], &values), Owned::bf16(&[8], &[77.; 8])),
        };
        let shape = [4];
        let strides = [-1];
        let mut source = input.view();
        source.shape = &shape;
        source.strides = &strides;
        source.byte_offset = 3 * dtype.byte_size();
        let mut target = output.view_mut();
        target.shape = &shape;
        target.strides = &strides;
        target.byte_offset = 3 * dtype.byte_size();
        assert!(nxrt_ir::is_dense(source.shape, source.strides));
        kernel.execute(&[source], &mut [target]).unwrap();
        let actual = match dtype {
            DataType::Float32 => output.to_f32(),
            DataType::Float16 => output.to_f16_as_f32(),
            _ => output.to_bf16_as_f32(),
        };
        assert_eq!(actual, [0., 0.5, 1., 0., 77., 77., 77., 77.]);
    }
}

#[test]
fn clip_exact_half_origin_reads_bound_inputs_before_mutation() {
    let kernel = ClipKernel {
        min: None,
        max: None,
    };
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let encode = |value| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(value).to_bits()
            } else {
                half::bf16::from_f32(value).to_bits()
            }
        };
        let mut values = [0.25, -2., 3., 0.75].map(encode);
        let ptr = values.as_mut_ptr();
        let x = TensorView::new(
            nxrt_ep_api::DevicePtr(ptr.cast()),
            dtype,
            &[4],
            &[1],
            nxrt_ir::DeviceId::cpu(),
        );
        let minimum = TensorView::new(
            nxrt_ep_api::DevicePtr(ptr.cast()),
            dtype,
            &[],
            &[],
            nxrt_ir::DeviceId::cpu(),
        );
        let maximum = TensorView::new(
            nxrt_ep_api::DevicePtr(ptr.wrapping_add(3).cast()),
            dtype,
            &[],
            &[],
            nxrt_ir::DeviceId::cpu(),
        );
        let output = TensorMut::new(
            nxrt_ep_api::DevicePtrMut(ptr.cast()),
            dtype,
            &[4],
            &[1],
            nxrt_ir::DeviceId::cpu(),
        );
        kernel
            .execute(&[x, minimum, maximum], &mut [output])
            .unwrap();
        assert_eq!(values, [0.25, 0.25, 0.75, 0.75].map(encode));
    }
}

#[test]
fn clip_tensor_bounds() {
    let x = Owned::f32(&[3], &[-2., 0.5, 3.]);
    let lo = Owned::f32(&[], &[0.]);
    let hi = Owned::f32(&[], &[1.]);
    let mut y = Owned::zeros_f32(&[3]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
    .unwrap();
    assert_eq!(y.to_f32(), vec![0., 0.5, 1.]);
}

#[test]
fn clip_supports_int8_defaults_and_f16_tensor_bounds() {
    let x = Owned {
        bytes: vec![(-3i8) as u8, 0, 4],
        shape: vec![3],
        strides: vec![1],
        dtype: DataType::Int8,
    };
    let mut int_out = Owned::zeros(DataType::Int8, &[3]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(&[x.view()], &mut [int_out.view_mut()])
    .unwrap();
    assert_eq!(int_out.bytes, x.bytes);

    let f16 = Owned::f16(&[3], &[-2., 0.5, 3.]);
    let lo = Owned::f16(&[], &[0.]);
    let hi = Owned::f16(&[], &[1.]);
    let mut f16_out = Owned::zeros(DataType::Float16, &[3]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(
        &[f16.view(), lo.view(), hi.view()],
        &mut [f16_out.view_mut()],
    )
    .unwrap();
    assert_eq!(f16_out.to_f16_as_f32(), vec![0., 0.5, 1.]);
}

#[test]
fn clip_bfloat16_matches_widened_reference() {
    let input = Owned::bf16(&[2, 4], &[-3.25, -0.5, 0.25, 1.5, 4.0, 0.75, -1.0, 2.0]);
    let minimum = Owned::bf16(&[], &[-0.75]);
    let maximum = Owned::bf16(&[], &[1.25]);
    let mut output = Owned::zeros(DataType::BFloat16, &[2, 4]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(
        &[input.view(), minimum.view(), maximum.view()],
        &mut [output.view_mut()],
    )
    .unwrap();
    let minimum = minimum.to_bf16_as_f32()[0];
    let maximum = maximum.to_bf16_as_f32()[0];
    let expected: Vec<f32> = input
        .to_bf16_as_f32()
        .into_iter()
        .map(|value| value.clamp(minimum, maximum))
        .collect();
    assert_eq!(output.to_bf16_as_f32(), expected);
}

#[test]
fn clip_clamps_negative_i32_values() {
    let x = Owned::i32(&[5], &[-5, -1, 0, 3, 9]);
    let lo = Owned::i32(&[], &[-2]);
    let hi = Owned::i32(&[], &[4]);
    let mut y = Owned::zeros(DataType::Int32, &[5]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
    .unwrap();
    assert_eq!(y.to_i32(), vec![-2, -1, 0, 3, 4]);
}

#[test]
fn clip_honors_absent_integer_bound_slots() {
    let x = Owned::i32(&[5], &[-5, -1, 0, 3, 9]);
    let lo = Owned::i32(&[], &[-2]);
    let hi = Owned::i32(&[], &[4]);

    let mut lower_only = Owned::zeros(DataType::Int32, &[5]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(
        &[x.view(), lo.view(), TensorView::absent(DataType::Int32)],
        &mut [lower_only.view_mut()],
    )
    .unwrap();
    assert_eq!(lower_only.to_i32(), vec![-2, -1, 0, 3, 9]);

    let mut upper_only = Owned::zeros(DataType::Int32, &[5]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(
        &[x.view(), TensorView::absent(DataType::Int32), hi.view()],
        &mut [upper_only.view_mut()],
    )
    .unwrap();
    assert_eq!(upper_only.to_i32(), vec![-5, -1, 0, 3, 4]);
}

#[test]
fn clip_supports_i64_tensor_bounds() {
    let x = Owned::i64(&[5], &[-9, -2, 0, 4, 12]);
    let lo = Owned::i64(&[], &[-3]);
    let hi = Owned::i64(&[], &[5]);
    let mut y = Owned::zeros(DataType::Int64, &[5]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
    .unwrap();
    assert_eq!(y.to_i64(), vec![-3, -2, 0, 4, 5]);
}

#[test]
fn clip_supports_f64_tensor_bounds() {
    let f64_owned = |shape: &[usize], data: &[f64]| Owned {
        bytes: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        shape: shape.to_vec(),
        strides: nxrt_ir::compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides"),
        dtype: DataType::Float64,
    };
    let x = f64_owned(&[5], &[-3.5, -1.0, 0.5, 2.0, 8.5]);
    let lo = f64_owned(&[], &[-2.0]);
    let hi = f64_owned(&[], &[4.0]);
    let mut y = Owned::zeros(DataType::Float64, &[5]);
    ClipKernel {
        min: None,
        max: None,
    }
    .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
    .unwrap();
    let values: Vec<f64> = y
        .bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect();
    assert_eq!(values, vec![-2.0, -1.0, 0.5, 2.0, 4.0]);
}

#[test]
fn argmax_last_tie_negative_axis() {
    let x = Owned::f32(&[2, 3], &[1., 4., 4., 3., 2., 1.]);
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
fn arg_reductions_accept_unaligned_contiguous_f32_logits() {
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::DeviceId;
    let mut storage = [0u64; 4];
    let len = std::mem::size_of_val(&storage);
    // SAFETY: unique byte access to live all-bits-valid u64 storage.
    let bytes = unsafe { std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), len) };
    for (i, value) in [1f32, 4., 4., 5., 0., 0.].iter().enumerate() {
        bytes[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&value.to_le_bytes());
    }
    let input = TensorView::new(
        DevicePtr(bytes.as_ptr().wrapping_add(1).cast()),
        DataType::Float32,
        &[2, 3],
        &[3, 1],
        DeviceId::cpu(),
    );
    assert!(input.is_contiguous());
    assert!(!input.data_ptr::<f32>().is_aligned());
    for (op, name) in [(ArgOp::Max, "ArgMax"), (ArgOp::Min, "ArgMin")] {
        for last in [false, true] {
            let kernel = ArgKernel {
                op,
                axis: -1,
                keepdims: false,
                select_last_index: last,
            };
            let mut output = Owned::zeros(DataType::Int64, &[2]);
            assert!(
                !arg_reduce_contiguous_f32(&kernel, name, &input, &mut output.view_mut()).unwrap()
            );
            kernel.execute(&[input], &mut [output.view_mut()]).unwrap();
            let expected = match (op, last) {
                (ArgOp::Max, false) => [1, 0],
                (ArgOp::Max, true) => [2, 0],
                (ArgOp::Min, false) => [0, 1],
                (ArgOp::Min, true) => [0, 2],
            };
            assert_eq!(output.to_i64(), expected, "{name} last={last}");
        }
    }
}
