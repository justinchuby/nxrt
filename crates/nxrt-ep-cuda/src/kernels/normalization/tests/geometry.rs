use super::*;

#[test]
fn private_residual_rmsnorm_sizes_outputs_at_each_batch() {
    let dtype = DataType::BFloat16;
    let scale = TensorMetadata::new(DataType::Float32, &[16], true);
    for batch in [1, 7] {
        let shape = [batch, 3, 16];
        let inputs = [
            TensorMetadata::new(dtype, &shape, true),
            TensorMetadata::new(dtype, &shape, true),
            scale,
        ];
        assert_eq!(
            private_skip_rmsnorm_output_shapes(&inputs).unwrap(),
            vec![
                shape.to_vec(),
                vec![batch, 3],
                vec![batch, 3],
                shape.to_vec()
            ],
        );
    }
    let inputs = [
        TensorMetadata::new(dtype, &[2, 3, 16], true),
        TensorMetadata::new(dtype, &[1, 3, 16], true),
        scale,
    ];
    assert!(private_skip_rmsnorm_output_shapes(&inputs).is_err());
}

#[test]
fn skip_metadata_preserves_dimensions_and_right_aligned_broadcast_strides() {
    assert_eq!(
        skip_broadcast_metadata(&[1, 2, 4], &[2, 1])
            .expect("fixture shape has representable contiguous strides"),
        [1, 2, 4, 0, 1, 0]
    );
    assert_eq!(
        skip_broadcast_metadata(&[2, 1, 4], &[1, 4])
            .expect("fixture shape has representable contiguous strides"),
        [2, 1, 4, 0, 0, 1]
    );
    assert_eq!(
        skip_broadcast_metadata(&[2, 3], &[])
            .expect("fixture shape has representable contiguous strides"),
        [2, 3, 0, 0]
    );
}

#[test]
fn skip_layer_norm_optional_outputs_ignore_absent_storage_dtypes() {
    let tensor_shape = [2usize, 4];
    let tensor_strides = [4i64, 1];
    let stat_shape = [2usize];
    let stat_strides = [1i64];
    let mut output = [0u8; 16];
    let mut mean = [0u8; 4];
    let mut invstd_scratch = [0u8; 8];
    let mut sum_scratch = [0u8; 16];
    let mut outputs = [
        TensorMut::new(
            DevicePtrMut(output.as_mut_ptr().cast()),
            DataType::Float16,
            &tensor_shape,
            &tensor_strides,
            DeviceId::cpu(),
        ),
        TensorMut::new(
            DevicePtrMut(mean.as_mut_ptr().cast()),
            DataType::Float16,
            &stat_shape,
            &stat_strides,
            DeviceId::cpu(),
        ),
        TensorMut::new(
            DevicePtrMut(invstd_scratch.as_mut_ptr().cast()),
            DataType::Float32,
            &stat_shape,
            &stat_strides,
            DeviceId::cpu(),
        )
        .mark_absent(),
        TensorMut::new(
            DevicePtrMut(sum_scratch.as_mut_ptr().cast()),
            DataType::Float16,
            &tensor_shape,
            &tensor_strides,
            DeviceId::cpu(),
        )
        .mark_absent(),
    ];

    let (mean_ptr, invstd_ptr, stat_dtype) =
        optional_stat_ptrs_typed("SkipLayerNormalization", &mut outputs, 2, DataType::Float16)
            .expect("an absent Float32 statistic must not conflict with a present f16 statistic");
    assert_ne!(mean_ptr, 0);
    assert_eq!(invstd_ptr, 0);
    assert_eq!(stat_dtype, DataType::Float16);
    assert_eq!(
        optional_sum_ptr_typed(
            "SkipLayerNormalization",
            &mut outputs,
            tensor_shape.iter().product(),
            DataType::Float16,
        )
        .expect("an absent residual-sum slot must not expose scratch storage"),
        0
    );
}

#[test]
fn sources_expose_their_entry_points() {
    assert!(LAYERNORM_SRC.contains("layernorm_f32"));
    assert!(LAYERNORM_SRC.contains("layernorm_f16"));
    assert!(LAYERNORM_SRC.contains("layernorm_bf16"));
    assert!(RMSNORM_SRC.contains("rmsnorm_f32"));
    assert!(RMSNORM_SRC.contains("rmsnorm_f16"));
    assert!(RMSNORM_SRC.contains("rmsnorm_bf16"));
    assert!(SKIP_LAYERNORM_SRC.contains("skip_layernorm"));
    assert!(SKIP_LAYERNORM_SRC.contains("__half"));
    assert!(SKIP_LAYERNORM_SRC.contains("__nv_bfloat16"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f32"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_bf16"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f32_dense"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f16"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f16_warp_half4"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f16_block_half4"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f16_block_half4_warp"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f32_warp"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f32_dense_warp"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_bf16_warp"));
    assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_warp_tail"));
}

#[test]
fn norm_dispatch_preserves_existing_entries_and_adds_bf16() {
    assert_eq!(layernorm_entry(DataType::Float16), "layernorm_f16");
    assert_eq!(layernorm_entry(DataType::Float32), "layernorm_f32");
    assert_eq!(layernorm_entry(DataType::BFloat16), "layernorm_bf16");
    assert_eq!(rmsnorm_entry(DataType::Float16), "rmsnorm_f16");
    assert_eq!(rmsnorm_entry(DataType::Float32), "rmsnorm_f32");
    assert_eq!(rmsnorm_entry(DataType::BFloat16), "rmsnorm_bf16");
}

#[test]
fn norm_block_width_respects_shape_and_device_limit() {
    assert_eq!(preferred_norm_block_threads(3584, 1024), 256);
    assert_eq!(preferred_norm_block_threads(96, 1024), 128);
    assert_eq!(preferred_norm_block_threads(3584, 128), 128);
    assert_eq!(preferred_norm_block_threads(17, 1024), 32);
}

#[test]
fn norm_block_widens_only_when_the_grid_cannot_fill_the_device() {
    // Decode: one group, so 107 of an A100's 108 SMs sit idle no matter how
    // the block is sized. Spend the row on threads instead of leaving a
    // 6656-wide reduction at 26 elements per thread.
    assert_eq!(norm_block_threads(6656, 1, 108, 1024), 1024);
    // Prefill: the grid already covers the device, so widening would only
    // trade block parallelism for thread parallelism. Stay where we were.
    assert_eq!(norm_block_threads(6656, 108, 108, 1024), NORM_BLOCK);
    assert_eq!(norm_block_threads(6656, 4096, 108, 1024), NORM_BLOCK);
    // Exactly one block per SM is already "full": the boundary is inclusive
    // on the non-widening side.
    assert_eq!(norm_block_threads(6656, 107, 108, 1024), 1024);
}

#[test]
fn norm_block_never_exceeds_what_the_shape_or_the_device_can_use() {
    // A narrow row cannot use more threads than it has elements, starved or
    // not: qk-norm at head_dim 128 stays at 128 even with 107 idle SMs.
    assert_eq!(norm_block_threads(128, 32, 108, 1024), 128);
    assert_eq!(norm_block_threads(17, 1, 108, 1024), 32);
    // A device that refuses 1024-thread blocks caps the widening.
    assert_eq!(norm_block_threads(6656, 1, 108, 512), 512);
    // Non-power-of-two device limits round down, since the block tree halves.
    assert_eq!(norm_block_threads(6656, 1, 108, 768), 512);
    // A device reporting no SM count must not divide by zero or widen wildly.
    assert_eq!(norm_block_threads(6656, 1, 0, 1024), NORM_BLOCK);
}

#[test]
fn warp_shuffle_skip_rmsnorm_matches_shared_tree_for_hidden_and_tail_sizes() {
    for hidden in [896, 1024, 2048, 4096, 5120] {
        let (residual, gamma) = skip_rmsnorm_residuals(hidden);
        let previous = previous_shared_tree_skip_rmsnorm(&residual, &gamma);
        let warp = half4_warp_skip_rmsnorm(&residual, &gamma);
        let max_error = previous
            .iter()
            .zip(&warp)
            .map(|(previous, warp)| (previous.to_f32() - warp.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_error <= 2.0e-3,
            "hidden={hidden} shared-tree/warp max fp16 error {max_error}"
        );
    }

    let hidden = 900;
    let (residual, gamma) = skip_rmsnorm_residuals(hidden);
    let previous = previous_shared_tree_skip_rmsnorm(&residual, &gamma);
    let generic = generic_warp_shuffle_skip_rmsnorm(&residual, &gamma);
    let max_error = previous
        .iter()
        .zip(&generic)
        .map(|(previous, generic)| (previous.to_f32() - generic.to_f32()).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_error <= 2.0e-3,
        "hidden={hidden} shared-tree/generic max fp16 error {max_error}"
    );
}

#[test]
fn fp16_skip_rmsnorm_warp_selection_is_structural() {
    for hidden in [128, 256, 512, 896, 1024, 2048, 4096, 5120] {
        let selection = select_skip_rmsnorm_variant(true, true, hidden, false, true);
        assert_eq!(
            selection.variant,
            SkipRmsnormVariant::F16WarpHalf4,
            "hidden={hidden}: {}",
            selection.reason
        );
        assert!(selection.reason.contains("hidden%128==0"));
    }

    let tail = select_skip_rmsnorm_variant(true, true, 900, false, true);
    assert_eq!(tail.variant, SkipRmsnormVariant::F16Generic);
    assert!(tail.reason.contains("hidden%128==0"));
}

#[test]
fn generalized_half4_warp_is_bit_identical_for_hidden_896() {
    let (residual, gamma) = skip_rmsnorm_residuals(896);
    let residual: [f16; 896] = residual.try_into().unwrap();
    let gamma: [f16; 896] = gamma.try_into().unwrap();
    let fixed = fixed_seven_half4_warp_skip_rmsnorm(&residual, &gamma);
    let generalized = half4_warp_skip_rmsnorm(&residual, &gamma);
    assert_eq!(
        fixed
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        generalized
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn fp32_dense_skip_rmsnorm_matches_reference_and_optional_outputs() {
    let Ok(ep) = CudaExecutionProvider::new(0) else {
        eprintln!("skipping fp32 dense skip RMSNorm test: CUDA unavailable");
        return;
    };
    let hidden = 3584usize;
    let shape = [1, hidden];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let gamma_shape = [hidden];
    let gamma_strides = compute_contiguous_strides(&gamma_shape)
        .expect("fixture shape has representable contiguous strides");
    let stat_shape = [1usize];
    let stat_strides = [1i64];
    let input = (0..hidden)
        .map(|index| ((index * 37 % 101) as f32 - 50.0) / 31.0)
        .collect::<Vec<_>>();
    let skip = (0..hidden)
        .map(|index| ((index * 17 % 67) as f32 - 33.0) / 47.0)
        .collect::<Vec<_>>();
    let gamma = (0..hidden)
        .map(|index| 0.75 + (index * 13 % 41) as f32 / 64.0)
        .collect::<Vec<_>>();
    let residual = input
        .iter()
        .zip(&skip)
        .map(|(input, skip)| input + skip)
        .collect::<Vec<_>>();
    let sum_squares = residual.iter().fold(0.0f64, |sum, value| {
        sum + f64::from(*value) * f64::from(*value)
    });
    let inverse_standard_deviation = (sum_squares / hidden as f64 + 1e-5f64).sqrt().recip() as f32;

    let allocate = |elements: usize| {
        ep.allocate(elements * std::mem::size_of::<f32>(), 256)
            .unwrap()
    };
    let input_buffer = allocate(hidden);
    let skip_buffer = allocate(hidden);
    let gamma_buffer = allocate(hidden);
    let mut output_buffer = allocate(hidden);
    let mut mean_buffer = allocate(1);
    let mut inverse_standard_deviation_buffer = allocate(1);
    let mut sum_buffer = allocate(hidden);
    let runtime = ep.runtime();
    unsafe {
        runtime
            .htod(f32_bytes(&input), cuptr(input_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(f32_bytes(&skip), cuptr(skip_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(f32_bytes(&gamma), cuptr(gamma_buffer.as_ptr()))
            .unwrap();
    }
    let inputs = [
        TensorView::new(
            DevicePtr(input_buffer.as_ptr()),
            DataType::Float32,
            &shape,
            &strides,
            ep.device_id(),
        ),
        TensorView::new(
            DevicePtr(skip_buffer.as_ptr()),
            DataType::Float32,
            &shape,
            &strides,
            ep.device_id(),
        ),
        TensorView::new(
            DevicePtr(gamma_buffer.as_ptr()),
            DataType::Float32,
            &gamma_shape,
            &gamma_strides,
            ep.device_id(),
        ),
    ];
    let mut outputs = [
        TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::Float32,
            &shape,
            &strides,
            ep.device_id(),
        ),
        TensorMut::new(
            DevicePtrMut(mean_buffer.as_mut_ptr()),
            DataType::Float32,
            &stat_shape,
            &stat_strides,
            ep.device_id(),
        ),
        TensorMut::new(
            DevicePtrMut(inverse_standard_deviation_buffer.as_mut_ptr()),
            DataType::Float32,
            &stat_shape,
            &stat_strides,
            ep.device_id(),
        ),
        TensorMut::new(
            DevicePtrMut(sum_buffer.as_mut_ptr()),
            DataType::Float32,
            &shape,
            &strides,
            ep.device_id(),
        ),
    ];
    let kernel = SkipSimplifiedLayerNormKernel {
        epsilon: 1e-5,
        runtime: runtime.clone(),
        metadata: Mutex::new(SkipBroadcastMetadataCache::new(runtime.clone())),
        private_rewrite: false,
        native_bf16_available: runtime
            .require_nvrtc_half_headers("SkipSimplifiedLayerNormalization")
            .is_ok(),
        last_call_capture_safe: AtomicBool::new(false),
    };
    kernel.run(&inputs, &mut outputs, None).unwrap();
    runtime.synchronize().unwrap();

    let mut output = vec![0.0f32; hidden];
    let mut mean = [f32::NAN];
    let mut got_inverse_standard_deviation = [f32::NAN];
    let mut sum = vec![0.0f32; hidden];
    unsafe {
        runtime
            .dtoh(f32_bytes_mut(&mut output), cuptr(output_buffer.as_ptr()))
            .unwrap();
        runtime
            .dtoh(f32_bytes_mut(&mut mean), cuptr(mean_buffer.as_ptr()))
            .unwrap();
        runtime
            .dtoh(
                f32_bytes_mut(&mut got_inverse_standard_deviation),
                cuptr(inverse_standard_deviation_buffer.as_ptr()),
            )
            .unwrap();
        runtime
            .dtoh(f32_bytes_mut(&mut sum), cuptr(sum_buffer.as_ptr()))
            .unwrap();
    }
    assert_eq!(mean[0], 0.0);
    assert_eq!(sum, residual);
    assert!((got_inverse_standard_deviation[0] - inverse_standard_deviation).abs() < 2e-6);
    for index in 0..hidden {
        let reference = residual[index] * inverse_standard_deviation * gamma[index];
        assert!(
            (output[index] - reference).abs() < 2e-5,
            "output mismatch at {index}: {} vs {reference}",
            output[index]
        );
    }
    for buffer in [
        input_buffer,
        skip_buffer,
        gamma_buffer,
        output_buffer,
        mean_buffer,
        inverse_standard_deviation_buffer,
        sum_buffer,
    ] {
        ep.deallocate(buffer).unwrap();
    }
}
