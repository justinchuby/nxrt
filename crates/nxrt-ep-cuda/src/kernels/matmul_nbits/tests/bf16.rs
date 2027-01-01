use super::*;

/// The block-32 split-K decode GEMV narrows its fp16 epilogue straight into
/// the caller's bf16 tensor instead of writing an fp16 staging buffer that
/// `run_bf16` would then cast. That must be bit-identical to the staged
/// route, because greedy decoding is only stable if every token is.
///
/// The reference here is deliberately the staged route itself: run the fp16
/// GEMV into an fp16 buffer, then `cast_half` it to bf16. That is exactly
/// what the direct store replaces, and it is why the kernel rounds
/// fp32 -> fp16 -> bf16 rather than fp32 -> bf16.
///
/// The counter assertion is load-bearing. Without it a routing change that
/// silently fell back to staging would still compare equal, and this test
/// would pass while covering nothing.
#[test]
fn bf16_direct_store_matches_staged_cast_bit_for_bit() {
    use half::bf16;

    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping MatMulNBits bf16 direct-store test: CUDA runtime unavailable");
        return;
    };

    // Shaped to select `matmul_nbits_gemv_f16_scales_f16_zp_splitk`: block
    // 32, fp16-family scales, per-block zero points, K a multiple of 256,
    // and both dimensions past the small-shape (64-thread) path. K is at
    // the gate's measured split-K depth (see `ZP_SPLITK_BANDWIDTH_MIN_K`)
    // so the routing this test exists to cover is actually taken; the
    // counter assertion below fails loudly if that ever stops being true.
    let k = ZP_SPLITK_BANDWIDTH_MIN_K;
    let n = 2048usize;
    let block_size = 32usize;
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;

    let mut state = 0x51ed_2701_c0ff_ee11u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let activation_bf16: Vec<bf16> = (0..k).map(|_| bf16::from_f32(next())).collect();
    let packed: Vec<u8> = (0..n * k_blocks * blob_size)
        .map(|_| next().to_bits() as u8)
        .collect();
    let scales_bf16: Vec<bf16> = (0..n * k_blocks)
        .map(|_| bf16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
        .collect();
    let zero_points: Vec<u8> = (0..n * k_blocks.div_ceil(2))
        .map(|_| ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();

    let device = DeviceId::cuda(0);
    let a_shape = [1usize, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let zp_shape = [n, k_blocks.div_ceil(2)];
    let zp_strides = [k_blocks.div_ceil(2) as i64, 1];
    let y_shape = [1usize, n];
    let y_strides = [n as i64, 1];

    let act_dev = runtime.alloc_raw(activation_bf16.len() * 2).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime.alloc_raw(scales_bf16.len() * 2).unwrap();
    let zp_dev = runtime.alloc_raw(zero_points.len()).unwrap();
    let out_dev = runtime.alloc_raw(n * 2).unwrap();
    let act_f16_dev = runtime.alloc_raw(k * 2).unwrap();
    let scales_f16_dev = runtime.alloc_raw(scales_bf16.len() * 2).unwrap();
    let ref_f16_dev = runtime.alloc_raw(n * 2).unwrap();
    let ref_bf16_dev = runtime.alloc_raw(n * 2).unwrap();
    // SAFETY: device buffers exactly cover their source slices.
    unsafe {
        runtime.htod(as_bytes(&activation_bf16), act_dev).unwrap();
        runtime.htod(&packed, packed_dev).unwrap();
        runtime.htod(as_bytes(&scales_bf16), scales_dev).unwrap();
        runtime.htod(&zero_points, zp_dev).unwrap();
    }

    let kernel = MatMulNBitsKernel {
        runtime: runtime.clone(),
        k,
        n,
        bits: 4,
        block_size,
        accuracy_level: 0,

        round_affine_weights: false,
        marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
        constant_inputs: [true; 8],
        interleaved_weight: arc_swap::ArcSwapOption::empty(),
        fold_bias_post_round: false,
        gate_up_swiglu: false,
        decomposed_silu: false,
        rmsnorm_prologue: false,
        rmsnorm_epsilon: 1e-5,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    };

    let bf16_inputs = vec![
        TensorView::new(
            device_ptr(act_dev),
            DataType::BFloat16,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_dev),
            DataType::BFloat16,
            &scales_shape,
            &scales_strides,
            device,
        ),
        TensorView::new(
            device_ptr(zp_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        ),
    ];

    let before = BF16_DIRECT_OUT_STORES.with(|count| count.get());
    let mut got_out = [TensorMut::new(
        device_ptr_mut(out_dev),
        DataType::BFloat16,
        &y_shape,
        &y_strides,
        device,
    )];
    run_with_prepared_workspace(&kernel, &bf16_inputs, &mut got_out).unwrap();
    runtime.synchronize().unwrap();
    let direct_stores = BF16_DIRECT_OUT_STORES.with(|count| count.get()) - before;

    // Reference: the staged route this replaces.
    super::super::super::cast::launch_cast_raw(
        &runtime,
        cuptr(act_dev as *const c_void),
        DataType::BFloat16,
        act_f16_dev,
        DataType::Float16,
        k,
    )
    .unwrap();
    super::super::super::cast::launch_cast_raw(
        &runtime,
        cuptr(scales_dev as *const c_void),
        DataType::BFloat16,
        scales_f16_dev,
        DataType::Float16,
        scales_bf16.len(),
    )
    .unwrap();
    let ref_inputs = vec![
        TensorView::new(
            device_ptr(act_f16_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_f16_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        ),
        TensorView::new(
            device_ptr(zp_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        ),
    ];
    let mut ref_f16 = [TensorMut::new(
        device_ptr_mut(ref_f16_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    )];
    run_with_prepared_workspace(&kernel, &ref_inputs, &mut ref_f16).unwrap();
    super::super::super::cast::launch_cast_raw(
        &runtime,
        ref_f16_dev,
        DataType::Float16,
        ref_bf16_dev,
        DataType::BFloat16,
        n,
    )
    .unwrap();
    runtime.synchronize().unwrap();

    let mut got = vec![bf16::ZERO; n];
    let mut want = vec![bf16::ZERO; n];
    // SAFETY: each host buffer matches its device source.
    unsafe {
        runtime.dtoh(as_bytes_mut(&mut got), out_dev).unwrap();
        runtime.dtoh(as_bytes_mut(&mut want), ref_bf16_dev).unwrap();
        for buffer in [
            act_dev,
            packed_dev,
            scales_dev,
            zp_dev,
            out_dev,
            act_f16_dev,
            scales_f16_dev,
            ref_f16_dev,
            ref_bf16_dev,
        ] {
            runtime.free_raw(buffer).unwrap();
        }
    }

    assert_eq!(
        direct_stores, 1,
        "the bf16 run did not take the direct-store path, so this test would \
             compare the staged route against itself"
    );
    for index in 0..n {
        assert_eq!(
            got[index].to_bits(),
            want[index].to_bits(),
            "direct bf16 store diverged from the staged cast at column {index}"
        );
    }
}

/// Regression guard for the small-batch loop. For
/// `1 < m <= DECODE_GEMV_LOOP_MAX_M`, `run_f16` launches one single-row
/// GEMV per row, and row 0 starts exactly at the staging pointer. An offer
/// keyed on the pointer alone therefore let row 0 claim the whole bf16
/// output, wrote only row 0's columns, and skipped the narrowing cast --
/// leaving rows 1.. stale. The single-row parity test could not see this,
/// and it was visible end to end as a diverging first sampled token.
///
/// The offer now also carries the element count it covers, so a launch that
/// writes one row of a multi-row output cannot accept it.
#[test]
fn bf16_direct_store_declines_the_small_batch_row_loop() {
    use half::bf16;

    let Some((_provider, runtime)) = runtime() else {
        eprintln!(
            "skipping MatMulNBits bf16 small-batch direct-store test: CUDA runtime unavailable"
        );
        return;
    };
    let m = 2usize;
    let k = 2048usize;
    let n = 2048usize;
    let block_size = 32usize;
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;

    let mut state = 0x7c0f_fee5_1234_9876u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let activation_bf16: Vec<bf16> = (0..m * k).map(|_| bf16::from_f32(next())).collect();
    let packed: Vec<u8> = (0..n * k_blocks * blob_size)
        .map(|_| next().to_bits() as u8)
        .collect();
    let scales_bf16: Vec<bf16> = (0..n * k_blocks)
        .map(|_| bf16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
        .collect();
    let zero_points: Vec<u8> = (0..n * k_blocks.div_ceil(2))
        .map(|_| ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();

    let device = DeviceId::cuda(0);
    let a_shape = [m, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let zp_shape = [n, k_blocks.div_ceil(2)];
    let zp_strides = [k_blocks.div_ceil(2) as i64, 1];
    let y_shape = [m, n];
    let y_strides = [n as i64, 1];

    let act_dev = runtime.alloc_raw(activation_bf16.len() * 2).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime.alloc_raw(scales_bf16.len() * 2).unwrap();
    let zp_dev = runtime.alloc_raw(zero_points.len()).unwrap();
    let out_dev = runtime.alloc_raw(m * n * 2).unwrap();
    let act_f16_dev = runtime.alloc_raw(m * k * 2).unwrap();
    let scales_f16_dev = runtime.alloc_raw(scales_bf16.len() * 2).unwrap();
    let ref_f16_dev = runtime.alloc_raw(m * n * 2).unwrap();
    let ref_bf16_dev = runtime.alloc_raw(m * n * 2).unwrap();
    // SAFETY: device buffers exactly cover their source slices.
    unsafe {
        runtime.htod(as_bytes(&activation_bf16), act_dev).unwrap();
        runtime.htod(&packed, packed_dev).unwrap();
        runtime.htod(as_bytes(&scales_bf16), scales_dev).unwrap();
        runtime.htod(&zero_points, zp_dev).unwrap();
    }

    let kernel = MatMulNBitsKernel {
        runtime: runtime.clone(),
        k,
        n,
        bits: 4,
        block_size,
        accuracy_level: 0,

        round_affine_weights: false,
        marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
        constant_inputs: [true; 8],
        interleaved_weight: arc_swap::ArcSwapOption::empty(),
        fold_bias_post_round: false,
        gate_up_swiglu: false,
        decomposed_silu: false,
        rmsnorm_prologue: false,
        rmsnorm_epsilon: 1e-5,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    };

    let bf16_inputs = vec![
        TensorView::new(
            device_ptr(act_dev),
            DataType::BFloat16,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_dev),
            DataType::BFloat16,
            &scales_shape,
            &scales_strides,
            device,
        ),
        TensorView::new(
            device_ptr(zp_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        ),
    ];

    let before = BF16_DIRECT_OUT_STORES.with(|count| count.get());
    let mut got_out = [TensorMut::new(
        device_ptr_mut(out_dev),
        DataType::BFloat16,
        &y_shape,
        &y_strides,
        device,
    )];
    run_with_prepared_workspace(&kernel, &bf16_inputs, &mut got_out).unwrap();
    runtime.synchronize().unwrap();
    let direct_stores = BF16_DIRECT_OUT_STORES.with(|count| count.get()) - before;

    super::super::super::cast::launch_cast_raw(
        &runtime,
        cuptr(act_dev as *const c_void),
        DataType::BFloat16,
        act_f16_dev,
        DataType::Float16,
        m * k,
    )
    .unwrap();
    super::super::super::cast::launch_cast_raw(
        &runtime,
        cuptr(scales_dev as *const c_void),
        DataType::BFloat16,
        scales_f16_dev,
        DataType::Float16,
        scales_bf16.len(),
    )
    .unwrap();
    let ref_inputs = vec![
        TensorView::new(
            device_ptr(act_f16_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_f16_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        ),
        TensorView::new(
            device_ptr(zp_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        ),
    ];
    let mut ref_f16 = [TensorMut::new(
        device_ptr_mut(ref_f16_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    )];
    run_with_prepared_workspace(&kernel, &ref_inputs, &mut ref_f16).unwrap();
    super::super::super::cast::launch_cast_raw(
        &runtime,
        ref_f16_dev,
        DataType::Float16,
        ref_bf16_dev,
        DataType::BFloat16,
        m * n,
    )
    .unwrap();
    runtime.synchronize().unwrap();

    let mut got = vec![bf16::ZERO; m * n];
    let mut want = vec![bf16::ZERO; m * n];
    // SAFETY: each host buffer matches its device source.
    unsafe {
        runtime.dtoh(as_bytes_mut(&mut got), out_dev).unwrap();
        runtime.dtoh(as_bytes_mut(&mut want), ref_bf16_dev).unwrap();
        for buffer in [
            act_dev,
            packed_dev,
            scales_dev,
            zp_dev,
            out_dev,
            act_f16_dev,
            scales_f16_dev,
            ref_f16_dev,
            ref_bf16_dev,
        ] {
            runtime.free_raw(buffer).unwrap();
        }
    }

    assert_eq!(
        direct_stores, 0,
        "a per-row launch accepted the whole-output direct-store offer; rows \
             past the first would be left stale"
    );
    for index in 0..m * n {
        assert_eq!(
            got[index].to_bits(),
            want[index].to_bits(),
            "small-batch bf16 output diverged at row {}, column {}",
            index / n,
            index % n
        );
    }
}

/// The BFloat16 activation path caches its Float16-staged **constant** scales
/// across calls (see [`Bf16ConstCache`]) instead of re-casting them every
/// step. This must stay bit-identical to inline per-call staging: converting
/// BFloat16 -> Float16 yields the same bits whether done once or repeatedly,
/// and the tuned fp16 GEMV then reads identical scales. This test runs the
/// bf16 path twice (cache miss, then cache hit) and compares it, bit for bit,
/// to a reference that stages every bf16 input to Float16 inline.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
#[test]
fn bf16_scale_cache_is_bit_exact_to_inline_staging() {
    use half::bf16;

    let (_provider, runtime) = runtime().expect("BF16 scale-cache parity requires a CUDA runtime");

    let k = 256usize;
    let n = 64usize;
    let block_size = 32usize;
    let k_blocks = k / block_size;
    let blob_size = block_size / 2; // int4: two weights per byte

    let mut state = 0x0bad_c0de_dead_beefu64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let activation_bf16: Vec<bf16> = (0..k).map(|_| bf16::from_f32(next())).collect();
    let packed: Vec<u8> = (0..n * k_blocks * blob_size)
        .map(|_| next().to_bits() as u8)
        .collect();
    let scales_bf16: Vec<bf16> = (0..n * k_blocks)
        .map(|_| bf16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
        .collect();
    let zero_points: Vec<u8> = (0..n * k_blocks.div_ceil(2))
        .map(|_| ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();

    let device = DeviceId::cuda(0);
    let a_shape = [1usize, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let zp_shape = [n, k_blocks.div_ceil(2)];
    let zp_strides = [k_blocks.div_ceil(2) as i64, 1];
    let y_shape = [1usize, n];
    let y_strides = [n as i64, 1];

    let act_dev = runtime.alloc_raw(activation_bf16.len() * 2).unwrap();
    let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
    let scales_dev = runtime.alloc_raw(scales_bf16.len() * 2).unwrap();
    let zp_dev = runtime.alloc_raw(zero_points.len()).unwrap();
    let out1_dev = runtime.alloc_raw(n * 2).unwrap();
    let out2_dev = runtime.alloc_raw(n * 2).unwrap();
    // SAFETY: device buffers exactly cover their source slices.
    unsafe {
        runtime.htod(as_bytes(&activation_bf16), act_dev).unwrap();
        runtime.htod(&packed, packed_dev).unwrap();
        runtime.htod(as_bytes(&scales_bf16), scales_dev).unwrap();
        runtime.htod(&zero_points, zp_dev).unwrap();
    }

    let inputs = vec![
        TensorView::new(
            device_ptr(act_dev),
            DataType::BFloat16,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_dev),
            DataType::BFloat16,
            &scales_shape,
            &scales_strides,
            device,
        ),
        TensorView::new(
            device_ptr(zp_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        ),
    ];

    let kernel = MatMulNBitsKernel {
        runtime: runtime.clone(),
        k,
        n,
        bits: 4,
        block_size,
        accuracy_level: 0,

        round_affine_weights: false,
        marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
        constant_inputs: [true; 8],
        interleaved_weight: arc_swap::ArcSwapOption::empty(),
        fold_bias_post_round: false,
        gate_up_swiglu: false,
        decomposed_silu: false,
        rmsnorm_prologue: false,
        rmsnorm_epsilon: 1e-5,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    };

    let mut out1 = [TensorMut::new(
        device_ptr_mut(out1_dev),
        DataType::BFloat16,
        &y_shape,
        &y_strides,
        device,
    )];
    run_with_prepared_workspace(&kernel, &inputs, &mut out1).unwrap();
    let mut out2 = [TensorMut::new(
        device_ptr_mut(out2_dev),
        DataType::BFloat16,
        &y_shape,
        &y_strides,
        device,
    )];
    run_with_prepared_workspace(&kernel, &inputs, &mut out2).unwrap();
    runtime.synchronize().unwrap();

    // Reference: stage every bf16 input to Float16 inline (no cache) and run
    // the fp16 GEMV directly, then narrow to BFloat16 exactly as run_bf16 does.
    let act_f16_dev = runtime.alloc_raw(k * 2).unwrap();
    let scales_f16_dev = runtime.alloc_raw(scales_bf16.len() * 2).unwrap();
    let ref_f16_dev = runtime.alloc_raw(n * 2).unwrap();
    let ref_bf16_dev = runtime.alloc_raw(n * 2).unwrap();
    super::super::super::cast::launch_cast_raw(
        &runtime,
        cuptr(act_dev as *const c_void),
        DataType::BFloat16,
        act_f16_dev,
        DataType::Float16,
        k,
    )
    .unwrap();
    super::super::super::cast::launch_cast_raw(
        &runtime,
        cuptr(scales_dev as *const c_void),
        DataType::BFloat16,
        scales_f16_dev,
        DataType::Float16,
        scales_bf16.len(),
    )
    .unwrap();
    let ref_inputs = vec![
        TensorView::new(
            device_ptr(act_f16_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_f16_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        ),
        TensorView::new(
            device_ptr(zp_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        ),
    ];
    let mut ref_f16 = [TensorMut::new(
        device_ptr_mut(ref_f16_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    )];
    run_with_prepared_workspace(&kernel, &ref_inputs, &mut ref_f16).unwrap();
    super::super::super::cast::launch_cast_raw(
        &runtime,
        ref_f16_dev,
        DataType::Float16,
        ref_bf16_dev,
        DataType::BFloat16,
        n,
    )
    .unwrap();
    runtime.synchronize().unwrap();

    let mut got1 = vec![bf16::ZERO; n];
    let mut got2 = vec![bf16::ZERO; n];
    let mut want = vec![bf16::ZERO; n];
    // SAFETY: each host buffer matches its device source.
    unsafe {
        runtime.dtoh(as_bytes_mut(&mut got1), out1_dev).unwrap();
        runtime.dtoh(as_bytes_mut(&mut got2), out2_dev).unwrap();
        runtime.dtoh(as_bytes_mut(&mut want), ref_bf16_dev).unwrap();
        for buffer in [
            act_dev,
            packed_dev,
            scales_dev,
            zp_dev,
            out1_dev,
            out2_dev,
            act_f16_dev,
            scales_f16_dev,
            ref_f16_dev,
            ref_bf16_dev,
        ] {
            runtime.free_raw(buffer).unwrap();
        }
    }

    for index in 0..n {
        assert_eq!(
            got1[index].to_bits(),
            got2[index].to_bits(),
            "cached bf16 scale path is non-deterministic across steps at column {index}"
        );
        assert_eq!(
            got1[index].to_bits(),
            want[index].to_bits(),
            "cached bf16 scale path diverged from inline staging at column {index}"
        );
    }
}

/// Same-pointer mutation must be observed for ordinary scales and either
/// member of a gate/up pair when only its sibling is immutable.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests"
)]
#[test]
fn bf16_scale_updates_same_address_for_dynamic_and_mixed_constant_pairs() {
    use half::bf16;
    use nxrt_ep_api::ExecutionProvider;
    let ep = crate::CudaExecutionProvider::new_default()
        .expect("dynamic BF16 scales regression requires a CUDA provider");
    let runtime = ep.runtime().clone();
    runtime
        .require_nvrtc_half_headers("dynamic BF16 scales regression")
        .unwrap();
    let (k, n, block_size) = (256usize, 8usize, 32usize);
    let blocks = k / block_size;
    let activation = vec![bf16::ONE; k];
    // q=9 with implicit zero-point 8 produces one per weight.
    let packed = vec![0x99u8; n * blocks * block_size / 2];
    let scales = vec![bf16::from_f32(0.25); n * blocks];
    let updated_scales = vec![bf16::from_f32(0.5); n * blocks];
    let a_dev = runtime.alloc_raw(k * 2).unwrap();
    let b_dev = runtime.alloc_raw(packed.len()).unwrap();
    let gate_scale_dev = runtime.alloc_raw(scales.len() * 2).unwrap();
    let up_scale_dev = runtime.alloc_raw(scales.len() * 2).unwrap();
    let y_dev = runtime.alloc_raw(n * 2).unwrap();
    let device = DeviceId::cuda(0);
    let a_shape = [1, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, blocks, block_size / 2];
    let b_strides = [(blocks * block_size / 2) as i64, (block_size / 2) as i64, 1];
    let scale_shape = [n, blocks];
    let scale_strides = [blocks as i64, 1];
    let y_shape = [1, n];
    let y_strides = [n as i64, 1];
    // SAFETY: buffers cover the full typed host slices.
    unsafe {
        runtime.htod(as_bytes(&activation), a_dev).unwrap();
        runtime.htod(&packed, b_dev).unwrap();
    }
    for (fused, dynamic_slot) in [(false, 2), (true, 2), (true, 4)] {
        unsafe {
            runtime.htod(as_bytes(&scales), gate_scale_dev).unwrap();
            runtime.htod(as_bytes(&scales), up_scale_dev).unwrap();
        }
        let mut kernel = MatMulNBitsKernel {
            runtime: runtime.clone(),
            k,
            n,
            bits: 4,
            block_size,
            accuracy_level: 0,

            round_affine_weights: false,
            marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
            constant_inputs: [false; 8],
            interleaved_weight: arc_swap::ArcSwapOption::empty(),
            fold_bias_post_round: false,
            gate_up_swiglu: fused,
            decomposed_silu: false,
            rmsnorm_prologue: false,
            rmsnorm_epsilon: 1e-5,
            last_call_capture_safe: AtomicBool::new(false),
            bf16_const_cache: Bf16ConstCache::default(),
        };
        if fused {
            let mut constants = [false; 8];
            constants[if dynamic_slot == 2 { 4 } else { 2 }] = true;
            kernel.set_constant_inputs(&constants);
        }
        let mut inputs = vec![
            TensorView::new(
                device_ptr(a_dev),
                DataType::BFloat16,
                &a_shape,
                &a_strides,
                device,
            ),
            TensorView::new(
                device_ptr(b_dev),
                DataType::Uint8,
                &b_shape,
                &b_strides,
                device,
            ),
            TensorView::new(
                device_ptr(gate_scale_dev),
                DataType::BFloat16,
                &scale_shape,
                &scale_strides,
                device,
            ),
        ];
        if fused {
            inputs.extend([
                TensorView::new(
                    device_ptr(b_dev),
                    DataType::Uint8,
                    &b_shape,
                    &b_strides,
                    device,
                ),
                TensorView::new(
                    device_ptr(up_scale_dev),
                    DataType::BFloat16,
                    &scale_shape,
                    &scale_strides,
                    device,
                ),
            ]);
        }
        let metadata = inputs
            .iter()
            .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
            .collect::<Vec<_>>();
        let requirement = kernel.workspace_requirement_for(&metadata).unwrap();
        let mut owner = ep
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact((requirement.capacity.minimum() as usize) as u64),
                requirement.alignment,
                requirement.role(),
            )
            .unwrap();
        let workspace = WorkspaceView::new(DevicePtrMut(owner.as_mut_ptr()), owner.len());
        let scale_address = if dynamic_slot == 2 {
            gate_scale_dev
        } else {
            up_scale_dev
        };
        for (iteration, expected) in if fused {
            [4096.0, 8192.0]
        } else {
            [64.0, 128.0]
        }
        .into_iter()
        .enumerate()
        {
            if iteration == 1 {
                // Same allocation and shape; only the mutable operand's contents change.
                unsafe {
                    runtime
                        .htod(as_bytes(&updated_scales), scale_address)
                        .unwrap();
                }
            }
            let mut output = [TensorMut::new(
                device_ptr_mut(y_dev),
                DataType::BFloat16,
                &y_shape,
                &y_strides,
                device,
            )];
            kernel.run(&inputs, &mut output, Some(workspace)).unwrap();
            runtime.synchronize().unwrap();
            let mut got = vec![bf16::ZERO; n];
            unsafe {
                runtime.dtoh(as_bytes_mut(&mut got), y_dev).unwrap();
            }
            for value in got {
                assert_eq!(
                    value,
                    bf16::from_f32(expected),
                    "fused={fused}, dynamic_slot={dynamic_slot}, iteration={iteration}"
                );
            }
            assert_eq!(
                kernel
                    .bf16_const_cache
                    .current
                    .load()
                    .as_ref()
                    .map_or(0, |entry| entry.signature.len()),
                usize::from(fused)
            );
            assert_eq!(
                kernel.device_graph_resources().len(),
                usize::from(fused),
                "only actual immutable cache owners belong to kernel resources"
            );
        }
        let mut output = [TensorMut::new(
            device_ptr_mut(y_dev),
            DataType::BFloat16,
            &y_shape,
            &y_strides,
            device,
        )];
        runtime.begin_graph_capture(&[&kernel]).unwrap();
        let missing_pin = kernel
            .run(&inputs, &mut output, Some(workspace))
            .unwrap_err();
        assert!(
            missing_pin.to_string().contains("workspace"),
            "{missing_pin}"
        );
        runtime.abort_graph_capture().unwrap();
        runtime.reset_graph().unwrap();
        kernel.run(&inputs, &mut output, Some(workspace)).unwrap();
        runtime.stream().synchronize().unwrap();
        let pin = owner
            .device_graph_resource()
            .unwrap()
            .expect("governed workspace must expose a real pin");
        runtime
            .begin_graph_capture_with_resources(&[&kernel], vec![pin])
            .unwrap();
        let before = runtime.allocation_counts();
        kernel.run(&inputs, &mut output, Some(workspace)).unwrap();
        let after = runtime.allocation_counts();
        assert_eq!(
            (before.allocations, before.frees),
            (after.allocations, after.frees),
            "warm BF16 capture must not allocate or free private staging"
        );
        runtime.end_graph_capture().unwrap();
        for (values, expected) in [
            (&scales, if fused { 4096.0 } else { 64.0 }),
            (&updated_scales, if fused { 8192.0 } else { 128.0 }),
        ] {
            unsafe {
                runtime.htod(as_bytes(values), scale_address).unwrap();
            }
            runtime.replay_graph().unwrap();
            runtime.stream().synchronize().unwrap();
            let mut got = vec![bf16::ZERO; n];
            unsafe {
                runtime.dtoh(as_bytes_mut(&mut got), y_dev).unwrap();
            }
            assert!(
                got.iter().all(|value| *value == bf16::from_f32(expected)),
                "capture replay failed to refresh dynamic scales, fused={fused}, slot={dynamic_slot}"
            );
        }
        runtime.reset_graph().unwrap();
        ep.deallocate_workspace(owner).unwrap();
    }
    // SAFETY: every launch above completed; each allocation is retired once.
    unsafe {
        for pointer in [a_dev, b_dev, gate_scale_dev, up_scale_dev, y_dev] {
            runtime.free_raw(pointer).unwrap();
        }
    }
}

/// Achieved-bandwidth probe for the int4 decode GEMV, swept over the REAL
/// projection shapes of the 30B model this repo is tuned against.
///
/// # Why this exists
///
/// Issue #1574 established that decode reaches only ~20% of the A100 weight
/// -bandwidth roofline and that the INT4 GEMVs run at 18-26% of HBM peak.
/// Confirming that took a four-step nsys ritual per data point — profile at
/// 32 tokens, profile at 96, export both to sqlite, subtract to strip the
/// load/prefill fixed costs — and every step had a way to silently produce a
/// wrong answer (see the nsys notes in `measurement-discipline`). That is far
/// too slow and too failure-prone a loop to iterate a kernel against.
///
/// This probe collapses it: it drives the SAME dispatch the model decodes
/// with (`MatMulNBitsKernel::run`), at the same shapes, and reports the
/// number the kernel work is actually bounded by — achieved read bandwidth.
/// There is no graph capture, no prefill, and no load phase to subtract, so
/// the reading needs no differencing to be meaningful.
///
/// # The shapes are not invented
///
/// They are every distinct `MatMulNBits` shape in the model's decoder graph,
/// with the exact per-token call counts, so the weighted total is the whole
/// token's GEMV cost rather than a microbenchmark of one favourable case.
/// The counts sum to 416 nodes/token, which is exactly the per-token
/// `matmul_nbits` launch count observed under nsys — that agreement is what
/// makes the extrapolated tok/s below a fair prediction rather than a guess.
///
/// # Reading the output
///
/// The headline is the last line: decode tok/s implied by GEMV time ALONE.
/// It is an UPPER BOUND on end-to-end decode — attention, norms, sampling and
/// launch gaps are all excluded — so the gap between it and a real
/// `profile_native` run is the non-GEMV budget, and the gap between it and
/// the bandwidth roofline is what a better GEMV can still recover.
///
/// Percent-of-peak is quoted against `A100_SXM4_80GB_PEAK_GBPS`. On any other
/// device the GB/s column is still correct and the percentage is not; adjust
/// the constant rather than trusting the ratio.
///
/// # Two things this probe got wrong, and now controls for
///
/// The first version of it reported the k/v projection at 28 GB/s and led to
/// a filed issue about a starved GQA grid. Both the number and the issue were
/// artifacts:
///
/// 1. **Host dispatch inside the timing window.** Bracketing a single
///    `run()` between two events measures the host as well as the kernel,
///    and `run()` costs ~24 us. That is larger than several of these kernels.
///    The timed region is now a captured CUDA graph, which is also what
///    production decode replays. k/v went from 23.9 us to 4.6 us -- the
///    "pathology" was five sixths measurement overhead. The host cost is
///    still reported, in its own column, because it is the real ceiling for
///    any path that is not captured.
/// 2. **An unramped clock.** An idle A100 in this box sits at 210 MHz
///    against a 1410 MHz maximum with persistence mode off, and a short probe
///    reports whatever partial ramp it caught. This cost 17% on the widest
///    shape, and which way it biased an A/B depended on whether a neighbour
///    happened to be using an adjacent GPU. The sweep is now preceded by a
///    ramp that runs until the timing stops improving AND at least 8 s of
///    continuous work has elapsed, and it re-measures the first shape at the
///    end to prove the device did not drift underneath the comparison.
///
/// The general lesson, which applies to the next probe as much as this one:
/// an absolute number from a microbenchmark is worth nothing until something
/// independent agrees with it. Here the check is that per-shape times must be
/// ordered by bytes moved. When k/v (1 MB) appeared SLOWER than q (16 MB),
/// that was the signal -- and it pointed at the probe, not the kernel.
#[test]
#[ignore = "perf microbench; requires a dedicated idle SM80+ CUDA device"]
fn decode_gemv_achieved_bandwidth_by_projection_shape() {
    use cudarc::driver::result::event;
    use cudarc::driver::sys;
    use cudarc::driver::sys::CUdeviceptr;

    /// Datasheet HBM2e peak of the box this was written against. Only the
    /// percent-of-peak column depends on it.
    const A100_SXM4_80GB_PEAK_GBPS: f64 = 2039.0;
    /// `(K, N, calls_per_token, label)` — every distinct decoder GEMV shape.
    const SHAPES: [(usize, usize, usize, &str); 6] = [
        (6656, 19968, 104, "gate/up"),
        (19968, 6656, 52, "down"),
        (6656, 4096, 104, "q"),
        (4096, 6656, 52, "o"),
        (6656, 202048, 1, "lm_head"),
        (6656, 256, 104, "k/v (GQA)"),
    ];
    const BLOCK: usize = 32;

    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping GEMV bandwidth probe: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("gemv bandwidth probe")
        .is_err()
    {
        eprintln!("skipping GEMV bandwidth probe: fp16 NVRTC headers unavailable");
        return;
    }
    runtime.bind().unwrap();
    let reps = zc_env_usize("GEMV_PROBE_REPS", 15).max(5);

    /// Everything one shape needs to be launched repeatedly. Device buffers
    /// are allocated once and reused so the ramp below is not paying for
    /// allocation, and so all shapes are resident while any is measured.
    struct ShapeBench {
        kernel: MatMulNBitsKernel,
        label: &'static str,
        k: usize,
        n: usize,
        calls: usize,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
        activation_dev: CUdeviceptr,
        packed_dev: CUdeviceptr,
        scales_dev: CUdeviceptr,
        zp_dev: CUdeviceptr,
        output_dev: CUdeviceptr,
        /// Weights + scales + zero points. The fp16 activation (2*K bytes)
        /// and the fp16 output (2*N) are three orders of magnitude smaller at
        /// these shapes and are left out so the number is unambiguously
        /// weight traffic.
        bytes: f64,
    }

    impl ShapeBench {
        fn launch(&self) {
            let a_shape = [1usize, self.k];
            let a_strides = [self.k as i64, 1];
            let b_shape = [self.n, self.k_blocks, self.blob_size];
            let b_strides = [
                (self.k_blocks * self.blob_size) as i64,
                self.blob_size as i64,
                1,
            ];
            let scales_shape = [self.n, self.k_blocks];
            let scales_strides = [self.k_blocks as i64, 1];
            let zp_shape = [self.n, self.zp_row_bytes];
            let zp_strides = [self.zp_row_bytes as i64, 1];
            let y_shape = [1usize, self.n];
            let y_strides = [self.n as i64, 1];
            let device = DeviceId::cuda(0);
            let inputs = vec![
                TensorView::new(
                    device_ptr(self.activation_dev),
                    DataType::Float16,
                    &a_shape,
                    &a_strides,
                    device,
                ),
                TensorView::new(
                    device_ptr(self.packed_dev),
                    DataType::Uint8,
                    &b_shape,
                    &b_strides,
                    device,
                ),
                TensorView::new(
                    device_ptr(self.scales_dev),
                    DataType::Float16,
                    &scales_shape,
                    &scales_strides,
                    device,
                ),
                TensorView::new(
                    device_ptr(self.zp_dev),
                    DataType::Uint8,
                    &zp_shape,
                    &zp_strides,
                    device,
                ),
            ];
            let mut outputs = [TensorMut::new(
                device_ptr_mut(self.output_dev),
                DataType::Float16,
                &y_shape,
                &y_strides,
                device,
            )];
            self.kernel.run(&inputs, &mut outputs, None).unwrap();
        }

        /// Median GPU milliseconds per launch, plus the host milliseconds
        /// spent enqueueing one.
        ///
        /// The two are separated on purpose, and the separation is the whole
        /// reason this helper is not three lines long. Bracketing ONE launch
        /// between two events measures neither: `cuEventRecord` timestamps
        /// the stream, so a start event, a host-side `run()` and an end event
        /// enclose the host dispatch as well as the kernel, and `run()` is
        /// not cheap -- it re-reads tuning env vars, re-derives the launch
        /// geometry and re-looks-up the NVRTC entry on every call. Measured
        /// that way the k/v projection appeared to spend 35 us moving 1 MB,
        /// which is 30 GB/s and absurd; almost all of it was the host.
        ///
        /// So enqueue `BATCH` launches between the events. The host runs
        /// ahead of the stream, consecutive kernels execute back to back, and
        /// the elapsed time divided by `BATCH` is the kernel. This is also
        /// what production decode sees, because CUDA graph replay removes the
        /// per-launch host work entirely.
        ///
        /// The host cost is still worth knowing -- it is the ceiling a
        /// non-captured path would hit -- so it is timed separately, by
        /// wall-clocking the enqueue loop before any synchronisation.
        fn median_ms(&self, reps: usize) -> (f64, f64) {
            const BATCH: usize = 32;
            let runtime = &self.kernel.runtime;

            // Host cost first, on the uncaptured path, because that is the
            // path whose host cost is interesting.
            let mut host = Vec::with_capacity(reps);
            for _ in 0..reps {
                let enqueue_begin = std::time::Instant::now();
                for _ in 0..BATCH {
                    self.launch();
                }
                host.push(enqueue_begin.elapsed().as_secs_f64() * 1e3 / BATCH as f64);
                runtime.synchronize().unwrap();
            }
            host.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let host_ms = host[host.len() / 2];

            // Capture the batch into a graph so the timed loop contains no
            // host work at all. Without this the cheapest shapes cannot be
            // measured: the k/v projection's kernel and its `run()` dispatch
            // are both about 24 us, so the stream starves and the events
            // report the host, not the GPU.
            let captured = runtime.reset_graph().is_ok()
                && runtime.begin_graph_capture(&[&self.kernel]).is_ok()
                && {
                    for _ in 0..BATCH {
                        self.launch();
                    }
                    runtime.end_graph_capture().is_ok()
                };
            if !captured {
                runtime.abort_graph_capture().ok();
            }

            let mut gpu = Vec::with_capacity(reps);
            for _ in 0..reps {
                let start = event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).unwrap();
                let end = event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).unwrap();
                // SAFETY: both events belong to this context and bracket the
                // batch on the same stream the kernel enqueues to.
                unsafe {
                    event::record(start, runtime.stream_ptr()).unwrap();
                    if captured {
                        runtime.replay_graph().unwrap();
                    } else {
                        for _ in 0..BATCH {
                            self.launch();
                        }
                    }
                    event::record(end, runtime.stream_ptr()).unwrap();
                    event::synchronize(end).unwrap();
                    gpu.push(event::elapsed(start, end).unwrap() as f64 / BATCH as f64);
                    event::destroy(start).ok();
                    event::destroy(end).ok();
                }
            }
            runtime.reset_graph().ok();
            gpu.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (gpu[gpu.len() / 2], host_ms)
        }
    }

    let mut benches = Vec::new();
    for (k, n, calls, label) in SHAPES {
        let k_blocks = k / BLOCK;
        let blob_size = BLOCK / 2;
        let zp_row_bytes = k_blocks.div_ceil(2);

        // Bandwidth does not depend on the VALUES, only on the traffic, so
        // fill with a cheap deterministic pattern instead of paying for a
        // realistic quantization (this keeps lm_head, at 672 MB of packed
        // weights, from dominating the probe's own runtime).
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_byte = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        };
        let packed: Vec<u8> = (0..n * k_blocks * blob_size).map(|_| next_byte()).collect();
        let zp: Vec<u8> = (0..n * zp_row_bytes).map(|_| next_byte()).collect();
        let scales: Vec<f16> = (0..n * k_blocks).map(|_| f16::from_f32(0.02)).collect();
        let activation: Vec<f16> = (0..k).map(|_| f16::from_f32(0.01)).collect();

        let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
        let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
        let scales_dev = runtime.alloc_raw(scales.len() * 2).unwrap();
        let zp_dev = runtime.alloc_raw(zp.len()).unwrap();
        let output_dev = runtime.alloc_raw(n * 2).unwrap();
        // SAFETY: every device buffer was sized from the slice it receives.
        unsafe {
            runtime.htod(as_bytes(&activation), activation_dev).unwrap();
            runtime.htod(&packed, packed_dev).unwrap();
            runtime.htod(as_bytes(&scales), scales_dev).unwrap();
            runtime.htod(&zp, zp_dev).unwrap();
        }

        let bench = ShapeBench {
            kernel: MatMulNBitsKernel {
                runtime: runtime.clone(),
                k,
                n,
                bits: 4,
                block_size: BLOCK,
                accuracy_level: 4,

                round_affine_weights: false,
                marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
                constant_inputs: [true; 8],
                interleaved_weight: arc_swap::ArcSwapOption::empty(),
                fold_bias_post_round: false,
                gate_up_swiglu: false,
                decomposed_silu: false,
                rmsnorm_prologue: false,
                rmsnorm_epsilon: 1e-5,
                last_call_capture_safe: AtomicBool::new(false),
                bf16_const_cache: Bf16ConstCache::default(),
            },
            label,
            k,
            n,
            calls,
            k_blocks,
            blob_size,
            zp_row_bytes,
            activation_dev,
            packed_dev,
            scales_dev,
            zp_dev,
            output_dev,
            bytes: (n * k_blocks * blob_size + n * k_blocks * 2 + n * zp_row_bytes) as f64,
        };
        // First call also compiles the NVRTC module; never time it.
        bench.launch();
        runtime.synchronize().unwrap();
        benches.push(bench);
    }

    // Bring the SM clock up BEFORE measuring anything. An idle A100 in this
    // box sits at 210 MHz against a 1410 MHz maximum and persistence mode is
    // off, so a probe that starts timing immediately reports whatever partial
    // ramp it happened to catch. That is not a small effect: the same code on
    // the same device measured 816 GB/s on a GPU another tenant had left warm
    // and 586 GB/s on an idle one -- a 1.4x swing with nothing changed. Any
    // A/B run across two such states is pure noise, and the direction of the
    // noise is set by which of the box's eight GPUs a neighbour is using.
    //
    // Rather than trust a fixed sleep, ramp until the timing itself stops
    // improving: that is the observable the clock actually controls, so it
    // needs no NVML and no privileges. `ramp` is deliberately the widest
    // shape so the device is loaded the way decode loads it.
    let ramp = &benches[0];
    let ramp_start = std::time::Instant::now();
    let ramp_deadline = ramp_start + std::time::Duration::from_secs(30);
    let mut previous = f64::INFINITY;
    let mut ramp_trace = Vec::new();
    loop {
        let (now, _) = ramp.median_ms(5);
        ramp_trace.push(now * 1000.0);
        let settled = now > previous * 0.985;
        previous = now;
        // Convergence alone is not enough: two short readings agree long
        // before the clock is done climbing. A first attempt at this loop
        // stopped at "107 -> 107 us" and the very same shape then measured
        // 90 us at the end of the sweep -- a 16% drift the ramp had declared
        // settled. So also demand a floor on how long the device has been
        // kept busy, which is what the clock actually responds to.
        if settled && ramp_start.elapsed() >= std::time::Duration::from_secs(8) {
            break;
        }
        if std::time::Instant::now() >= ramp_deadline {
            eprintln!(
                "WARNING: clock had not settled after 30 s of ramping; \
                     absolute numbers below are not comparable across runs"
            );
            break;
        }
    }
    let ramp_best = ramp_trace.iter().cloned().fold(f64::INFINITY, f64::min);
    println!(
        "clock ramp on {}: {:.0} -> {:.0} us over {} readings in {:.1} s \
             (best {:.0} us, {:.0}% off the first)",
        ramp.label,
        ramp_trace[0],
        ramp_trace[ramp_trace.len() - 1],
        ramp_trace.len(),
        ramp_start.elapsed().as_secs_f64(),
        ramp_best,
        100.0 * (ramp_trace[0] - ramp_best) / ramp_trace[0]
    );

    let mut total_ms_per_token = 0.0f64;
    let mut total_bytes_per_token = 0.0f64;
    println!(
        "{:<10} {:>7} {:>7} {:>6} {:>10} {:>9} {:>7} {:>9} {:>7} {:>9}",
        "shape", "K", "N", "calls", "median_us", "MB/call", "GB/s", "%peak", "ms/tok", "host_us"
    );

    let (first_before, _) = benches[0].median_ms(reps);
    let mut total_host_ms_per_token = 0.0f64;
    for bench in &benches {
        let (median_ms, host_ms) = bench.median_ms(reps);
        total_host_ms_per_token += host_ms * bench.calls as f64;
        let gbps = bench.bytes / (median_ms * 1e-3) / 1e9;
        let ms_tok = median_ms * bench.calls as f64;
        total_ms_per_token += ms_tok;
        total_bytes_per_token += bench.bytes * bench.calls as f64;
        println!(
            "{:<10} {:>7} {:>7} {:>6} {:>10.1} {:>9.2} {:>7.0} {:>8.1}% {:>7.2} {:>9.1}",
            bench.label,
            bench.k,
            bench.n,
            bench.calls,
            median_ms * 1000.0,
            bench.bytes / 1e6,
            gbps,
            100.0 * gbps / A100_SXM4_80GB_PEAK_GBPS,
            ms_tok,
            host_ms * 1000.0
        );
    }

    // Re-read the first shape last. If the device drifted (clock throttle, a
    // neighbour starting work) the sweep above compared shapes measured under
    // different conditions, and the per-shape ranking is not trustworthy.
    let (first_after, _) = benches[0].median_ms(reps);
    let drift = (first_after - first_before).abs() / first_before;
    if drift > 0.03 {
        eprintln!(
            "WARNING: {} drifted {:.1}% across the sweep ({:.1} -> {:.1} us); \
                 the device was not stable and these rows are not comparable",
            benches[0].label,
            100.0 * drift,
            first_before * 1000.0,
            first_after * 1000.0
        );
    } else {
        println!("\ndevice stable across sweep: {:.1}% drift", 100.0 * drift);
    }

    for bench in &benches {
        // SAFETY: every pointer came from `alloc_raw` above and is freed once.
        unsafe {
            runtime.free_raw(bench.activation_dev).ok();
            runtime.free_raw(bench.packed_dev).ok();
            runtime.free_raw(bench.scales_dev).ok();
            runtime.free_raw(bench.zp_dev).ok();
            runtime.free_raw(bench.output_dev).ok();
        }
    }

    let aggregate_gbps = total_bytes_per_token / (total_ms_per_token * 1e-3) / 1e9;
    let implied_tps = 1000.0 / total_ms_per_token;
    let roofline_tps = A100_SXM4_80GB_PEAK_GBPS * 1e9 / total_bytes_per_token;
    println!(
        "\nweight traffic {:.2} GB/token, GEMV time {:.2} ms/token\n\
             aggregate achieved bandwidth {:.0} GB/s ({:.1}% of peak)\n\
             decode ceiling from GEMV alone: {:.1} tok/s (bandwidth roofline {:.1} tok/s)\n\
             host dispatch for the same launches: {:.2} ms/token \
             (uncaptured ceiling {:.1} tok/s)",
        total_bytes_per_token / 1e9,
        total_ms_per_token,
        aggregate_gbps,
        100.0 * aggregate_gbps / A100_SXM4_80GB_PEAK_GBPS,
        implied_tps,
        roofline_tps,
        total_host_ms_per_token,
        1000.0 / total_host_ms_per_token
    );
    assert!(
        implied_tps.is_finite() && implied_tps > 0.0,
        "GEMV bandwidth probe produced no usable timing"
    );
}
