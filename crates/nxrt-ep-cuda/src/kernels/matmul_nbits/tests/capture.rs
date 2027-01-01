use super::*;

/// #864 second question: can CUDA graph capture bake a **host-mapped**
/// device pointer into a captured `MatMulNBits` launch and replay it
/// correctly? Capture is a hard gate on the streaming path (`captures > 0`,
/// `fallbacks == 0`, #796); if host-mapped pointers cannot be captured the
/// hybrid's cold path is incompatible with capture. This captures the real
/// decode GEMV reading its weights zero-copy from host memory, replays it,
/// and asserts the replayed output matches an eager host-mapped run.
///
/// `#[ignore]`: needs a live CUDA device. Run solo:
///   cargo test -p nxrt-ep-cuda --features cuda --release \
///     zerocopy_kernel_capture_with_host_mapped_pointer -- --ignored --nocapture --test-threads=1
#[test]
#[ignore]
fn zerocopy_kernel_capture_with_host_mapped_pointer() {
    use cudarc::driver::sys;

    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping capture probe: CUDA runtime unavailable");
        return;
    };
    if runtime.require_nvrtc_half_headers("capture probe").is_err() {
        eprintln!("skipping capture probe: fp16 NVRTC headers unavailable");
        return;
    }
    runtime.bind().unwrap();

    const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 0x02;
    const CU_MEMHOSTREGISTER_READ_ONLY: u32 = 0x08;

    let k = zc_env_usize("ZC_K", 5120);
    let block_size = zc_env_usize("ZC_BLOCK", 32);
    let n = zc_env_usize("ZC_CAPTURE_N", 4608);
    assert!(k.is_multiple_of(block_size));
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;
    let zp_row_bytes = k_blocks.div_ceil(2);
    let packed_bytes = n * k_blocks * blob_size;

    let (activation, packed, scales, zp_packed) = zc_make_inputs(k, n, block_size);

    let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
    let scales_dev = runtime.alloc_raw(scales.len() * 2).unwrap();
    let zp_dev = runtime.alloc_raw(zp_packed.len().max(1)).unwrap();
    let output_dev = runtime.alloc_raw(n * 2).unwrap();

    // SAFETY: each device buffer was sized to its source slice.
    unsafe {
        runtime.htod(as_bytes(&activation), activation_dev).unwrap();
        runtime.htod(as_bytes(&scales), scales_dev).unwrap();
        runtime.htod(&zp_packed, zp_dev).unwrap();
    }

    let host_ptr = packed.as_ptr() as *mut c_void;
    // SAFETY: `packed` outlives the registration and is unregistered below.
    unsafe {
        sys::cuMemHostRegister_v2(
            host_ptr,
            packed_bytes,
            CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READ_ONLY,
        )
        .result()
        .expect("cuMemHostRegister(DEVICEMAP|READ_ONLY)");
    }
    let mut packed_host_dptr: CUdeviceptr = 0;
    // SAFETY: `host_ptr` was just registered with DEVICEMAP.
    unsafe {
        sys::cuMemHostGetDevicePointer_v2(&mut packed_host_dptr, host_ptr, 0)
            .result()
            .expect("cuMemHostGetDevicePointer");
    }

    let kernel = zc_kernel(&runtime, k, n, block_size);

    let a_shape = [1usize, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let s_shape = [n, k_blocks];
    let s_strides = [k_blocks as i64, 1];
    let zp_shape = [n, zp_row_bytes];
    let zp_strides = [zp_row_bytes as i64, 1];
    let y_shape = [1usize, n];
    let y_strides = [n as i64, 1];
    let device = DeviceId::cuda(0);

    let inputs = vec![
        TensorView::new(
            device_ptr(activation_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_host_dptr),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_dev),
            DataType::Float16,
            &s_shape,
            &s_strides,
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
    let mut outputs = [TensorMut::new(
        device_ptr_mut(output_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    )];

    // Eager reference (also compiles the NVRTC module before capture).
    kernel.run(&inputs, &mut outputs, None).unwrap();
    runtime.synchronize().unwrap();
    let mut eager = vec![f16::ZERO; n];
    // SAFETY: `output_dev` holds `n` fp16 values.
    unsafe { runtime.dtoh(as_bytes_mut(&mut eager), output_dev).unwrap() };

    // Clobber the output so a broken replay cannot masquerade as a pass.
    // SAFETY: `output_dev` holds `n` fp16 values.
    unsafe {
        runtime
            .htod(as_bytes(&vec![f16::ONE; n]), output_dev)
            .unwrap()
    };

    let captured = runtime
        .begin_graph_capture(&[&kernel as &dyn Kernel])
        .is_ok();
    let mut replay_match = false;
    if captured {
        kernel.run(&inputs, &mut outputs, None).unwrap();
        match runtime.end_graph_capture() {
            Ok(()) => {
                for _ in 0..4 {
                    runtime.replay_graph().unwrap();
                }
                runtime.synchronize().unwrap();
                let mut got = vec![f16::ZERO; n];
                // SAFETY: `output_dev` holds `n` fp16 values.
                unsafe { runtime.dtoh(as_bytes_mut(&mut got), output_dev).unwrap() };
                replay_match = got
                    .iter()
                    .zip(eager.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                runtime.reset_graph().ok();
                println!(
                    "\n=== #864 capture-with-host-mapped-pointer probe ===\n\
                         capture: SUPPORTED; replay output bit-identical to eager: {}",
                    if replay_match { "YES" } else { "NO" }
                );
            }
            Err(e) => {
                runtime.abort_graph_capture().ok();
                println!(
                    "\n=== #864 capture-with-host-mapped-pointer probe ===\n\
                         capture: end_graph_capture FAILED: {e:?}"
                );
            }
        }
    } else {
        println!(
            "\n=== #864 capture-with-host-mapped-pointer probe ===\n\
                 capture: begin_graph_capture declined (kernel/audit not capturable in this build)"
        );
    }

    // SAFETY: `host_ptr` is still registered and `packed` still alive.
    unsafe {
        sys::cuMemHostUnregister(host_ptr)
            .result()
            .expect("cuMemHostUnregister");
    }
    // SAFETY: each pointer came from this runtime's `alloc_raw`, freed once.
    unsafe {
        runtime.free_raw(activation_dev).unwrap();
        runtime.free_raw(scales_dev).unwrap();
        runtime.free_raw(zp_dev).unwrap();
        runtime.free_raw(output_dev).unwrap();
    }
    drop(packed);

    if captured {
        assert!(
            replay_match,
            "graph replay with a host-mapped weight pointer produced a different result \
                 than the eager host-mapped run"
        );
    }
}

#[test]
fn fp16_down_projection_is_bit_exact_to_staged_kernel() {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping down-projection GEMV parity test: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping down-projection GEMV parity test: fp16 NVRTC headers unavailable");
        return;
    }

    // Prove the specialization matches the general GEMV bit-numerically for
    // the Qwen down shape AND an unrelated non-Qwen tall-skinny shape, so
    // the generalized selection is correct beyond one architecture.
    for (k, n) in [
        (QWEN_DOWN_K, QWEN_DOWN_N),
        (5632usize, 2048usize),
        // K=16384, N=8192 selects the 4-column grid-fill entry on a 132-SM
        // device, so this covers the `_c4` variant bit-exactly too.
        (16_384usize, 8192usize),
    ] {
        assert_eq!(
            select_f16_gemv_variant(k, n, 32, true, false).variant,
            F16GemvVariant::DownProjection,
            "shape K={k}, N={n} must select the down variant under test"
        );
        let block_size = 32usize;
        let k_blocks = k / block_size;
        let blob_size = block_size / 2;

        let activation: Vec<f16> = (0..k)
            .map(|i| f16::from_f32(((i * 17 % 257) as f32 - 128.0) / 128.0))
            .collect();
        let packed: Vec<u8> = (0..n * k_blocks * blob_size)
            .map(|i| ((i * 29 + i / 7 + 13) & 0xff) as u8)
            .collect();
        let scales: Vec<f16> = (0..n * k_blocks)
            .map(|i| f16::from_f32(0.01 + (i % 17) as f32 * 0.0005))
            .collect();

        let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
        let packed_dev = runtime.alloc_raw(packed.len()).unwrap();
        let scales_dev = runtime.alloc_raw(scales.len() * 2).unwrap();
        let staged_output_dev = runtime.alloc_raw(n * 2).unwrap();
        let down_output_dev = runtime.alloc_raw(n * 2).unwrap();
        // SAFETY: device buffers exactly cover their source slices.
        unsafe {
            runtime.htod(as_bytes(&activation), activation_dev).unwrap();
            runtime.htod(&packed, packed_dev).unwrap();
            runtime.htod(as_bytes(&scales), scales_dev).unwrap();
        }

        let device = DeviceId::cuda(0);
        let a_shape = [1usize, k];
        let a_strides = [k as i64, 1];
        let b_shape = [n, k_blocks, blob_size];
        let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
        let scales_shape = [n, k_blocks];
        let scales_strides = [k_blocks as i64, 1];
        let y_shape = [1usize, n];
        let y_strides = [n as i64, 1];
        let activation_view = TensorView::new(
            device_ptr(activation_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        );
        let packed_view = TensorView::new(
            device_ptr(packed_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        );
        let scales_view = TensorView::new(
            device_ptr(scales_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        );
        let mut down_output = TensorMut::new(
            device_ptr_mut(down_output_dev),
            DataType::Float16,
            &y_shape,
            &y_strides,
            device,
        );
        let kernel = MatMulNBitsKernel {
            runtime: runtime.clone(),
            k,
            n,
            bits: 4,
            block_size,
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
        };
        let staged_source = format!("{GEMV_F16_SRC}\n{STAGED_DOWN_REFERENCE_SRC}");
        let staged_function = runtime
            .nvrtc_function(
                "matmul_nbits_gemv_f16_down_staged_reference",
                &staged_source,
                STAGED_DOWN_REFERENCE_ENTRY,
            )
            .unwrap();
        let activation_ptr = cuptr(activation_view.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed_view.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales_view.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr: CUdeviceptr = 0;
        let bias_ptr: CUdeviceptr = 0;
        let staged_output_ptr = staged_output_dev;
        let k_i32 = as_i32("K", k).unwrap();
        let n_i32 = as_i32("N", n).unwrap();
        let block_size_i32 = as_i32("block_size", block_size).unwrap();
        let k_blocks_i32 = as_i32("K block count", k_blocks).unwrap();
        let blob_size_i32 = as_i32("block blob size", blob_size).unwrap();
        let zp_row_bytes_i32 = as_i32("zero-point row byte count", k_blocks.div_ceil(2)).unwrap();
        let scales_fp16_flag = 1i32;
        let bias_post_round_flag = 0i32;
        let mut staged_builder = runtime.stream().launch_builder(&staged_function);
        staged_builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&staged_output_ptr)
            .arg(&k_i32)
            .arg(&n_i32)
            .arg(&block_size_i32)
            .arg(&k_blocks_i32)
            .arg(&blob_size_i32)
            .arg(&zp_row_bytes_i32)
            .arg(&scales_fp16_flag)
            .arg(&bias_post_round_flag);
        // SAFETY: this launches the exact pre-change down-projection entry
        // over the same validated buffers used by the replacement below.
        unsafe {
            staged_builder
                .launch(LaunchConfig {
                    grid_dim: (n.div_ceil(GEMV_F16_DOWN_COLUMNS_PER_BLOCK) as u32, 1, 1),
                    block_dim: (GEMV_F16_DOWN_THREADS, 1, 1),
                    shared_mem_bytes: (k * std::mem::size_of::<f16>()) as u32,
                })
                .unwrap();
        }
        kernel
            .launch_f16_gemv_variant(
                &activation_view,
                &packed_view,
                &scales_view,
                true,
                None,
                None,
                &mut down_output,
                k_blocks,
                blob_size,
                k_blocks.div_ceil(2),
                select_f16_gemv_variant(k, n, block_size, true, false),
            )
            .unwrap();
        runtime.synchronize().unwrap();

        let mut staged = vec![f16::ZERO; n];
        let mut down = vec![f16::ZERO; n];
        // SAFETY: both output allocations hold `n` fp16 values.
        unsafe {
            runtime
                .dtoh(as_bytes_mut(&mut staged), staged_output_dev)
                .unwrap();
            runtime
                .dtoh(as_bytes_mut(&mut down), down_output_dev)
                .unwrap();
            runtime.free_raw(activation_dev).unwrap();
            runtime.free_raw(packed_dev).unwrap();
            runtime.free_raw(scales_dev).unwrap();
            runtime.free_raw(staged_output_dev).unwrap();
            runtime.free_raw(down_output_dev).unwrap();
        }

        assert_eq!(
            as_bytes(&staged),
            as_bytes(&down),
            "register-loaded down projection must be bit-exact to the pre-change staged kernel \
                 at K={k}, N={n}"
        );
    }
}
