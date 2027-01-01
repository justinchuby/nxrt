use super::*;

/// Gate/up SwiGLU MLP fusion parity + capture-safety for the Marlin M>1 path.
/// Drives the real fused op (gate_up_swiglu = true) with the flag off (tiled
/// two-GEMM + SiluMul reference) then on (paired Marlin GEMMs + the identical
/// SiluMul), and asserts the outputs match within the relayout tolerance.
/// Also checks the capture-safety contract on the plain (no-gamma) variant:
/// cold call repacks immutable weights and is NOT capture-safe; a warm
/// replay uses prepared caller scratch and cached weight pins.
pub(super) fn run_marlin_gate_up_parity(
    with_gamma: bool,
    decomposed: bool,
    check_capture: bool,
    split_k: bool,
) {
    let _route = TiledMarlinRoute::select();
    use nxrt_ep_api::ExecutionProvider;
    struct MarlinSettings {
        split_k: Option<std::ffi::OsString>,
        enabled: Option<std::ffi::OsString>,
    }
    impl Drop for MarlinSettings {
        fn drop(&mut self) {
            // SAFETY: these ignored environment probes run serially.
            unsafe {
                for (name, original) in [
                    ("NXRT_MARLIN_SPLITK", &self.split_k),
                    ("NXRT_MARLIN_M_GT_1", &self.enabled),
                ] {
                    match original {
                        Some(value) => std::env::set_var(name, value),
                        None => std::env::remove_var(name),
                    }
                }
            }
        }
    }
    let _settings = MarlinSettings {
        split_k: std::env::var_os("NXRT_MARLIN_SPLITK"),
        enabled: std::env::var_os("NXRT_MARLIN_M_GT_1"),
    };
    // SAFETY: the ignored Marlin probes run with --test-threads=1.
    unsafe {
        std::env::set_var("NXRT_MARLIN_SPLITK", if split_k { "1" } else { "0" });
    }
    let Ok(ep) = crate::CudaExecutionProvider::new_default() else {
        eprintln!("skipping Marlin gate/up parity: CUDA runtime unavailable");
        return;
    };
    let runtime = ep.runtime().clone();
    if runtime
        .require_nvrtc_half_headers("marlin_gate_up")
        .is_err()
        || !marlin_gemm::device_supports_marlin(runtime.capabilities().compute_capability())
    {
        eprintln!("skipping Marlin gate/up parity: headers unavailable or pre-SM80");
        return;
    }

    let m = 16usize;
    let k = 1024usize;
    let n = 256usize;
    let block_size = 32usize;
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;
    let zp_row_bytes = (k_blocks * 4).div_ceil(8);

    let mut state = 0xa5a5_1234_dead_beef_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let mut activation = vec![f16::ZERO; m * k];
    for h in activation.iter_mut() {
        *h = f16::from_f32(next() * 0.5);
    }
    let mut make_weights = |scale: f32| {
        let mut packed = vec![0u8; n * k_blocks * blob_size];
        for byte in packed.iter_mut() {
            *byte = ((next() * 0.5 + 0.5) * 255.0) as u8;
        }
        let mut scales = vec![f16::ZERO; n * k_blocks];
        for h in scales.iter_mut() {
            *h = f16::from_f32(scale * (0.5 + 0.5 * (next() * 0.5 + 0.5)));
        }
        let mut zp = vec![0u8; n * zp_row_bytes];
        for byte in zp.iter_mut() {
            *byte = ((next() * 0.5 + 0.5) * 255.0) as u8;
        }
        (packed, scales, zp)
    };
    // Modest weight magnitudes so silu stays in a well-conditioned range.
    let (packed_gate, scales_gate, zp_gate) = make_weights(0.02);
    let (packed_up, scales_up, zp_up) = make_weights(0.02);
    let mut gamma = vec![f16::ZERO; k];
    for h in gamma.iter_mut() {
        *h = f16::from_f32(0.5 + 0.5 * (next() * 0.5 + 0.5));
    }

    let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
    let packed_gate_dev = runtime.alloc_raw(packed_gate.len()).unwrap();
    let scales_gate_dev = runtime.alloc_raw(scales_gate.len() * 2).unwrap();
    let packed_up_dev = runtime.alloc_raw(packed_up.len()).unwrap();
    let scales_up_dev = runtime.alloc_raw(scales_up.len() * 2).unwrap();
    let zp_gate_dev = runtime.alloc_raw(zp_gate.len()).unwrap();
    let zp_up_dev = runtime.alloc_raw(zp_up.len()).unwrap();
    let gamma_dev = runtime.alloc_raw(gamma.len() * 2).unwrap();
    let output_dev = runtime.alloc_raw(m * n * 2).unwrap();
    // SAFETY: buffers sized to their sources.
    unsafe {
        runtime.htod(as_bytes(&activation), activation_dev).unwrap();
        runtime.htod(&packed_gate, packed_gate_dev).unwrap();
        runtime
            .htod(as_bytes(&scales_gate), scales_gate_dev)
            .unwrap();
        runtime.htod(&packed_up, packed_up_dev).unwrap();
        runtime.htod(as_bytes(&scales_up), scales_up_dev).unwrap();
        runtime.htod(&zp_gate, zp_gate_dev).unwrap();
        runtime.htod(&zp_up, zp_up_dev).unwrap();
        runtime.htod(as_bytes(&gamma), gamma_dev).unwrap();
    }

    let device = DeviceId::cuda(0);
    let a_shape = [m, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let zp_shape = [n, zp_row_bytes];
    let zp_strides = [zp_row_bytes as i64, 1];
    let gamma_shape = [k];
    let gamma_strides = [1i64];
    let y_shape = [m, n];
    let y_strides = [n as i64, 1];

    // [x, W_gate, scales_gate, W_up, scales_up, gamma@5, zp_gate@6, zp_up@7]
    let mut inputs = vec![
        TensorView::new(
            device_ptr(activation_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_gate_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_gate_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        ),
        TensorView::new(
            device_ptr(packed_up_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        ),
        TensorView::new(
            device_ptr(scales_up_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        ),
    ];
    if with_gamma {
        inputs.push(TensorView::new(
            device_ptr(gamma_dev),
            DataType::Float16,
            &gamma_shape,
            &gamma_strides,
            device,
        ));
    } else {
        inputs.push(TensorView::absent(DataType::Float16));
    }
    inputs.push(TensorView::new(
        device_ptr(zp_gate_dev),
        DataType::Uint8,
        &zp_shape,
        &zp_strides,
        device,
    ));
    inputs.push(TensorView::new(
        device_ptr(zp_up_dev),
        DataType::Uint8,
        &zp_shape,
        &zp_strides,
        device,
    ));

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
        gate_up_swiglu: true,
        decomposed_silu: decomposed,
        rmsnorm_prologue: with_gamma,
        rmsnorm_epsilon: 1e-5,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    };

    // SAFETY: serial ignored probe; prepare the upper bound with Marlin enabled.
    unsafe {
        std::env::set_var("NXRT_MARLIN_M_GT_1", "1");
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
    let settlement = owner.managed_settlement_wait().unwrap();
    let workspace = WorkspaceView::new(DevicePtrMut(owner.as_mut_ptr()), owner.len());
    let output = || {
        TensorMut::new(
            device_ptr_mut(output_dev),
            DataType::Float16,
            &y_shape,
            &y_strides,
            device,
        )
    };
    let run = |want_marlin: bool| -> Vec<f16> {
        // SAFETY: serial ignored GPU test; flag toggling is race-free here.
        unsafe {
            if want_marlin {
                std::env::set_var("NXRT_MARLIN_M_GT_1", "1");
            } else {
                // Marlin M>1 is default-ON, so the tiled arm must opt out
                // explicitly; unsetting the variable would select Marlin.
                std::env::set_var("NXRT_MARLIN_M_GT_1", "0");
            }
        }
        let mut outputs = [TensorMut::new(
            device_ptr_mut(output_dev),
            DataType::Float16,
            &y_shape,
            &y_strides,
            device,
        )];
        kernel.run(&inputs, &mut outputs, Some(workspace)).unwrap();
        runtime.synchronize().unwrap();
        let mut got = vec![f16::ZERO; m * n];
        // SAFETY: `output_dev` holds `m * n` fp16 values.
        unsafe {
            runtime.dtoh(as_bytes_mut(&mut got), output_dev).unwrap();
        }
        got
    };

    let tiled = run(false);
    let marlin_cold = run(true);
    let cold_safe = kernel.last_call_capture_safe.load(Ordering::Relaxed);
    let marlin_warm = run(true);
    let warm_safe = kernel.last_call_capture_safe.load(Ordering::Relaxed);
    assert!(
        !cold_safe,
        "cold immutable repack must remain capture-unsafe"
    );
    assert_eq!(
        kernel.device_graph_resources().len(),
        2,
        "only both immutable repacked weights belong to the kernel"
    );
    if check_capture {
        let short =
            WorkspaceView::new(workspace.ptr(), requirement.capacity.minimum() as usize - 1);
        assert!(kernel.run(&inputs, &mut [output()], Some(short)).is_err());
        assert!(!kernel.capture_support().is_supported());
        kernel
            .run(&inputs, &mut [output()], Some(workspace))
            .unwrap();
        runtime.begin_graph_capture(&[&kernel]).unwrap();
        let error = kernel
            .run(&inputs, &mut [output()], Some(workspace))
            .unwrap_err();
        assert!(
            error.to_string().contains("real workspace owner"),
            "{error}"
        );
        runtime.abort_graph_capture().unwrap();
        kernel
            .run(&inputs, &mut [output()], Some(workspace))
            .unwrap();
        let pin = owner.device_graph_resource().unwrap().unwrap();
        runtime
            .begin_graph_capture_with_resources(&[&kernel], vec![pin])
            .unwrap();
        let allocations = runtime.allocation_counts();
        let transfers = runtime.transfer_counts();
        let syncs = runtime.forced_synchronization_count();
        kernel
            .run(&inputs, &mut [output()], Some(workspace))
            .unwrap();
        assert_eq!(runtime.allocation_counts(), allocations);
        assert_eq!(runtime.transfer_counts(), transfers);
        assert_eq!(runtime.forced_synchronization_count(), syncs);
        runtime.end_graph_capture().unwrap();
        // The installed graph, not the original handle or kernel cache,
        // now owns every captured scratch and immutable weight pin.
        ep.deallocate_workspace(owner).unwrap();
        kernel.marlin_repack_cache.release_all();
        assert_ne!(settlement.charged_bytes(), 0);
        for _ in 0..3 {
            runtime.replay_graph().unwrap();
        }
        let mut replayed = vec![f16::ZERO; m * n];
        unsafe {
            runtime
                .dtoh(as_bytes_mut(&mut replayed), output_dev)
                .unwrap();
        }
        assert_eq!(replayed, marlin_warm);
        runtime.reset_graph().unwrap();
    } else {
        ep.deallocate_workspace(owner).unwrap();
    }
    assert_eq!(
        settlement.wait(std::time::Duration::from_secs(30)),
        nxrt_memory_governor::AllocationSettlementStatus::Released
    );
    // SAFETY: every pointer came from this runtime's alloc_raw, freed once.
    unsafe {
        runtime.free_raw(activation_dev).unwrap();
        runtime.free_raw(packed_gate_dev).unwrap();
        runtime.free_raw(scales_gate_dev).unwrap();
        runtime.free_raw(packed_up_dev).unwrap();
        runtime.free_raw(scales_up_dev).unwrap();
        runtime.free_raw(zp_gate_dev).unwrap();
        runtime.free_raw(zp_up_dev).unwrap();
        runtime.free_raw(gamma_dev).unwrap();
        runtime.free_raw(output_dev).unwrap();
    }

    let mut worst_abs = 0.0f32;
    let mut max_out = 0.0f32;
    for (mv, tv) in marlin_warm.iter().zip(tiled.iter()) {
        let mf = mv.to_f32();
        let tf = tv.to_f32();
        assert!(mf.is_finite(), "Marlin gate/up output must be finite");
        worst_abs = worst_abs.max((mf - tf).abs());
        max_out = max_out.max(tf.abs());
    }
    let tol = 3e-2 * max_out.max(1e-3);
    eprintln!(
        "Marlin gate/up parity (gamma={with_gamma}, decomposed={decomposed}): \
             worst_abs={worst_abs:.5}, max_out={max_out:.5}, tol={tol:.5}, \
             cold_safe={cold_safe}, warm_safe={warm_safe}"
    );
    assert!(
        worst_abs <= tol,
        "Marlin gate/up output diverges from tiled: worst_abs={worst_abs} > tol={tol}"
    );
    assert_eq!(
        marlin_cold, marlin_warm,
        "warm gate/up Marlin replay must be byte-identical to the cold run"
    );
    if check_capture {
        assert!(warm_safe, "warm gate/up call must remain capture-safe");
    }
}
