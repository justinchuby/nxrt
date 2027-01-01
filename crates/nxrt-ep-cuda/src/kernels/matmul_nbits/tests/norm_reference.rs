use super::*;

pub(super) fn run_fused_gate_up_swiglu_rmsnorm_parity(gamma_dtype: DataType, explicit_zp: bool) {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping gate/up SwiGLU RMS-norm parity test: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping gate/up SwiGLU RMS-norm parity test: fp16 NVRTC headers unavailable");
        return;
    }

    let epsilon = 1e-5f32;
    // (M, K=hidden, N=intermediate); hidden % 128 == 0 for the warp_half4
    // reduction. Decode is the capture-safe fused kernel; M=5 prefill routes
    // through the normalize-into-scratch path.
    for (m, k, n) in [
        (1usize, 896usize, 2432usize),
        (1, 3584, 4864),
        (5, 896, 2432),
    ] {
        let block_size = 32usize;
        let k_blocks = k / block_size;
        let blob_size = block_size / 2;

        let mut state = 0xf00d_1ceb_00da_5555u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        let pack = |next: &mut dyn FnMut() -> f32| -> Vec<u8> {
            let mut quant = vec![0u8; n * k];
            for value in quant.iter_mut() {
                *value = ((next() * 0.5 + 0.5) * 15.0).round().clamp(0.0, 15.0) as u8;
            }
            let mut packed = vec![0u8; n * k_blocks * blob_size];
            for col in 0..n {
                for block in 0..k_blocks {
                    for pair in 0..blob_size {
                        let low = quant[col * k + block * block_size + pair * 2] & 15;
                        let high = quant[col * k + block * block_size + pair * 2 + 1] & 15;
                        packed[(col * k_blocks + block) * blob_size + pair] = low | (high << 4);
                    }
                }
            }
            packed
        };

        let activation: Vec<f16> = (0..m * k).map(|_| f16::from_f32(next())).collect();
        let packed_gate = pack(&mut next);
        let scales_gate: Vec<f16> = (0..n * k_blocks)
            .map(|_| f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
            .collect();
        let packed_up = pack(&mut next);
        let scales_up: Vec<f16> = (0..n * k_blocks)
            .map(|_| f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
            .collect();

        // Optional asymmetric zero points, nibble-packed [n, zp_row_bytes]
        // exactly as `int4_block_zero_point` reads them. Symmetric weights
        // use the implicit zp == 8 and carry no zero-point input.
        let zp_row_bytes = k_blocks.div_ceil(2);
        let pack_zp = |next: &mut dyn FnMut() -> f32| -> Vec<u8> {
            let mut zp = vec![0u8; n * zp_row_bytes];
            for col in 0..n {
                for block in 0..k_blocks {
                    let nibble =
                        (((next() * 0.5 + 0.5) * 15.0).round().clamp(0.0, 15.0) as u8) & 15;
                    let byte = &mut zp[col * zp_row_bytes + (block >> 1)];
                    if block & 1 == 1 {
                        *byte = (*byte & 0x0f) | (nibble << 4);
                    } else {
                        *byte = (*byte & 0xf0) | nibble;
                    }
                }
            }
            zp
        };
        let zp_gate = pack_zp(&mut next);
        let zp_up = pack_zp(&mut next);
        let gamma_is_f32 = gamma_dtype == DataType::Float32;
        let gamma_f32: Vec<f32> = (0..k).map(|_| 0.5 + 0.5 * (next() * 0.5 + 0.5)).collect();
        let gamma_bytes: Vec<u8> = if gamma_is_f32 {
            gamma_f32.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            gamma_f32
                .iter()
                .flat_map(|v| f16::from_f32(*v).to_le_bytes())
                .collect()
        };

        let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
        let packed_gate_dev = runtime.alloc_raw(packed_gate.len()).unwrap();
        let scales_gate_dev = runtime.alloc_raw(scales_gate.len() * 2).unwrap();
        let packed_up_dev = runtime.alloc_raw(packed_up.len()).unwrap();
        let scales_up_dev = runtime.alloc_raw(scales_up.len() * 2).unwrap();
        let gamma_dev = runtime.alloc_raw(gamma_bytes.len()).unwrap();
        let zp_gate_dev = runtime.alloc_raw(zp_gate.len()).unwrap();
        let zp_up_dev = runtime.alloc_raw(zp_up.len()).unwrap();
        let normalized_dev = runtime.alloc_raw(m * k * 2).unwrap();
        let output_elements = m * n;
        let ref_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
        let fused_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
        // SAFETY: device buffers exactly cover their source slices.
        unsafe {
            runtime.htod(as_bytes(&activation), activation_dev).unwrap();
            runtime.htod(&packed_gate, packed_gate_dev).unwrap();
            runtime
                .htod(as_bytes(&scales_gate), scales_gate_dev)
                .unwrap();
            runtime.htod(&packed_up, packed_up_dev).unwrap();
            runtime.htod(as_bytes(&scales_up), scales_up_dev).unwrap();
            runtime.htod(&gamma_bytes, gamma_dev).unwrap();
            if explicit_zp {
                runtime.htod(&zp_gate, zp_gate_dev).unwrap();
                runtime.htod(&zp_up, zp_up_dev).unwrap();
            }
        }

        let device = DeviceId::cuda(0);
        let a_shape = [m, k];
        let a_strides = [k as i64, 1];
        let b_shape = [n, k_blocks, blob_size];
        let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
        let scales_shape = [n, k_blocks];
        let scales_strides = [k_blocks as i64, 1];
        let gamma_shape = [k];
        let gamma_strides = [1i64];
        let y_shape = [m, n];
        let y_strides = [n as i64, 1];

        let activation_view = TensorView::new(
            device_ptr(activation_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        );
        let _normalized_view = TensorView::new(
            device_ptr(normalized_dev),
            DataType::Float16,
            &a_shape,
            &a_strides,
            device,
        );
        let packed_gate_view = TensorView::new(
            device_ptr(packed_gate_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        );
        let scales_gate_view = TensorView::new(
            device_ptr(scales_gate_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        );
        let packed_up_view = TensorView::new(
            device_ptr(packed_up_dev),
            DataType::Uint8,
            &b_shape,
            &b_strides,
            device,
        );
        let scales_up_view = TensorView::new(
            device_ptr(scales_up_dev),
            DataType::Float16,
            &scales_shape,
            &scales_strides,
            device,
        );
        let gamma_view = TensorView::new(
            device_ptr(gamma_dev),
            gamma_dtype,
            &gamma_shape,
            &gamma_strides,
            device,
        );
        let zp_shape = [n, zp_row_bytes];
        let zp_strides = [zp_row_bytes as i64, 1];
        let zp_gate_view = TensorView::new(
            device_ptr(zp_gate_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        );
        let zp_up_view = TensorView::new(
            device_ptr(zp_up_dev),
            DataType::Uint8,
            &zp_shape,
            &zp_strides,
            device,
        );
        let fused_out = TensorMut::new(
            device_ptr_mut(fused_out_dev),
            DataType::Float16,
            &y_shape,
            &y_strides,
            device,
        );

        let plain_swiglu = MatMulNBitsKernel {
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
            decomposed_silu: false,
            rmsnorm_prologue: false,
            rmsnorm_epsilon: epsilon,
            last_call_capture_safe: AtomicBool::new(false),
            bf16_const_cache: Bf16ConstCache::default(),
        };
        let fused_swiglu = MatMulNBitsKernel {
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
            decomposed_silu: false,
            rmsnorm_prologue: true,
            rmsnorm_epsilon: epsilon,
            last_call_capture_safe: AtomicBool::new(false),
            bf16_const_cache: Bf16ConstCache::default(),
        };

        // Reference: normalize the activation (production prefill norm
        // kernel), then run the proven non-prologue paired gate/up SwiGLU.
        plain_swiglu
            .launch_rmsnorm_prefill(
                &activation_view,
                &gamma_view,
                cuptr(device_ptr(normalized_dev).0),
                m,
            )
            .unwrap();
        {
            // The reference GEMV is looped per row (M==1 each) rather than
            // run once over all M rows. RMS norm is a per-row reduction and
            // a plain M==1 gate/up SwiGLU always dispatches the capture-safe
            // fused decode GEMV, so row r of this reference is exactly a
            // standalone M==1 normalize+SwiGLU of row r. That keeps the
            // reference byte-identical to the fused rmsnorm per-row decode
            // loop under test even though the plain (gamma=None) path no
            // longer loops M>1 (it falls to the prefill/Marlin GEMM, which
            // is ~3 ULP off a decode GEMV; see the two-op ULP sweep and
            // #1334). Running the plain reference over all M rows here would
            // route through that GEMM and spuriously red this parity test.
            let norm_row_shape = [1usize, k];
            let norm_row_strides = [k as i64, 1];
            let out_row_shape = [1usize, n];
            let out_row_strides = [n as i64, 1];
            let norm_row_bytes = (k * 2) as CUdeviceptr; // fp16
            let out_row_bytes = (n * 2) as CUdeviceptr; // fp16
            for row in 0..m {
                let norm_row = TensorView::new(
                    device_ptr(normalized_dev + row as CUdeviceptr * norm_row_bytes),
                    DataType::Float16,
                    &norm_row_shape,
                    &norm_row_strides,
                    device,
                );
                let out_row = TensorMut::new(
                    device_ptr_mut(ref_out_dev + row as CUdeviceptr * out_row_bytes),
                    DataType::Float16,
                    &out_row_shape,
                    &out_row_strides,
                    device,
                );
                let mut ref_outputs = [out_row];
                let ref_inputs_base = [
                    norm_row,
                    packed_gate_view,
                    scales_gate_view,
                    packed_up_view,
                    scales_up_view,
                ];
                if explicit_zp {
                    // Slot 5 gamma absent (already normalized), slots 6/7 zp.
                    let ref_inputs = [
                        ref_inputs_base[0],
                        ref_inputs_base[1],
                        ref_inputs_base[2],
                        ref_inputs_base[3],
                        ref_inputs_base[4],
                        TensorView::absent(DataType::Float16),
                        zp_gate_view,
                        zp_up_view,
                    ];
                    run_with_prepared_workspace(&plain_swiglu, &ref_inputs, &mut ref_outputs)
                        .unwrap();
                } else {
                    run_with_prepared_workspace(&plain_swiglu, &ref_inputs_base, &mut ref_outputs)
                        .unwrap();
                }
            }
        }

        // Subject: the fused prologue kernel over the raw (residual sum)
        // activation with gamma at slot 5.
        {
            let mut fused_outputs = [fused_out];
            let fused_inputs_base = [
                activation_view,
                packed_gate_view,
                scales_gate_view,
                packed_up_view,
                scales_up_view,
                gamma_view,
            ];
            if explicit_zp {
                let fused_inputs = [
                    fused_inputs_base[0],
                    fused_inputs_base[1],
                    fused_inputs_base[2],
                    fused_inputs_base[3],
                    fused_inputs_base[4],
                    fused_inputs_base[5],
                    zp_gate_view,
                    zp_up_view,
                ];
                run_with_prepared_workspace(&fused_swiglu, &fused_inputs, &mut fused_outputs)
                    .unwrap();
            } else {
                run_with_prepared_workspace(&fused_swiglu, &fused_inputs_base, &mut fused_outputs)
                    .unwrap();
            }
        }
        // Capture-safety tracks the decode-GEMV *routing*, not a fixed
        // M==1 rule (see the companion note on the non-rmsnorm assertion
        // above). `05e1fd10` could only capture M==1 because every M>1
        // fused gate/up-SwiGLU with an RMS-norm prologue reached
        // `launch_gate_up_swiglu_rmsnorm_prefill`, which normalizes into
        // freshly `alloc_raw`'d scratch and so cannot be graph-recorded.
        // The small-M loop now dispatches `1 < m <= DECODE_GEMV_LOOP_MAX_M`
        // as per-row capture-safe M==1 fused kernels (each byte-identical
        // to M==1), making those M genuinely capture-safe; only
        // `m > DECODE_GEMV_LOOP_MAX_M` still reaches the scratch prefill
        // path. Narrowed to exactly that range, not deleted.
        assert_eq!(
            fused_swiglu.last_call_capture_safe.load(Ordering::Relaxed),
            (1..=DECODE_GEMV_LOOP_MAX_M).contains(&m),
            "capture-safe iff the decode-GEMV routing is per-row M==1 \
                 launches: M==1 or small-batch M<=DECODE_GEMV_LOOP_MAX_M; \
                 M>window still reaches the uncapturable prefill GEMM"
        );
        runtime.synchronize().unwrap();

        let mut reference = vec![f16::ZERO; output_elements];
        let mut fused = vec![f16::ZERO; output_elements];
        // SAFETY: both output allocations hold `output_elements` fp16 values.
        unsafe {
            runtime
                .dtoh(as_bytes_mut(&mut reference), ref_out_dev)
                .unwrap();
            runtime
                .dtoh(as_bytes_mut(&mut fused), fused_out_dev)
                .unwrap();
            runtime.free_raw(activation_dev).unwrap();
            runtime.free_raw(packed_gate_dev).unwrap();
            runtime.free_raw(scales_gate_dev).unwrap();
            runtime.free_raw(packed_up_dev).unwrap();
            runtime.free_raw(scales_up_dev).unwrap();
            runtime.free_raw(gamma_dev).unwrap();
            runtime.free_raw(zp_gate_dev).unwrap();
            runtime.free_raw(zp_up_dev).unwrap();
            runtime.free_raw(normalized_dev).unwrap();
            runtime.free_raw(ref_out_dev).unwrap();
            runtime.free_raw(fused_out_dev).unwrap();
        }

        for index in 0..output_elements {
            assert_eq!(
                fused[index].to_bits(),
                reference[index].to_bits(),
                "fused gate/up SwiGLU RMS prologue diverged at M={m}, K={k}, N={n}, \
                     row={}, column={}: fused={:?} reference={:?}",
                index / n,
                index % n,
                fused[index],
                reference[index]
            );
        }
    }
}

pub(super) fn run_fused_skip_rmsnorm_parity(gamma_dtype: DataType, bits: usize, explicit_zp: bool) {
    let Some((_provider, runtime)) = runtime() else {
        eprintln!("skipping fused skip-rmsnorm parity test: CUDA runtime unavailable");
        return;
    };
    if runtime
        .require_nvrtc_half_headers("matmul_nbits_gemv_f16")
        .is_err()
    {
        eprintln!("skipping fused skip-rmsnorm parity test: fp16 NVRTC headers unavailable");
        return;
    }

    // hidden % 128 == 0 (warp_half4 gate); preceding is a down projection
    // (pre_k > hidden), the following is a general projection (hidden <= n).
    // int8 exercises Phi's actual qkv/down dims; int4 keeps the Qwen shapes.
    let (hidden, pre_k, post_n) = if bits == 8 {
        (3072usize, 8192usize, 5120usize)
    } else {
        (896usize, QWEN_DOWN_K, 1152usize)
    };
    let epsilon = 1e-5f32;
    let block_size = 32usize;
    let blob_size = block_size * bits / 8;
    let device = DeviceId::cuda(0);

    for (m, following_bias) in [(1usize, false), (1, true), (5, true)] {
        let mut state = 0x51ce_d00d_f00d_1234u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        // Pack random int4/int8 codes into the block-32 layout the kernels
        // unpack (nibble pairs for int4, one byte per weight for int8).
        let pack = |next: &mut dyn FnMut() -> f32, n: usize, k: usize| -> Vec<u8> {
            let k_blocks = k / block_size;
            let mut packed = vec![0u8; n * k_blocks * blob_size];
            if bits == 8 {
                for byte in packed.iter_mut() {
                    *byte = ((next() * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                }
                return packed;
            }
            let mut quant = vec![0u8; n * k];
            for value in quant.iter_mut() {
                *value = ((next() * 0.5 + 0.5) * 15.0).round().clamp(0.0, 15.0) as u8;
            }
            for col in 0..n {
                for block in 0..k_blocks {
                    for pair in 0..blob_size {
                        let low = quant[col * k + block * block_size + pair * 2] & 15;
                        let high = quant[col * k + block * block_size + pair * 2 + 1] & 15;
                        packed[(col * k_blocks + block) * blob_size + pair] = low | (high << 4);
                    }
                }
            }
            packed
        };

        // Non-uniform asymmetric zero points, one byte per block (int8) so the
        // dequant is `(code - zp) * scale`. `None` keeps the symmetric default
        // (zp == 128 for int8), preserving the byte-identical int4 path.
        let zp_bytes = |next: &mut dyn FnMut() -> f32, n: usize, k: usize| -> Vec<u8> {
            let k_blocks = k / block_size;
            (0..n * k_blocks)
                .map(|_| (128.0 + (next() * 16.0)).round().clamp(96.0, 160.0) as u8)
                .collect()
        };

        let pre_k_blocks = pre_k / block_size;
        let post_k_blocks = hidden / block_size;

        let activation: Vec<f16> = (0..m * pre_k).map(|_| f16::from_f32(next())).collect();
        let packed_pre = pack(&mut next, hidden, pre_k);
        let scales_pre: Vec<f16> = (0..hidden * pre_k_blocks)
            .map(|_| f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
            .collect();
        let packed_post = pack(&mut next, post_n, hidden);
        let scales_post: Vec<f16> = (0..post_n * post_k_blocks)
            .map(|_| f16::from_f32(0.015 + 0.01 * (next() * 0.5 + 0.5)))
            .collect();
        // The residual is a plain fp16 activation, one hidden vector per token.
        let residual: Vec<f16> = (0..m * hidden).map(|_| f16::from_f32(next())).collect();
        // Gamma values are produced identically regardless of storage dtype;
        // fp16 keeps the byte-identical Qwen path, fp32 exercises Phi's export.
        let gamma_is_f32 = gamma_dtype == DataType::Float32;
        let gamma_f32: Vec<f32> = (0..hidden)
            .map(|_| 0.5 + 0.5 * (next() * 0.5 + 0.5))
            .collect();
        let gamma_bytes: Vec<u8> = if gamma_is_f32 {
            gamma_f32.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            gamma_f32
                .iter()
                .flat_map(|v| f16::from_f32(*v).to_le_bytes())
                .collect()
        };
        let bias_post: Vec<f16> = (0..post_n).map(|_| f16::from_f32(next())).collect();
        // Per-block asymmetric zero points (int8 only); `explicit_zp == false`
        // uses the symmetric default and omits the input entirely.
        let zp_pre: Vec<u8> = if explicit_zp {
            zp_bytes(&mut next, hidden, pre_k)
        } else {
            Vec::new()
        };
        let zp_post: Vec<u8> = if explicit_zp {
            zp_bytes(&mut next, post_n, hidden)
        } else {
            Vec::new()
        };

        // Device buffers.
        let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
        let packed_pre_dev = runtime.alloc_raw(packed_pre.len()).unwrap();
        let scales_pre_dev = runtime.alloc_raw(scales_pre.len() * 2).unwrap();
        let packed_post_dev = runtime.alloc_raw(packed_post.len()).unwrap();
        let scales_post_dev = runtime.alloc_raw(scales_post.len() * 2).unwrap();
        let residual_dev = runtime.alloc_raw(residual.len() * 2).unwrap();
        let gamma_dev = runtime.alloc_raw(gamma_bytes.len()).unwrap();
        let bias_post_dev = runtime.alloc_raw(bias_post.len() * 2).unwrap();
        let matmul_out_dev = runtime.alloc_raw(m * hidden * 2).unwrap();
        let normalized_dev = runtime.alloc_raw(m * hidden * 2).unwrap();
        let sum_dev = runtime.alloc_raw(m * hidden * 2).unwrap();
        let mean_dev = runtime.alloc_raw(m * 2).unwrap();
        let invstd_dev = runtime.alloc_raw(m * 2).unwrap();
        let y_ref_dev = runtime.alloc_raw(m * post_n * 2).unwrap();
        let pre_fused_dev = runtime.alloc_raw(m * hidden * 2).unwrap();
        let y_fused_dev = runtime.alloc_raw(m * post_n * 2).unwrap();
        let zp_pre_dev = explicit_zp.then(|| runtime.alloc_raw(zp_pre.len()).unwrap());
        let zp_post_dev = explicit_zp.then(|| runtime.alloc_raw(zp_post.len()).unwrap());

        // SAFETY: device buffers exactly cover their source slices.
        unsafe {
            runtime.htod(as_bytes(&activation), activation_dev).unwrap();
            runtime.htod(&packed_pre, packed_pre_dev).unwrap();
            runtime.htod(as_bytes(&scales_pre), scales_pre_dev).unwrap();
            runtime.htod(&packed_post, packed_post_dev).unwrap();
            runtime
                .htod(as_bytes(&scales_post), scales_post_dev)
                .unwrap();
            runtime.htod(as_bytes(&residual), residual_dev).unwrap();
            runtime.htod(&gamma_bytes, gamma_dev).unwrap();
            runtime.htod(as_bytes(&bias_post), bias_post_dev).unwrap();
            if let Some(dev) = zp_pre_dev {
                runtime.htod(&zp_pre, dev).unwrap();
            }
            if let Some(dev) = zp_post_dev {
                runtime.htod(&zp_post, dev).unwrap();
            }
        }

        // Tensor descriptors.
        let pre_a_shape = [m, pre_k];
        let pre_a_strides = [pre_k as i64, 1];
        let pre_b_shape = [hidden, pre_k_blocks, blob_size];
        let pre_b_strides = [(pre_k_blocks * blob_size) as i64, blob_size as i64, 1];
        let pre_scales_shape = [hidden, pre_k_blocks];
        let pre_scales_strides = [pre_k_blocks as i64, 1];
        let hidden_shape = [m, hidden];
        let hidden_strides = [hidden as i64, 1];
        let gamma_shape = [hidden];
        let gamma_strides = [1i64];
        let post_b_shape = [post_n, post_k_blocks, blob_size];
        let post_b_strides = [(post_k_blocks * blob_size) as i64, blob_size as i64, 1];
        let post_scales_shape = [post_n, post_k_blocks];
        let post_scales_strides = [post_k_blocks as i64, 1];
        let post_bias_shape = [post_n];
        let post_bias_strides = [1i64];
        let y_shape = [m, post_n];
        let y_strides = [post_n as i64, 1];
        let stat_shape = [m];
        let stat_strides = [1i64];

        let activation_view = TensorView::new(
            device_ptr(activation_dev),
            DataType::Float16,
            &pre_a_shape,
            &pre_a_strides,
            device,
        );
        let packed_pre_view = TensorView::new(
            device_ptr(packed_pre_dev),
            DataType::Uint8,
            &pre_b_shape,
            &pre_b_strides,
            device,
        );
        let scales_pre_view = TensorView::new(
            device_ptr(scales_pre_dev),
            DataType::Float16,
            &pre_scales_shape,
            &pre_scales_strides,
            device,
        );
        let packed_post_view = TensorView::new(
            device_ptr(packed_post_dev),
            DataType::Uint8,
            &post_b_shape,
            &post_b_strides,
            device,
        );
        let scales_post_view = TensorView::new(
            device_ptr(scales_post_dev),
            DataType::Float16,
            &post_scales_shape,
            &post_scales_strides,
            device,
        );
        let residual_view = TensorView::new(
            device_ptr(residual_dev),
            DataType::Float16,
            &hidden_shape,
            &hidden_strides,
            device,
        );
        let gamma_view = TensorView::new(
            device_ptr(gamma_dev),
            gamma_dtype,
            &gamma_shape,
            &gamma_strides,
            device,
        );
        let bias_post_view = TensorView::new(
            device_ptr(bias_post_dev),
            DataType::Float16,
            &post_bias_shape,
            &post_bias_strides,
            device,
        );
        let matmul_out_view = TensorView::new(
            device_ptr(matmul_out_dev),
            DataType::Float16,
            &hidden_shape,
            &hidden_strides,
            device,
        );
        let normalized_input_view = TensorView::new(
            device_ptr(normalized_dev),
            DataType::Float16,
            &hidden_shape,
            &hidden_strides,
            device,
        );
        let pre_fused_input_view = TensorView::new(
            device_ptr(pre_fused_dev),
            DataType::Float16,
            &hidden_shape,
            &hidden_strides,
            device,
        );
        // Asymmetric zero-point views (int8 only), one byte per block.
        let pre_zp_shape = [hidden, pre_k_blocks];
        let pre_zp_strides = [pre_k_blocks as i64, 1];
        let post_zp_shape = [post_n, post_k_blocks];
        let post_zp_strides = [post_k_blocks as i64, 1];
        let zp_pre_view = zp_pre_dev.map(|dev| {
            TensorView::new(
                device_ptr(dev),
                DataType::Uint8,
                &pre_zp_shape,
                &pre_zp_strides,
                device,
            )
        });
        let zp_post_view = zp_post_dev.map(|dev| {
            TensorView::new(
                device_ptr(dev),
                DataType::Uint8,
                &post_zp_shape,
                &post_zp_strides,
                device,
            )
        });

        let make_kernel = |k: usize, n: usize, fold: bool, rmsnorm: bool| MatMulNBitsKernel {
            runtime: runtime.clone(),
            k,
            n,
            bits,
            block_size,
            accuracy_level: 4,

            round_affine_weights: false,
            marlin_repack_cache: marlin_gemm::RepackCache::new(runtime.clone()),
            constant_inputs: [true; 8],
            interleaved_weight: arc_swap::ArcSwapOption::empty(),
            fold_bias_post_round: fold,
            gate_up_swiglu: false,
            decomposed_silu: false,
            rmsnorm_prologue: rmsnorm,
            rmsnorm_epsilon: epsilon,
            last_call_capture_safe: AtomicBool::new(false),
            bf16_const_cache: Bf16ConstCache::default(),
        };

        // ── Reference: preceding GEMV → skip_rmsnorm → following GEMV ──
        let preceding_ref = make_kernel(pre_k, hidden, false, false);
        {
            let mut matmul_out = TensorMut::new(
                device_ptr_mut(matmul_out_dev),
                DataType::Float16,
                &hidden_shape,
                &hidden_strides,
                device,
            );
            run_with_prepared_workspace(
                &preceding_ref,
                &{
                    let mut inputs = vec![activation_view, packed_pre_view, scales_pre_view];
                    if let Some(zp) = zp_pre_view {
                        inputs.push(zp);
                    }
                    inputs
                },
                std::slice::from_mut(&mut matmul_out),
            )
            .unwrap();
        }

        let mut skip_node = Node::new(
            nxrt_ir::NodeId(0),
            "SkipSimplifiedLayerNormalization",
            Vec::new(),
            Vec::new(),
        );
        skip_node
            .attributes
            .insert("epsilon".into(), nxrt_ir::Attribute::Float(epsilon));
        let skip_kernel = crate::kernels::normalization::SkipSimplifiedLayerNormFactory {
            runtime: runtime.clone(),
        }
        .create(&skip_node, &[])
        .unwrap();
        {
            let normalized = TensorMut::new(
                device_ptr_mut(normalized_dev),
                DataType::Float16,
                &hidden_shape,
                &hidden_strides,
                device,
            );
            let mean = TensorMut::new(
                device_ptr_mut(mean_dev),
                DataType::Float16,
                &stat_shape,
                &stat_strides,
                device,
            );
            let invstd = TensorMut::new(
                device_ptr_mut(invstd_dev),
                DataType::Float16,
                &stat_shape,
                &stat_strides,
                device,
            );
            let sum = TensorMut::new(
                device_ptr_mut(sum_dev),
                DataType::Float16,
                &hidden_shape,
                &hidden_strides,
                device,
            );
            skip_kernel
                .execute(
                    &[matmul_out_view, residual_view, gamma_view],
                    &mut [normalized, mean, invstd, sum],
                )
                .unwrap();
        }

        let following_ref = make_kernel(hidden, post_n, false, false);
        {
            let mut y_ref = TensorMut::new(
                device_ptr_mut(y_ref_dev),
                DataType::Float16,
                &y_shape,
                &y_strides,
                device,
            );
            let mut inputs = vec![normalized_input_view, packed_post_view, scales_post_view];
            if zp_post_view.is_some() || following_bias {
                inputs.push(zp_post_view.unwrap_or(TensorView::absent(DataType::Uint8)));
            }
            if following_bias {
                inputs.push(TensorView::absent(DataType::Int32));
                inputs.push(bias_post_view);
            }
            run_with_prepared_workspace(&following_ref, &inputs, std::slice::from_mut(&mut y_ref))
                .unwrap();
        }

        // ── Fused: residual epilogue in preceding, norm prologue in following ──
        let preceding_fused = make_kernel(pre_k, hidden, true, false);
        {
            let mut pre_fused = TensorMut::new(
                device_ptr_mut(pre_fused_dev),
                DataType::Float16,
                &hidden_shape,
                &hidden_strides,
                device,
            );
            run_with_prepared_workspace(
                &preceding_fused,
                &[
                    activation_view,
                    packed_pre_view,
                    scales_pre_view,
                    zp_pre_view.unwrap_or(TensorView::absent(DataType::Uint8)),
                    TensorView::absent(DataType::Int32),
                    residual_view,
                ],
                std::slice::from_mut(&mut pre_fused),
            )
            .unwrap();
        }

        let following_fused = make_kernel(hidden, post_n, false, true);
        {
            let mut y_fused = TensorMut::new(
                device_ptr_mut(y_fused_dev),
                DataType::Float16,
                &y_shape,
                &y_strides,
                device,
            );
            let mut inputs = vec![
                pre_fused_input_view,
                packed_post_view,
                scales_post_view,
                zp_post_view.unwrap_or(TensorView::absent(DataType::Uint8)),
                TensorView::absent(DataType::Int32),
            ];
            if following_bias {
                inputs.push(bias_post_view);
            } else {
                inputs.push(TensorView::absent(DataType::Float16));
            }
            inputs.push(gamma_view);
            run_with_prepared_workspace(
                &following_fused,
                &inputs,
                std::slice::from_mut(&mut y_fused),
            )
            .unwrap();
        }

        runtime.synchronize().unwrap();

        let mut sum_host = vec![f16::ZERO; m * hidden];
        let mut pre_fused_host = vec![f16::ZERO; m * hidden];
        let mut y_ref_host = vec![f16::ZERO; m * post_n];
        let mut y_fused_host = vec![f16::ZERO; m * post_n];
        // SAFETY: host buffers match their device sources.
        unsafe {
            runtime.dtoh(as_bytes_mut(&mut sum_host), sum_dev).unwrap();
            runtime
                .dtoh(as_bytes_mut(&mut pre_fused_host), pre_fused_dev)
                .unwrap();
            runtime
                .dtoh(as_bytes_mut(&mut y_ref_host), y_ref_dev)
                .unwrap();
            runtime
                .dtoh(as_bytes_mut(&mut y_fused_host), y_fused_dev)
                .unwrap();
            for buffer in [
                activation_dev,
                packed_pre_dev,
                scales_pre_dev,
                packed_post_dev,
                scales_post_dev,
                residual_dev,
                gamma_dev,
                bias_post_dev,
                matmul_out_dev,
                normalized_dev,
                sum_dev,
                mean_dev,
                invstd_dev,
                y_ref_dev,
                pre_fused_dev,
                y_fused_dev,
            ] {
                runtime.free_raw(buffer).unwrap();
            }
            for buffer in [zp_pre_dev, zp_post_dev].into_iter().flatten() {
                runtime.free_raw(buffer).unwrap();
            }
        }

        // The preceding fused output is the residual sum (input + skip).
        for index in 0..m * hidden {
            assert_eq!(
                pre_fused_host[index].to_bits(),
                sum_host[index].to_bits(),
                "residual epilogue diverged from skip_rmsnorm sum at M={m}, \
                     following_bias={following_bias}, token={}, column={}",
                index / hidden,
                index % hidden
            );
        }
        // The fused projection matches the three-op sequence. It is normally
        // bit-identical, EXCEPT two fp-reassociation sources make it merely
        // near-equal:
        //   (1) the asymmetric int8-zp M=1 case, where the three-op
        //       reference's standalone int8 GEMV routes to the split-K entry
        //       (K % 256 == 0, grid-starved), reordering the fp32 block-sum
        //       across K_SPLIT cooperating warps; and
        //   (2) any decode-shaped norm (num_groups <=
        //       SKIP_RMSNORM_BLOCK_MAX_GROUPS), where the reference's
        //       standalone SkipSimplifiedLayerNorm routes to the multi-warp
        //       `skip_rmsnorm_f16_block_half4` variant, which reduces the
        //       fp32 sum-of-squares in block-tree order while the fused norm
        //       prologue keeps the single-warp order.
        // Both are near-equal valid computations, so those paths are
        // validated to a tight magnitude-relative tolerance (which still
        // catches a dropped zero point or fp16 accumulation, both of which
        // diverge grossly) instead of byte-identity.
        let splitk_path = bits == 8 && explicit_zp && m == 1;
        let norm_block_reference =
            m as u32 <= crate::kernels::normalization::SKIP_RMSNORM_BLOCK_MAX_GROUPS;
        let near_equal = splitk_path || norm_block_reference;
        if near_equal {
            let mut max_abs = 0.0f32;
            let mut worst = 0.0f32;
            for index in 0..m * post_n {
                let fused = y_fused_host[index].to_f32();
                let reference = y_ref_host[index].to_f32();
                assert!(
                    fused.is_finite(),
                    "near-equal fused int8-zp GEMV produced a non-finite output at M={m}, \
                         following_bias={following_bias}, column={}",
                    index % post_n
                );
                max_abs = max_abs.max(reference.abs());
                worst = worst.max((fused - reference).abs());
            }
            let bound = (max_abs * 2e-3).max(1e-3);
            assert!(
                worst < bound,
                "fused norm prologue diverged (beyond fp reassociation) from \
                     skip_rmsnorm + GEMV at \
                     M={m}, following_bias={following_bias}: \
                     max_abs_diff={worst:.3e} bound={bound:.3e}"
            );
        } else {
            for index in 0..m * post_n {
                assert_eq!(
                    y_fused_host[index].to_bits(),
                    y_ref_host[index].to_bits(),
                    "fused norm prologue diverged from skip_rmsnorm + GEMV at M={m}, \
                         following_bias={following_bias}, token={}, column={}",
                    index / post_n,
                    index % post_n
                );
            }
        }
    }
}
