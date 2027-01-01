use super::*;

#[test]
fn f32_gamma_warp_selection_is_structural_and_gated() {
    // fp32 gamma now qualifies for the vectorized warp path (default on).
    for hidden in [128usize, 3072, 4096] {
        let sel = select_skip_rmsnorm_variant(true, true, hidden, false, false);
        assert_eq!(
            sel.variant,
            SkipRmsnormVariant::F16WarpHalf4,
            "hidden={hidden} fp32-gamma should take warp_half4"
        );
        assert!(sel.reason.contains("gamma=fp32"));
    }
    // fp16 gamma is unchanged.
    let half = select_skip_rmsnorm_variant(true, true, 3072, false, true);
    assert_eq!(half.variant, SkipRmsnormVariant::F16WarpHalf4);
    assert!(half.reason.contains("gamma=fp16"));
}

#[test]
fn fp32_gamma_gpu_skip_rmsnorm_matches_warp_reference_at_phi_and_qwen_dims() {
    let ep = match CudaExecutionProvider::new_default() {
        Ok(ep) => ep,
        Err(error) => {
            eprintln!("skip: no CUDA GPU/runtime available ({error})");
            return;
        }
    };
    // 128 = Qwen-class small warp; 3072 = Phi-4-mini hidden (both %128==0).
    for hidden in [128usize, 3072] {
        let (output, residual, gamma) = run_skip_rmsnorm_gpu_f32_gamma(&ep, hidden);
        let reference = half4_warp_skip_rmsnorm_f32_gamma(&residual, &gamma);
        let max_error = output
            .iter()
            .zip(&reference)
            .map(|(got, want)| (got.to_f32() - want.to_f32()).abs())
            .fold(0.0f32, f32::max);
        // fp32-accum + fp32-gamma path is ULP-tight to the reference.
        let parity_tol = 1.0e-3f32;
        assert!(
            max_error <= parity_tol,
            "hidden={hidden} fp32-gamma warp GPU max error {max_error}"
        );

        // Mutation guard: a kernel that accumulated the sum-of-squares in
        // fp16 would exceed the parity bound above, so this test would catch
        // a broken accumulation dtype (proving the fp32 contract is real).
        let broken = f16_accumulation_skip_rmsnorm_f32_gamma(&residual, &gamma);
        let broken_error = reference
            .iter()
            .zip(&broken)
            .map(|(want, bad)| (want.to_f32() - bad.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            broken_error > parity_tol,
            "hidden={hidden} fp16-accumulation guard too weak ({broken_error}); \
                 test cannot detect a broken accumulation dtype"
        );
    }
}

#[test]
fn fp16_skip_rmsnorm_gpu_is_generic_across_structural_hidden_sizes() {
    let ep = match CudaExecutionProvider::new_default() {
        Ok(ep) => ep,
        Err(error) => {
            eprintln!("skip: no CUDA GPU/runtime available ({error})");
            return;
        }
    };
    for hidden in [896, 1024, 2048, 4096, 5120] {
        let selection = select_skip_rmsnorm_variant(true, true, hidden, false, true);
        assert_eq!(selection.variant, SkipRmsnormVariant::F16WarpHalf4);
        let (output, residual, gamma) = run_fp16_skip_rmsnorm_gpu(&ep, hidden);
        let reference = previous_shared_tree_skip_rmsnorm(&residual, &gamma);
        let max_error = output
            .iter()
            .zip(&reference)
            .map(|(output, reference)| (output.to_f32() - reference.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_error <= 2.0e-3,
            "hidden={hidden} GPU half4/shared-tree max fp16 error {max_error}"
        );
    }

    let hidden = 900;
    let selection = select_skip_rmsnorm_variant(true, true, hidden, false, true);
    assert_eq!(selection.variant, SkipRmsnormVariant::F16Generic);
    let (output, residual, gamma) = run_fp16_skip_rmsnorm_gpu(&ep, hidden);
    let reference = previous_shared_tree_skip_rmsnorm(&residual, &gamma);
    let max_error = output
        .iter()
        .zip(&reference)
        .map(|(output, reference)| (output.to_f32() - reference.to_f32()).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_error <= 2.0e-3,
        "hidden={hidden} GPU generic/shared-tree max fp16 error {max_error}"
    );
}

#[test]
fn fp16_skip_rmsnorm_source_uses_one_warp_without_shared_reduction() {
    // The prefill (many-rows) fp16 skip path stays one warp per row with a
    // pure warp-shuffle reduction. Scope the assertions to the warp kernel
    // body only — the decode `skip_rmsnorm_f16_block_half4` variant that
    // follows it deliberately uses a `__syncthreads` block-tree reduction.
    let warp_start = SKIP_RMSNORM_SRC
        .find("extern \"C\" __global__ void skip_rmsnorm_f16_warp_half4")
        .unwrap();
    let block_start = SKIP_RMSNORM_SRC
        .find("__device__ __forceinline__ void skip_rmsnorm_f16_block_half4_tpl")
        .unwrap();
    assert!(block_start > warp_start);
    let warp_body = &SKIP_RMSNORM_SRC[warp_start..block_start];
    assert!(warp_body.contains("__half2"));
    assert!(warp_body.contains("__shfl_down_sync"));
    assert!(!warp_body.contains("extern __shared__"));
    assert!(!warp_body.contains("__syncthreads"));

    // The decode block variant fans one row across a whole block and reduces
    // through the file's launch-invariant `red[tid]` block tree.
    let block_body = &SKIP_RMSNORM_SRC[block_start..];
    assert!(block_body.contains("extern __shared__ float red[]"));
    assert!(block_body.contains("__syncthreads"));
}

#[test]
fn require_f32_names_op_and_dtype() {
    let e = require_f32("LayerNormalization", "Scale", DataType::Float16).unwrap_err();
    let msg = format!("{e}");
    assert!(msg.contains("LayerNormalization"), "{msg}");
    assert!(msg.contains("Float16"), "{msg}");
}

#[test]
fn require_contiguous_is_actionable() {
    let e = require_contiguous("RMSNormalization", "X", false).unwrap_err();
    let msg = format!("{e}");
    assert!(msg.contains("non-contiguous"), "{msg}");
    assert!(msg.contains("materialise"), "{msg}");
}

#[test]
fn norm_group_split_matches_axis() {
    // shape [4, 8], axis -1 → 4 groups of 8; last-dim norm.
    let shape = [4usize, 8];
    let axis = resolve_axis("LayerNormalization", -1, shape.len()).unwrap();
    let norm_size: usize = shape[axis..].iter().product();
    let groups: usize = shape[..axis].iter().product();
    assert_eq!((groups, norm_size), (4, 8));
}

#[test]
fn bf16_layernorm_and_rmsnorm_match_fp32_references() {
    let ep = match CudaExecutionProvider::new_default() {
        Ok(ep) => ep,
        Err(error) => {
            eprintln!("skip: no CUDA GPU/runtime available ({error})");
            return;
        }
    };
    for layer_norm in [false, true] {
        let output = run_bf16_norm_gpu(&ep, layer_norm);
        let reference = bf16_norm_reference(layer_norm);
        let max_error = output
            .iter()
            .zip(&reference)
            .map(|(actual, expected)| (actual.to_f32() - expected.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_error <= 0.015625,
            "{} max bf16 error {max_error}",
            if layer_norm {
                "LayerNormalization"
            } else {
                "RMSNormalization"
            }
        );
    }
}

/// f64 numerical oracle for the bf16 `RMSNormalization` fold path at
/// Muse-Glimmer's decoder width (hidden = 6656, bf16 activations, f32 scale
/// — the exact shape `CudaDropNormalizationCasts` produces). This gates the
/// parallel f32 tree reduction in `rmsnorm_bf16`: the kernel output must
/// match a per-element f64 ground-truth RMS to within one bf16 ulp, and the
/// parallel tree mean-square must be at least as close to the f64 truth as
/// a serial left-to-right f32 sum. This is
/// the numerical justification (for Chew's precision gate) that the tree
/// reduction is a legitimate full-f32-precision reduction, not a regression.
#[test]
fn bf16_rmsnorm_tree_reduction_matches_f64_oracle_at_muse_glimmer_width() {
    let ep = match CudaExecutionProvider::new_default() {
        Ok(ep) => ep,
        Err(error) => {
            eprintln!("skip: no CUDA GPU/runtime available ({error})");
            return;
        }
    };
    let hidden = 6656usize;
    let epsilon = 1e-6f32;
    // Deterministic, mixed-magnitude activations that stress FP summation
    // order (values span ~3 orders of magnitude, alternating sign).
    let x_f32: Vec<f32> = (0..hidden)
        .map(|i| {
            let t = (i as f32) * 0.017_f32;
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            sign * (0.001 + (t.sin() * t.cos()).abs() * 3.0)
        })
        .collect();
    let x_bf16: Vec<bf16> = x_f32.iter().map(|v| bf16::from_f32(*v)).collect();
    // Gemma-style "+1" f32 scale (the fold leaves scale in f32).
    let scale_f32: Vec<f32> = (0..hidden).map(|i| 1.0 + ((i % 7) as f32) * 0.03).collect();

    let shape = [1usize, hidden];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let param_shape = [hidden];
    let param_strides = compute_contiguous_strides(&param_shape)
        .expect("fixture shape has representable contiguous strides");

    let x_buffer = ep
        .allocate(std::mem::size_of_val(x_bf16.as_slice()), 256)
        .unwrap();
    let scale_buffer = ep
        .allocate(std::mem::size_of_val(scale_f32.as_slice()), 256)
        .unwrap();
    let mut out_buffer = ep
        .allocate(std::mem::size_of_val(x_bf16.as_slice()), 256)
        .unwrap();
    let runtime = ep.runtime();
    unsafe {
        runtime
            .htod(bf16_bytes(&x_bf16), cuptr(x_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(f32_bytes(&scale_f32), cuptr(scale_buffer.as_ptr()))
            .unwrap();
    }
    let x = TensorView::new(
        DevicePtr(x_buffer.as_ptr()),
        DataType::BFloat16,
        &shape,
        &strides,
        ep.device_id(),
    );
    let scale_view = TensorView::new(
        DevicePtr(scale_buffer.as_ptr()),
        DataType::Float32,
        &param_shape,
        &param_strides,
        ep.device_id(),
    );
    let output = TensorMut::new(
        DevicePtrMut(out_buffer.as_mut_ptr()),
        DataType::BFloat16,
        &shape,
        &strides,
        ep.device_id(),
    );
    RmsNormKernel {
        axis: -1,
        epsilon,
        stash: RmsNormStash::Float32,
        runtime: runtime.clone(),
        warmed_signature: Mutex::new(None),
        last_call_capture_safe: AtomicBool::new(false),
    }
    .run(&[x, scale_view], &mut [output])
    .unwrap();
    runtime.synchronize().unwrap();

    let mut out_bytes = vec![0u8; std::mem::size_of_val(x_bf16.as_slice())];
    unsafe {
        runtime
            .dtoh(&mut out_bytes, cuptr(out_buffer.as_ptr()))
            .unwrap();
    }
    let out_bf16: Vec<bf16> = out_bytes
        .chunks_exact(2)
        .map(|raw| bf16::from_bits(u16::from_ne_bytes(raw.try_into().unwrap())))
        .collect();

    // The kernel upcasts the *stored* bf16 activations, so the oracle must
    // use the same bf16-rounded values (not the original f32) as ground
    // truth for the elements; the reduction itself is done in f64.
    let x_ref: Vec<f64> = x_bf16.iter().map(|v| f64::from(v.to_f32())).collect();
    let ms_f64: f64 = x_ref.iter().map(|v| v * v).sum::<f64>() / hidden as f64;
    let inv_std_f64 = 1.0 / (ms_f64 + f64::from(epsilon)).sqrt();

    // Kernel output vs f64 ground truth, measured in bf16 ulp.
    let mut max_ulp = 0i32;
    for i in 0..hidden {
        let expect = x_ref[i] * inv_std_f64 * f64::from(scale_f32[i]);
        let expect_bf16 = bf16::from_f32(expect as f32);
        let ulp = (i32::from(out_bf16[i].to_bits()) - i32::from(expect_bf16.to_bits())).abs();
        max_ulp = max_ulp.max(ulp);
    }
    assert!(
        max_ulp <= 1,
        "bf16 rmsnorm output diverges from f64 oracle by {max_ulp} bf16 ulp (want <= 1)"
    );

    // The parallel tree mean-square must be at least as close to f64 truth
    // as the serial left-to-right f32 order. Reproduce both in f32.
    let serial_ms: f32 = {
        let mut ss = 0.0f32;
        for v in &x_bf16 {
            let f = v.to_f32();
            ss += f * f;
        }
        ss / hidden as f32
    };
    let tree_ms: f32 = {
        let mut level: Vec<f32> = x_bf16
            .iter()
            .map(|v| {
                let f = v.to_f32();
                f * f
            })
            .collect();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut i = 0;
            while i + 1 < level.len() {
                next.push(level[i] + level[i + 1]);
                i += 2;
            }
            if i < level.len() {
                next.push(level[i]);
            }
            level = next;
        }
        level[0] / hidden as f32
    };
    let serial_err = (f64::from(serial_ms) - ms_f64).abs();
    let tree_err = (f64::from(tree_ms) - ms_f64).abs();
    assert!(
        tree_err <= serial_err * 1.000_001 + 1e-9,
        "tree mean-square error {tree_err:e} exceeds serial error {serial_err:e}"
    );
}
