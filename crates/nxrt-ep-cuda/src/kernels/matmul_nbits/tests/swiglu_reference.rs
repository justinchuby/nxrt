use super::*;

// Faithful replica of the elementwise `silu_mul_f16` scalar path (which is
// byte-identical to its half2 path): `fp16(silu(f32(g)) * f32(u))`. Used to
// build the two-op reference the paired kernel must reproduce bit-for-bit.
pub(super) const REF_SILU_MUL_SRC: &str = r#"
#include <cuda_fp16.h>
__device__ float ref_op_silu(float x) {
    if (x >= 0.0f) {
        const float denominator = __fadd_rn(1.0f, (float)exp((double)-x));
        return __fdiv_rn(x, denominator);
    }
    const float e = (float)exp((double)x);
    const float numerator = __fmul_rn(x, e);
    return __fdiv_rn(numerator, __fadd_rn(1.0f, e));
}
extern "C" __global__ void ref_silu_mul_f16(
    const __half* g, const __half* u, __half* y, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2half_rn(
            __fmul_rn(ref_op_silu(__half2float(g[i])), __half2float(u[i])));
    }
}
"#;

/// fp16 ULP distance between two half-precision bit patterns, using a
/// sign-magnitude → monotone-integer key so that adjacent representable
/// values are exactly 1 apart. Not meaningful for NaN/Inf; the SwiGLU
/// sweep bounds its activations so those do not arise.
pub(super) fn f16_ulp_diff(a: u16, b: u16) -> i64 {
    let key = |bits: u16| -> i64 {
        let mag = (bits & 0x7fff) as i64;
        if bits & 0x8000 != 0 { -mag } else { mag }
    };
    (key(a) - key(b)).abs()
}

/// One (M, K, N, seed) case of the fused gate/up SwiGLU vs two-op reference
/// comparison. Reference construction is IDENTICAL to
/// [`fp16_gate_up_swiglu_is_bit_exact_to_two_op_path`]: M==1 uses two
/// standalone General decode GEMVs, M>1 uses the tiled prefill GEMM, both
/// followed by the reference silu_mul. Returns
/// `(max_ulp, elements_with_nonzero_ulp, total_elements)`.
pub(super) fn gate_up_swiglu_two_op_ulp_case(
    runtime: &Arc<CudaRuntime>,
    m: usize,
    k: usize,
    n: usize,
    seed: u64,
) -> (i64, usize, usize) {
    const REF_SILU_MUL_SRC: &str = r#"
#include <cuda_fp16.h>
__device__ float ref_op_silu(float x) {
    if (x >= 0.0f) {
        const float denominator = __fadd_rn(1.0f, (float)exp((double)-x));
        return __fdiv_rn(x, denominator);
    }
    const float e = (float)exp((double)x);
    const float numerator = __fmul_rn(x, e);
    return __fdiv_rn(numerator, __fadd_rn(1.0f, e));
}
extern "C" __global__ void ref_silu_mul_f16(
    const __half* g, const __half* u, __half* y, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2half_rn(
            __fmul_rn(ref_op_silu(__half2float(g[i])), __half2float(u[i])));
    }
}
"#;
    let block_size = 32usize;
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;

    let mut state = seed;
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

    let activation_dev = runtime.alloc_raw(activation.len() * 2).unwrap();
    let packed_gate_dev = runtime.alloc_raw(packed_gate.len()).unwrap();
    let scales_gate_dev = runtime.alloc_raw(scales_gate.len() * 2).unwrap();
    let packed_up_dev = runtime.alloc_raw(packed_up.len()).unwrap();
    let scales_up_dev = runtime.alloc_raw(scales_up.len() * 2).unwrap();
    let output_elements = m * n;
    let gate_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
    let up_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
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
    }

    let device = DeviceId::cuda(0);
    let a_shape = [m, k];
    let a_strides = [k as i64, 1];
    let b_shape = [n, k_blocks, blob_size];
    let b_strides = [(k_blocks * blob_size) as i64, blob_size as i64, 1];
    let scales_shape = [n, k_blocks];
    let scales_strides = [k_blocks as i64, 1];
    let y_shape = [m, n];
    let y_strides = [n as i64, 1];
    let activation_view = TensorView::new(
        device_ptr(activation_dev),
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
    let mut gate_out = TensorMut::new(
        device_ptr_mut(gate_out_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    );
    let mut up_out = TensorMut::new(
        device_ptr_mut(up_out_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    );
    let fused_out = TensorMut::new(
        device_ptr_mut(fused_out_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    );

    let gemv_kernel = MatMulNBitsKernel {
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
    if m == 1 {
        let selection = select_f16_gemv_variant(k, n, block_size, true, false);
        gemv_kernel
            .launch_f16_gemv_variant(
                &activation_view,
                &packed_gate_view,
                &scales_gate_view,
                true,
                None,
                None,
                &mut gate_out,
                k_blocks,
                blob_size,
                k_blocks.div_ceil(2),
                selection,
            )
            .unwrap();
        gemv_kernel
            .launch_f16_gemv_variant(
                &activation_view,
                &packed_up_view,
                &scales_up_view,
                true,
                None,
                None,
                &mut up_out,
                k_blocks,
                blob_size,
                k_blocks.div_ceil(2),
                selection,
            )
            .unwrap();
    } else {
        gemv_kernel
            .launch_f16_gemm(
                &activation_view,
                &packed_gate_view,
                &scales_gate_view,
                true,
                None,
                None,
                &mut gate_out,
                m,
                k_blocks,
                gemv_kernel.block_size * gemv_kernel.bits / 8,
                0,
            )
            .unwrap();
        gemv_kernel
            .launch_f16_gemm(
                &activation_view,
                &packed_up_view,
                &scales_up_view,
                true,
                None,
                None,
                &mut up_out,
                m,
                k_blocks,
                gemv_kernel.block_size * gemv_kernel.bits / 8,
                0,
            )
            .unwrap();
    }
    let ref_function = runtime
        .nvrtc_function(
            "matmul_nbits_ref_silu_mul",
            REF_SILU_MUL_SRC,
            "ref_silu_mul_f16",
        )
        .unwrap();
    let gate_out_ptr = cuptr(device_ptr(gate_out_dev).0);
    let up_out_ptr = cuptr(device_ptr(up_out_dev).0);
    let ref_out_ptr = cuptr(device_ptr(ref_out_dev).0);
    let output_elements_i32 = output_elements as i32;
    let mut ref_builder = runtime.stream().launch_builder(&ref_function);
    ref_builder
        .arg(&gate_out_ptr)
        .arg(&up_out_ptr)
        .arg(&ref_out_ptr)
        .arg(&output_elements_i32);
    // SAFETY: all three buffers hold `output_elements` fp16 values.
    unsafe {
        ref_builder.launch(LaunchConfig {
            grid_dim: (output_elements.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .unwrap();

    let inputs = [
        activation_view,
        packed_gate_view,
        scales_gate_view,
        packed_up_view,
        scales_up_view,
    ];
    let mut outputs = [fused_out];
    run_with_prepared_workspace(&gemv_kernel, &inputs, &mut outputs).unwrap();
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
        runtime.free_raw(gate_out_dev).unwrap();
        runtime.free_raw(up_out_dev).unwrap();
        runtime.free_raw(ref_out_dev).unwrap();
        runtime.free_raw(fused_out_dev).unwrap();
    }

    let mut max_ulp = 0i64;
    let mut nonzero = 0usize;
    for index in 0..output_elements {
        let d = f16_ulp_diff(fused[index].to_bits(), reference[index].to_bits());
        if d > 0 {
            nonzero += 1;
        }
        if d > max_ulp {
            max_ulp = d;
        }
    }
    (max_ulp, nonzero, output_elements)
}

/// One (M, K, N, seed, gamma_dtype) case of the fused gate/up SwiGLU *with an
/// RMS-norm prologue* vs the two-op reference. Reference: normalize the
/// activation with the production prefill norm kernel, then two standalone
/// projections (M==1 → General GEMV, M>1 → tiled GEMM) + reference silu_mul
/// on the normalized activation. Subject: the fused rmsnorm-prologue kernel
/// over the raw activation with gamma at slot 5. Returns
/// `(max_ulp, elements_with_nonzero_ulp, total_elements)`.
///
/// This is the RMS-norm analog of [`gate_up_swiglu_two_op_ulp_case`]: it
/// measures whether the rmsnorm decode-GEMV loop is byte-identical to the
/// two-op (prefill-equivalent) rmsnorm path, i.e. whether the "rmsnorm half"
/// is genuinely a byte-safe substitute for what `main` ships, or only
/// byte-identical to a loop-vs-loop reference.
pub(super) fn gate_up_swiglu_rmsnorm_two_op_ulp_case(
    runtime: &Arc<CudaRuntime>,
    m: usize,
    k: usize,
    n: usize,
    seed: u64,
    gamma_dtype: DataType,
) -> (i64, usize, usize) {
    const REF_SILU_MUL_SRC: &str = r#"
#include <cuda_fp16.h>
__device__ float ref_op_silu(float x) {
    if (x >= 0.0f) {
        const float denominator = __fadd_rn(1.0f, (float)exp((double)-x));
        return __fdiv_rn(x, denominator);
    }
    const float e = (float)exp((double)x);
    const float numerator = __fmul_rn(x, e);
    return __fdiv_rn(numerator, __fadd_rn(1.0f, e));
}
extern "C" __global__ void ref_silu_mul_f16(
    const __half* g, const __half* u, __half* y, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2half_rn(
            __fmul_rn(ref_op_silu(__half2float(g[i])), __half2float(u[i])));
    }
}
"#;
    let epsilon = 1e-5f32;
    let block_size = 32usize;
    let k_blocks = k / block_size;
    let blob_size = block_size / 2;

    let mut state = seed;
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
    let normalized_dev = runtime.alloc_raw(m * k * 2).unwrap();
    let output_elements = m * n;
    let gate_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
    let up_out_dev = runtime.alloc_raw(output_elements * 2).unwrap();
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
    let normalized_view = TensorView::new(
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
    let mut gate_out = TensorMut::new(
        device_ptr_mut(gate_out_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    );
    let mut up_out = TensorMut::new(
        device_ptr_mut(up_out_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    );
    let fused_out = TensorMut::new(
        device_ptr_mut(fused_out_dev),
        DataType::Float16,
        &y_shape,
        &y_strides,
        device,
    );

    let plain_kernel = MatMulNBitsKernel {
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
        rmsnorm_epsilon: epsilon,
        last_call_capture_safe: AtomicBool::new(false),
        bf16_const_cache: Bf16ConstCache::default(),
    };
    let fused_kernel = MatMulNBitsKernel {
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

    // Reference: normalize with the production prefill norm, then two-op on
    // the normalized activation (main's prefill-equivalent rmsnorm path).
    plain_kernel
        .launch_rmsnorm_prefill(
            &activation_view,
            &gamma_view,
            cuptr(device_ptr(normalized_dev).0),
            m,
        )
        .unwrap();
    if m == 1 {
        let selection = select_f16_gemv_variant(k, n, block_size, true, false);
        plain_kernel
            .launch_f16_gemv_variant(
                &normalized_view,
                &packed_gate_view,
                &scales_gate_view,
                true,
                None,
                None,
                &mut gate_out,
                k_blocks,
                blob_size,
                k_blocks.div_ceil(2),
                selection,
            )
            .unwrap();
        plain_kernel
            .launch_f16_gemv_variant(
                &normalized_view,
                &packed_up_view,
                &scales_up_view,
                true,
                None,
                None,
                &mut up_out,
                k_blocks,
                blob_size,
                k_blocks.div_ceil(2),
                selection,
            )
            .unwrap();
    } else {
        plain_kernel
            .launch_f16_gemm(
                &normalized_view,
                &packed_gate_view,
                &scales_gate_view,
                true,
                None,
                None,
                &mut gate_out,
                m,
                k_blocks,
                plain_kernel.block_size * plain_kernel.bits / 8,
                0,
            )
            .unwrap();
        plain_kernel
            .launch_f16_gemm(
                &normalized_view,
                &packed_up_view,
                &scales_up_view,
                true,
                None,
                None,
                &mut up_out,
                m,
                k_blocks,
                plain_kernel.block_size * plain_kernel.bits / 8,
                0,
            )
            .unwrap();
    }
    let ref_function = runtime
        .nvrtc_function(
            "matmul_nbits_ref_silu_mul",
            REF_SILU_MUL_SRC,
            "ref_silu_mul_f16",
        )
        .unwrap();
    let gate_out_ptr = cuptr(device_ptr(gate_out_dev).0);
    let up_out_ptr = cuptr(device_ptr(up_out_dev).0);
    let ref_out_ptr = cuptr(device_ptr(ref_out_dev).0);
    let output_elements_i32 = output_elements as i32;
    let mut ref_builder = runtime.stream().launch_builder(&ref_function);
    ref_builder
        .arg(&gate_out_ptr)
        .arg(&up_out_ptr)
        .arg(&ref_out_ptr)
        .arg(&output_elements_i32);
    // SAFETY: all three buffers hold `output_elements` fp16 values.
    unsafe {
        ref_builder.launch(LaunchConfig {
            grid_dim: (output_elements.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .unwrap();

    // Subject: the fused rmsnorm-prologue kernel over the RAW activation.
    let inputs = [
        activation_view,
        packed_gate_view,
        scales_gate_view,
        packed_up_view,
        scales_up_view,
        gamma_view,
    ];
    let mut outputs = [fused_out];
    run_with_prepared_workspace(&fused_kernel, &inputs, &mut outputs).unwrap();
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
        runtime.free_raw(normalized_dev).unwrap();
        runtime.free_raw(gate_out_dev).unwrap();
        runtime.free_raw(up_out_dev).unwrap();
        runtime.free_raw(ref_out_dev).unwrap();
        runtime.free_raw(fused_out_dev).unwrap();
    }

    let mut max_ulp = 0i64;
    let mut nonzero = 0usize;
    for index in 0..output_elements {
        let d = f16_ulp_diff(fused[index].to_bits(), reference[index].to_bits());
        if d > 0 {
            nonzero += 1;
        }
        if d > max_ulp {
            max_ulp = d;
        }
    }
    (max_ulp, nonzero, output_elements)
}
