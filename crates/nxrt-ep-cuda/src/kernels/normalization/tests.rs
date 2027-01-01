use half::{bf16, f16};
use nxrt_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider};
use nxrt_ir::{DeviceId, compute_contiguous_strides};

use super::*;
use crate::CudaExecutionProvider;

fn skip_rmsnorm_residuals(hidden: usize) -> (Vec<f16>, Vec<f16>) {
    let residual = (0..hidden)
        .map(|index| {
            let input = f16::from_f32(((index * 37 % 101) as f32 - 50.0) / 31.0);
            let skip = f16::from_f32(((index * 17 % 67) as f32 - 33.0) / 47.0);
            let bias = f16::from_f32(((index * 11 % 29) as f32 - 14.0) / 113.0);
            f16::from_f32(input.to_f32() + skip.to_f32() + bias.to_f32())
        })
        .collect();
    let gamma = (0..hidden)
        .map(|index| f16::from_f32(0.75 + (index * 13 % 41) as f32 / 64.0))
        .collect();
    (residual, gamma)
}

fn normalize_f16(residual: &[f16], gamma: &[f16], sum_squares: f32) -> Vec<f16> {
    let inv_std = 1.0 / (sum_squares / residual.len() as f32 + 1e-5).sqrt();
    residual
        .iter()
        .zip(gamma)
        .map(|(residual, gamma)| f16::from_f32(residual.to_f32() * inv_std * gamma.to_f32()))
        .collect()
}

fn previous_shared_tree_skip_rmsnorm(residual: &[f16], gamma: &[f16]) -> Vec<f16> {
    let mut lanes = [0.0f32; NORM_BLOCK as usize];
    for (lane, sum) in lanes.iter_mut().enumerate() {
        for value in residual.iter().skip(lane).step_by(NORM_BLOCK as usize) {
            let value = value.to_f32();
            *sum += value * value;
        }
    }
    let mut offset = lanes.len() / 2;
    while offset > 0 {
        for lane in 0..offset {
            lanes[lane] += lanes[lane + offset];
        }
        offset /= 2;
    }
    normalize_f16(residual, gamma, lanes[0])
}

fn generic_warp_shuffle_skip_rmsnorm(residual: &[f16], gamma: &[f16]) -> Vec<f16> {
    let mut lanes = [0.0f32; 32];
    let pairs = residual.len() / 2;
    for (lane, sum) in lanes.iter_mut().enumerate() {
        for pair in (lane..pairs).step_by(32) {
            let first = residual[pair * 2].to_f32();
            let second = residual[pair * 2 + 1].to_f32();
            *sum += first * first;
            *sum += second * second;
        }
    }
    if !residual.len().is_multiple_of(2) {
        let tail = residual[residual.len() - 1].to_f32();
        lanes[0] += tail * tail;
    }
    let mut offset = 16;
    while offset > 0 {
        let previous = lanes;
        for lane in 0..(32 - offset) {
            lanes[lane] += previous[lane + offset];
        }
        offset /= 2;
    }
    normalize_f16(residual, gamma, lanes[0])
}

fn half4_warp_skip_rmsnorm(residual: &[f16], gamma: &[f16]) -> Vec<f16> {
    assert!(
        residual
            .len()
            .is_multiple_of(SKIP_RMSNORM_WARP_HALF4_MULTIPLE)
    );
    let mut lanes = [0.0f32; 32];
    let chunks_per_lane = residual.len() / SKIP_RMSNORM_WARP_HALF4_MULTIPLE;
    for (lane, sum) in lanes.iter_mut().enumerate() {
        let mut ss0 = 0.0f32;
        let mut ss1 = 0.0f32;
        let mut ss2 = 0.0f32;
        let mut ss3 = 0.0f32;
        for item in 0..chunks_per_lane {
            let base = (lane + item * 32) * 4;
            let value0 = residual[base].to_f32();
            let value1 = residual[base + 1].to_f32();
            let value2 = residual[base + 2].to_f32();
            let value3 = residual[base + 3].to_f32();
            ss0 += value0 * value0;
            ss1 += value1 * value1;
            ss2 += value2 * value2;
            ss3 += value3 * value3;
        }
        *sum = (ss0 + ss1) + (ss2 + ss3);
    }
    let mut offset = 16;
    while offset > 0 {
        let previous = lanes;
        for lane in 0..(32 - offset) {
            lanes[lane] += previous[lane + offset];
        }
        offset /= 2;
    }
    normalize_f16(residual, gamma, lanes[0])
}

fn fixed_seven_half4_warp_skip_rmsnorm(residual: &[f16; 896], gamma: &[f16; 896]) -> Vec<f16> {
    let mut lanes = [0.0f32; 32];
    for (lane, sum) in lanes.iter_mut().enumerate() {
        let mut ss0 = 0.0f32;
        let mut ss1 = 0.0f32;
        let mut ss2 = 0.0f32;
        let mut ss3 = 0.0f32;
        for item in 0..7 {
            let base = (lane + item * 32) * 4;
            let value0 = residual[base].to_f32();
            let value1 = residual[base + 1].to_f32();
            let value2 = residual[base + 2].to_f32();
            let value3 = residual[base + 3].to_f32();
            ss0 += value0 * value0;
            ss1 += value1 * value1;
            ss2 += value2 * value2;
            ss3 += value3 * value3;
        }
        *sum = (ss0 + ss1) + (ss2 + ss3);
    }
    let mut offset = 16;
    while offset > 0 {
        let previous = lanes;
        for lane in 0..(32 - offset) {
            lanes[lane] += previous[lane + offset];
        }
        offset /= 2;
    }
    normalize_f16(residual, gamma, lanes[0])
}

fn f16_bytes(values: &[f16]) -> &[u8] {
    // SAFETY: f16 is plain two-byte data and the byte slice retains the input lifetime.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

fn run_fp16_skip_rmsnorm_gpu(
    ep: &CudaExecutionProvider,
    hidden: usize,
) -> (Vec<f16>, Vec<f16>, Vec<f16>) {
    let shape = [1, hidden];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let gamma_shape = [hidden];
    let gamma_strides = compute_contiguous_strides(&gamma_shape)
        .expect("fixture shape has representable contiguous strides");
    let input = (0..hidden)
        .map(|index| f16::from_f32(((index * 37 % 101) as f32 - 50.0) / 31.0))
        .collect::<Vec<_>>();
    let skip = (0..hidden)
        .map(|index| f16::from_f32(((index * 17 % 67) as f32 - 33.0) / 47.0))
        .collect::<Vec<_>>();
    let gamma = (0..hidden)
        .map(|index| f16::from_f32(0.75 + (index * 13 % 41) as f32 / 64.0))
        .collect::<Vec<_>>();
    let residual = input
        .iter()
        .zip(&skip)
        .map(|(input, skip)| f16::from_f32(input.to_f32() + skip.to_f32()))
        .collect::<Vec<_>>();

    let input_buffer = ep
        .allocate(hidden * std::mem::size_of::<f16>(), 256)
        .unwrap();
    let skip_buffer = ep
        .allocate(hidden * std::mem::size_of::<f16>(), 256)
        .unwrap();
    let gamma_buffer = ep
        .allocate(hidden * std::mem::size_of::<f16>(), 256)
        .unwrap();
    let mut output_buffer = ep
        .allocate(hidden * std::mem::size_of::<f16>(), 256)
        .unwrap();
    let runtime = ep.runtime();
    unsafe {
        runtime
            .htod(f16_bytes(&input), cuptr(input_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(f16_bytes(&skip), cuptr(skip_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(f16_bytes(&gamma), cuptr(gamma_buffer.as_ptr()))
            .unwrap();
    }

    {
        let inputs = [
            TensorView::new(
                DevicePtr(input_buffer.as_ptr()),
                DataType::Float16,
                &shape,
                &strides,
                ep.device_id(),
            ),
            TensorView::new(
                DevicePtr(skip_buffer.as_ptr()),
                DataType::Float16,
                &shape,
                &strides,
                ep.device_id(),
            ),
            TensorView::new(
                DevicePtr(gamma_buffer.as_ptr()),
                DataType::Float16,
                &gamma_shape,
                &gamma_strides,
                ep.device_id(),
            ),
        ];
        let output = TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::Float16,
            &shape,
            &strides,
            ep.device_id(),
        );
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
        kernel.run(&inputs, &mut [output], None).unwrap();
    }

    let mut output_bytes = vec![0u8; hidden * std::mem::size_of::<f16>()];
    unsafe {
        runtime
            .dtoh(&mut output_bytes, cuptr(output_buffer.as_ptr()))
            .unwrap();
    }
    let output = output_bytes
        .chunks_exact(2)
        .map(|raw| f16::from_bits(u16::from_ne_bytes(raw.try_into().unwrap())))
        .collect();
    ep.deallocate(input_buffer).unwrap();
    ep.deallocate(skip_buffer).unwrap();
    ep.deallocate(gamma_buffer).unwrap();
    ep.deallocate(output_buffer).unwrap();
    (output, residual, gamma)
}

fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: f32 is plain-old-data; reinterpreting as bytes is sound.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

/// Byte-exactness gate for the native bf16 fused Skip-RMSNorm: its output and
/// residual sum must be bit-identical to the standalone decode path
/// (`Add(bf16)` then `rmsnorm_bf16`) that `optimizer.rs` folds away. This is
/// the numeric contract Chew gates: the fold only fires because the fused
/// kernel rounds the residual sum to bf16 before the RMS reduction and reuses
/// the identical block-tree summation, so no greedy token can diverge.
fn assert_bf16_skip_byte_exact(gamma_bf16: bool, stat_dtypes: [DataType; 2]) {
    let Ok(ep) = CudaExecutionProvider::new(0) else {
        eprintln!("skipping bf16 skip RMSNorm byte-exactness test: CUDA unavailable");
        return;
    };
    let hidden = 6656usize; // Muse-Glimmer-30B hidden size.
    let shape = [1usize, hidden];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let gamma_shape = [hidden];
    let gamma_strides = compute_contiguous_strides(&gamma_shape)
        .expect("fixture shape has representable contiguous strides");
    let runtime = ep.runtime();

    let input: Vec<bf16> = (0..hidden)
        .map(|i| bf16::from_f32(((i * 37 % 101) as f32 - 50.0) / 31.0))
        .collect();
    let skip: Vec<bf16> = (0..hidden)
        .map(|i| bf16::from_f32(((i * 17 % 67) as f32 - 33.0) / 47.0))
        .collect();
    // gamma as f32 values; uploaded as bf16 or f32 depending on the case.
    let gamma_f32: Vec<f32> = (0..hidden)
        .map(|i| 0.75 + (i * 13 % 41) as f32 / 64.0)
        .collect();

    // Standalone reference: `Add(bf16)` rounds each residual, then
    // `rmsnorm_bf16` normalizes it. Both are the exact production kernels.
    let residual_ref: Vec<bf16> = input
        .iter()
        .zip(&skip)
        .map(|(a, b)| bf16::from_f32(a.to_f32() + b.to_f32()))
        .collect();

    let bytes = std::mem::size_of_val(input.as_slice());
    let gamma_bytes = if gamma_bf16 {
        hidden * std::mem::size_of::<bf16>()
    } else {
        hidden * std::mem::size_of::<f32>()
    };
    let input_buffer = ep.allocate(bytes, 256).unwrap();
    let skip_buffer = ep.allocate(bytes, 256).unwrap();
    let residual_buffer = ep.allocate(bytes, 256).unwrap();
    let gamma_buffer = ep.allocate(gamma_bytes, 256).unwrap();
    let mut ref_out_buffer = ep.allocate(bytes, 256).unwrap();
    let mut y_buffer = ep.allocate(bytes, 256).unwrap();
    let mut sum_buffer = ep.allocate(bytes, 256).unwrap();
    let mut mean_buffer = ep.allocate(std::mem::size_of::<f32>(), 256).unwrap();
    let mut invstd_buffer = ep.allocate(std::mem::size_of::<f32>(), 256).unwrap();

    unsafe {
        runtime
            .htod(&f32::NAN.to_ne_bytes(), cuptr(mean_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(&f32::NAN.to_ne_bytes(), cuptr(invstd_buffer.as_ptr()))
            .unwrap();
    }
    let gamma_bf16_vec: Vec<bf16> = gamma_f32.iter().map(|v| bf16::from_f32(*v)).collect();
    unsafe {
        runtime
            .htod(bf16_bytes(&input), cuptr(input_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(bf16_bytes(&skip), cuptr(skip_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(bf16_bytes(&residual_ref), cuptr(residual_buffer.as_ptr()))
            .unwrap();
        if gamma_bf16 {
            runtime
                .htod(bf16_bytes(&gamma_bf16_vec), cuptr(gamma_buffer.as_ptr()))
                .unwrap();
        } else {
            runtime
                .htod(f32_bytes(&gamma_f32), cuptr(gamma_buffer.as_ptr()))
                .unwrap();
        }
    }

    let gamma_dtype = if gamma_bf16 {
        DataType::BFloat16
    } else {
        DataType::Float32
    };
    let gamma_view = TensorView::new(
        DevicePtr(gamma_buffer.as_ptr()),
        gamma_dtype,
        &gamma_shape,
        &gamma_strides,
        ep.device_id(),
    );

    // Reference: standalone rmsnorm_bf16 over the pre-rounded residual.
    RmsNormKernel {
        axis: -1,
        epsilon: 1e-5,
        stash: RmsNormStash::Float32,
        runtime: runtime.clone(),
        warmed_signature: Mutex::new(None),
        last_call_capture_safe: AtomicBool::new(false),
    }
    .run(
        &[
            TensorView::new(
                DevicePtr(residual_buffer.as_ptr()),
                DataType::BFloat16,
                &shape,
                &strides,
                ep.device_id(),
            ),
            gamma_view,
        ],
        &mut [TensorMut::new(
            DevicePtrMut(ref_out_buffer.as_mut_ptr()),
            DataType::BFloat16,
            &shape,
            &strides,
            ep.device_id(),
        )],
    )
    .unwrap();

    // Fused native bf16 skip kernel over the raw input/skip.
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
    kernel
        .run(
            &[
                TensorView::new(
                    DevicePtr(input_buffer.as_ptr()),
                    DataType::BFloat16,
                    &shape,
                    &strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(skip_buffer.as_ptr()),
                    DataType::BFloat16,
                    &shape,
                    &strides,
                    ep.device_id(),
                ),
                gamma_view,
            ],
            &mut [
                TensorMut::new(
                    DevicePtrMut(y_buffer.as_mut_ptr()),
                    DataType::BFloat16,
                    &shape,
                    &strides,
                    ep.device_id(),
                ),
                TensorMut::new(
                    DevicePtrMut(mean_buffer.as_mut_ptr()),
                    stat_dtypes[0],
                    &[1usize],
                    &[1i64],
                    ep.device_id(),
                ),
                TensorMut::new(
                    DevicePtrMut(invstd_buffer.as_mut_ptr()),
                    stat_dtypes[1],
                    &[1usize],
                    &[1i64],
                    ep.device_id(),
                ),
                TensorMut::new(
                    DevicePtrMut(sum_buffer.as_mut_ptr()),
                    DataType::BFloat16,
                    &shape,
                    &strides,
                    ep.device_id(),
                ),
            ],
            None,
        )
        .unwrap();
    runtime.synchronize().unwrap();
    assert!(
        kernel.last_call_capture_safe.load(Ordering::Relaxed),
        "native bf16 skip must stay capture-safe at num_groups==1"
    );

    let expected_inv = 1.0
        / (residual_ref.iter().map(|v| v.to_f32().powi(2)).sum::<f32>() / hidden as f32 + 1e-5)
            .sqrt();
    for (index, buffer) in [&mean_buffer, &invstd_buffer].into_iter().enumerate() {
        let mut bytes = [0; 4];
        unsafe {
            runtime.dtoh(&mut bytes, cuptr(buffer.as_ptr())).unwrap();
        }
        let got = if stat_dtypes[index] == DataType::BFloat16 {
            assert_eq!(
                &bytes[2..],
                &f32::NAN.to_ne_bytes()[2..],
                "BF16 stat must write exactly two bytes"
            );
            bf16::from_bits(u16::from_ne_bytes(bytes[..2].try_into().unwrap())).to_f32()
        } else {
            f32::from_ne_bytes(bytes)
        };
        let expected = if index == 0 { 0.0 } else { expected_inv };
        assert!(
            (got - expected).abs()
                < if stat_dtypes[index] == DataType::BFloat16 {
                    0.01
                } else {
                    2e-5
                },
            "stat {index} {:?}: got {got}, expected {expected}",
            stat_dtypes[index]
        );
    }

    let read_bf16 = |buffer: &nxrt_ep_api::DeviceBuffer| -> Vec<u16> {
        let mut raw = vec![0u8; bytes];
        unsafe {
            runtime.dtoh(&mut raw, cuptr(buffer.as_ptr())).unwrap();
        }
        raw.chunks_exact(2)
            .map(|c| u16::from_ne_bytes(c.try_into().unwrap()))
            .collect()
    };
    let ref_bits = read_bf16(&ref_out_buffer);
    let y_bits = read_bf16(&y_buffer);
    let sum_bits = read_bf16(&sum_buffer);
    let residual_ref_bits: Vec<u16> = residual_ref.iter().map(|v| v.to_bits()).collect();

    assert_eq!(
        sum_bits, residual_ref_bits,
        "fused residual sum must be bit-identical to standalone Add(bf16) (gamma_bf16={gamma_bf16})"
    );
    assert_eq!(
        y_bits, ref_bits,
        "fused norm output must be bit-identical to standalone Add(bf16)+rmsnorm_bf16 (gamma_bf16={gamma_bf16})"
    );

    for buffer in [
        input_buffer,
        skip_buffer,
        residual_buffer,
        gamma_buffer,
        ref_out_buffer,
        y_buffer,
        sum_buffer,
        mean_buffer,
        invstd_buffer,
    ] {
        ep.deallocate(buffer).unwrap();
    }
}

fn f32_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: f32 is plain-old-data; reinterpreting as bytes is sound.
    unsafe {
        std::slice::from_raw_parts_mut(
            values.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(values),
        )
    }
}
fn bf16_bytes(values: &[bf16]) -> &[u8] {
    // SAFETY: bf16 is plain two-byte data and the byte slice retains the input lifetime.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

fn run_bf16_norm_gpu(ep: &CudaExecutionProvider, layer_norm: bool) -> Vec<bf16> {
    let shape = [2, 5];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let param_shape = [shape[1]];
    let param_strides = compute_contiguous_strides(&param_shape)
        .expect("fixture shape has representable contiguous strides");
    let input = (0..shape.iter().product())
        .map(|index| bf16::from_f32((index as f32 - 4.5) / 3.0))
        .collect::<Vec<_>>();
    let scale = (0..shape[1])
        .map(|index| bf16::from_f32(0.75 + index as f32 * 0.125))
        .collect::<Vec<_>>();
    let bias = (0..shape[1])
        .map(|index| bf16::from_f32((index as f32 - 2.0) / 16.0))
        .collect::<Vec<_>>();
    let bytes = std::mem::size_of_val(input.as_slice());
    let param_bytes = std::mem::size_of_val(scale.as_slice());
    let input_buffer = ep.allocate(bytes, 256).unwrap();
    let scale_buffer = ep.allocate(param_bytes, 256).unwrap();
    let bias_buffer = ep.allocate(param_bytes, 256).unwrap();
    let mut output_buffer = ep.allocate(bytes, 256).unwrap();
    let runtime = ep.runtime();
    unsafe {
        runtime
            .htod(bf16_bytes(&input), cuptr(input_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(bf16_bytes(&scale), cuptr(scale_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(bf16_bytes(&bias), cuptr(bias_buffer.as_ptr()))
            .unwrap();
    }

    let x = TensorView::new(
        DevicePtr(input_buffer.as_ptr()),
        DataType::BFloat16,
        &shape,
        &strides,
        ep.device_id(),
    );
    let scale_view = TensorView::new(
        DevicePtr(scale_buffer.as_ptr()),
        DataType::BFloat16,
        &param_shape,
        &param_strides,
        ep.device_id(),
    );
    let output = TensorMut::new(
        DevicePtrMut(output_buffer.as_mut_ptr()),
        DataType::BFloat16,
        &shape,
        &strides,
        ep.device_id(),
    );
    if layer_norm {
        let bias_view = TensorView::new(
            DevicePtr(bias_buffer.as_ptr()),
            DataType::BFloat16,
            &param_shape,
            &param_strides,
            ep.device_id(),
        );
        LayerNormKernel {
            axis: -1,
            epsilon: 1e-5,
            runtime: runtime.clone(),
            warmed_signature: Mutex::new(None),
            last_call_capture_safe: AtomicBool::new(false),
        }
        .run(&[x, scale_view, bias_view], &mut [output])
        .unwrap();
    } else {
        RmsNormKernel {
            axis: -1,
            epsilon: 1e-5,
            stash: RmsNormStash::Float32,
            runtime: runtime.clone(),
            warmed_signature: Mutex::new(None),
            last_call_capture_safe: AtomicBool::new(false),
        }
        .run(&[x, scale_view], &mut [output])
        .unwrap();
    }

    let mut output_bytes = vec![0u8; bytes];
    unsafe {
        runtime
            .dtoh(&mut output_bytes, cuptr(output_buffer.as_ptr()))
            .unwrap();
    }
    let output = output_bytes
        .chunks_exact(2)
        .map(|raw| bf16::from_bits(u16::from_ne_bytes(raw.try_into().unwrap())))
        .collect();
    ep.deallocate(input_buffer).unwrap();
    ep.deallocate(scale_buffer).unwrap();
    ep.deallocate(bias_buffer).unwrap();
    ep.deallocate(output_buffer).unwrap();
    output
}

fn bf16_norm_reference(layer_norm: bool) -> Vec<bf16> {
    let groups = 2;
    let hidden = 5;
    let input = (0..groups * hidden)
        .map(|index| bf16::from_f32((index as f32 - 4.5) / 3.0).to_f32())
        .collect::<Vec<_>>();
    let scale = (0..hidden)
        .map(|index| bf16::from_f32(0.75 + index as f32 * 0.125).to_f32())
        .collect::<Vec<_>>();
    let bias = (0..hidden)
        .map(|index| bf16::from_f32((index as f32 - 2.0) / 16.0).to_f32())
        .collect::<Vec<_>>();
    let mut output = Vec::with_capacity(input.len());
    for group in input.chunks_exact(hidden) {
        if layer_norm {
            let mean = group.iter().sum::<f32>() / hidden as f32;
            let variance = group
                .iter()
                .map(|value| (value - mean) * (value - mean))
                .sum::<f32>()
                / hidden as f32;
            let inv_std = 1.0 / (variance + 1e-5).sqrt();
            output.extend((0..hidden).map(|index| {
                bf16::from_f32((group[index] - mean) * inv_std * scale[index] + bias[index])
            }));
        } else {
            let mean_square = group.iter().map(|value| value * value).sum::<f32>() / hidden as f32;
            let inv_std = 1.0 / (mean_square + 1e-5).sqrt();
            output.extend(
                (0..hidden).map(|index| bf16::from_f32(group[index] * inv_std * scale[index])),
            );
        }
    }
    output
}

/// Run `SkipSimplifiedLayerNormalization` on the GPU with fp16 activations
/// but an **fp32 gamma** (the shape Phi's cast-fold leaves behind), returning
/// `(output, residual, gamma_f32)`.
fn run_skip_rmsnorm_gpu_f32_gamma(
    ep: &CudaExecutionProvider,
    hidden: usize,
) -> (Vec<f16>, Vec<f16>, Vec<f32>) {
    let shape = [1, hidden];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let gamma_shape = [hidden];
    let gamma_strides = compute_contiguous_strides(&gamma_shape)
        .expect("fixture shape has representable contiguous strides");
    let input = (0..hidden)
        .map(|index| f16::from_f32(((index * 37 % 101) as f32 - 50.0) / 31.0))
        .collect::<Vec<_>>();
    let skip = (0..hidden)
        .map(|index| f16::from_f32(((index * 17 % 67) as f32 - 33.0) / 47.0))
        .collect::<Vec<_>>();
    // fp32 gamma with sub-fp16 precision, so the full-precision multiply is
    // observable and an fp16 gamma round-trip would perturb the result.
    let gamma = (0..hidden)
        .map(|index| 0.7501 + (index % 41) as f32 * 0.012_345)
        .collect::<Vec<f32>>();
    let residual = input
        .iter()
        .zip(&skip)
        .map(|(input, skip)| f16::from_f32(input.to_f32() + skip.to_f32()))
        .collect::<Vec<_>>();

    let input_buffer = ep
        .allocate(hidden * std::mem::size_of::<f16>(), 256)
        .unwrap();
    let skip_buffer = ep
        .allocate(hidden * std::mem::size_of::<f16>(), 256)
        .unwrap();
    let gamma_buffer = ep
        .allocate(hidden * std::mem::size_of::<f32>(), 256)
        .unwrap();
    let mut output_buffer = ep
        .allocate(hidden * std::mem::size_of::<f16>(), 256)
        .unwrap();
    let runtime = ep.runtime();
    unsafe {
        runtime
            .htod(f16_bytes(&input), cuptr(input_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(f16_bytes(&skip), cuptr(skip_buffer.as_ptr()))
            .unwrap();
        runtime
            .htod(f32_bytes(&gamma), cuptr(gamma_buffer.as_ptr()))
            .unwrap();
    }
    {
        let inputs = [
            TensorView::new(
                DevicePtr(input_buffer.as_ptr()),
                DataType::Float16,
                &shape,
                &strides,
                ep.device_id(),
            ),
            TensorView::new(
                DevicePtr(skip_buffer.as_ptr()),
                DataType::Float16,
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
        let output = TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::Float16,
            &shape,
            &strides,
            ep.device_id(),
        );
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
        kernel.run(&inputs, &mut [output], None).unwrap();
    }
    let mut output_bytes = vec![0u8; hidden * std::mem::size_of::<f16>()];
    unsafe {
        runtime
            .dtoh(&mut output_bytes, cuptr(output_buffer.as_ptr()))
            .unwrap();
    }
    let output = output_bytes
        .chunks_exact(2)
        .map(|raw| f16::from_bits(u16::from_ne_bytes(raw.try_into().unwrap())))
        .collect();
    ep.deallocate(input_buffer).unwrap();
    ep.deallocate(skip_buffer).unwrap();
    ep.deallocate(gamma_buffer).unwrap();
    ep.deallocate(output_buffer).unwrap();
    (output, residual, gamma)
}

/// warp_half4 reduction order (fp32, four accumulators) with an fp32 gamma
/// applied at full precision, matching the widened kernel.
fn half4_warp_skip_rmsnorm_f32_gamma(residual: &[f16], gamma: &[f32]) -> Vec<f16> {
    let mut lanes = [0.0f32; 32];
    let chunks_per_lane = residual.len() / SKIP_RMSNORM_WARP_HALF4_MULTIPLE;
    for (lane, sum) in lanes.iter_mut().enumerate() {
        let (mut ss0, mut ss1, mut ss2, mut ss3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for item in 0..chunks_per_lane {
            let base = (lane + item * 32) * 4;
            let v0 = residual[base].to_f32();
            let v1 = residual[base + 1].to_f32();
            let v2 = residual[base + 2].to_f32();
            let v3 = residual[base + 3].to_f32();
            ss0 += v0 * v0;
            ss1 += v1 * v1;
            ss2 += v2 * v2;
            ss3 += v3 * v3;
        }
        *sum = (ss0 + ss1) + (ss2 + ss3);
    }
    let mut offset = 16;
    while offset > 0 {
        let previous = lanes;
        for lane in 0..(32 - offset) {
            lanes[lane] += previous[lane + offset];
        }
        offset /= 2;
    }
    let inv_std = 1.0 / (lanes[0] / residual.len() as f32 + 1e-5).sqrt();
    residual
        .iter()
        .zip(gamma)
        .map(|(r, g)| f16::from_f32(r.to_f32() * inv_std * g))
        .collect()
}

/// Same reduction but accumulating the sum-of-squares in fp16 (the broken
/// contract). Used only as a mutation guard: the real kernel must diverge
/// from this.
fn f16_accumulation_skip_rmsnorm_f32_gamma(residual: &[f16], gamma: &[f32]) -> Vec<f16> {
    let mut ss = f16::from_f32(0.0);
    for r in residual {
        ss = f16::from_f32(ss.to_f32() + (r.to_f32() * r.to_f32()));
    }
    let inv_std = 1.0 / (ss.to_f32() / residual.len() as f32 + 1e-5).sqrt();
    residual
        .iter()
        .zip(gamma)
        .map(|(r, g)| f16::from_f32(r.to_f32() * inv_std * g))
        .collect()
}

mod dispatch;
mod geometry;
mod workspace;
