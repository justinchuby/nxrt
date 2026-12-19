//! CUDA-private `HalfWeightMatMul`: `Y[.., N] = X[.., K] · Wᵀ` with Float32
//! activations and a Float16/BFloat16 weight `W[N, K]` kept in its stored
//! precision (as llama.cpp's `mul_mat_vec_f` does).
//!
//! Without this lowering a half-precision projection weight is widened and
//! transposed in full on every step (`MatMul(X, Transpose(Cast(W)))`), which
//! for Gemma 4's per-layer embedding projection moves ~110 MB per token.
//!
//! * Up to [`GEMV_MAX_ROWS`] rows (decode and short verification): one warp per
//!   output column reads its weight row once, widens it exactly in registers
//!   and accumulates every activation row in Float32. No workspace, no host
//!   synchronization; capture-safe.
//! * More rows (prefill): widen `W` once into step-scoped workspace and run the
//!   cuBLASLt Float32 GEMM with `transB`, the same arithmetic as the unlowered
//!   graph.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceLifetime, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};

use crate::blas::{self, GemmDtype, GemmEx};
use crate::error::driver_err;
use crate::runtime::{CudaRuntime, cuptr};

pub(crate) const OP: &str = "HalfWeightMatMul";
/// Activation rows handled by the in-register GEMV; more rows take the GEMM.
pub(crate) const GEMV_MAX_ROWS: usize = 8;

const MODULE: &str = "half_weight_matmul_v4";
const GEMV_WARPS: u32 = 8;
const WIDEN_BLOCK: u32 = 256;
const WEIGHT_ALIGNMENT: usize = 256;

const SOURCE: &str = r#"
// Exact widening without the CUDA half headers.
template <bool BF16>
__device__ __forceinline__ float hw_widen(unsigned short bits) {
  if (BF16) {
    return __uint_as_float(((unsigned int)bits) << 16);
  }
  float out;
  asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
  return out;
}

template <bool BF16>
__device__ __forceinline__ void hw_gemv(
    const float* __restrict__ x, const unsigned short* __restrict__ w,
    float* __restrict__ y, int rows, long long n, long long k, int vectorized) {
  const int lane = threadIdx.x & 31;
  const long long col = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (col >= n) {
    return;
  }
  const unsigned short* wr = w + col * k;
  float acc[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    acc[r] = 0.0f;
  }
  if (vectorized) {
    for (long long i = (long long)lane * 8; i < k; i += 256) {
      const uint4 raw = *reinterpret_cast<const uint4*>(wr + i);
      const unsigned int parts[4] = {raw.x, raw.y, raw.z, raw.w};
      float wv[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wv[2 * j] = hw_widen<BF16>((unsigned short)(parts[j] & 0xffffu));
        wv[2 * j + 1] = hw_widen<BF16>((unsigned short)(parts[j] >> 16));
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r < rows) {
          const float4 a = *reinterpret_cast<const float4*>(x + r * k + i);
          const float4 b = *reinterpret_cast<const float4*>(x + r * k + i + 4);
          float s = acc[r];
          s = fmaf(wv[0], (a.x), s);
          s = fmaf(wv[1], (a.y), s);
          s = fmaf(wv[2], (a.z), s);
          s = fmaf(wv[3], (a.w), s);
          s = fmaf(wv[4], (b.x), s);
          s = fmaf(wv[5], (b.y), s);
          s = fmaf(wv[6], (b.z), s);
          s = fmaf(wv[7], (b.w), s);
          acc[r] = s;
        }
      }
    }
  } else {
    for (long long i = lane; i < k; i += 32) {
      const float wv = hw_widen<BF16>(wr[i]);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r < rows) {
          acc[r] = fmaf(wv, (x[r * k + i]), acc[r]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if (r < rows) {
      float s = acc[r];
      s += __shfl_xor_sync(0xffffffffu, s, 16);
      s += __shfl_xor_sync(0xffffffffu, s, 8);
      s += __shfl_xor_sync(0xffffffffu, s, 4);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      if (lane == 0) {
        y[r * n + col] = s;
      }
    }
  }
}

template <bool BF16>
__device__ __forceinline__ void hw_widen_all(
    const unsigned short* __restrict__ w, float* __restrict__ out, unsigned long long count) {
  for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < count; i += (unsigned long long)gridDim.x * blockDim.x) {
    out[i] = hw_widen<BF16>(w[i]);
  }
}

extern "C" __global__ void half_weight_gemv_bf16(
    const float* x, const unsigned short* w, float* y, int rows, long long n, long long k,
    int vectorized) {
  hw_gemv<true>(x, w, y, rows, n, k, vectorized);
}
extern "C" __global__ void half_weight_gemv_f16(
    const float* x, const unsigned short* w, float* y, int rows, long long n, long long k,
    int vectorized) {
  hw_gemv<false>(x, w, y, rows, n, k, vectorized);
}
extern "C" __global__ void half_weight_widen_bf16(
    const unsigned short* w, float* out, unsigned long long count) {
  hw_widen_all<true>(w, out, count);
}
extern "C" __global__ void half_weight_widen_f16(
    const unsigned short* w, float* out, unsigned long long count) {
  hw_widen_all<false>(w, out, count);
}
"#;

/// Whether `weight` is a stored precision this lowering reads in place.
pub(crate) fn supports_weight_dtype(weight: DataType) -> bool {
    matches!(weight, DataType::Float16 | DataType::BFloat16)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    rows: usize,
    n: usize,
    k: usize,
}

fn geometry(x: &[usize], w: &[usize]) -> Result<Geometry> {
    let (&[n, k], Some((&kx, leading))) = (w, x.split_last()) else {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep {OP}: expected X[.., K] and W[N, K], got X {x:?} and W {w:?}; bind a rank-2 projection weight"
        )));
    };
    if kx != k {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep {OP}: X inner dimension {kx} differs from W[N={n}, K={k}]; bind the projection's original input width"
        )));
    }
    let rows = leading
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .filter(|rows| rows.checked_mul(k.max(n)).is_some())
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep {OP}: X {x:?} overflows addressable elements; reduce the batch or sequence"
            ))
        })?;
    Ok(Geometry { rows, n, k })
}

pub struct HalfWeightMatMulFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for HalfWeightMatMulFactory {
    fn create(&self, _node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        // Compiled shapes decide the path before any execution; unknown
        // geometry stays out of capture until it runs.
        let rows = match input_shapes {
            [x, w] => geometry(x, w).map_or(usize::MAX, |g| g.rows),
            _ => usize::MAX,
        };
        Ok(Box::new(HalfWeightMatMulKernel::new(
            self.runtime.clone(),
            rows,
        )))
    }
}

pub(crate) struct HalfWeightMatMulKernel {
    runtime: Arc<CudaRuntime>,
    /// Activation rows of the compiled or most recent geometry.
    rows: AtomicUsize,
    /// Set after a successful eager GEMV launch; capture requires it.
    warmed: AtomicBool,
}

impl HalfWeightMatMulKernel {
    fn new(runtime: Arc<CudaRuntime>, rows: usize) -> Self {
        Self {
            runtime,
            rows: AtomicUsize::new(rows),
            warmed: AtomicBool::new(false),
        }
    }

    fn gemm_params(g: Geometry, x: u64, weight: u64, y: u64) -> GemmEx {
        // Row-major Y[M, N] is the column-major N×M matrix W·Xᵀ: W[N, K]
        // row-major is K×N column-major (transposed), X[M, K] is K×M.
        GemmEx {
            dtype: GemmDtype::F32,
            transa: true,
            transb: false,
            m: g.n,
            n: g.rows,
            k: g.k,
            alpha: 1.0,
            beta: 0.0,
            a: weight,
            lda: g.k,
            b: x,
            ldb: g.k,
            c: y,
            ldc: g.n,
            epilogue: None,
        }
    }

    fn f32_region(rows: usize, cols: usize) -> Result<usize> {
        rows.checked_mul(cols)
            .and_then(|elements| elements.checked_mul(4))
            .and_then(|bytes| bytes.checked_next_multiple_of(WEIGHT_ALIGNMENT))
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "cuda_ep {OP}: a Float32 [{rows}, {cols}] scratch region overflows addressable bytes"
                ))
            })
    }

    fn workspace_for(&self, inputs: &[TensorMetadata<'_>]) -> Result<WorkspaceRequirement> {
        let [x, w] = inputs else {
            return Ok(WorkspaceRequirement::NONE);
        };
        if x.dtype != DataType::Float32 || !supports_weight_dtype(w.dtype) {
            return Ok(WorkspaceRequirement::NONE);
        }
        let g = geometry(x.shape, w.shape)?;
        if g.rows <= GEMV_MAX_ROWS || g.n == 0 || g.k == 0 {
            return Ok(WorkspaceRequirement::NONE);
        }
        let gemm =
            blas::gemm_ex_workspace_bytes(self.runtime.blas(), &Self::gemm_params(g, 0, 0, 0))?;
        let bytes = Self::f32_region(g.n, g.k)?
            .checked_add(gemm)
            .ok_or_else(|| {
                EpError::KernelFailed(format!("cuda_ep {OP}: workspace size overflows"))
            })?;
        Ok(WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(bytes as u64),
            alignment: WEIGHT_ALIGNMENT,
            // Prefill-only scratch: retire it at the request boundary rather
            // than holding a widened copy of the weight for the session.
            lifetime: WorkspaceLifetime::StepScoped,
        })
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let (input_count, output_count) = (inputs.len(), outputs.len());
        let ([x, w], [y]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {OP}: expected inputs (X, W) and one output, got {input_count} and {output_count}"
            )));
        };
        if x.dtype != DataType::Float32 || y.dtype != DataType::Float32 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {OP}: X and Y must be Float32, got {:?} and {:?}",
                x.dtype, y.dtype
            )));
        }
        let bf16 = match w.dtype {
            DataType::BFloat16 => true,
            DataType::Float16 => false,
            other => {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {OP}: W must be Float16 or BFloat16, got {other:?}; keep the unlowered MatMul for this weight"
                )));
            }
        };
        if !x.is_contiguous() || !w.is_contiguous() || !y.is_contiguous() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {OP}: X, W and Y must be dense row-major; materialize strided views first"
            )));
        }
        let g = geometry(x.shape, w.shape)?;
        self.rows.store(g.rows, Ordering::Relaxed);
        let mut expected = x.shape.to_vec();
        *expected.last_mut().expect("geometry requires a rank-1+ X") = g.n;
        if y.shape != expected.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {OP}: Y has shape {:?}, expected {expected:?}",
                y.shape
            )));
        }
        if g.rows == 0 || g.n == 0 {
            return Ok(());
        }
        if g.k == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {OP}: an empty contraction (K = 0) is not lowered; keep the unlowered MatMul"
            )));
        }
        let x_ptr = cuptr(x.data_ptr::<u8>() as *const c_void);
        let w_ptr = cuptr(w.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(y.data_ptr_mut::<u8>() as *const c_void);
        let (n, k) = (g.n as i64, g.k as i64);
        if g.rows <= GEMV_MAX_ROWS {
            let entry = if bf16 {
                "half_weight_gemv_bf16"
            } else {
                "half_weight_gemv_f16"
            };
            let func = self.runtime.nvrtc_function(MODULE, SOURCE, entry)?;
            let rows = g.rows as i32;
            let vectorized = i32::from(
                g.k.is_multiple_of(8) && w_ptr.is_multiple_of(16) && x_ptr.is_multiple_of(16),
            );
            let grid = u32::try_from(g.n.div_ceil(GEMV_WARPS as usize)).map_err(|_| {
                EpError::KernelFailed(format!(
                    "cuda_ep {OP}: N={} exceeds the GEMV grid; split the projection",
                    g.n
                ))
            })?;
            let mut builder = self.runtime.stream().launch_builder(&func);
            builder
                .arg(&x_ptr)
                .arg(&w_ptr)
                .arg(&y_ptr)
                .arg(&rows)
                .arg(&n)
                .arg(&k)
                .arg(&vectorized);
            // SAFETY: X/W/Y are dense device tensors validated for the
            // geometry above; the vector path is taken only for 16-byte
            // aligned rows. Register-only kernel: no workspace or host sync.
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (GEMV_WARPS * 32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| driver_err("launch half_weight_gemv", e))?;
            self.warmed.store(true, Ordering::Relaxed);
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {OP}: {} activation rows take the widened-weight GEMM, which runs eagerly; capture at most {GEMV_MAX_ROWS} rows",
                g.rows
            )));
        }
        let workspace = workspace.ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep {OP}: {} rows require prepared workspace for the widened weight; prepare the kernel workspace before execution",
                g.rows
            ))
        })?;
        let widened = Self::f32_region(g.n, g.k)?;
        if workspace.bytes() < widened {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {OP}: workspace has {} bytes, the widened weight needs {widened}",
                workspace.bytes()
            )));
        }
        let widen_entry = if bf16 {
            "half_weight_widen_bf16"
        } else {
            "half_weight_widen_f16"
        };
        let func = self.runtime.nvrtc_function(MODULE, SOURCE, widen_entry)?;
        let base = workspace.ptr().0 as usize;
        let widened_ptr = cuptr(base as *const c_void);
        let count = (g.n * g.k) as u64;
        let blocks = (g.n * g.k).div_ceil(WIDEN_BLOCK as usize).clamp(1, 65_535) as u32;
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder.arg(&w_ptr).arg(&widened_ptr).arg(&count);
        // SAFETY: the workspace covers `widened` bytes (checked above) and W
        // holds `count` half elements.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (WIDEN_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_err("launch half_weight_widen", e))?;
        let gemm_workspace = WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut((base + widened) as *mut c_void),
            workspace.bytes() - widened,
        );
        let params = Self::gemm_params(g, x_ptr, widened_ptr, y_ptr);
        // SAFETY: X, the widened weight and Y are live dense allocations of
        // the planned geometry; Y aliases neither operand.
        unsafe {
            blas::governed_gemm_ex(
                self.runtime.blas(),
                self.runtime.stream_ptr(),
                &params,
                Some(gemm_workspace),
                OP,
            )?;
        }
        // Step-scoped scratch may be reclaimed once this request completes.
        self.runtime.synchronize()
    }
}

impl Kernel for HalfWeightMatMulKernel {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let [x, w] = inputs else {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {OP}: expected X and W to determine the output shape"
            )));
        };
        let g = geometry(x.shape, w.shape)?;
        let mut shape = x.shape.to_vec();
        *shape.last_mut().expect("geometry requires a rank-1+ X") = g.n;
        Ok(Some(vec![shape]))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        self.workspace_for(inputs)
            .map(nxrt_ep_api::WorkspacePreparation::Ready)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.run(inputs, outputs, kernel_execution_context.workspace())
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        false
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        // The GEMV path has fixed launch geometry and no host work; the GEMM
        // path synchronizes and runs eagerly.
        if self.rows.load(Ordering::Relaxed) > GEMV_MAX_ROWS {
            nxrt_ep_api::CaptureSupport::unsupported(
                "more than eight activation rows take the eager widened-weight GEMM",
            )
        } else if !self.warmed.load(Ordering::Relaxed) {
            nxrt_ep_api::CaptureSupport::unsupported(
                "requires a warmed eager GEMV launch at the captured geometry",
            )
        } else {
            nxrt_ep_api::CaptureSupport::Supported
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider};

    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable gpu-tests"
    )]
    fn half_weight_matmul_matches_widened_reference_for_gemv_and_gemm() {
        let ep =
            crate::CudaExecutionProvider::new_default().expect("CUDA device must be available");
        let runtime = ep.runtime();
        let upload = |bytes: &[u8]| {
            let buffer = ep.allocate(bytes.len().max(1), 256).unwrap();
            // SAFETY: the live allocation covers `bytes`.
            unsafe { runtime.htod(bytes, cuptr(buffer.as_ptr())).unwrap() };
            buffer
        };
        let n = 37usize;
        // K = 264 takes the 16-byte vector path, K = 13 the scalar path.
        for k in [264usize, 13] {
            for weight_dtype in [DataType::BFloat16, DataType::Float16] {
                let weights: Vec<f32> = (0..n * k)
                    .map(|i| ((i * 37 % 101) as f32 - 50.0) / 61.0)
                    .collect();
                let (stored, widened): (Vec<u8>, Vec<f32>) = match weight_dtype {
                    DataType::BFloat16 => (
                        weights
                            .iter()
                            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                            .collect(),
                        weights
                            .iter()
                            .map(|v| half::bf16::from_f32(*v).to_f32())
                            .collect(),
                    ),
                    _ => (
                        weights
                            .iter()
                            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                            .collect(),
                        weights
                            .iter()
                            .map(|v| half::f16::from_f32(*v).to_f32())
                            .collect(),
                    ),
                };
                let w = upload(&stored);
                // GEMV rows (1, 3, 8) and GEMM rows (9, 40).
                for rows in [1usize, 3, 8, 9, 40] {
                    let x: Vec<f32> = (0..rows * k)
                        .map(|i| (i as f32 * 0.731).sin() * 1.37 + 1.0e-3)
                        .collect();
                    let x_buffer =
                        upload(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
                    {
                        let kernel = HalfWeightMatMulKernel::new(runtime.clone(), rows);
                        assert!(
                            !matches!(
                                kernel.capture_support(),
                                nxrt_ep_api::CaptureSupport::Supported
                            ),
                            "a cold kernel must not admit capture"
                        );
                        let expected: Vec<f64> = (0..rows * n)
                            .map(|o| {
                                let (r, c) = (o / n, o % n);
                                (0..k)
                                    .map(|i| {
                                        f64::from(widened[c * k + i]) * f64::from(x[r * k + i])
                                    })
                                    .sum()
                            })
                            .collect();
                        let y = ep.allocate(rows * n * 4, 256).unwrap();
                        let ws_bytes = HalfWeightMatMulKernel::f32_region(n, k).unwrap()
                            + blas::WORKSPACE_BYTES;
                        let workspace = ep.allocate(ws_bytes, 256).unwrap();
                        let (x_shape, w_shape, y_shape) = ([rows, k], [n, k], [rows, n]);
                        let (x_st, w_st, y_st) = ([k as i64, 1], [k as i64, 1], [n as i64, 1]);
                        let inputs = [
                            TensorView::new(
                                DevicePtr(x_buffer.as_ptr()),
                                DataType::Float32,
                                &x_shape,
                                &x_st,
                                ep.device_id(),
                            ),
                            TensorView::new(
                                DevicePtr(w.as_ptr()),
                                weight_dtype,
                                &w_shape,
                                &w_st,
                                ep.device_id(),
                            ),
                        ];
                        let mut outputs = [TensorMut::new(
                            DevicePtrMut(y.as_ptr().cast_mut()),
                            DataType::Float32,
                            &y_shape,
                            &y_st,
                            ep.device_id(),
                        )];
                        kernel
                            .run(
                                &inputs,
                                &mut outputs,
                                Some(WorkspaceView::new(
                                    DevicePtrMut(workspace.as_ptr().cast_mut()),
                                    ws_bytes,
                                )),
                            )
                            .unwrap();
                        runtime.synchronize().unwrap();
                        let mut bytes = vec![0u8; rows * n * 4];
                        // SAFETY: the live buffer covers `rows * n` f32 values.
                        unsafe { runtime.dtoh(&mut bytes, cuptr(y.as_ptr())).unwrap() };
                        let actual: Vec<f32> = bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        let tolerance = 1.0e-4 * (k as f64).sqrt();
                        for (o, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                            assert!(
                                (f64::from(got) - want).abs() <= tolerance * want.abs().max(1.0),
                                "{weight_dtype:?} k={k} rows={rows} output {o}: {got} vs {want}"
                            );
                        }
                        assert_eq!(
                            matches!(
                                kernel.capture_support(),
                                nxrt_ep_api::CaptureSupport::Supported
                            ),
                            rows <= GEMV_MAX_ROWS,
                            "rows={rows}: only the GEMV path admits capture"
                        );
                    }
                }
            }
        }
    }
}
