const KERNEL_SOURCE: &str = concat!(
    include_str!("geometry.rs"),
    "\n",
    include_str!("variants.rs"),
    "\n",
    include_str!("workspace.rs"),
    "\n",
    include_str!("half_dispatch.rs"),
    "\n",
    include_str!("marlin.rs"),
    "\n",
    include_str!("prefill.rs"),
    "\n",
    include_str!("swiglu.rs"),
    "\n",
    include_str!("gemv.rs"),
    "\n",
    include_str!("accuracy.rs"),
    "\n",
    include_str!("dequant.rs"),
    "\n",
    include_str!("../matmul_nbits.rs")
);
use half::f16;

use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId};

use super::*;

fn empty_bf16_record(signature: &[(CUdeviceptr, usize)]) -> Result<PreparedBf16Constants> {
    Ok(PreparedBf16Constants {
        signature: signature.to_vec(),
        layout: bf16_constant_layout(signature)?,
        allocation: None,
    })
}

/// These ignored Marlin probes mutate process-wide dispatch settings and
/// must be invoked serially (--test-threads=1), like their Marlin flag arms.
struct TiledMarlinRoute(std::option::Option<std::ffi::OsString>);
impl TiledMarlinRoute {
    fn select() -> Self {
        let old = std::env::var_os("NXRT_DEQUANT_F16_GEMM");
        // SAFETY: only serial, explicitly ignored device probes select this arm.
        unsafe {
            std::env::set_var("NXRT_DEQUANT_F16_GEMM", "0");
        }
        Self(old)
    }
}
impl Drop for TiledMarlinRoute {
    fn drop(&mut self) {
        // SAFETY: restore before leaving the serial device probe, including unwind.
        unsafe {
            match &self.0 {
                Some(value) => std::env::set_var("NXRT_DEQUANT_F16_GEMM", value),
                None => std::env::remove_var("NXRT_DEQUANT_F16_GEMM"),
            }
        }
    }
}

/// Numerical fixtures own real backing through completion, without a kernel
/// allocation fallback. Zero-requirement decode fixtures add no allocation.
fn run_with_prepared_workspace(
    kernel: &MatMulNBitsKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    let metadata = inputs
        .iter()
        .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
        .collect::<Vec<_>>();
    let requirement = kernel.workspace_requirement_for(&metadata)?;
    let owner = if requirement.capacity.minimum() == 0 {
        None
    } else {
        Some(NativeDeviceAllocation::allocate_shared(
            &kernel.runtime,
            usize::try_from(requirement.capacity.minimum())
                .map_err(|_| error("test workspace size exceeds usize"))?,
            nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
        )?)
    };
    let view = owner.as_ref().map(|owner| {
        WorkspaceView::new(
            DevicePtrMut(raw_ptr(owner.ptr())),
            requirement.capacity.minimum() as usize,
        )
    });
    let result = kernel.run(inputs, outputs, view);
    let completion = if owner.is_some() {
        // Fixture completion must not inherit the optional eager-sync defer policy.
        kernel
            .runtime
            .stream()
            .synchronize()
            .map_err(|error| driver_err("complete MatMulNBits workspace fixture", error))
    } else {
        Ok(())
    };
    match (result, completion) {
        (Err(error), Err(completion)) => Err(super::error(format!(
            "fixture execution failed: {error}; workspace completion also failed: {completion}"
        ))),
        (Err(error), _) | (_, Err(error)) => Err(error),
        _ => Ok(()),
    }
}

#[test]
fn accuracy4_workspace_has_no_factory_owner_or_capture_resource_fallback() {
    let source = KERNEL_SOURCE
        .split("#[cfg(test)]\nmod tests")
        .next()
        .unwrap();
    assert!(!source.contains("struct Accuracy4Workspace"));
    assert!(!source.contains("accuracy4_workspace:"));
    let begin = source.find("fn launch_accuracy4_gemv(").unwrap();
    let end = source[begin..].find("fn launch_accuracy4(").unwrap() + begin;
    for bypass in [
        ".alloc_raw(",
        ".free_raw(",
        ".lock()",
        "NativeDeviceAllocation",
    ] {
        assert!(
            !source[begin..end].contains(bypass),
            "quantized activation launch must consume borrowed scratch, not {bypass}"
        );
    }
}

#[test]
fn bf16_workspace_staging_has_no_private_arena_and_checks_capture_before_casts() {
    let source = KERNEL_SOURCE
        .split("#[cfg(test)]\nmod tests")
        .next()
        .unwrap();
    assert!(!source.contains("struct Bf16Scratch"));
    assert!(!source.contains("bf16_scratch:"));
    let body = source
        .split_once("fn run_bf16(")
        .unwrap()
        .1
        .split_once("    /// Direct fp16-activation")
        .unwrap()
        .0;
    assert!(
        body.find("require_registered_workspace_capture").unwrap()
            < body.find("cache.staged").unwrap()
    );
    assert!(
        body.find("require_registered_workspace_capture").unwrap()
            < body.find("launch_cast_raw").unwrap()
    );
    assert!(!body.contains("Vec<"));
}

#[test]
fn prefill_workspace_has_no_private_temporary_allocation_fallback() {
    let source = KERNEL_SOURCE;
    for name in [
        "launch_f16_gemm_rmsnorm_prefill",
        "launch_gate_up_swiglu_prefill",
        "launch_gate_up_swiglu_rmsnorm_prefill",
    ] {
        let key = format!("fn {name}(");
        let body = source
            .split_once(&key)
            .unwrap()
            .1
            .split_once("    #[allow(clippy::too_many_arguments)]")
            .unwrap()
            .0;
        assert!(
            !body.contains(".alloc_raw("),
            "{name} regained private allocation"
        );
        assert!(
            !body.contains(".free_raw("),
            "{name} regained private retirement"
        );
    }
}

#[test]
fn bf16_staging_preserves_call_resource_initialization() {
    let source = KERNEL_SOURCE;
    let body = source
        .split_once("fn run_bf16(")
        .unwrap()
        .1
        .split_once("    /// Direct fp16-activation")
        .unwrap()
        .0;
    assert!(
        !body.contains("self.run("),
        "BF16 must not restart top-level call/resource initialization"
    );
    assert!(body.contains("self.dispatch_f16("));
}

/// Guards the `NXRT_INTERLEAVE_DEQUANT` / `NXRT_GEMV_PIPELINE`
/// levers, which the interleaved-dequant byte-identity test flips by writing
/// the PROCESS environment.
///
/// A plain mutex is not enough here, and used to be the bug: it only excludes
/// other lock *holders*, while an env var is visible to every thread in the
/// binary. Any parity test running concurrently would silently pick up the
/// lever, route through `ensure_interleaved`, allocate the interleaved
/// weights on first sight and therefore report that call capture-UNSAFE —
/// failing an assertion about a kernel it never meant to exercise, at a
/// timing that depended on the harness's thread interleaving.
///
/// So the writer takes the exclusive side and every helper that depends on
/// the levers being at their default (OFF) takes the shared side.
static INTERLEAVE_TEST_ENV_LOCK: std::sync::OnceLock<std::sync::RwLock<()>> =
    std::sync::OnceLock::new();

/// Exclusive guard that clears the dispatch levers when it drops.
///
/// Restoring the environment on the normal path only is not enough: these
/// helpers `unwrap()` their kernel runs, so a failing assertion unwinds past
/// the cleanup and leaves the lever set. The `RwLock` is then poisoned, and
/// readers — which recover with `into_inner` rather than cascade the
/// failure — would run with a lever nobody asked for, turning one real
/// failure into a run of unrelated ones. Clearing from `Drop` makes the
/// restore unwind-safe.
struct LeverEnvGuard(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

impl LeverEnvGuard {
    fn acquire() -> Self {
        Self(
            INTERLEAVE_TEST_ENV_LOCK
                .get_or_init(Default::default)
                .write()
                .unwrap_or_else(|e| e.into_inner()),
        )
    }
}

impl Drop for LeverEnvGuard {
    fn drop(&mut self) {
        // SAFETY: still inside the exclusive section, so no other thread is
        // reading the environment concurrently.
        unsafe {
            std::env::remove_var("NXRT_INTERLEAVE_DEQUANT");
            std::env::remove_var("NXRT_GENERAL_SPLITK");
            std::env::remove_var("NXRT_GEMV_PIPELINE");
            std::env::remove_var("NXRT_GATEUP_VEC");
            std::env::remove_var("NXRT_GATEUP_OCC");
        }
    }
}

/// Shared guard for a test that requires the dispatch levers to be OFF.
fn default_levers_guard() -> std::sync::RwLockReadGuard<'static, ()> {
    INTERLEAVE_TEST_ENV_LOCK
        .get_or_init(Default::default)
        .read()
        .unwrap_or_else(|e| e.into_inner())
}

// Qwen2.5-0.5B down-projection shape (K=intermediate, N=hidden). Used as a
// test fixture for the tall-skinny down variant and, transposed, as the
// gate/up shape — the runtime code never keys on these values.
const QWEN_DOWN_K: usize = 4864;
const QWEN_DOWN_N: usize = 896;
const STAGED_DOWN_REFERENCE_ENTRY: &str = "matmul_nbits_gemv_f16_scales_f16_down_staged_reference";
const STAGED_DOWN_REFERENCE_SRC: &str = r#"
extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_down_staged_reference(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    (void)block_size;
    (void)zero_points;
    (void)zp_row_bytes;
    (void)scales_fp16;
    extern __shared__ uint4 activation_shared[];
    __shared__ float warp_sums[8][8];
    const __half* __restrict__ scales =
        reinterpret_cast<const __half*>(scales_raw);
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int column_base = (int)blockIdx.x * 8;

    for (int vector = tid; vector * 8 < k; vector += (int)blockDim.x) {
        activation_shared[vector] =
            permute_activation_f16x8(activation + vector * 8);
    }
    __syncthreads();

    float values[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int block = tid; block < k_blocks; block += (int)blockDim.x) {
        const uint4 activation0 = activation_shared[block * 4];
        const uint4 activation1 = activation_shared[block * 4 + 1];
        const uint4 activation2 = activation_shared[block * 4 + 2];
        const uint4 activation3 = activation_shared[block * 4 + 3];
#pragma unroll
        for (int tile_column = 0; tile_column < 8; ++tile_column) {
            const int column = column_base + tile_column;
            if (column < n) {
                const long packed_start =
                    ((long)column * k_blocks + block) * blob_size;
                const uint4 packed_weights =
                    *reinterpret_cast<const uint4*>(packed + packed_start);
                const __half scale = scales[(long)column * k_blocks + block];
                values[tile_column] += dot_int4x32_f16_permuted_scaled(
                    packed_weights,
                    activation0,
                    activation1,
                    activation2,
                    activation3,
                    scale);
            }
        }
    }

#pragma unroll
    for (int tile_column = 0; tile_column < 8; ++tile_column) {
        const float value = warp_sum(values[tile_column]);
        if (lane == 0) {
            warp_sums[warp][tile_column] = value;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 8) {
        const int column = column_base + lane;
        float value = warp_sums[0][lane];
        value += warp_sums[1][lane];
        value += warp_sums[2][lane];
        value += warp_sums[3][lane];
        value += warp_sums[4][lane];
        value += warp_sums[5][lane];
        value += warp_sums[6][lane];
        value += warp_sums[7][lane];
        output[column] = fold_bias_f16(value, bias, column, bias_post_round);
    }
}
"#;

fn runtime() -> Option<crate::test_support::NativeRuntimeFixture> {
    crate::test_support::maybe_native_runtime()
}

fn as_bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: reinterpreting a POD slice as raw bytes for a host->device copy.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

fn as_bytes_mut<T: Copy>(values: &mut [T]) -> &mut [u8] {
    // SAFETY: reinterpreting a POD slice as raw bytes for a device->host copy.
    unsafe {
        std::slice::from_raw_parts_mut(
            values.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(values),
        )
    }
}

fn device_ptr(raw: CUdeviceptr) -> DevicePtr {
    DevicePtr(raw as usize as *const c_void)
}

fn device_ptr_mut(raw: CUdeviceptr) -> DevicePtrMut {
    DevicePtrMut(raw as usize as *mut c_void)
}

mod bf16;
mod capture;
mod dequant;
mod gates;
mod int8;
mod marlin;
mod precision;
mod swiglu;
mod variants;
mod workspace;

mod marlin_reference;
use marlin_reference::*;

mod reference;
use reference::*;

mod int8_reference;
use int8_reference::*;

mod swiglu_reference;
use swiglu_reference::*;

mod norm_reference;
use norm_reference::*;
