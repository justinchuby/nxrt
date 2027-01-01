//! Vectorised transcendental primitives for the activation family (`Tanh`,
//! `Sigmoid`, `Erf`, `Gelu` in both its exact and tanh forms, `FastGelu`,
//! `QuickGelu`, `BiasGelu`).
//!
//! The MLAS-derived algorithms and coefficients retain Microsoft's MIT
//! copyright and permission notice in this crate's `MLAS_LICENSE`, independently
//! of the optional reference/vendor crate.
//!
//! # Why this exists
//!
//! The scalar kernels evaluate one `libm` transcendental per element. On this
//! class of hardware a dependent `tanhf` is ~13 ns and `f64::tanh` ~25 ns per
//! element, which is roughly two orders of magnitude above what ONNX Runtime
//! achieves for the same op. ORT's advantage is not algorithmic: MLAS ships
//! hand-written FMA3 kernels (`lib/x86_64/{Tanh,Logistic,Erf}KernelFma3.S`)
//! that evaluate a *polynomial* over a clamped range, eight lanes at a time,
//! with no branches and no libm call.
//!
//! This module reproduces those approximations in safe-ish Rust over
//! architecture intrinsics (AVX2+FMA, SSE2 or NEON), without
//! linking an external math-kernel library.
//!
//! # Numerical contract
//!
//! * The polynomials and their evaluation order are taken verbatim from
//!   `MlasTanhConstants` / `MlasLogisticConstants` (which MLAS in turn took
//!   from Eigen) and `MlasErfConstants`, so a build using this path tracks
//!   ORT's own CPU output.
//! * `erf` is the one member of the family whose scalar fallback is *more*
//!   accurate than its vector path: `libm::erf` is correctly rounded, MLAS's
//!   polynomial is only faithfully rounded (measured worst error 5.96e-8 =
//!   1 ulp below 1.0, over a 400 003-point sweep of `[-6, 6]` plus both branch
//!   boundaries). That is the same trade ORT itself makes, and 1 ulp is two
//!   orders of magnitude inside the conformance suite's `rtol=1e-4`.
//! * MLAS clamps its input to the polynomial's valid band and returns the
//!   polynomial value at the clamp point; this module *saturates* instead,
//!   substituting the exact limit outside the band. On this host the two
//!   agree bit-for-bit everywhere they were probed, `±Inf` included: the
//!   vendored `MlasComputeLogistic` returns exactly `0.0` for `sigmoid(-Inf)`
//!   and for every `x <= -18`. That is not an underflow: at the clamp point
//!   the rational evaluates to `-5.96e-8`, and `logistic.cpp`'s own *output*
//!   clamp (`std::clamp((p / q) + 0.5f, 0.0f, 1.0f)`) pins that negative
//!   value to `0.0`. Saturation is therefore an *equivalent* formulation that
//!   makes the endpoints exact by construction rather than by that accident —
//!   it is not a correctness win, and earlier revisions of this comment
//!   wrongly claimed clamping leaked `1.5e-8` at `-Inf`. It is still the
//!   formulation worth keeping: it is exact for any future constant set, and
//!   it costs nothing measurable. Note that saturation is *not* correctly
//!   rounded at the very edge of the `tanh` band: `sigmoid(18) = 1 - 1.523e-8`
//!   does round to `1.0f32`, but `tanh(9) = 1 - 3.046e-8` rounds to
//!   `0.99999994` (`0x3F7FFFFF`) because `3.046e-8` exceeds the `2.98e-8`
//!   half-ulp threshold below `1.0`. `tanh` only rounds to `1.0f32` from
//!   `|x| >= 9.010914` (the first f32 whose `tanh` does), so the substituted
//!   `±1` is one ulp high on `9 < |x| < 9.010914`. MLAS and ORT return `1.0`
//!   there too, the scaled error is `6.62e-9` against the module's asserted
//!   `4e-7` bound, and the alternative in that range is the rational's own
//!   out-of-range overshoot, so this is accepted rather than special-cased.
//! * `NaN` propagates unchanged. Both the clamp (`maxps`/`minps` with the
//!   value as the *second* operand, matching MLAS) and the saturation selects
//!   (ordered compares, which are false for `NaN`) preserve it. Measured
//!   against ORT 1.28.0 CPU, the payload and sign survive exactly
//!   (`0x7FC01234 -> 0x7FC01234`) and a signalling `NaN` is quieted with its
//!   payload kept (`0x7F800001 -> 0x7FC00001`), on both the vector and the
//!   scalar path.
//! * Signed zero is preserved: the numerator is odd, so `p * (-0.0) = -0.0`
//!   and `-0.0 / q = -0.0`.
//! * **Two deliberate divergences from ORT**, both verified by running ORT
//!   1.28.0 on identical inputs. Over 140 probed `(function, special value)`
//!   pairs these are the only two disagreements; in 32 of the remaining pairs
//!   this vector path matches ORT where the exact-libm scalar fallback does
//!   not.
//!     1. `tanh` is pinned to `[-1, 1]` (see the note at the pin site); ORT
//!        returns `1.0000001` at `x = 8.442762`.
//!     2. `tanh_gelu(-Inf)` and `quick_gelu(-Inf)` return `+0.0`, the
//!        mathematical limit; ORT evaluates `-Inf * 0` and returns `NaN`.
//!        ONNX does not specify either. The limit is pinned by
//!        `gelu_special_values`; the scalar fallback and the f64 references
//!        agree only because they carry the same explicit `-Inf` guard, so
//!        that agreement documents intent rather than corroborating it.
//!
//! # ISA dependence
//!
//! Dispatch is by runtime feature detection and only ever *adds* a path:
//! baseline SSE2 and NEON use four lanes when wider vectors are unavailable.
//! As with ORT, this means results can differ by
//! ~1e-7 relative between an AVX2 host and a non-AVX2 host. Tests therefore
//! assert an error bound against an `f64` reference rather than bit equality.

#![allow(clippy::excessive_precision)]

use crate::dtype::{output_direct_write_eligible, slice_byte_range, write_dense_f32_narrow};
use nxrt_ep_api::{Result, TensorMut};

// ---------------------------------------------------------------------------
// Direct-write plumbing
// ---------------------------------------------------------------------------

/// Apply `f` to `x` and land the result in `out`, writing straight into the
/// output tensor's storage whenever that is sound.
///
/// The obvious spelling — `let mut y = vec![0.0; n]; f(&x, &mut y);
/// write_dense_f32_narrow(op, out, &y)` — makes three passes over the data
/// (zero the scratch, compute into it, copy it out) plus an allocation. At
/// prefill sizes the activation itself is a handful of cycles per element, so
/// those extra passes, not the arithmetic, set the runtime: they cost more than
/// the kernel.
///
/// So when [`output_direct_write_eligible`] says the output is a contiguous,
/// host-visible, correctly-sized `f32` buffer that does *not* alias the input we
/// still have to read, `f` writes into it in place and the scratch disappears.
/// Any other case — f16/bf16/f64 output, a strided view, a device pointer, or
/// an in-place `y = act(y)` node where the ranges do overlap — falls back to the
/// owned buffer, which is exactly the situation `write_dense_f32_narrow` exists
/// to handle. Correctness never depends on which arm runs.
///
/// `f` must be a pure elementwise map: `y[i]` may depend on `x[i]` but on no
/// other index. The narrow-output arm below evaluates it in chunks, so a
/// closure that reads across lanes — a row-broadcast bias, say — would see a
/// different window per chunk. Those callers exist ([`write_mapped_reading`]'s
/// `also_read` cases), and declaring their extra range is what keeps them off
/// the chunked path; the gate is structural rather than a convention.
macro_rules! write_mapped {
    ($op:expr, $out:expr, $x:expr, $f:expr $(,)?) => {{
        match ($op, &mut *$out) {
            (op, out) => {
                $crate::kernels::simd_activations::prepare_mapped_reading(op, out, $x, &[], $f)
                    .and_then(|prepared| {
                        $crate::kernels::simd_activations::finish_mapped(op, out, prepared)
                    })
            }
        }
    }};
}
pub(crate) use write_mapped;

/// Bulk `f32` → 16-bit narrow writing through a raw pointer so uninitialized
/// `HostAllocator` output buffers remain sound.
///
/// # Safety
/// The caller must have confirmed the corresponding ISA is available and that
/// `dst` points to at least `src.len()` writable, 2-byte aligned `u16` slots
/// disjoint from `src`.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
type NarrowFn = unsafe fn(&[f32], *mut u16);

/// End of the fused-narrow chunk starting at `start`, for a tensor of `n`.
///
/// Absorb a short final chunk to avoid a second dispatch. Align the other
/// boundaries to full vectors for both NEON and AVX2.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
fn chunk_end(start: usize, n: usize) -> usize {
    let end = (start + NARROW_CHUNK).min(n);
    if n - end < SIMD_MIN_LEN { n } else { end }
}

/// Elements of `f32` scratch held between the kernel and the narrow when the
/// two are fused.
///
/// 8192 f32 is 32 KiB, so a chunk's intermediate is still in L1/L2 when the
/// narrow reads it back. The unfused path allocated one buffer the size of the
/// whole tensor and made three passes over it — widen, compute, narrow — which
/// on a 1 Mi tensor is 4 MB streamed twice more than it needs to be.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(miri))
))]
pub(crate) const NARROW_CHUNK: usize = 8192;

/// [`write_mapped`] for closures that read a slice *besides* `x`.
///
/// The disjointness check has to cover every buffer the closure still reads
/// once we start writing, not just the primary input. FastGelu's bias is the
/// motivating case: it is a `Cow::Borrowed` view of the bias tensor whenever
/// that tensor is contiguous `f32`, so it is live borrowed storage, and the
/// fused kernel re-reads it for every row. Were it ever handed to us aliasing
/// the output, writing row 0 would corrupt the bias that every later row still
/// depends on — and we would be holding `&mut` and `&` over the same bytes.
/// Callers declare those extra ranges here and the direct-write arm is skipped
/// when any of them overlaps the output.
#[cfg(test)]
macro_rules! write_mapped_reading {
    ($op:expr, $out:expr, $x:expr, $also_read:expr, $f:expr $(,)?) => {{
        match ($op, &mut *$out) {
            (op, out) => $crate::kernels::simd_activations::prepare_mapped_reading(
                op, out, $x, $also_read, $f,
            )
            .and_then(|prepared| {
                $crate::kernels::simd_activations::finish_mapped(op, out, prepared)
            }),
        }
    }};
}

// Overlapping inputs cannot remain function arguments while their backing is
// written through a raw output pointer: Miri strongly protects those shared
// references until this function returns. Compute first, then let the macros
// publish the owned result only after every read argument and captured read has
// left `prepare_mapped_reading`.
pub(crate) enum PreparedMapped {
    Complete,
    Owned(Vec<f32>),
}

pub(crate) fn finish_mapped(op: &str, out: &mut TensorMut, prepared: PreparedMapped) -> Result<()> {
    match prepared {
        PreparedMapped::Complete => Ok(()),
        PreparedMapped::Owned(values) => write_dense_f32_narrow(op, out, &values),
    }
}

/// [`write_mapped`] for row-broadcast closures (e.g. `BiasGelu`/`FastGelu`)
/// whose input consists of independent rows of `width` elements.
///
/// Chunks by whole rows into an L1-resident staging buffer (preserving the
/// `SIMD_MIN_LEN` tail absorption so bit-identity with single-pass execution is
/// maintained) and copies via raw pointers into `out`, staying sound on
/// uninitialized `HostAllocator` outputs without whole-tensor allocations.
macro_rules! write_mapped_rows {
    ($op:expr, $out:expr, $x:expr, $width:expr, $also_read:expr, $f:expr $(,)?) => {{
        match ($op, &mut *$out) {
            (op, out) => $crate::kernels::simd_activations::prepare_mapped_rows(
                op, out, $x, $width, $also_read, $f,
            )
            .and_then(|prepared| {
                $crate::kernels::simd_activations::finish_mapped(op, out, prepared)
            }),
        }
    }};
}
pub(crate) use write_mapped_rows;

/// Zero-allocation partition of `0..total_len` into nominal `chunk`-sized task
/// ranges, absorbing any trailing remainder shorter than [`SIMD_MIN_LEN`] into
/// the preceding task so no worker falls back to scalar arithmetic when the
/// full tensor is above the vector threshold.
#[cfg(not(miri))]
struct StagedRanges {
    total_len: usize,
    chunk: usize,
    count: usize,
}

#[cfg(not(miri))]
impl StagedRanges {
    fn new(total_len: usize, chunk: usize) -> Self {
        debug_assert!(chunk > 0 && chunk < total_len);
        let mut count = total_len.div_ceil(chunk);
        if count >= 2 && total_len - (count - 1) * chunk < SIMD_MIN_LEN {
            count -= 1;
        }
        Self {
            total_len,
            chunk,
            count,
        }
    }

    #[inline]
    fn range(&self, index: usize) -> (usize, usize) {
        let start = index * self.chunk;
        let end = if index + 1 == self.count {
            self.total_len
        } else {
            start + self.chunk
        };
        (start, end - start)
    }
}

/// Dispatches staged uninitialized writes using the same host-pool (`HOST_MIN_LEN`)
/// and native `task_runtime` (`PAR_MIN_LEN`) split policy as [`run_chunked`],
/// absorbing undersized tails via [`StagedRanges`] without heap allocation.
///
/// `#[inline(never)]` keeps this cold dispatch machinery out of hot inner loops.
#[cfg(not(miri))]
#[inline(never)]
fn dispatch_staged_uninit<F>(
    x: &[f32],
    out_uninit: &mut [std::mem::MaybeUninit<f32>],
    row_width: Option<usize>,
    run_range: F,
) where
    F: Fn(&[f32], &mut [std::mem::MaybeUninit<f32>]) + Sync,
{
    let n = x.len();
    if !dispatch_staged_split(n, row_width) {
        serial_scope(|| run_range(x, out_uninit));
        return;
    }
    let span = RawSpan {
        src: x.as_ptr(),
        dst: out_uninit.as_mut_ptr().cast::<f32>(),
    };
    dispatch_staged_ranges(n, row_width, &|start, len| {
        // SAFETY: `dispatch_staged_ranges` hands out disjoint in-bounds
        // `(start, len)` ranges of `0..n`, and `x`/`out_uninit` are disjoint.
        let (src, dst) = unsafe {
            (
                core::slice::from_raw_parts(span.src().add(start), len),
                core::slice::from_raw_parts_mut(
                    span.dst().add(start).cast::<std::mem::MaybeUninit<f32>>(),
                    len,
                ),
            )
        };
        run_range(src, dst);
    });
}

/// Source/destination base pointers shared by every staged range task.
#[derive(Clone, Copy)]
struct RawSpan {
    src: *const f32,
    dst: *mut f32,
}

// SAFETY: every task reads and writes only its own disjoint range of the span.
unsafe impl Send for RawSpan {}
unsafe impl Sync for RawSpan {}

impl RawSpan {
    #[inline(always)]
    fn src(&self) -> *const f32 {
        self.src
    }

    #[inline(always)]
    fn dst(&self) -> *mut f32 {
        self.dst
    }
}

/// Whether [`dispatch_staged_ranges`] may split `n` elements across workers;
/// `false` means the caller runs the whole span serially.
#[cfg(not(miri))]
fn dispatch_staged_split(n: usize, row_width: Option<usize>) -> bool {
    if n < HOST_MIN_LEN
        || force_serial()
        || nxrt_ep_api::host_parallel::in_host_task()
        || crate::task_runtime::pool::in_task()
    {
        return false;
    }
    if let Some(host) = nxrt_ep_api::host_parallel::current() {
        return host.prefer_host() && staged_ranges(n, row_width, true).is_some();
    }
    n >= PAR_MIN_LEN
        && rayon::current_thread_index().is_none()
        && staged_ranges(n, row_width, false).is_some()
}

#[cfg(not(miri))]
fn staged_ranges(n: usize, row_width: Option<usize>, host: bool) -> Option<StagedRanges> {
    let chunk = if host {
        match row_width {
            Some(width) => host_chunk_len_rows(n, width),
            None => host_chunk_len(n),
        }
        .map(|(chunk, _)| chunk)
    } else {
        let threads = crate::task_runtime::planning_width();
        match row_width {
            Some(width) => par_chunk_len_rows(n, width, threads),
            None => par_chunk_len(n, threads),
        }
    }?;
    let ranges = StagedRanges::new(n, chunk);
    (ranges.count >= 2).then_some(ranges)
}

/// Runs `run(start, len)` over the host-pool (`HOST_MIN_LEN`) or native
/// `task_runtime` (`PAR_MIN_LEN`) partition of `0..n`, each range once and
/// inside [`serial_scope`]. Callers check [`dispatch_staged_split`] first.
#[cfg(not(miri))]
#[inline(never)]
fn dispatch_staged_ranges(n: usize, row_width: Option<usize>, run: &(dyn Fn(usize, usize) + Sync)) {
    if let Some(host) = nxrt_ep_api::host_parallel::current() {
        if let Some(ranges) = staged_ranges(n, row_width, true) {
            host.run(ranges.count, &|index| {
                let (start, len) = ranges.range(index);
                serial_scope(|| run(start, len));
            });
            return;
        }
    } else if let Some(ranges) = staged_ranges(n, row_width, false) {
        let ranges = &ranges;
        crate::task_runtime::for_each_range(ranges.count, 1, |start_idx, end_idx| {
            for index in start_idx..end_idx {
                let (start, len) = ranges.range(index);
                serial_scope(|| run(start, len));
            }
        });
        return;
    }
    serial_scope(|| run(0, n));
}

/// Elements staged in L1 between an elementwise kernel and its store.
const STAGE_CHUNK: usize = 8192;

/// Evaluates `f` over `len` elements from `src` in L1-sized stages and stores
/// each stage to `dst` through a raw pointer.
///
/// Stages absorb a trailing remainder shorter than [`SIMD_MIN_LEN`], so every
/// element takes the same vector or scalar path as one whole-slice call.
///
/// # Safety
/// `src` must be valid for reads and `dst` valid for writes of `len` aligned
/// `f32`s, and the two must either be disjoint or identical (`src == dst`).
/// Each stage's shared borrow of `src` ends before that stage is written back,
/// so the identical case never overlaps a live reference with a write.
unsafe fn run_staged_raw<F>(src: *const f32, dst: *mut f32, len: usize, f: &F)
where
    F: Fn(&[f32], &mut [f32]),
{
    let mut stage = [0.0f32; STAGE_CHUNK + SIMD_MIN_LEN];
    let mut start = 0usize;
    while start < len {
        let mut end = (start + STAGE_CHUNK).min(len);
        if len - end < SIMD_MIN_LEN {
            end = len;
        }
        let chunk_len = end - start;
        let buf = &mut stage[..chunk_len];
        // SAFETY: `start..end` lies within the caller's `len` readable elements.
        f(
            unsafe { core::slice::from_raw_parts(src.add(start), chunk_len) },
            buf,
        );
        // SAFETY: `dst[start..end]` is writable and disjoint from `stage`.
        unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), dst.add(start), chunk_len) };
        start = end;
    }
}

/// [`write_f32_staged_uninit`] for an in-place `y = f(y)` node whose input and
/// output are the same `n` contiguous `f32`s.
///
/// Each stage is read through a short-lived shared slice, computed into L1
/// scratch, and stored back with raw pointers after that borrow ends, so the
/// input and output are never borrowed as overlapping `&` and `&mut`. Results
/// and parallel partitioning match the disjoint path exactly.
///
/// # Safety
/// `data` must be valid for reads and writes of `n` aligned, initialized `f32`s,
/// with no live Rust reference to them for the duration of the call.
pub(crate) unsafe fn write_f32_staged_in_place<F>(data: *mut f32, n: usize, f: F)
where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    if n == 0 {
        return;
    }
    let span = RawSpan {
        src: data,
        dst: data,
    };
    let run = |start: usize, len: usize| {
        // SAFETY: each range is in-bounds and touched by exactly one task;
        // `src == dst` satisfies `run_staged_raw`'s identical-span contract.
        unsafe { run_staged_raw(span.src().add(start), span.dst().add(start), len, &f) }
    };
    // Workers start in the standard FP mode, so a caller with a different
    // mode (e.g. DAZ/FTZ) stays serial to keep subnormal results unchanged.
    #[cfg(not(miri))]
    if crate::task_runtime::caller_has_standard_fp_mode() && dispatch_staged_split(n, None) {
        dispatch_staged_ranges(n, None, &|start, len| {
            let _fp = crate::task_runtime::StandardFpModeGuard::enter();
            run(start, len);
        });
        return;
    }
    serial_scope(|| run(0, n));
}

/// L1-staged elementwise f32 writer into potentially uninitialized `out_uninit`.
///
/// Chunks into `8192`-element L1 buffers (absorbing any trailing `< SIMD_MIN_LEN`
/// elements so vector/scalar dispatch stays bit-identical to a single pass),
/// preserves the host-pool (`HOST_MIN_LEN`) and Rayon (`PAR_MIN_LEN`) split
/// policies with tail-merged task boundaries on non-Miri builds, and copies
/// each chunk via `copy_nonoverlapping` so `&mut [f32]` is never formed over
/// uninitialized `HostAllocator` output storage.
pub(crate) fn write_f32_staged_uninit<F>(
    x: &[f32],
    out_uninit: &mut [std::mem::MaybeUninit<f32>],
    f: F,
) where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    assert_eq!(x.len(), out_uninit.len());
    let n = x.len();
    if n == 0 {
        return;
    }
    let run_staged = |src: &[f32], dst: &mut [std::mem::MaybeUninit<f32>]| {
        // SAFETY: `src` and `dst` are equal-length disjoint slices.
        unsafe { run_staged_raw(src.as_ptr(), dst.as_mut_ptr().cast::<f32>(), src.len(), &f) }
    };

    #[cfg(not(miri))]
    {
        dispatch_staged_uninit(x, out_uninit, None, run_staged);
    }
    #[cfg(miri)]
    {
        serial_scope(|| run_staged(x, out_uninit));
    }
}

pub(crate) fn prepare_mapped_rows<F>(
    op: &str,
    out: &mut TensorMut,
    x: &[f32],
    width: usize,
    also_read: &[core::ops::Range<usize>],
    f: F,
) -> Result<PreparedMapped>
where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    crate::dtype::validate_host_output(op, out)?;
    let n = x.len();
    let mut reads = Vec::with_capacity(1 + also_read.len());
    reads.push(slice_byte_range(x));
    reads.extend_from_slice(also_read);
    if output_direct_write_eligible(out, n, &reads) {
        if n == 0 {
            return Ok(PreparedMapped::Complete);
        }
        if width != 0 && n.is_multiple_of(width) {
            // SAFETY: `output_direct_write_eligible` confirmed a validated,
            // aligned, contiguous Host Float32 tensor holding `n` elements
            // disjoint from `x` and `also_read`. Writing through
            // `&mut [MaybeUninit<f32>]` stays sound on uninitialized outputs.
            let out_uninit = unsafe {
                std::slice::from_raw_parts_mut(out.data_ptr_mut::<std::mem::MaybeUninit<f32>>(), n)
            };
            const STAGE_TARGET: usize = 8192;
            let min_rows_for_simd = SIMD_MIN_LEN.div_ceil(width).max(1);
            let rows_per_stage = (STAGE_TARGET / width).max(min_rows_for_simd);
            // Only whole rows whose total elements are strictly `< SIMD_MIN_LEN`
            // can ever be absorbed into a stage; for `width >= SIMD_MIN_LEN`
            // this is 0 so common widths like 4096 stay entirely on the stack.
            let max_absorbed_rows = (SIMD_MIN_LEN - 1) / width;
            let max_stage_elems_cap = rows_per_stage
                .saturating_add(max_absorbed_rows)
                .saturating_mul(width);
            let run_row_range = |src: &[f32], dst: &mut [std::mem::MaybeUninit<f32>]| {
                let total_rows = src.len() / width;
                let needed = max_stage_elems_cap.min(src.len());
                let mut stack_buf = [0.0f32; STAGE_TARGET + SIMD_MIN_LEN];
                let mut heap_buf = Vec::new();
                let stage_storage: &mut [f32] = if needed <= stack_buf.len() {
                    &mut stack_buf[..needed]
                } else {
                    heap_buf.resize(needed, 0.0);
                    &mut heap_buf
                };
                let mut row = 0usize;
                while row < total_rows {
                    let mut end_row = (row + rows_per_stage).min(total_rows);
                    if (total_rows - end_row) * width < SIMD_MIN_LEN {
                        end_row = total_rows;
                    }
                    let start = row * width;
                    let end = end_row * width;
                    let len = end - start;
                    let mid = &mut stage_storage[..len];
                    f(&src[start..end], mid);
                    // SAFETY: `dst[start..end]` covers `len` aligned writable slots disjoint from `mid`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            mid.as_ptr(),
                            dst[start..end].as_mut_ptr().cast::<f32>(),
                            len,
                        );
                    }
                    row = end_row;
                }
            };
            #[cfg(not(miri))]
            {
                dispatch_staged_uninit(x, out_uninit, Some(width), run_row_range);
            }
            #[cfg(miri)]
            {
                serial_scope(|| run_row_range(x, out_uninit));
            }
            return Ok(PreparedMapped::Complete);
        }
    }
    let mut y = vec![0.0f32; n];
    serial_scope(|| f(x, &mut y));
    Ok(PreparedMapped::Owned(y))
}

pub(crate) fn prepare_mapped_reading<F>(
    op: &str,
    out: &mut TensorMut,
    x: &[f32],
    also_read: &[core::ops::Range<usize>],
    f: F,
) -> Result<PreparedMapped>
where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    crate::dtype::validate_host_output(op, out)?;
    let n = x.len();
    let eligible = if also_read.is_empty() {
        output_direct_write_eligible(out, n, &[slice_byte_range(x)])
    } else {
        let mut reads = Vec::with_capacity(1 + also_read.len());
        reads.push(slice_byte_range(x));
        reads.extend_from_slice(also_read);
        output_direct_write_eligible(out, n, &reads)
    };
    if eligible {
        if n == 0 {
            return Ok(PreparedMapped::Complete);
        }
        if also_read.is_empty() {
            // SAFETY: `output_direct_write_eligible` confirmed a validated,
            // aligned, contiguous Host Float32 tensor holding `n` elements
            // disjoint from `x`. Staging through L1 and writing via raw
            // pointers stays sound on uninitialized `HostAllocator` outputs.
            let dst_uninit = unsafe {
                std::slice::from_raw_parts_mut(out.data_ptr_mut::<std::mem::MaybeUninit<f32>>(), n)
            };
            write_f32_staged_uninit(x, dst_uninit, f);
            return Ok(PreparedMapped::Complete);
        }
    }
    // Fuse the kernel and the narrow for a contiguous 16-bit output, the shape
    // every f16/bf16 activation lands in. Chunking keeps each intermediate in
    // L1 instead of writing a tensor-sized `f32` buffer out to memory and
    // reading all of it back.
    //
    // Approximate kernels keep the same arithmetic for all slice lengths.
    // Align stages to vector lanes and absorb tiny tails to avoid extra calls.
    #[cfg(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "aarch64", not(miri))
    ))]
    if also_read.is_empty() && n != 0 && out.is_contiguous() && out.numel() == n {
        use nxrt_ir::DataType;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let narrow: Option<NarrowFn> = {
            use crate::dtype::{bf16x, f16c};
            match out.dtype {
                DataType::Float16 if f16c::available() => Some(f16c::narrow_ptr),
                DataType::BFloat16 if bf16x::available() => Some(bf16x::narrow_ptr),
                _ => None,
            }
        };
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        let narrow: Option<NarrowFn> = match out.dtype {
            DataType::Float16 => Some(crate::dtype::neon_f32_to_f16_bulk_ptr),
            DataType::BFloat16 => Some(crate::dtype::neon_f32_to_bf16_bulk_ptr),
            _ => None,
        };
        if let Some(narrow) = narrow {
            let out_ptr = out.data_ptr_mut::<u16>();
            let out_bytes = n
                .checked_mul(2)
                .and_then(|bytes| (out_ptr as usize).checked_add(bytes))
                .map(|end| (out_ptr as usize)..end);
            let x_bytes = slice_byte_range(x);
            // Mixed-dtype callers can still borrow x from the output's bytes.
            // Verify alignment, non-wrapping extent, and disjointness; write
            // through raw pointers so uninitialized HostAllocator outputs stay sound.
            if out_ptr.is_aligned()
                && let Some(out_bytes) = out_bytes
                && !crate::dtype::byte_ranges_overlap(&x_bytes, &out_bytes)
            {
                // The final chunk can absorb a short tail, so size for that.
                let mut scratch = vec![0.0f32; (NARROW_CHUNK + SIMD_MIN_LEN).min(n)];
                // Serial for the same reason the unfused arm is: see `serial_scope`.
                serial_scope(|| {
                    let mut start = 0;
                    while start < n {
                        let end = chunk_end(start, n);
                        let mid = &mut scratch[..end - start];
                        f(&x[start..end], mid);
                        // SAFETY: ISA availability, alignment, and disjointness
                        // were verified above; `start..end` lies within `0..n`.
                        unsafe { narrow(mid, out_ptr.add(start)) };
                        start = end;
                    }
                });
                return Ok(PreparedMapped::Complete);
            }
        }
    }
    let mut y = vec![0.0f32; n];
    // Serial on purpose: see `serial_scope`. This arm always ends in a full
    // serial pass over `y`, so splitting the kernel only costs locality.
    serial_scope(|| f(x, &mut y));
    Ok(PreparedMapped::Owned(y))
}

/// Smallest slice length for which the vector path is worth its dispatch
/// overhead. Below this the scalar loop wins (measured: crossover sits between
/// 8 and 32 elements; 32 is the conservative side of it).
///
/// Only bit-equivalent kernels may use this crossover. A one-ulp shift
/// in an activation can change a downstream quantized code.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const SIMD_MIN_LEN: usize = 32;

/// Smallest slice length worth splitting across threads.
///
/// These kernels are memory-bound at length, so the payoff is real bandwidth,
/// not arithmetic: one core cannot saturate this socket's memory controllers.
/// Below the threshold the fork/join costs more than the work it hands out, so
/// the split has to earn its place.
///
/// **This threshold is set by what the split costs inside a real session, not
/// by what it costs in a benchmark loop.** A rayon worker parks when it runs
/// out of work, and a session hands the pool one short burst per node with
/// non-trivial gaps in between, so nearly every call pays to wake the pool
/// again. A tight benchmark loop never sees that, because it keeps the workers
/// spinning. Measured through a real ORT session, our EP against ORT's CPU EP
/// on the same graph and the same input:
///
/// | elements | `PAR_MIN_LEN` 16 Ki | `PAR_MIN_LEN` 1 Mi |
/// |---|---|---|
/// | 16384 | 0.19x | 1.20x |
/// | 32768 | 0.17x | 1.43x |
/// | 65536 | 0.16x | 1.60x |
/// | 131072 | 0.21x | 1.68x |
/// | 262144 | 0.98x | 1.80x |
///
/// (`Sqrt`, f32, ORT 1.28.0. Both sides at `intra_op_num_threads = 1`; ours
/// additionally at `RAYON_NUM_THREADS = 32`, so the comparison is our
/// *parallel* kernel against single-threaded ORT — which is what makes the
/// wake-up visible. p50 of 200 interleaved runs, our EP's assignment asserted
/// from ORT's profiler.) The wake-up costs ~50 us and the work below a megabyte is worth less
/// than that, so the old 16 Ki threshold turned a 1.2-1.8x win into a 5x loss
/// on exactly the sizes a decode step uses.
///
/// One threshold for every kernel is a simplification, and a measured one.
/// A later 16-thread sweep found the expensive kernels want it lower: dropping
/// `PAR_MIN_LEN` to 256 Ki made `Gelu` 1.26-2.35x faster over 256 Ki - 2 Mi,
/// `Erf` 1.23-1.78x and `FastGelu` 1.28-2.03x, while making `Sqrt` at 256 Ki
/// *2.3x slower*. Break-even scales with per-element cost, and `Sqrt` — the
/// cheapest, most bandwidth-bound kernel here — is the one this constant was
/// derived from, so it is conservative for the transcendentals. Splitting it
/// into a per-kernel cost class needs the class plumbed through four generic
/// entry points and is left to a follow-up; this value is the safe one,
/// because being too high costs throughput while being too low cost 5x.
///
/// Kept well above [`SIMD_MIN_LEN`] so that every chunk is still long enough to
/// take the vector path. That matters for more than speed: the scalar and
/// vector paths are not bit-identical for the approximated kernels, so a chunk
/// that fell back to scalar would make the result depend on the thread count.
pub(crate) const PAR_MIN_LEN: usize = 1_048_576;

/// Minimum elements per thread.
///
/// A chunk shorter than this spends more time waking the worker that runs it
/// than the worker saves. At the measured ~50 us wake-up and ~0.3 ns/element,
/// break-even is around 160 Ki elements per chunk; 256 Ki keeps a margin and
/// still splits a 4 Mi prefill sixteen ways.
const PAR_MIN_CHUNK: usize = 262_144;

thread_local! {
    /// Set while a caller has to keep the f32 kernel on one thread.
    ///
    /// The f16/bf16 activations are a sandwich: widen the input into an f32
    /// scratch, run the kernel, narrow the scratch back. Only the middle layer is
    /// parallelisable here, and splitting just that layer measured *slower* than
    /// leaving it alone — on a 2M-element prefill, Sqrt/f16 dropped to 0.59x and
    /// Tanh/f16 to 0.79x against the same binary at one thread. Spreading the
    /// scratch across sixteen private caches only to have a serial narrow pull all
    /// 8 MB of it back costs more locality than the arithmetic saves, and it makes
    /// the result wildly variable (bf16 prefill ranged 1.6-3.4 ns/element across
    /// repeats where f32 held to +/-5%).
    ///
    /// So the narrow-output arm of `write_mapped_reading` runs the kernel under
    /// this guard and takes the serial path, which is exactly what it did before.
    /// The fix for f16/bf16 is to fuse widen, compute and narrow into a single
    /// pass per chunk so each thread keeps its slice in L2 — a different change,
    /// and one that has to be measured on its own.
    static FORCE_SERIAL: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Runs `f` with the elementwise kernels' parallel split disabled.
///
/// Restores the previous value on unwind as well as on return. A leaked flag
/// would only cost speed, never correctness -- serial and parallel results are
/// bit-identical -- but it would leave that thread quietly serialised for every
/// later activation, which is a hard bug to find afterwards.
pub(crate) fn serial_scope<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_SERIAL.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(FORCE_SERIAL.with(|c| c.replace(true)));
    f()
}

#[inline]
fn force_serial() -> bool {
    FORCE_SERIAL.with(core::cell::Cell::get)
}

/// Chunk length for [`run_chunked`], or `None` to run the slice in one call.
///
/// Split out from the execution so the boundaries can be swept over thread
/// counts this machine does not have. Rounding to eight lanes keeps every
/// chunk on an AVX2 vector boundary, and the [`PAR_MIN_CHUNK`] floor keeps
/// each one long enough to stay on the vector path — a chunk that fell back to
/// scalar would round differently from its neighbours.
#[inline]
fn par_chunk_len(len: usize, threads: usize) -> Option<usize> {
    if threads < 2 {
        return None;
    }
    let chunk = len.div_ceil(threads).max(PAR_MIN_CHUNK).next_multiple_of(8);
    (chunk < len).then_some(chunk)
}

/// Chunks to cut `len` into when the *host* runtime owns the pool.
///
/// The rayon split asks the pool how wide it is and cuts exactly that many
/// pieces, because a rayon `par_chunks` costs a wake-up per piece and handing
/// it more pieces than threads is wasted scheduling. The host pool is the
/// opposite: it is already spinning, we cannot ask ORT how many intra-op
/// threads it was given, and `TrySimpleParallelFor` claims indices
/// dynamically. So we cut by *size* rather than by thread count and let the
/// host decide how many of its threads to point at the result.
///
/// Cutting by size rather than by pool width is also a **correctness**
/// property, not only a scheduling one: the chunk boundaries — and therefore
/// the exact bit pattern of the output — depend only on `len`, never on how
/// many intra-op threads the session happens to have. The same tensor produces
/// the same bits whether it is run at `intra_op = 1` or `16`, so a result can
/// never move when the session is reconfigured. Had we cut by pool width (as
/// the rayon path does), reducing `intra_op` would re-chunk the slice and
/// perturb the last-lane rounding of the split boundaries.
///
/// [`HOST_MIN_CHUNK`] is the floor, so a chunk is never too short to be worth
/// dispatching or to stay on the vector path; this cap is the other end, and
/// keeps a very long slice from turning into thousands of tiny tasks. Raising
/// it to 256 or 1024 measured within noise of 64 at every size swept, so 64 —
/// four tasks per thread on a sixteen-thread session, enough for the host to
/// balance with — is the one that dispatches least.
const MAX_HOST_CHUNKS: usize = 64;

/// Length below which the host split is not worth dispatching.
///
/// Sixteen times lower than [`PAR_MIN_LEN`], and for a concrete reason: that
/// constant pays for waking rayon's workers, and ORT's intra-op workers are
/// already awake — they spin. Measured at `intra_op = 16` against ORT's own
/// CPU EP, splitting a 256 Ki slice on the host pool instead of leaving it
/// whole moved `Gelu` from 0.15x to 0.94x, `FastGelu` 0.11x to 0.64x, `Erf`
/// 0.24x to 1.33x and `Sqrt` 0.19x to 0.91x. At 64 Ki the split still helps
/// (`Tanh` 0.40x to 1.36x, `Relu` 0.61x to 1.12x); at 16 Ki it stopped
/// mattering, every gate measuring within noise of every other, so this is the
/// last length where the evidence is one-sided.
const HOST_MIN_LEN: usize = 65_536;

/// Shortest chunk worth handing to one of the host's threads.
///
/// [`PAR_MIN_CHUNK`] is 256 Ki because a rayon wake-up costs ~50 us. A host
/// task costs a fraction of that, and the sweep is monotone in this direction:
/// at `intra_op = 16` over 64 Ki - 1 Mi, dropping the floor from 256 Ki to
/// 64 Ki to 16 Ki to 4 Ki improved almost every op at almost every size
/// (`Erf` at 256 Ki: 0.18x, 0.33x, 0.79x, 1.02x against ORT; `Gelu`: 0.16x,
/// 0.31x, 0.90x, 0.98x). 4 Ki is where it flattened.
const HOST_MIN_CHUNK: usize = 4_096;

/// Chunk length and count for the host-pool split, or `None` to stay whole.
#[inline]
fn host_chunk_len(len: usize) -> Option<(usize, usize)> {
    if len < HOST_MIN_LEN {
        return None;
    }
    let chunk = len
        .div_ceil(MAX_HOST_CHUNKS)
        .max(HOST_MIN_CHUNK)
        .next_multiple_of(8);
    (chunk < len).then(|| (chunk, len.div_ceil(chunk)))
}

/// [`host_chunk_len`] for the bias-fused kernels: whole multiples of `width`.
#[inline]
fn host_chunk_len_rows(len: usize, width: usize) -> Option<(usize, usize)> {
    if width == 0 || len < HOST_MIN_LEN {
        return None;
    }
    let rows = len
        .div_ceil(width)
        .div_ceil(MAX_HOST_CHUNKS)
        .max(HOST_MIN_CHUNK.div_ceil(width));
    let chunk = rows.checked_mul(width)?;
    (chunk < len).then(|| (chunk, len.div_ceil(chunk)))
}

/// `input`/`output` as raw pointers, so the host's threads can share them.
///
/// Rayon proves disjointness with `par_chunks_mut`; the host pool has no such
/// API, so the split is done by index arithmetic and the disjointness argument
/// moves into [`run_on_host`].
struct HostChunks {
    input: *const f32,
    output: *mut f32,
    len: usize,
    chunk: usize,
}

// SAFETY: the only thing shared across threads is a pair of pointers plus the
// two lengths needed to derive a chunk from an index. `run_on_host` gives each
// index a disjoint half-open range of both slices, and `HostParallel::run`
// promises each index runs exactly once, so no two threads ever hold
// overlapping references to the output.
unsafe impl Sync for HostChunks {}

impl HostChunks {
    /// Runs `body` on the `index`-th chunk of the input and output slices.
    ///
    /// Takes the body rather than returning the two slices so that the
    /// caller's closure captures the whole `&HostChunks` — which is `Sync` —
    /// instead of the raw pointer fields individually, which are not.
    ///
    /// # Safety
    ///
    /// `index` must be below the chunk count this was built for, and no two
    /// live calls may share one: the `&mut` handed to `body` is only unique
    /// because distinct indices give disjoint ranges.
    unsafe fn run_chunk<F>(&self, index: usize, body: &F)
    where
        F: Fn(&[f32], &mut [f32]),
    {
        let start = index * self.chunk;
        // The last chunk is short whenever `chunk` does not divide `len`.
        let this = self.chunk.min(self.len - start);
        // SAFETY: `start + this <= len` by construction, and the caller
        // guarantees no other thread holds this range.
        let (input, output) = unsafe {
            (
                core::slice::from_raw_parts(self.input.add(start), this),
                core::slice::from_raw_parts_mut(self.output.add(start), this),
            )
        };
        body(input, output);
    }
}

/// Runs `body` on the host runtime's pool if this session has one worth using.
///
/// Returns whether `body` was run at all; a `false` return leaves `output`
/// untouched and the caller free to pick another split.
///
/// `#[inline(never)]` on purpose. Everything here is cold -- the decision is a
/// relaxed load, and the split it guards only happens inside an ORT session
/// whose pool has been proven parallel -- while `run_chunked`'s callers are the
/// hottest elementwise kernels in the crate. Inlining it grew `run_chunked`
/// enough to repartition codegen units: at `intra_op = 1` it cost `Relu` 34% at
/// 1 Mi (236 -> 315 us) with no path change at all, the same failure mode as
/// the instantiation note on `clip_chunked`.
#[inline(never)]
fn try_host<F>(input: &[f32], output: &mut [f32], body: &F) -> bool
where
    F: Fn(&[f32], &mut [f32]) + Sync + Send,
{
    let Some(host) = nxrt_ep_api::host_parallel::current() else {
        return false;
    };
    if !host.prefer_host() {
        return false;
    }
    match host_chunk_len(input.len()) {
        Some((chunk, count)) => run_on_host(host, input, output, chunk, count, body),
        // Too short to split across the host's threads. Our own pool is not
        // the answer either: it would be a second pool on the same cores.
        None => body(input, output),
    }
    true
}

/// [`try_host`] for the row-shaped split. Outlined for the same reason.
#[inline(never)]
fn try_host_rows<F>(input: &[f32], output: &mut [f32], width: usize, body: &F) -> bool
where
    F: Fn(&[f32], &mut [f32]) + Sync + Send,
{
    let Some(host) = nxrt_ep_api::host_parallel::current() else {
        return false;
    };
    if !host.prefer_host() {
        return false;
    }
    match host_chunk_len_rows(input.len(), width) {
        Some((chunk, count)) => run_on_host(host, input, output, chunk, count, body),
        None => body(input, output),
    }
    true
}

/// Splits `input`/`output` into `count` chunks of `chunk` and runs `body` on
/// each one on the host runtime's pool.
///
/// Bit-identical to calling `body` on the whole slice, but *not* because every
/// chunk is vector-shaped — the last one usually is not: `host_chunk_len`
/// rounds the chunk up, so a length of 65537 ends with a chunk of one. It
/// holds because every chunk *starts* on an 8-lane boundary and every chunk
/// runs the same kernel, which handles its own remainder with a masked tail.
/// The scalar-versus-vector decision is taken once, on the whole slice, before
/// any of this: no chunk can take a path its neighbours did not. A kernel that
/// fell back to scalar arithmetic per chunk, or that reduced across elements,
/// would break this and must not be handed to it.
fn run_on_host<F>(
    host: nxrt_ep_api::HostParallel,
    input: &[f32],
    output: &mut [f32],
    chunk: usize,
    count: usize,
    body: &F,
) where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    debug_assert_eq!(input.len(), output.len());
    debug_assert!(chunk > 0 && count > 0);
    let shared = HostChunks {
        input: input.as_ptr(),
        output: output.as_mut_ptr(),
        len: input.len(),
        chunk,
    };
    let shared = &shared;
    host.run(count, &|index| {
        // SAFETY: `HostParallel::run` invokes every index in `0..count`
        // exactly once, so this call owns its range for its whole duration.
        unsafe { shared.run_chunk(index, body) };
    });
}

/// Chunk length for [`run_chunked_rows`], always a whole multiple of `width`.
#[inline]
fn par_chunk_len_rows(len: usize, width: usize, threads: usize) -> Option<usize> {
    if threads < 2 || width == 0 {
        return None;
    }
    let rows = len
        .div_ceil(width)
        .div_ceil(threads)
        .max(PAR_MIN_CHUNK.div_ceil(width));
    let chunk = rows.checked_mul(width)?;
    (chunk < len).then_some(chunk)
}

/// Split `input`/`output` across the rayon pool and run `body` on each chunk.
///
/// Elementwise ops are exactly chunk-independent, so this is bit-identical to
/// running `body` over the whole slice — provided every chunk takes the same
/// code path, which is why chunks are never shorter than [`PAR_MIN_CHUNK`] and
/// are rounded to a multiple of eight lanes.
///
/// Falls back to a single call when the pool has one thread, when the slice is
/// short, or when already inside a rayon worker: nesting a `par_chunks` inside
/// an outer parallel region only adds scheduling overhead, since the outer
/// region is already keeping the pool busy.
///
/// `pub(crate)` because it is not specific to this file: any elementwise f32
/// kernel wants it, and the `SiLU`/`Relu`/`Clip` paths in sibling
/// modules were single-threaded for want of it.
#[inline]
fn run_chunked<F>(input: &[f32], output: &mut [f32], body: F)
where
    F: Fn(&[f32], &mut [f32]) + Sync + Send,
{
    let len = input.len();
    // Test the length *before* touching rayon. `current_num_threads` reaches
    // the global registry, and initialising it spawns the pool; paying that on
    // a 4096-element decode call cost ~1.4 us, which is more than the whole
    // call. Measured as a uniform 0.6-0.8x regression on every short case
    // until this check moved above it.
    if len < HOST_MIN_LEN || force_serial() {
        body(input, output);
        return;
    }
    // Inside a host task we are already occupying one of the host's threads;
    // splitting again would nest a pool inside the pool we were handed.
    if nxrt_ep_api::host_parallel::in_host_task() {
        body(input, output);
        return;
    }
    // Prefer the host's pool over ours whenever the host has one. Ours would
    // be a *second* pool on the same cores: measured 1.5-3.1x slower than
    // staying serial at 1 Mi under an `intra_op = 16` session.
    //
    // A host pool of *one* thread is the opposite case. It is not using the
    // machine, so there is nothing to contend with and our own pool is the
    // right tool: at `intra_op = 1`, rayon beat borrowing ORT's single thread
    // by 2-9x over 1-4 Mi. `prefer_host` decides which of the two a session is
    // by watching whether the host's pool ever actually runs our chunks.
    if try_host(input, &mut *output, &body) {
        return;
    }
    if len < PAR_MIN_LEN {
        body(input, output);
        return;
    }
    // Nesting a split inside an outer parallel region only adds scheduling
    // overhead: the outer region is already keeping the pool busy. Rayon is
    // still checked because plenty of this crate fans out through it directly.
    if rayon::current_thread_index().is_some() || crate::task_runtime::in_task() {
        body(input, output);
        return;
    }
    let Some(chunk) = par_chunk_len(len, crate::task_runtime::width()) else {
        body(input, output);
        return;
    };

    note_parallel_dispatch();
    run_on_task_runtime(input, output, chunk, &body);
}

/// Splits `input`/`output` into `chunk`-sized pieces across the native task
/// runtime and runs `body` on each.
///
/// Bit-identical to calling `body` on the whole slice, for the same reason
/// [`run_on_host`] is: the kernels are elementwise, every chunk is a multiple of
/// eight lanes, and none is shorter than [`PAR_MIN_CHUNK`], so no chunk takes a
/// different code path from its neighbours.
///
/// The runtime's pool replaces rayon here because rayon parks its workers
/// between regions and an elementwise op is *all* region boundary: an isolated
/// region measured 67 us back-to-back and 226 us when the previous one ended
/// 20 us earlier, which is the spacing between two activations in a decode step.
///
/// `#[inline(never)]` for the same reason as [`try_host`]: `run_chunked`'s
/// callers are the hottest elementwise kernels in the crate, and growing it has
/// repartitioned codegen units before -- 34% on `Relu` at 1 Mi with no path
/// change at all.
#[inline(never)]
fn run_on_task_runtime<F>(input: &[f32], output: &mut [f32], chunk: usize, body: &F)
where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    debug_assert_eq!(input.len(), output.len());
    crate::task_runtime::chunk_runs_mut(output, chunk, 1, |first, out| {
        let start = first * chunk;
        body(&input[start..start + out.len()], out);
    });
}

#[cfg(test)]
thread_local! {
    /// Times *this* thread has handed work to the pool from [`run_chunked`].
    ///
    /// Thread-local rather than a global atomic so that concurrently running
    /// tests cannot bump each other's count: the increment happens on the
    /// calling thread, before the slice is split.
    static PARALLEL_DISPATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
fn note_parallel_dispatch() {
    #[cfg(test)]
    PARALLEL_DISPATCHES.with(|c| c.set(c.get() + 1));
}

/// Chunk a whole-slice kernel that needs no captured state.
///
/// Takes a `fn` pointer rather than `impl Fn` on purpose: every caller shares
/// one instantiation, and that instantiation lives in this module. See
/// `clip_chunked` for why that matters.
pub(crate) fn run_chunked_fn(input: &[f32], output: &mut [f32], body: fn(&[f32], &mut [f32])) {
    run_chunked(input, output, body);
}

/// Chunk a parameterized `Swish(x; alpha) = x * sigmoid(alpha * x)` slice kernel.
pub(crate) fn swish_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    let eval = |src: &[f32], dst: &mut [f32]| {
        for (o, &x) in dst.iter_mut().zip(src) {
            let z = alpha * x;
            let s = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                e / (1.0 + e)
            };
            *o = x * s;
        }
    };
    if !crate::task_runtime::caller_has_standard_fp_mode() {
        eval(input, output);
        return;
    }
    run_chunked(input, output, |src, dst| {
        let _fp = crate::task_runtime::StandardFpModeGuard::enter();
        #[cfg(all(
            not(miri),
            any(
                target_arch = "x86_64",
                all(target_arch = "x86", target_feature = "sse2"),
                all(target_arch = "aarch64", target_feature = "neon")
            )
        ))]
        // SAFETY: the target guarantees SSE2 or NEON. Unlike QuickGelu,
        // ONNX Swish preserves x * sigmoid(alpha*x) even at negative infinity.
        unsafe {
            four::quick_gelu::<false>(src, dst, alpha)
        }
        #[cfg(not(all(
            not(miri),
            any(
                target_arch = "x86_64",
                all(target_arch = "x86", target_feature = "sse2"),
                all(target_arch = "aarch64", target_feature = "neon")
            )
        )))]
        {
            check_scalar_tail(src.len());
            eval(src, dst);
        }
    });
}

/// How many times this thread has reached [`run_chunked`]'s parallel branch.
#[cfg(test)]
pub(crate) fn parallel_dispatches() -> usize {
    PARALLEL_DISPATCHES.with(std::cell::Cell::get)
}

/// [`run_chunked`] for the bias-fused kernels, whose element mapping is
/// `bias[i % width]`.
///
/// Chunks are whole multiples of `width`, so every chunk starts on a row
/// boundary and its elements keep the same bias offsets they had in the
/// un-split slice. A chunk cut mid-row would silently rotate the bias.
#[inline]
fn run_chunked_rows<F>(input: &[f32], output: &mut [f32], width: usize, body: F)
where
    F: Fn(&[f32], &mut [f32]) + Sync + Send,
{
    let len = input.len();
    if len < HOST_MIN_LEN || width == 0 || force_serial() {
        body(input, output);
        return;
    }
    if nxrt_ep_api::host_parallel::in_host_task() {
        body(input, output);
        return;
    }
    if try_host_rows(input, &mut *output, width, &body) {
        return;
    }
    if len < PAR_MIN_LEN {
        body(input, output);
        return;
    }
    if rayon::current_thread_index().is_some() || crate::task_runtime::in_task() {
        body(input, output);
        return;
    }
    let Some(chunk) = par_chunk_len_rows(len, width, crate::task_runtime::width()) else {
        body(input, output);
        return;
    };

    run_on_task_runtime(input, output, chunk, &body);
}

#[cfg(all(
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "x86", target_feature = "sse2")
    ),
    not(miri)
))]
#[path = "simd_activations_four.rs"]
mod four;

#[cfg(all(
    not(miri),
    any(
        target_arch = "x86_64",
        all(target_arch = "x86", target_feature = "sse2")
    )
))]
pub(super) use four::exp_lanes as exp_sse2;

// ---------------------------------------------------------------------------
// MLAS constants
// ---------------------------------------------------------------------------

/// `MlasTanhConstants`, `onnxruntime/core/mlas/lib/tanh.cpp`.
///
/// Shared by the x86 SIMD and ARM64 NEON implementations.
#[cfg(any(
    target_arch = "x86_64",
    all(
        any(
            target_arch = "aarch64",
            all(target_arch = "x86", target_feature = "sse2")
        ),
        not(miri)
    )
))]
mod tanh_c {
    pub(super) const LOWER: f32 = -9.0;
    pub(super) const UPPER: f32 = 9.0;
    pub(super) const ALPHA_13: f32 = -2.76076847742355e-16;
    pub(super) const ALPHA_11: f32 = 2.00018790482477e-13;
    pub(super) const ALPHA_9: f32 = -8.60467152213735e-11;
    pub(super) const ALPHA_7: f32 = 5.12229709037114e-08;
    pub(super) const ALPHA_5: f32 = 1.48572235717979e-05;
    pub(super) const ALPHA_3: f32 = 6.37261928875436e-04;
    pub(super) const ALPHA_1: f32 = 4.89352455891786e-03;
    pub(super) const BETA_6: f32 = 1.19825839466702e-06;
    pub(super) const BETA_4: f32 = 1.18534705686654e-04;
    pub(super) const BETA_2: f32 = 2.26843463243900e-03;
    pub(super) const BETA_0: f32 = 4.89352518554385e-03;
}

/// `MlasLogisticConstants`, `onnxruntime/core/mlas/lib/logistic.cpp`.
///
/// Shared by the x86 SIMD and ARM64 NEON implementations.
#[cfg(any(
    target_arch = "x86_64",
    all(
        any(
            target_arch = "aarch64",
            all(target_arch = "x86", target_feature = "sse2")
        ),
        not(miri)
    )
))]
mod logistic_c {
    pub(super) const LOWER: f32 = -18.0;
    pub(super) const UPPER: f32 = 18.0;
    pub(super) const ALPHA_9: f32 = 4.37031012579801e-11;
    pub(super) const ALPHA_7: f32 = 1.15627324459942e-07;
    pub(super) const ALPHA_5: f32 = 6.08574864600143e-05;
    pub(super) const ALPHA_3: f32 = 8.51377133304701e-03;
    pub(super) const ALPHA_1: f32 = 2.48287947061529e-01;
    pub(super) const BETA_10: f32 = 6.10247389755681e-13;
    pub(super) const BETA_8: f32 = 5.76102136993427e-09;
    pub(super) const BETA_6: f32 = 6.29106785017040e-06;
    pub(super) const BETA_4: f32 = 1.70198817374094e-03;
    pub(super) const BETA_2: f32 = 1.16817656904453e-01;
    pub(super) const BETA_0: f32 = 9.93151921023180e-01;
}

/// `MlasErfConstants`, `onnxruntime/core/mlas/lib/erf.cpp`.
///
/// MLAS took the algorithm and coefficients from the "efficient faithfully
/// rounded implementation of erff" reference cited at the top of that file.
/// Shared by the x86 SIMD and ARM64 NEON implementations.
///
/// The two polynomials split at `|x| = 0.921875`:
///
/// * below it, `erf(x) ≈ x·(1 + P(x²))` with `SMALL_P5_MINUS_ONE` folded so
///   the final step is a single `fma(r, x, x)`;
/// * above it, `erf(x) = 1 - exp(-R(|x|))` with `R` a degree-7 polynomial in
///   `|x|` (again with the leading `1` folded into `BIG_P6_MINUS_ONE`), and
///   `exp` evaluated by the standard range-reduce/`2^k` scheme whose constants
///   follow.
#[cfg(any(
    target_arch = "x86_64",
    all(
        any(
            target_arch = "aarch64",
            all(target_arch = "x86", target_feature = "sse2")
        ),
        not(miri)
    )
))]
mod erf_c {
    /// `erf` is within half an ulp of `±1` past this, so MLAS clamps `|x|` here
    /// and lets the big-branch polynomial return exactly `1`.
    pub(super) const UPPER_ABS_RANGE: f32 = 3.925;
    pub(super) const SPLIT_BOUNDARY: f32 = 0.921875;

    pub(super) const SMALL_P0: f32 = -5.99104969e-4;
    pub(super) const SMALL_P1: f32 = 4.99339588e-3;
    pub(super) const SMALL_P2: f32 = -2.67667342e-2;
    pub(super) const SMALL_P3: f32 = 1.12818025e-1;
    pub(super) const SMALL_P4: f32 = -3.76124859e-1;
    pub(super) const SMALL_P5_MINUS_ONE: f32 = 1.28379151e-1;

    pub(super) const BIG_P0: f32 = 1.72948930e-5;
    pub(super) const BIG_P1: f32 = -3.83208680e-4;
    pub(super) const BIG_P2: f32 = 3.88393435e-3;
    pub(super) const BIG_P3: f32 = -2.42545605e-2;
    pub(super) const BIG_P4: f32 = 1.06777847e-1;
    pub(super) const BIG_P5: f32 = 6.34846687e-1;
    pub(super) const BIG_P6_MINUS_ONE: f32 = 1.28717512e-1;

    // Independent `exp` parameters, used only by the big branch.
    pub(super) const EXP_LOWER_RANGE: f32 = -88.376_262_664_794_9;
    /// MLAS spells this `1.44269504088896341f`, which rounds to exactly
    /// `f32::consts::LOG2_E`.
    pub(super) const EXP_LOG2_RECIPROCAL: f32 = std::f32::consts::LOG2_E;
    pub(super) const EXP_LOG2_HI: f32 = -6.93145752e-1;
    pub(super) const EXP_LOG2_LO: f32 = -1.42860677e-6;
    pub(super) const EXP_P0: f32 = 1.38319808e-3;
    pub(super) const EXP_P1: f32 = 8.37550033e-3;
    pub(super) const EXP_P2: f32 = 4.16689515e-2;
    pub(super) const EXP_P3: f32 = 1.66664466e-1;
    pub(super) const EXP_P4: f32 = 4.99999851e-1;
    pub(super) const EXP_P5: f32 = 1.0;
    pub(super) const EXP_P6: f32 = 1.0;
    /// `1.5 · 2^23`: adding then subtracting it rounds a float to the nearest
    /// integer under the default rounding mode without a `roundps`.
    pub(super) const EXP_C: f32 = 1.25829120e7;
}

/// Cephes `logf` constants.
///
/// These are the same coefficients Eigen's `plog` carries, which is what ORT's
/// CPU `Log` ultimately evaluates, so matching them is what buys us parity
/// rather than merely accuracy. Shared by the x86 AVX2 and ARM64 NEON kernels.
#[cfg(any(
    target_arch = "x86_64",
    all(
        any(
            target_arch = "aarch64",
            all(target_arch = "x86", target_feature = "sse2")
        ),
        not(miri)
    )
))]
mod log_c {
    /// `sqrt(0.5)`. The mantissa is folded into `[sqrt(0.5), sqrt(2))` around
    /// this point so the polynomial argument `f = m - 1` stays small and
    /// symmetric about zero.
    pub(super) const SQRT_HALF: f32 = core::f32::consts::FRAC_1_SQRT_2;
    pub(super) const P0: f32 = 7.037_683_6E-2;
    pub(super) const P1: f32 = -1.151_461_0E-1;
    pub(super) const P2: f32 = 1.167_699_9E-1;
    pub(super) const P3: f32 = -1.242_014_1E-1;
    pub(super) const P4: f32 = 1.424_932_3E-1;
    pub(super) const P5: f32 = -1.666_805_8E-1;
    pub(super) const P6: f32 = 2.000_071_5E-1;
    pub(super) const P7: f32 = -2.499_999_4E-1;
    pub(super) const P8: f32 = 3.333_333_1E-1;
    /// `ln 2` split so that `e * LN2_HI` is exact for every `e` a `f32`
    /// exponent can hold; `LN2_LO` carries the remainder.
    pub(super) const LN2_HI: f32 = 0.693_359_38;
    pub(super) const LN2_LO: f32 = -2.121_944_4E-4;
    /// Denormal inputs have no usable exponent field, so they are scaled by
    /// `2^25` first and `25` is subtracted from the recovered exponent.
    pub(super) const DENORM_SCALE: f32 = 33_554_432.0;
    pub(super) const DENORM_EXP: f32 = 25.0;
}

/// `MlasExpConstants` (`onnxruntime/core/mlas/lib/compute.cpp`), the parameter
/// set behind `MlasComputeExp`.
///
/// These are *not* the `erf_c::EXP_*` values above. `erf_c`'s copy is the older
/// polynomial extracted from `MlasErfConstants`, valid only on
/// `[-88.376, 0]` — enough for `erf`'s big branch, which never sees a positive
/// argument. A standalone `Exp` operator has to cover the whole `f32` line, so
/// MLAS uses a separately refined polynomial plus XNNPACK's two-piece exponent
/// reconstruction, which extends the representable output range down to
/// `-103.972` (subnormal results) and up to `88.776` (overflow to `+Inf`).
#[cfg(any(
    target_arch = "x86_64",
    all(
        any(
            target_arch = "aarch64",
            all(target_arch = "x86", target_feature = "sse2")
        ),
        not(miri)
    )
))]
mod exp_c {
    /// Below this every result is `0`; `-Inf` clamps here.
    pub(super) const LOWER_RANGE: f32 = -103.9720840454;
    /// Above this every result overflows `f32`; `+Inf` clamps here and the
    /// reconstruction below still evaluates to `+Inf`.
    pub(super) const UPPER_RANGE: f32 = 88.7762626647950;
    /// `1.5 · 2^23`, the round-to-nearest-integer magic constant. Also reused
    /// as the raw bit source for the exponent reconstruction.
    pub(super) const ROUNDING_BIAS: f32 = 1.25829120e7;
    pub(super) const LOG2_RECIPROCAL: f32 = std::f32::consts::LOG2_E;
    pub(super) const LOG2_HIGH: f32 = -6.93145752e-1;
    pub(super) const LOG2_LOW: f32 = -1.42860677e-6;
    pub(super) const P0: f32 = f32::from_bits(0x3AB4_A000);
    pub(super) const P1: f32 = f32::from_bits(0x3C09_2F6E);
    pub(super) const P2: f32 = f32::from_bits(0x3D2A_ADAD);
    pub(super) const P3: f32 = f32::from_bits(0x3E2A_AA28);
    pub(super) const P4: f32 = f32::from_bits(0x3EFF_FFFB);
    /// MLAS stores a single `poly_56` field because the degree-5 and degree-6
    /// coefficients are both exactly `1.0`. In `MlasComputeExpVector` — the
    /// variant ported here — only one of them appears in the Horner chain; the
    /// other is merged into the overflow-exponent multiply/add below, following
    /// XNNPACK. (The reduced-range helper further down `compute.cpp` instead
    /// applies `poly_56` twice, because it has no overflow term to fold into.)
    pub(super) const P56: f32 = 1.0;
    /// Exponent field clamps for the two-piece `2^m` reconstruction.
    pub(super) const MINIMUM_EXPONENT: i32 = 0xC100_0000u32 as i32;
    pub(super) const MAXIMUM_EXPONENT: i32 = 0x3F80_0000;
}

/// Constants for 4-part Cody-Waite `pi/2` range reduction and Cephes minimax
/// `sin`/`cos` polynomials on `[-pi/4, pi/4]` (max error `<= 2 ULP` for all
/// `|x| <= 8192.0`, including multiples of `pi/2`).
#[cfg(any(
    target_arch = "x86_64",
    all(
        any(
            target_arch = "aarch64",
            all(target_arch = "x86", target_feature = "sse2")
        ),
        not(miri)
    )
))]
pub(super) mod trig_c {
    pub(super) const RANGE_LIMIT: f32 = 8192.0;
    pub(super) const FRAC_2_PI: f32 = std::f32::consts::FRAC_2_PI;
    // c1, c2, c3 each carry 11 leading significand bits (13 trailing zero bits)
    // so `k * c_i` is exact for every integer `|k| <= 5216` (`|x| <= 8192`).
    // c4 holds the remaining 24 bits of pi/2 (total residual < 8.4e-20).
    pub(super) const PIO2_1: f32 = 1.5703125;
    pub(super) const PIO2_2: f32 = 0.0004837512969970703;
    pub(super) const PIO2_3: f32 = 7.549533620476723e-08;
    pub(super) const PIO2_4: f32 = 2.5633440682570896e-12;
    pub(super) const S1: f32 = -1.666_665_5e-1;
    pub(super) const S2: f32 = 8.332_161e-3;
    pub(super) const S3: f32 = -1.951_529_6e-4;
    pub(super) const C1: f32 = 4.166_664_6e-2;
    pub(super) const C2: f32 = -1.388_731_6e-3;
    pub(super) const C3: f32 = 2.443_315_7e-5;
}

/// `√(2/π)` and the cubic coefficient of the tanh GELU approximation, rounded
/// to `f32`. Matches ORT's `contrib_ops/cpu/bert/fast_gelu.cc`.
const GELU_B: f32 = 0.7978845608028654;
const GELU_C: f32 = 0.044715;

/// `1/√2`, the inner scale of exact GELU, rounded to `f32`. ORT's
/// `Gelu(approximate="none")` CPU kernel scales by `M_SQRT1_2` in `float`
/// before calling `MlasComputeErf`, so this matches its evaluation order.
#[cfg(any(
    target_arch = "x86_64",
    all(
        any(
            target_arch = "aarch64",
            all(target_arch = "x86", target_feature = "sse2")
        ),
        not(miri)
    )
))]
const FRAC_1_SQRT_2_F32: f32 = std::f32::consts::FRAC_1_SQRT_2;

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Returns `true` when the AVX2+FMA vector kernels in this module are live.
///
/// Deliberately answers on every architecture (`false` off `x86_64`) so tests
/// can branch on it portably; only the `x86_64` dispatch arms call it, hence
/// the conditional `dead_code` allowance.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[inline]
pub(crate) fn vector_path_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(test, not(miri)))]
        if FORCE_BASELINE.get() {
            return false;
        }
        crate::isa::avx2_fma()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn record_activation(len: usize, isa: crate::dispatch_ledger::Isa) {
    use crate::dispatch_ledger::{KernelFamily, Observation};
    crate::dispatch_ledger::record_with(|| {
        Observation::elementwise(KernelFamily::Activations, "f32", len, isa)
    });
}

#[inline]
fn run_serial(input: &[f32], output: &mut [f32], body: impl FnOnce(&[f32], &mut [f32])) {
    body(input, output);
}

#[cfg(all(
    not(miri),
    any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        )
    )
))]
mod exact;

#[cfg(all(
    test,
    not(miri),
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "x86", target_feature = "sse2")
    )
))]
thread_local! {
    #[cfg(any(target_arch="x86_64",target_arch="aarch64"))]
    pub(super) static FORCE_BASELINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static BASELINE_LANES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The portable build and interpreter deliberately allow whole scalar
/// slices. In ordinary builds only a partial baseline vector may remain.
#[inline]
fn check_scalar_tail(remaining: usize) {
    if !cfg!(any(feature = "scalar-fallback", miri)) {
        assert!(
            remaining < 4,
            "activation missed SIMD for {remaining} lanes. Check the baseline dispatch or enable nxrt-ep-cpu/scalar-fallback for portable builds."
        );
    }
}

/// Select the ISA once per slice. Only exact kernels may switch to scalar
/// arithmetic for short inputs. The scalar scheduler is independent of this
/// decision. Bias kernels must split at row boundaries on every ISA.
macro_rules! dispatch {
    (@observe $i:ident, $o:ident, $scalar:path, $avx:path, $four:path) => {
        dispatch!(@flat true, 1, $i, $o, $scalar, $avx, $four; run_chunked())
    };
    ($i:ident, $o:ident, $scalar:path, $avx:path, $four:path) => {
        dispatch!($i, $o, $scalar, $avx, $four; run_chunked())
    };
    ($i:ident, $o:ident, $scalar:path, $avx:path, $four:path; $scheduler:ident $args:tt) => {
        dispatch!(@flat false, 1, $i, $o, $scalar, $avx, $four; $scheduler $args)
    };
    (@exact $i:ident, $o:ident, $scalar:expr, $avx:path, $base:expr) => {
        dispatch!(@exact $i, $o, $scalar, $avx, $base; run_chunked())
    };
    (@exact $i:ident, $o:ident, $scalar:expr, $avx:path, $base:expr; $scheduler:ident($($arg:ident),*)) => {{
        dispatch!(@select false, SIMD_MIN_LEN, $i, $o, $avx; ($($arg),*));
        let scalar = $scalar;
        $scheduler($i, $o, |input, output| {
            #[cfg(all(not(miri), any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"),
            )))]
            let n = ($base).apply(input, output);
            #[cfg(not(all(not(miri), any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"),
            ))))]
            let n = 0;
            #[cfg(all(test,not(miri),any(target_arch="x86_64",target_arch="aarch64")))]
            BASELINE_LANES.with(|count| count.set(count.get() + n));
            check_scalar_tail(input.len() - n);
            for (y, &x) in output[n..].iter_mut().zip(&input[n..]) {
                *y = scalar(x $(, $arg)*);
            }
        });
    }};
    (@flat $observe:literal, $min:expr, $i:ident, $o:ident, $scalar:expr, $avx:path $(, $four:path)?; $scheduler:ident($($arg:ident),*)) => {{
        dispatch!(@select $observe, $min, $i, $o, $avx $(, $four)?; ($($arg),*));
        check_scalar_tail($i.len());
        let scalar = $scalar;
        $scheduler($i, $o, |input, output| {
            for (y, &x) in output.iter_mut().zip(input) {
                *y = scalar(x $(, $arg)*);
            }
        });
    }};
    (@rows $i:ident, $o:ident, $bias:ident, $width:ident, $scalar:path, $avx:path, $four:path) => {{
        debug_assert_eq!($bias.len(), $width);
        debug_assert_ne!($width, 0);
        dispatch!(@select false, 1, $i, $o, $avx, $four; [$bias, $width]);
        check_scalar_tail($width.min($i.len()));
        run_chunked_rows($i, $o, $width, |input, output| {
            for (xs, ys) in input.chunks($width).zip(output.chunks_mut($width)) {
                for ((y, &x), &b) in ys.iter_mut().zip(xs).zip($bias) {
                    *y = $scalar(x + b);
                }
            }
        });
    }};
    (@select $observe:literal, $min:expr, $i:ident, $o:ident, $avx:path $(, $four:path)?; $layout:tt) => {{
        use crate::dispatch_ledger::Isa;
        debug_assert_eq!($i.len(), $o.len());
        $(
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if $i.len() >= $min && std::arch::is_aarch64_feature_detected!("neon") {
                if $observe {
                    record_activation($i.len(), Isa::Neon);
                }
                dispatch!(@run $i, $o, $four, $layout);
                return;
            }
        )?
        #[cfg(target_arch = "x86_64")]
        if $i.len() >= $min && vector_path_available() {
            if $observe {
                record_activation($i.len(), Isa::Avx2Fma);
            }
            dispatch!(@run $i, $o, $avx, $layout);
            return;
        }
        $(
            #[cfg(all(any(target_arch="x86_64",all(target_arch="x86",target_feature="sse2")),not(miri)))]
            if $i.len() >= $min {
                if $observe { record_activation($i.len(), Isa::SseBaseline); }
                dispatch!(@run $i, $o, $four, $layout);
                return;
            }
        )?
        if $observe {
            record_activation($i.len(), Isa::Scalar);
        }
    }};
    (@run $i:ident, $o:ident, $kernel:path, ($($arg:ident),*)) => {
        // SAFETY: @select checked the ISA. The kernel bounds partial vectors.
        run_chunked($i, $o, |x, y| unsafe { $kernel(x, y $(, $arg)*) })
    };
    (@run $i:ident, $o:ident, $kernel:path, [$bias:ident, $width:ident]) => {
        // SAFETY: @select checked the ISA. @rows verified the bias layout.
        run_chunked_rows($i, $o, $width, |x, y| unsafe { $kernel(x, $bias, $width, y) })
    };
}

/// `y = tanh(x)`.
pub(crate) fn tanh_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, tanh_scalar, tanh_avx2, four::tanh);
}

/// `y = √x`.
///
/// The native vector square root and the scalar tail use the same IEEE
/// rounding and the host floating-point environment, including signed zero.
pub(crate) fn sqrt_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, f32::sqrt, sqrt_avx2, exact::Op::Sqrt);
}

/// `y = 1 / (1 + e^-x)`.
pub(crate) fn sigmoid_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, sigmoid_scalar, sigmoid_avx2, four::sigmoid);
}

/// `y = e^x`.
///
/// The vector path is a port of `MlasComputeExpVector`
/// (`onnxruntime/core/mlas/lib/compute.cpp`), the same polynomial MLAS uses
/// inside its own softmax and logistic kernels. CPUs without these vector
/// instructions use `f32::exp` at every length. Over a
/// 65536-point sweep of `[-110, 89]` the worst observed error against an `f64`
/// reference is **1 ulp**, including through the subnormal range.
///
/// Special values match `f32::exp` and ORT: `NaN` in gives `NaN` out (see
/// [`avx2::exp_full_ps`] — it falls out of the clamp's operand order rather
/// than a mask), `+Inf` gives `+Inf`, `-Inf` gives `+0`, arguments above
/// `88.7762626647950` overflow to `+Inf`, and arguments below
/// `-103.9720840454` flush to `+0` through the subnormal range.
pub(crate) fn exp_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::exp, exp_avx2, four::exp);
}

/// `y = erf(x)`, the Gauss error function.
///
/// The vector path is a port of `MlasErfKernel` (`onnxruntime/core/mlas/lib/
/// erf.cpp`), which is what ORT's own CPU `Erf` and `Gelu(approximate="none")`
/// kernels evaluate via `MlasComputeErf`. It is a *faithfully rounded* `f32`
/// approximation, not the correctly-rounded `libm::erf` the scalar fallback
/// uses: see the module-level note on ISA dependence. Measured against an
/// `f64` reference over a dense sweep the worst observed error is 5.96e-8
/// (1 ulp below `1.0`), and against ORT 1.28.0 on identical inputs the two
/// agree bit-for-bit over 4M+ probed points — which is the point of porting
/// MLAS's coefficients rather than inventing a polynomial.
pub(crate) fn erf_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@observe input, output, erf_scalar, erf_avx2, four::erf);
}

/// `y = 0.5·x·(1 + erf(x/√2))`, the exact (`approximate="none"`) GELU.
///
/// Fused rather than composed out of [`erf_f32_slice`] so the intermediate
/// `x/√2` is never written to memory.
pub(crate) fn erf_gelu_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(
        @observe
        input,
        output,
        erf_gelu_scalar,
        erf_gelu_avx2,
        four::gelu
    );
}

/// `y = 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`, the tanh GELU
/// approximation used by `FastGelu`.
pub(crate) fn tanh_gelu_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(
        input,
        output,
        tanh_gelu_scalar,
        tanh_gelu_avx2,
        four::tanh_gelu
    );
}

/// `y = ln(x)`.
///
/// Vectorised rather than left to `f32::ln`: `Log` was the last unary op in
/// this module still taking a `libm` call per element.
pub(crate) fn log_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, log_scalar, log_avx2, four::log);
}

/// `y = x·tanh(softplus(x))`, `Mish`.
pub(crate) fn mish_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, mish_scalar, mish_avx2, four::mish);
}

/// `y = ln(1 + e^x)`, numerically stable `Softplus`.
pub(crate) fn softplus_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(
        input,
        output,
        softplus_scalar,
        softplus_avx2,
        four::softplus
    );
}

/// `y = sin(x)` with 4-part Cody-Waite reduction on `|x| <= 8192` and exact
/// scalar repair beyond it.
pub(crate) fn sin_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::sin, sin_avx2, four::sin);
}

/// `y = cos(x)` with 4-part Cody-Waite reduction on `|x| <= 8192` and exact
/// scalar repair beyond it.
pub(crate) fn cos_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(input, output, f32::cos, cos_avx2, four::cos);
}

/// `y = LeakyRelu(x, alpha)`.
pub(crate) fn leaky_relu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    dispatch!(@exact input, output, leaky_relu_scalar, leaky_relu_avx2, exact::Op::LeakyRelu(alpha); run_serial(alpha));
}

// Historical ARM64 bodies used only by the same-binary absorption diagnostic.
// Keep generic scheduler instantiations here: the codegen-locality guard is
// load-bearing for unrelated activation hot loops.

/// Preserve the ONNX HardSigmoid rounding before multiplying by x,
/// including signed zero and negative infinity times zero.
pub(crate) fn hard_swish_scalar(x: f32) -> f32 {
    x * hard_sigmoid_scalar(x, 1. / 6., 0.5)
}

pub(crate) fn hard_swish_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, hard_swish_scalar, hard_swish_avx2, exact::Op::HardSwish);
}

/// `y = HardSigmoid(x, alpha, beta)`.
pub(crate) fn hard_sigmoid_f32_slice(input: &[f32], output: &mut [f32], alpha: f32, beta: f32) {
    dispatch!(@exact input, output, hard_sigmoid_scalar, hard_sigmoid_avx2, exact::Op::HardSigmoid(alpha,beta); run_serial(alpha, beta));
}

/// `y = ThresholdedRelu(x, alpha)`.
pub(crate) fn thresholded_relu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    dispatch!(@exact input, output, thresholded_relu_scalar, thresholded_relu_avx2, exact::Op::ThresholdedRelu(alpha); run_serial(alpha));
}

/// `y = Selu(x, alpha, gamma)`.
pub(crate) fn selu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32, gamma: f32) {
    dispatch!(input, output, selu_scalar, selu_avx2, four::selu; run_serial(alpha, gamma));
}

/// `y = Elu(x, alpha)`.
pub(crate) fn elu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    dispatch!(input, output, elu_scalar, elu_avx2, four::elu; run_serial(alpha));
}

/// `y = max(0,x) + min(0, alpha·(exp(x/alpha) − 1))`, `Celu`.
///
/// `alpha` must be non-zero; ONNX requires it and the reciprocal below would
/// otherwise be infinite.
pub(crate) fn celu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    debug_assert!(alpha != 0.0);
    dispatch!(input, output, celu_scalar, celu_avx2, four::celu; run_chunked(alpha));
}

/// `y = x·sigmoid(alpha·x)`, the `QuickGelu` / Swish form.
pub(crate) fn quick_gelu_f32_slice(input: &[f32], output: &mut [f32], alpha: f32) {
    dispatch!(input, output, quick_gelu_scalar, quick_gelu_avx2, four::quick_gelu::<true>; run_chunked(alpha));
}

/// `tanh_gelu(x[i] + bias[i % width])` for every element, without ever
/// materialising `x + bias`.
///
/// FastGelu's bias is a broadcast over the last dimension, so folding it into a
/// scratch row before the transcendental costs a full extra write *and* read of
/// the activation tensor — at prefill sizes that is more traffic than the GELU
/// itself. Adding it in-register instead keeps the whole op at one read of `x`,
/// one write of `y`, and repeated reads of a `width`-element bias row that stays
/// resident in L1.
///
/// `width` must be non-zero and `bias.len()` must equal `width`. A trailing
/// partial row is written too, consuming the matching prefix of the bias, which
/// is what ONNX's `bias[i % width]` broadcast means. Results are bit-identical
/// to folding `x + bias` first and mapping over it, because the in-register add
/// is the same IEEE `f32` addition in the same order.
pub(crate) fn tanh_gelu_bias_f32_slice(
    input: &[f32],
    bias: &[f32],
    width: usize,
    output: &mut [f32],
) {
    dispatch!(@rows input, output, bias, width, tanh_gelu_scalar, tanh_gelu_bias_avx2, four::tanh_gelu_bias);
}

/// `erf_gelu(x[i] + bias[i % width])`, the `BiasGelu` contrib op.
///
/// Same in-register bias fold as [`tanh_gelu_bias_f32_slice`], and the same
/// contract: `width` non-zero, `bias.len() == width`, a trailing partial row
/// consumes the matching bias prefix.
pub(crate) fn erf_gelu_bias_f32_slice(
    input: &[f32],
    bias: &[f32],
    width: usize,
    output: &mut [f32],
) {
    dispatch!(@rows input, output, bias, width, erf_gelu_scalar, erf_gelu_bias_avx2, four::gelu_bias);
}

// ---------------------------------------------------------------------------
// Exact (bit-identical) elementwise kernels
// ---------------------------------------------------------------------------
//
// Unlike the rest of this module these are **not** approximations. Each is a
// sign-bit mask, an IEEE-754 division, or `vroundps` in an explicit rounding
// mode, so the vector body, the masked tail and the scalar fallback all produce
// bit-identical results — `-0.0`, `±Inf`, subnormals and NaN payloads included.
// There is no `SIMD_MIN_LEN` accuracy seam here, only a throughput one.
//
// They needed their own kernels because `UnaryMathKernel::execute_f32` used to
// hand `write_mapped` a closure that ran `MathOp::apply` — a 24-arm `match` —
// *inside* the element loop. LLVM could not hoist it, so even `Neg`, which is
// one `vxorps`, compiled to a per-element jump table. Measured against ORT that
// put `Neg` at 0.049x at 1M elements while the plugin EP was claiming the op.
// ---------------------------------------------------------------------------

/// `y = -x`. Flips the sign bit; exact for every input, `NaN` keeps its payload
/// with the sign flipped and `-0.0 -> +0.0`.
pub(crate) fn neg_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, |v: f32| -v, neg_avx2, exact::Op::Neg);
}

/// `y = |x|`. Clears the sign bit; exact, and `|NaN|` keeps its payload.
pub(crate) fn abs_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, f32::abs, abs_avx2, exact::Op::Abs);
}

/// `y = 1 / x`.
///
/// `vdivps`, **not** `vrcpps`: the reciprocal approximation carries only ~12
/// bits and would break the bit-exactness this group promises. Division is
/// correctly rounded, so this matches `1.0 / x` exactly, including
/// `1/+0 = +Inf` and `1/-0 = -Inf`.
pub(crate) fn reciprocal_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, |v: f32| 1.0 / v, reciprocal_avx2, exact::Op::Reciprocal);
}

/// `y = floor(x)`, `vroundps` mode 1 — identical to `f32::floor`.
pub(crate) fn floor_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, f32::floor, floor_avx2, exact::Op::Floor);
}

/// `y = ceil(x)`, `vroundps` mode 2 — identical to `f32::ceil`.
pub(crate) fn ceil_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, f32::ceil, ceil_avx2, exact::Op::Ceil);
}

/// `y = round-half-to-even(x)`, `vroundps` mode 0.
///
/// ONNX `Round` is banker's rounding, which is `f32::round_ties_even` and
/// `_MM_FROUND_TO_NEAREST_INT` — *not* `f32::round`, which rounds halves away
/// from zero.
pub(crate) fn round_ties_even_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, f32::round_ties_even, round_ties_even_avx2, exact::Op::Round);
}

/// ONNX `Sign`: `-1` / `0` / `+1`, with `sign(±0) = 0` and `sign(NaN) = NaN`.
///
/// Built from two *ordered* compares, which are false for `NaN`, so a `NaN`
/// input falls through both selects and is returned unchanged — matching the
/// scalar `is_nan()` branch bit-for-bit, payload included.
pub(crate) fn sign_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, sign_scalar, sign_avx2, exact::Op::Sign);
}

/// `y = x / (1 + |x|)`, ONNX `Softsign`.
///
/// One `vandps` and one `vdivps`, both exact, so this is bit-identical to the
/// scalar form rather than an approximation of it.
pub(crate) fn softsign_f32_slice(input: &[f32], output: &mut [f32]) {
    dispatch!(@exact input, output, softsign_scalar, softsign_avx2, exact::Op::Softsign);
}

/// ONNX `Sign`: `-1` / `0` / `+1`, with `sign(±0) = +0` and `sign(NaN) = NaN`.
///
/// The `NaN` input is returned **unchanged**, payload and sign bit included.
/// This function used to return the canonical `f32::NAN` instead, which
/// silently rewrote `0xFFC01234` to `0x7FC01234`. ORT 1.28.0's CPU `Sign`
/// preserves the input bit pattern (verified on both signs and a non-default
/// payload), and so does the AVX2 path below — its ordered compares are all
/// false for `NaN`, so the lane falls through every select. Canonicalising was
/// the odd one out, and it is what made the two paths disagree.
#[inline]
pub(crate) fn sign_scalar(x: f32) -> f32 {
    if x.is_nan() {
        x
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// ONNX `Softsign`: `x / (1 + |x|)`.
#[inline]
pub(crate) fn softsign_scalar(x: f32) -> f32 {
    x / (1.0 + x.abs())
}

// ---------------------------------------------------------------------------
// Scalar reference implementations
//
// These are the *exact* libm forms, not the polynomial. They are what runs
// when AVX2+FMA is unavailable, so a legacy target keeps today's accuracy and
// today's speed rather than inheriting a slow software-`fma` polynomial.
// ---------------------------------------------------------------------------

#[inline]
/// `ln(x)`, the scalar reference for [`log_f32_slice`].
fn log_scalar(x: f32) -> f32 {
    x.ln()
}

/// `Celu(x) = max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
///
/// This is ONNX's definition evaluated literally, which is also what ORT does.
/// `alpha` is required to be non-zero by the spec.
pub(crate) fn celu_scalar(x: f32, alpha: f32) -> f32 {
    // Transcribing the formula literally is not enough. Rust's `f32::max` and
    // `f32::min` are IEEE-754 `maxNum`/`minNum`: they return the *other*
    // operand when one is NaN, so both terms collapse to zero and `Celu(NaN)`
    // comes out `0.0`. ORT propagates NaN, and so does `celu_ps` (whose
    // `maxps` keeps it) -- without this guard the answer would depend on
    // whether the slice was long enough for the vector path and on whether the
    // host has AVX2, which is exactly what `dispatch!` exists to prevent.
    if x.is_nan() {
        return x;
    }
    // A negative alpha can make the second term -0. Resolve the
    // max(-0, +0) tie explicitly so their sum is +0 on every target.
    let positive = if x > 0.0 { x } else { 0.0 };
    positive + (alpha * ((x / alpha).exp() - 1.0)).min(0.0)
}

/// `Elu(x) = x` for `x >= 0`, `alpha * (e^x - 1)` below it.
///
/// `exp(x) - 1` rather than `exp_m1(x)`, deliberately. `exp_m1` is the more
/// accurate spelling near zero and is what `Activation::apply` used, but ORT
/// evaluates `(x.exp() - 1)` and there is no AVX2 `expm1` to match it with, so
/// a vector path would have to disagree with whichever one this returned. The
/// two differ by at most a half-ulp of `1.0` (~6e-8) in absolute terms,
/// comfortably inside this module's `4e-7` bound, and picking ORT's spelling
/// makes the scalar path, the vector path and the oracle the same function.
pub(crate) fn elu_scalar(x: f32, alpha: f32) -> f32 {
    if x >= 0.0 { x } else { alpha * (x.exp() - 1.0) }
}

/// `LeakyRelu(x) = x` for `x >= 0`, `alpha * x` below it.
///
/// NaN answers false to `>= 0` and comes back out of `alpha * NaN` as NaN, so
/// the sign of a quiet NaN payload is the only thing the two branches can
/// disagree about -- and the vector path passes NaN through untouched, which
/// is why the agreement test compares NaN by `is_nan()` and everything else
/// bit for bit.
pub(crate) fn leaky_relu_scalar(x: f32, alpha: f32) -> f32 {
    if x < 0.0 { alpha * x } else { x }
}

/// `HardSigmoid(x) = max(0, min(1, alpha * x + beta))`.
///
/// `clamp` rather than `min`/`max`: Rust's `f32::min`/`max` are IEEE
/// `minNum`/`maxNum` and return the *other* operand when one is NaN, so the
/// literal ONNX spelling would answer `0` for a NaN input. `f32::clamp`
/// returns NaN for a NaN input (it only panics when the *bounds* are NaN),
/// which is what the AVX2 path does and what this EP does everywhere else.
pub(crate) fn hard_sigmoid_scalar(x: f32, alpha: f32, beta: f32) -> f32 {
    (alpha * x + beta).clamp(0.0, 1.0)
}

/// `ThresholdedRelu(x) = x` for `x > alpha`, `0` otherwise.
pub(crate) fn thresholded_relu_scalar(x: f32, alpha: f32) -> f32 {
    if x > alpha { x } else { 0.0 }
}

/// `Selu(x) = gamma * x` for `x > 0`, `gamma * alpha * (e^x - 1)` otherwise.
///
/// ONNX's predicate is `x > 0`, so `-0` goes down the *negative* branch. That
/// used to be evaluated as `alpha * x.exp_m1()`, which preserves the sign and
/// returns `-0`; written with `exp() - 1` -- the only spelling an AVX2 path
/// can have, since there is no vector `expm1` -- the subtraction yields `+0`
/// instead. Those are different answers, so the sign had to be settled by
/// measurement rather than by preference: a signed-zero comparison against
/// ORT's own Selu kernel says **ORT returns `+0`**, which means the old
/// `exp_m1` scalar was the one that disagreed. This kernel matches ORT.
pub(crate) fn selu_scalar(x: f32, alpha: f32, gamma: f32) -> f32 {
    if x > 0.0 {
        gamma * x
    } else {
        gamma * (alpha * (x.exp() - 1.0))
    }
}

/// `Softplus(x) = ln(1 + e^x)`, in the stable form
/// `max(x, 0) + ln(1 + e^-|x|)`.
#[inline]
pub(crate) fn softplus_scalar(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `Mish(x) = x * tanh(softplus(x))`.
fn mish_scalar(x: f32) -> f32 {
    x * softplus_scalar(x).tanh()
}

fn tanh_scalar(x: f32) -> f32 {
    x.tanh()
}

/// Correctly-rounded `erf`, the fallback when no vector path applies.
/// `libm::erf` is `f64`; see
/// [`erf_f32_slice`].
#[inline]
fn erf_scalar(x: f32) -> f32 {
    crate::kernels::elementwise::erf(f64::from(x)) as f32
}

/// Exact GELU on the scalar fallback, in `f64` throughout to match the
/// pre-existing `kernels::gelu::exact_gelu`.
#[inline]
fn erf_gelu_scalar(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let xf = f64::from(x);
    (0.5 * xf * (1.0 + crate::kernels::elementwise::erf(xf * std::f64::consts::FRAC_1_SQRT_2)))
        as f32
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn tanh_gelu_scalar(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let xf = x as f64;
    let inner = f64::from(GELU_B) * (xf + f64::from(GELU_C) * xf * xf * xf);
    (0.5 * xf * (1.0 + inner.tanh())) as f32
}

#[inline]
fn quick_gelu_scalar(x: f32, alpha: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    x * sigmoid_scalar(alpha * x)
}

// ---------------------------------------------------------------------------
// AVX2 + FMA kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::tanh_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::sigmoid_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::exp_full_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sqrt_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| core::arch::x86_64::_mm256_sqrt_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn neg_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    // XOR the sign bit. `_mm256_sub_ps(zero, v)` would turn `-0.0` into `+0.0`
    // correctly but map `NaN` through an arithmetic op; the mask is exact.
    let sign = _mm256_set1_ps(-0.0);
    unsafe { avx2::map_ps(input, output, |v| _mm256_xor_ps(v, sign)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn abs_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    let mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    unsafe { avx2::map_ps(input, output, |v| _mm256_and_ps(v, mask)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn reciprocal_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    unsafe { avx2::map_ps(input, output, |v| _mm256_div_ps(one, v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn floor_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe { avx2::map_ps(input, output, |v| _mm256_floor_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ceil_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe { avx2::map_ps(input, output, |v| _mm256_ceil_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn round_ties_even_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe {
        avx2::map_ps(input, output, |v| {
            _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v)
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sign_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let minus_one = _mm256_set1_ps(-1.0);
        avx2::map_ps(input, output, |v| {
            // `_CMP_GT_OQ`/`_CMP_LT_OQ` are *ordered*: both are false for NaN,
            // so a NaN lane selects neither `±1` nor `0` and `v` survives.
            let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(v, zero);
            let neg = _mm256_cmp_ps::<_CMP_LT_OQ>(v, zero);
            // Zero (either sign) is ordered-equal to zero, so it takes this
            // arm and yields `+0.0`, which is what ONNX `Sign` specifies.
            let eq = _mm256_cmp_ps::<_CMP_EQ_OQ>(v, zero);
            let out = _mm256_blendv_ps(v, zero, eq);
            let out = _mm256_blendv_ps(out, one, pos);
            _mm256_blendv_ps(out, minus_one, neg)
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softsign_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe {
        let one = _mm256_set1_ps(1.0);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        avx2::map_ps(input, output, |v| {
            _mm256_div_ps(v, _mm256_add_ps(one, _mm256_and_ps(v, abs_mask)))
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn erf_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::erf_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn erf_gelu_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::erf_gelu_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_gelu_bias_avx2(input: &[f32], bias: &[f32], width: usize, output: &mut [f32]) {
    unsafe { avx2::map_bias_ps(input, bias, width, output, |v| avx2::tanh_gelu_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn erf_gelu_bias_avx2(input: &[f32], bias: &[f32], width: usize, output: &mut [f32]) {
    unsafe { avx2::map_bias_ps(input, bias, width, output, |v| avx2::erf_gelu_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_gelu_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::tanh_gelu_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quick_gelu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        avx2::map_ps(input, output, |v| avx2::quick_gelu_ps(v, a))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::log_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mish_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::mish_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softplus_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::map_ps(input, output, |v| avx2::softplus_ps(v)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sin_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::trig_slice::<false>(input, output) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cos_avx2(input: &[f32], output: &mut [f32]) {
    unsafe { avx2::trig_slice::<true>(input, output) }
}

/// `LeakyRelu` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn leaky_relu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        avx2::map_ps(input, output, |v| avx2::leaky_relu_ps(v, a));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hard_swish_avx2(input: &[f32], output: &mut [f32]) {
    use core::arch::x86_64::*;
    let alpha = _mm256_set1_ps(1. / 6.);
    let beta = _mm256_set1_ps(0.5);
    // SAFETY: the caller guarantees AVX2+FMA. map_ps bounds its tail.
    unsafe {
        avx2::map_ps(input, output, |v| {
            _mm256_mul_ps(v, avx2::hard_sigmoid_ps(v, alpha, beta))
        })
    }
}

/// `HardSigmoid` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hard_sigmoid_avx2(input: &[f32], output: &mut [f32], alpha: f32, beta: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        let b = core::arch::x86_64::_mm256_set1_ps(beta);
        avx2::map_ps(input, output, |v| avx2::hard_sigmoid_ps(v, a, b));
    }
}

/// `ThresholdedRelu` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn thresholded_relu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        avx2::map_ps(input, output, |v| avx2::thresholded_relu_ps(v, a));
    }
}

/// `Selu` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn selu_avx2(input: &[f32], output: &mut [f32], alpha: f32, gamma: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        let g = core::arch::x86_64::_mm256_set1_ps(gamma);
        avx2::map_ps(input, output, |v| avx2::selu_ps(v, a, g));
    }
}

/// `Elu` over a whole slice.
///
/// # Safety
/// The host must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn elu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    // SAFETY: the caller guarantees AVX2+FMA.
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        avx2::map_ps(input, output, |v| avx2::elu_ps(v, a));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn celu_avx2(input: &[f32], output: &mut [f32], alpha: f32) {
    unsafe {
        let a = core::arch::x86_64::_mm256_set1_ps(alpha);
        let inv = core::arch::x86_64::_mm256_set1_ps(1.0 / alpha);
        avx2::map_ps(input, output, |v| avx2::celu_ps(v, a, inv))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod exact_tests;

/// `Exp`'s vector path is a different approximation from `f32::exp`, so its
/// tests are error-bounded and special-value-pinned rather than bit-exact.
#[cfg(test)]
mod exp_tests;

/// Falsifiers for the saturation removed from `tanh_ps` / `sigmoid_ps`.
///
/// Both kernels used to follow the `[-1, 1]` / `[0, 1]` clamp with a pair of
/// `vcmpps` + `vblendvps` that forced the saturated constant for `|x|` beyond
/// the rational's clamp range. That step is redundant: the input clamp means
/// the rational never sees an argument past `±9` / `±18`, and at those points
/// the result is already outside the output clamp, so the clamp alone
/// saturates. These tests keep the old sequence as a reference and assert the
/// current kernels reproduce it bit for bit.
#[cfg(all(test, target_arch = "x86_64"))]
mod saturation_absorption;

/// Splitting an elementwise kernel across threads must not change its result.
///
/// This is not a tolerance check. Every kernel here is exactly
/// chunk-independent, so a parallel run has to be **bit-identical** to a serial
/// one — not merely close. The failure this guards against is a chunk that
/// lands on a different code path (short enough to drop out of the vector
/// path) or, for the bias kernels, one cut mid-row, which would rotate
/// `bias[i % width]` for every element after the cut. Either would make output
/// depend on the machine's core count.
///
/// Note on how the parallel side is obtained: `ThreadPool::install` runs its
/// closure *on a pool worker*, which trips the nesting guard in
/// [`run_chunked`] and silently serialises. So the parallel run is a plain
/// direct call — the test binary's global pool is multi-threaded — and only
/// the serial reference goes through a one-thread pool. An earlier version of
/// this test used `install` for both sides; it passed even with the row
/// alignment deliberately broken.
#[cfg(test)]
mod thread_invariance;

/// Activation entries must reach the pool through [`run_chunked`]. Numerical
/// equality alone cannot prove this: an entry that stays serial is trivially
/// split-invariant. These checks observe actual scheduler dispatches for
/// eligible tensors submitted from outside the pool.
#[cfg(test)]
mod parallel_reachability;

/// `run_chunked` is generic, and where it is *instantiated* changes codegen.
///
/// #1130 wrapped `Clip` in `run_chunked` from `selection.rs`. The runtime path
/// for the other unary ops did not change by a single instruction, but moving
/// that one instantiation across a module boundary repartitioned the crate's
/// codegen units and the AVX2 unary kernels in this module stopped being
/// vectorised. Measured at n = 65536, one thread, same machine, same commit
/// except for that instantiation:
///
/// | op | instantiated here | instantiated in `selection.rs` |
/// |---|---|---|
/// | `Sqrt` | 21.5 us | 48.5 us |
/// | `Tanh` | 30.4 us | 54.7 us |
/// | `Sigmoid` | 32.2 us | 57.1 us |
/// | `QuickGelu` | 42.6 us | 64.6 us |
/// | `FastGelu` | 55.7 us | 79.2 us |
///
/// Nothing in the compiler promises that partitioning is stable, so the rule is
/// mechanical rather than clever: `run_chunked` stays private to this module,
/// and callers elsewhere go through `run_chunked_fn` or `clip_chunked`, which
/// are instantiated here. This test enforces it, because the failure mode is a
/// 2.3x slowdown in files the author never opened and no test result changes.
#[cfg(test)]
mod chunking_instantiation_is_local;

/// The same hazard from the other side: keeping `run_chunked` private stops one
/// *known* way of repartitioning the crate, but the compiler is free to split it
/// sixteen ways regardless, and by default it does. Measured on the release
/// profile, this crate built as one codegen unit against the default sixteen:
///
/// | case (1 thread, p50 of 5 interleaved runs) | 16 CGUs | 1 CGU | ratio |
/// |---|---|---|---|
/// | `Sqrt` f32, 4096 elems | 0.639 ns/elem | 0.241 | 2.65x |
/// | `Tanh` f32, 4096 elems | 0.728 | 0.381 | 1.91x |
/// | `Sigmoid` f32, 4096 elems | 0.729 | 0.392 | 1.86x |
/// | `Sqrt` f16, 4096 elems | 0.907 | 0.511 | 1.78x |
/// | `Tanh` f32, 2 Mi elems | 0.202 | 0.099 | 2.04x |
/// | `QuickGelu` f32, 16 elems (control) | 8.56 | 8.66 | 0.99x |
///
/// 77 of 105 measured cases move by more than 1.15x; the ones that do not are
/// the 16-element shapes, where dispatch rather than the loop is the cost. That
/// is the signature of a de-vectorized inner loop, not of noise.
///
/// So the workspace pins `codegen-units = 1` for this package. That is a build
/// setting a rebase can drop without any test noticing, which is exactly how the
/// same class of regression reached `main` before, so this test reads it back.
#[cfg(test)]
mod codegen_units_are_pinned;

/// The host-pool split: what happens when ORT lends us its intra-op threads.
///
/// The production host is ORT's `KernelContext_ParallelFor`, which needs a
/// live session to exercise. These tests stand a real thread pool in its
/// place, so everything on our side of the seam — the chunk policy, the
/// disjointness of the ranges, the suppression of the rayon path and of
/// nesting — is covered without one.
#[cfg(test)]
mod host_pool_split;

/// Interleaved three-arm micro-measurement for the host-pool split.
///
/// This is the arm that decides PR #1143: everything measured before compared
/// *our rayon split against staying serial*, and serial won every row. Nothing
/// showed that dispatching the split onto the **host's** pool — the change this
/// PR actually makes — beats serial. This harness runs all three arms in one
/// process, interleaved per rep, so between-arm drift on a shared box cannot
/// flip the conclusion.
///
/// # Why a stand-in pool, and why it is trustworthy
///
/// A real ORT session cannot switch arms within one process — its rayon width
/// is a process global and its host install is a code path — so the three arms
/// are driven directly against the real `simd_activations` code paths. The one
/// thing that has to be reproduced faithfully is *why* our rayon split loses
/// under an ORT session: ORT's intra-op pool **spins**, so a second (rayon)
/// pool alongside it oversubscribes the cores. The stand-in models exactly
/// that — a persistent pool of workers that spin while idle (as ORT's do) and
/// claim indices dynamically when dispatched (`num_batch = 0` semantics) — and
/// it latches [`host_parallel::HOST_HELPED`] the honest way, by having a worker
/// (not the dispatcher) run one of the chunks, so `prefer_host` reaches its
/// steady state through the real mechanism rather than by fiat.
///
/// The `rayon split` arm is therefore a **built-in control**: its result is
/// already known from the PR's nine-row table (serial wins at `intra_op = 16`).
/// If this harness reproduces `rayon < serial`, the model is validated and its
/// `host-pool` number can be trusted. If it does not, the run is unusable and
/// we know it before drawing a conclusion.
///
/// Ignored by the normal gate; run with:
/// `EP_BENCH=1 cargo test --release -p nxrt-ep-cpu --lib three_arm_bench -- --nocapture --ignored --test-threads=1`
#[cfg(test)]
mod three_arm_bench;
