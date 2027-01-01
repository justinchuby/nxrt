use super::*;

/// Decode uses GEMV in production. Tests can override it on the current thread
/// with `HalfDecodeGemvScope` without affecting concurrent dispatch.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) fn half_decode_gemv_enabled() -> bool {
    #[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
    if let Some(forced) = HALF_DECODE_GEMV_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    true
}

/// RAII, thread-local scoping of the decode-GEMV gate for tests (#1736).
///
/// Constructing one forces [`half_decode_gemv_enabled`] to `enabled` on the
/// current thread; dropping it restores the previous value, including on panic,
/// so a failing test cannot leave the gate flipped for the tests that follow.
///
/// Being thread-local is what makes it safe under `cargo test`'s parallel
/// harness, and it is sound here only because the gate is read on the thread
/// that calls `execute`. That is not assumed: the route counters are thread-local
/// too, so if the read ever moved onto a pool worker the override would stop
/// applying *and* the count would drop to zero, failing the caller's
/// `gemv_calls == 1` assertion rather than silently reverting to the old
/// vacuous A/B.
#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) struct HalfDecodeGemvScope {
    pub(super) prev: Option<bool>,
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
impl HalfDecodeGemvScope {
    /// Force the decode-GEMV gate to `enabled` on this thread until dropped.
    pub(crate) fn new(enabled: bool) -> Self {
        let prev = HALF_DECODE_GEMV_OVERRIDE.with(|c| c.replace(Some(enabled)));
        Self { prev }
    }
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
impl Drop for HalfDecodeGemvScope {
    fn drop(&mut self) {
        HALF_DECODE_GEMV_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// The 16-bit storage format both operands share, if they share one.
///
/// Mixed and non-16-bit pairs return `None`: every kernel behind this reads
/// both operands as raw `u16` and widens them the same way, so a mismatch
/// would silently reinterpret one of them.
pub(crate) fn half_storage_format(
    a: nxrt_ir::DataType,
    b: nxrt_ir::DataType,
) -> Option<HalfFormat> {
    use nxrt_ir::DataType;
    match (a, b) {
        (DataType::Float16, DataType::Float16) => Some(HalfFormat::F16),
        (DataType::BFloat16, DataType::BFloat16) => Some(HalfFormat::Bf16),
        _ => None,
    }
}

/// Attempt the dedicated portable half GEMM path. Both operands must be
/// contiguous and have the same `Float16` or `BFloat16` dtype. The operands stay
/// in 16-bit storage until cache-panel packing, accumulation is always `f32`,
/// and the caller narrows once into the requested output dtype.
///
/// Declines for a large-`M` `f16` GEMM, where widening to `f32` and using the
/// the operands are not eligible for the native half path.
/// Every caller already falls through to that widened path.
pub(super) fn try_matmul_half_into(
    a: &TensorView,
    b: &TensorView,
    geom: &MatMulGeometry,

    tile: Option<&mut half_workspace::BoundTile<'_, '_>>,
    out: &mut operation::OutputSlot<'_>,
) -> Result<bool> {
    if out.len() != geom.result_len {
        return Err(EpError::KernelFailed(format!(
            "half MatMul requires {} output values, received {}; bind the complete destination",
            geom.result_len,
            out.len()
        )));
    }
    let format = match operation::select_dense(a, b, geom) {
        operation::DenseSelection::NotHalf => return Ok(false),
        operation::DenseSelection::Half(format) => format,
    };
    if geom.result_len == 0 || geom.k == 0 {
        validate_f32_widen_input("half MatMul empty A", a)?;
        validate_f32_widen_input("half MatMul empty B", b)?;
        out.initialized().fill(0.0);
        return Ok(true);
    }
    let tile=tile.ok_or_else(|| EpError::KernelFailed(format!(
        "half MatMul [{}, {}] x [{}, {}] reached execution without its prepared tile lane; prepare and pass the operation workspace before reading payloads",geom.m,geom.k,geom.k,geom.n
    )))?;
    let Some(a_bits) = half_source::contiguous("half MatMul A", a)? else {
        return Ok(false);
    };
    let Some(b_bits) = half_source::contiguous("half MatMul B", b)? else {
        return Ok(false);
    };

    run_half_product(format, a_bits, b_bits, geom, out.initialized(), tile)?;
    Ok(true)
}

pub(super) fn run_half_product(
    format: HalfFormat,
    a_bits: &[u16],
    b_bits: &[u16],
    geom: &MatMulGeometry,
    out: &mut [f32],
    tile: &mut half_workspace::BoundTile<'_, '_>,
) -> Result<()> {
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    let _ = format;
    // BNNS fp16→f32 path for M≥2 on macOS: reaches AMX, ~15–25× faster than
    // the portable NEON blocked GEMM at prefill shapes. Only for f16 (not bf16).
    // Called from the dispatch level, NOT from inside a Rayon parallel region.
    //
    // The M≥2 threshold is categorical (GEMV at M=1 vs GEMM at M≥2), not a
    // tuned crossover: there is no integer between 1 and 2, so this carries no
    // machine-specific assumption and should not be "tuned" to a higher value.
    // At M=1 the bandwidth-optimal NEON GEMV path (above) dominates; at M=2+
    // the arithmetic intensity is high enough for AMX to outperform even at
    // small M despite the ~50 µs GCD dispatch overhead per call.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if format == HalfFormat::F16 && geom.m >= 2 && accelerate_gemm::bnns_matmul_available() {
        #[cfg(test)]
        BNNS_F16_TEST_HITS.set(BNNS_F16_TEST_HITS.get() + 1);
        let t0 = std::time::Instant::now();
        bnns_half_dense_into(a_bits, b_bits, geom, out, tile)?;
        let elapsed = t0.elapsed();
        BNNS_PREFILL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        BNNS_PREFILL_NANOS.fetch_add(
            elapsed.as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        return Ok(());
    }

    half_dense_into(a_bits, b_bits, geom, out, tile)
}

/// Prepared operands shared by successive matrix tiles. Gather or widen
/// strided inputs once and preserve native contiguous half dispatch.
pub(in super::super) enum MatrixTiles<'a> {
    Empty,
    Float(Cow<'a, [f32]>, Cow<'a, [f32]>),
    Half(HalfFormat, &'a [u16], &'a [u16]),
}

impl<'a> MatrixTiles<'a> {
    pub(in super::super) fn new(
        a: &'a TensorView,
        b: &'a TensorView,
        tile: &MatMulGeometry,
    ) -> Result<Self> {
        if tile.k == 0 {
            validate_f32_widen_input("MatMul empty A", a)?;
            validate_f32_widen_input("MatMul empty B", b)?;
            return Ok(Self::Empty);
        }
        Ok(match operation::select_dense(a, b, tile) {
            operation::DenseSelection::NotHalf => Self::Float(
                to_dense_f32_widen("MatMul tiled A", a)?,
                to_dense_f32_widen("MatMul tiled B", b)?,
            ),
            operation::DenseSelection::Half(format) => {
                let invalid = || {
                    EpError::KernelFailed(
                        "MatMul half tiles need contiguous aligned input matrices, rebind both operands".into()
                    )
                };
                Self::Half(
                    format,
                    half_source::contiguous("MatMul tiled A", a)?.ok_or_else(invalid)?,
                    half_source::contiguous("MatMul tiled B", b)?.ok_or_else(invalid)?,
                )
            }
        })
    }

    pub(in super::super) fn run(
        &self,
        geom: &MatMulGeometry,
        left: usize,
        right: usize,
        out: &mut [f32],
        execution: &mut operation::BoundOperation<'_, '_>,
    ) -> Result<()> {
        if !geom.batch_shape.is_empty() || out.len() != geom.c_mat {
            return Err(EpError::KernelFailed(format!(
                "MatMul tile expected one matrix with {} output elements, received batch {:?} and {} elements, bind one complete tile",
                geom.c_mat,
                geom.batch_shape,
                out.len()
            )));
        }
        match self {
            Self::Empty => {
                out.fill(0.);
                Ok(())
            }
            Self::Float(a, b) => execution.run_f32(
                &a[left..left + geom.a_mat],
                &b[right..right + geom.b_mat],
                out,
            ),
            Self::Half(format, a, b) => {
                let tile = execution.half_tile().ok_or_else(|| EpError::KernelFailed(
                    "MatMul half tile requires its planned half workspace, prepare the matching matrix operation".into()
                ))?;
                run_half_product(
                    *format,
                    &a[left..left + geom.a_mat],
                    &b[right..right + geom.b_mat],
                    geom,
                    out,
                    tile,
                )
            }
        }
    }
}

/// Drive the half GEMM over a single, batched, or broadcast operand pair into
/// `out` (row-major f32), reusing the shared batch-broadcast walk.
pub(super) fn half_dense_into(
    a: &[u16],
    b: &[u16],
    geom: &MatMulGeometry,
    out: &mut [f32],
    tile: &mut half_workspace::BoundTile<'_, '_>,
) -> Result<()> {
    let (a_mat, b_mat, c_mat) = (geom.a_mat, geom.b_mat, geom.c_mat);
    if geom.batch_shape.is_empty() {
        tile.run(a, b, out)?;
        return Ok(());
    }
    let mut bidx = vec![0usize; geom.batch_shape.len()];
    let mut b_out = 0usize;
    loop {
        let a_off = broadcast_offset(&bidx, &geom.a_batch, &geom.a_batch_strides) * a_mat;
        let b_off = broadcast_offset(&bidx, &geom.b_batch, &geom.b_batch_strides) * b_mat;
        tile.run(
            &a[a_off..a_off + a_mat],
            &b[b_off..b_off + b_mat],
            &mut out[b_out * c_mat..b_out * c_mat + c_mat],
        )?;
        b_out += 1;
        if !next_index(&geom.batch_shape, &mut bidx) {
            break;
        }
    }
    Ok(())
}

/// Drive BNNS fp16→f32 matmul over a single, batched, or broadcast operand pair.
/// Each per-tile call is made from the dispatch level (not inside a Rayon parallel
/// region) to avoid oversubscribing GCD threads. Falls back to the portable
/// half GEMM if BNNS fails for a particular tile.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(super) fn bnns_half_dense_into(
    a: &[u16],
    b: &[u16],
    geom: &MatMulGeometry,
    out: &mut [f32],
    tile: &mut half_workspace::BoundTile<'_, '_>,
) -> Result<()> {
    let (m, k, n) = (geom.m, geom.k, geom.n);
    let (a_mat, b_mat, c_mat) = (geom.a_mat, geom.b_mat, geom.c_mat);
    if geom.batch_shape.is_empty() {
        if !accelerate_gemm::bnns_matmul_f16(a, b, out, m, k, n) {
            tile.run(a, b, out)?;
        }
        return Ok(());
    }
    let mut bidx = vec![0usize; geom.batch_shape.len()];
    let mut b_out = 0usize;
    loop {
        let a_off = broadcast_offset(&bidx, &geom.a_batch, &geom.a_batch_strides) * a_mat;
        let b_off = broadcast_offset(&bidx, &geom.b_batch, &geom.b_batch_strides) * b_mat;
        let a_tile = &a[a_off..a_off + a_mat];
        let b_tile = &b[b_off..b_off + b_mat];
        let c_tile = &mut out[b_out * c_mat..b_out * c_mat + c_mat];
        if !accelerate_gemm::bnns_matmul_f16(a_tile, b_tile, c_tile, m, k, n) {
            tile.run(a_tile, b_tile, c_tile)?;
        }
        b_out += 1;
        if !next_index(&geom.batch_shape, &mut bidx) {
            break;
        }
    }
    Ok(())
}

/// Whether a contiguous half GEMM tile is better served by the fused
/// widen-pack GEBP ([`x86_sgemm::half_prefill_gebp`]) than by the blocked half
/// GEMM.
///
/// The blocked half GEMM splits only over rows of C and re-widens/re-packs the
/// whole of `B` per row block, so its weight traffic scales with `m`: at
/// `m = 64` on this 32-thread host its own block size collapses to one row,
/// i.e. 64 full passes over the weight. The GEBP traverses `B` once per column
/// strip whatever `m` is, so the question is only whether a single widen-pack
/// of `B` is repaid — which is why the gate is on the *weight* size and not on
/// `m * k * n`.
///
/// The rule is therefore **weight-only**: every `m`, both formats, once
/// `k * n` clears [`HALF_PREFILL_GEBP_MIN_WEIGHT`]. `m >= 2` is settled by
/// that constant's own sweep.
///
/// `m == 1` is *not* settled by it. A non-batched half decode never arrives
/// here at all -- the GEMV in `try_matmul` takes it at every weight, because
/// the panel this kernel packs is reused across rows of `A` and at `m == 1`
/// there is one row (the handover this doc used to cite was measured a 1.3x-5.0x loss at 8
/// threads). What still arrives at `m == 1` is a *batched* half MatMul, which
/// the GEMV declines and whose only other destination is the row-blocked
/// GEMM -- so this gate keeps accepting it.
///
/// `format` and `m` are taken only so the signature still documents what the
/// decision is about and so a future format- or row-dependent term has a home.
///
/// Requires AVX2 + FMA because it reuses the f32 microkernel.
#[cfg(target_arch = "x86_64")]
pub(super) fn half_prefill_gebp_selected(format: HalfFormat, m: usize, k: usize, n: usize) -> bool {
    if !crate::backend::has_simd_x86() {
        return false;
    }
    if k.saturating_mul(n) < HALF_PREFILL_GEBP_MIN_WEIGHT {
        return false;
    }
    let _ = (format, m);
    true
}

/// Minimum `B` size, in **elements** (`K * N`), before the fused widen-pack
/// GEBP is used.
///
/// The GEBP widens and packs `B` once per column strip; below some weight size
/// that single pass, plus the fork/join over strips, costs more than the
/// re-packing it removes.
///
/// [`bench_half_prefill_gebp_crossover`], release build, p50 of 5, both routes
/// interleaved rep-by-rep. Ratio is `blocked / gebp`, so > 1 means the GEBP
/// wins; each cell is `T=32 / T=4`:
///
/// | K x N | elements | m=2 | m=4 | m=8 | m=16 |
/// |---|---|---|---|---|---|
/// | 256 x 256 | 65_536 | 0.60 / 0.77 | 0.59 / 0.86 | 0.56 / 1.02 | 3.42 / 1.09 |
/// | 512 x 512 | 262_144 | 1.18 / 1.84 | 3.76 / 2.39 | 3.59 / 3.18 | 4.21 / 1.29 |
/// | 768 x 768 | 589_824 | 4.42 / 3.08 | 5.44 / 3.39 | 3.84 / 3.71 | 5.76 / 1.64 |
/// | **1024 x 1024** | **1_048_576** | **5.01 / 3.36** | **7.69 / 3.42** | **6.61 / 4.24** | **4.67 / 1.95** |
/// | 1536 x 1536 | 2_359_296 | 6.79 / 3.59 | 6.63 / 5.53 | 7.67 / 5.53 | 7.38 / 2.47 |
/// | 2048 x 2048 | 4_194_304 | 6.58 / 3.47 | 7.37 / 3.15 | 6.39 / 6.79 | 8.69 / 3.53 |
///
/// (`f16`; the `bf16` half of the same run agrees within noise.)
///
/// That harness times the two routes directly. End to end through the
/// production kernel (`bench half_prefill_route_ab`, which also pays the
/// dispatch and the narrowing of the output) the ratios are damped and
/// `512 x 512` *loses* at `T=32` for `m = 2..8` (0.63x-0.98x) while still
/// winning at `T=4`. `1_048_576` is the smallest weight that wins in **both**
/// harnesses at both thread counts and in both formats, so that is the gate;
/// `512 x 512` and `768 x 768` are left on the blocked route rather than
/// claimed. Below the gate the loss is real, not noise: 0.56x at `256 x 256`.
///
/// Deliberately the same shape of rule -- and the same value -- as the sibling
/// guard `half_gemm::PARALLEL_MIN_WORK`, which exists because the same
/// fork/join stops paying at the same scale.
#[cfg(target_arch = "x86_64")]
pub(super) const HALF_PREFILL_GEBP_MIN_WEIGHT: usize = 1_048_576;

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn count_half_prefill_gebp() {
    #[cfg(test)]
    HALF_PREFILL_GEBP_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn half_prefill_gebp_calls() -> u64 {
    HALF_PREFILL_GEBP_CALLS.with(std::cell::Cell::get)
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn reset_half_prefill_gebp_calls() {
    HALF_PREFILL_GEBP_CALLS.with(|c| c.set(0));
    HALF_NATIVE_BF16_CALLS.with(|c| c.set(0));
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn count_half_native_bf16() {
    #[cfg(test)]
    HALF_NATIVE_BF16_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn half_native_bf16_calls() -> u64 {
    HALF_NATIVE_BF16_CALLS.with(std::cell::Cell::get)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(super) fn count_half_decode_gemv() {
    #[cfg(test)]
    HALF_DECODE_GEMV_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) fn half_decode_gemv_calls() -> u64 {
    HALF_DECODE_GEMV_CALLS.with(std::cell::Cell::get)
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) fn reset_half_decode_gemv_calls() {
    HALF_DECODE_GEMV_CALLS.with(|c| c.set(0));
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) fn half_decode_transposed_calls() -> u64 {
    HALF_DECODE_TRANSPOSED_CALLS.with(std::cell::Cell::get)
}

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) fn reset_half_decode_transposed_calls() {
    HALF_DECODE_TRANSPOSED_CALLS.with(|c| c.set(0));
}

/// Serve one `m == 1` 16-bit decode from whichever layout kernel is best for
/// the weight as stored, for every operator that has one.
///
/// `trans_b` describes storage, not intent: `true` means the weight is already
/// `[N, K]`, which is the layout `gemv_half_nk` wants. When it is `false` the
/// weight is `[K, N]`, and the choice is between reading it in place with
/// `gemv_half_kn` or transposing it once into the prepack cache and using the
/// `[N, K]` kernel for the rest of the session.
///
/// Measured on this AVX2 host at `t = 1`, transposing wins on *both* axes,
/// which is why it is preferred whenever the cache admits it:
///
/// | shape (k x n)  | `kn` in place | `nk` transposed | speedup |
/// |----------------|---------------|-----------------|---------|
/// | 4096 x 6144    | 5022 us       | 1688 us         | 2.98x   |
/// | 4096 x 4096    | 1967 us       | 979 us          | 2.01x   |
/// | 4096 x 14336   | 11332 us      | 3939 us         | 2.88x   |
/// | 14336 x 4096   | 11015 us      | 7068 us         | 1.56x   |
///
/// The reason is the traversal, not the arithmetic. `[K, N]` walks a column
/// tile with an `n * 2`-byte stride between consecutive `p`; at `n = 6144`
/// that is 12 KiB, so consecutive reads land on different pages and the
/// hardware prefetcher -- which does not cross a page boundary -- cannot run
/// ahead. `[N, K]` makes every output one contiguous `k`-element dot instead.
/// The in-place kernel sustains 10.0-17.1 GB/s where the transposed one
/// reaches 16.6-34.3 GB/s over identical byte counts.
///
/// Accuracy moves the same way: `[K, N]` carries one serial accumulator per
/// column across the whole contraction, `[N, K]` carries four and combines
/// them pairwise, so the transposed kernel is *also* 2.7-9.3x closer to the
/// `f64` reference. This route therefore has no accuracy trade to weigh.
///
/// Falls back to reading `[K, N]` in place when the weight is not a constant
/// initializer (a transpose per call would cost more than it saves) or when
/// the `#1056` cache governor declines the footprint.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(
    clippy::too_many_arguments,
    reason = "one call site per operator; the operands are the GEMV's own"
)]
pub(crate) fn half_decode_gemv_dispatch(
    format: HalfFormat,
    prepack: &MatMulPrepack,
    b_view: &TensorView,
    a: &[f32],
    b_bits: &[u16],
    out: &mut [f32],
    k: usize,
    n: usize,
    trans_b: bool,
) -> Result<()> {
    if trans_b {
        half_gemv::gemv_half_nk(format, a, b_bits, out, k, n);
        return Ok(());
    }
    if let Some(bt) = prepack.transposed_b_half(b_view, k, n, format)? {
        #[cfg(test)]
        HALF_DECODE_TRANSPOSED_CALLS.with(|c| c.set(c.get() + 1));
        half_gemv::gemv_half_nk(format, a, bt.as_slice(), out, k, n);
        return Ok(());
    }
    half_gemv::gemv_half_kn(format, a, b_bits, out, k, n);
    Ok(())
}

/// The x86 16-bit decode GEMV arm, shared by every operator whose math is
/// `A @ B` with a 2-D 16-bit `B` at `m == 1`.
///
/// Returns `Some(result)` (length `n`) when the route applies, `None` when any
/// guard declines and the caller must continue down its own chain.
///
/// **This exists because a copy of these guards is how #1381 stayed open.**
/// `MatMul` reached this route and `FusedMatMulBias` — the fusion the
/// optimizer produces for the `MatMul + Add(bias)` that almost every
/// `nn.Linear` becomes — did not, so the *better-optimized* form of a
/// projection was the slower one, by 1.55x-3.02x depending on shape and dtype.
/// The divergence was invisible because the two kernels agreed on values and
/// only disagreed on which kernel produced them. Extracting the arm makes
/// "same math, same route" a property of there being one arm, rather than of
/// two sites being edited together.
///
/// Every guard here is load-bearing and is asserted by
/// `half_decode_route_tests`:
/// - `m == 1`: above it, panel reuse repays `try_matmul_half_into`'s packing.
/// - unbatched, 2-D promoted `B`: a batched `m == 1` belongs on the GEBP.
/// - contiguous `B` with exactly `k * n` elements: the raw-bits read below.
/// - a 16-bit storage format both operands share, with SIMD for it.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) fn try_half_decode_gemv_into(
    prepack: &MatMulPrepack,
    a: &TensorView,
    b: &TensorView,
    geom: &MatMulGeometry,
    result: &mut operation::OutputSlot<'_>,
) -> Result<bool> {
    let (k, n) = (geom.k, geom.n);
    let Some(format) = operation::x86_decode_format(a, b, geom) else {
        return Ok(false);
    };
    let Some(b_bits) = half_source::contiguous("half decode B", b)? else {
        return Ok(false);
    };
    let a_dense = prepack.dense(0, a)?;
    if a_dense.len() != k {
        return Err(EpError::KernelFailed(format!(
            "half decode prepared A has {} values, expected K={k}; preserve the validated activation geometry",
            a_dense.len()
        )));
    }

    if result.len() != n {
        return Err(EpError::KernelFailed(format!(
            "half decode requires {n} output values, received {}; bind the complete destination",
            result.len()
        )));
    }
    count_half_decode_gemv();
    // Prepare any optional transpose before initializing a direct output buffer.
    if let Some(bt) = prepack.transposed_b_half(b, k, n, format)? {
        #[cfg(test)]
        HALF_DECODE_TRANSPOSED_CALLS.with(|c| c.set(c.get() + 1));
        half_gemv::gemv_half_nk(format, &a_dense, bt.as_slice(), result.initialized(), k, n);
        return Ok(true);
    }
    half_gemv::gemv_half_kn(format, &a_dense, b_bits, result.initialized(), k, n);
    Ok(true)
}
