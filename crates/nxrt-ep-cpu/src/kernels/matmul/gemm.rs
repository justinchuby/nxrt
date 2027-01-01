use super::*;

/// A resolved NT implementation for an available CPU backend. Private fields
/// keep unsupported backends out of callers' executable capability values.
#[derive(Clone, Copy)]
pub(crate) struct NtGemm {
    pub(super) backend: CpuBackend,
    pub(super) requires_retained_weights: bool,
}

impl NtGemm {
    pub(crate) fn resolve(backend: CpuBackend) -> Option<Self> {
        let reuse = match backend {
            // Apple NT's demonstrated advantage is amortized NK preparation.
            // Preserve NN for transient weights: initial real-execute probes
            // show no uniform transient benefit, including slower wall cells.
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            CpuBackend::Accelerate => Some(true),

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            CpuBackend::SimdX86 if crate::backend::has_simd_x86() => Some(false),
            _ => None,
        };
        reuse.map(|requires_retained_weights| Self {
            backend,
            requires_retained_weights,
        })
    }

    pub(crate) fn requires_retained_weights(self) -> bool {
        self.requires_retained_weights
    }

    /// C[M,N] = A[M,K] @ B[N,K]^T. Backend/layout reduction orders can differ;
    /// finite f64-oracle coverage does not imply bit-identical f32 outputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        self,
        a: &[f32],
        b_nk: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        record_gemm(self.backend, m, k, n);
        match self.backend {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            CpuBackend::Accelerate => accelerate_gemm::sgemm_nt(a, b_nk, c, m, k, n),

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            CpuBackend::SimdX86 => {
                x86_sgemm::sgemm_simd_nt(a, b_nk, c, m, k, n);
                Ok(())
            }
            _ => {
                let _ = (a, b_nk, c, m, k, n);
                Err(EpError::KernelFailed(format!(
                    "resolved NT GEMM contains unsupported backend {:?}; construct capabilities through NtGemm::resolve",
                    self.backend
                )))
            }
        }
    }
}

// Register microkernel tile: MR rows x NR cols of C accumulated in registers.
pub(super) const MR: usize = 4;

pub(super) const NR: usize = 4;

// Cache block over the K dimension so a panel of B stays resident in L1/L2
// while a strip of C accumulates across it.
pub(super) const KC: usize = 256;

pub(super) const MAX_MC: usize = 64;

/// A borrowed column window of B. Row stride belongs to the source matrix;
/// columns belong to this window and to each output row. No element is copied.
#[derive(Clone, Copy)]
pub(super) struct GemmBPanel<'a> {
    pub(super) values: &'a [f32],
    pub(super) row_stride: usize,
    pub(super) columns: usize,
}

/// Output storage exposes disjoint rows. Dense row blocks and borrowed column
/// strips run the same arithmetic without materializing a second output matrix.
pub(super) trait GemmOutputRows {
    fn row_mut(&mut self, row: usize) -> &mut [f32];
}

pub(super) struct DenseGemmOutput<'a> {
    pub(super) values: &'a mut [f32],
    pub(super) columns: usize,
}

impl GemmOutputRows for DenseGemmOutput<'_> {
    #[inline]
    fn row_mut(&mut self, row: usize) -> &mut [f32] {
        &mut self.values[row * self.columns..(row + 1) * self.columns]
    }
}

impl GemmOutputRows for [&mut [f32]] {
    #[inline]
    fn row_mut(&mut self, row: usize) -> &mut [f32] {
        self[row]
    }
}

#[cfg(test)]
pub(super) static GENERIC_BORROWED_COLS_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Pure-Rust blocked, register-tiled, rayon-parallelized f32 GEMM (the Generic
/// backend). Overwrites `c` with `a @ b`.
///
/// Strategy: the outer M dimension is split into pool-sized row blocks
/// distributed across Rayon. Each task blocks over K in `KC`-wide panels and
/// walks N in `NR`-wide strips, accumulating an `MR x NR` register tile so the
/// hot inner loop over the N strip autovectorizes. Contains no `unsafe`.
pub(super) fn gemm_generic(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c.fill(0.0);
        return;
    }
    let threads = rayon::current_num_threads();
    if threads > 1 && m < threads && n > 1 {
        gemm_generic_col_parallel(a, b, c, m, k, n, threads);
        return;
    }
    let mc = if threads <= 1 {
        MAX_MC.min(m)
    } else {
        let target_tasks = threads.saturating_mul(2);
        let rows = m.div_ceil(target_tasks).clamp(1, MAX_MC);
        if rows == 1 {
            1
        } else {
            rows.div_ceil(MR).saturating_mul(MR).min(MAX_MC)
        }
    };
    // Parallelize over row blocks of C; each block owns a disjoint slice of `c`
    // and reads shared, immutable `a`/`b`, so there is no aliasing. Size the
    // blocks from the Rayon pool: prefill commonly has fewer rows than cores,
    // while large matrices retain MR-row reuse and bounded task counts.
    // `for_each_init` rather than `for_each` so a worker-lane span covers this
    // worker's whole row block instead of being reopened per block.
    c.par_chunks_mut(mc * n).enumerate().for_each_init(
        || crate::trace::worker_span("MatMul.row_block"),
        |_span, (blk, c_block)| {
            let i0 = blk * mc;
            let rows = c_block.len() / n; // last block may be short
            let a_block = &a[i0 * k..i0 * k + rows * k];
            gemm_block(
                a_block,
                GemmBPanel {
                    values: b,
                    row_stride: n,
                    columns: n,
                },
                &mut DenseGemmOutput {
                    values: c_block,
                    columns: n,
                },
                rows,
                k,
            );
        },
    );
}

pub(super) fn gemm_generic_col_parallel(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c.fill(0.0);
        return;
    }
    let cols_per_strip = n.div_ceil(threads.max(1)).max(1);
    let strip_count = n.div_ceil(cols_per_strip);
    // Split each caller-owned output row once. Rust owns every mutable cell in
    // exactly one strip; only row references (not B/C elements) are allocated.
    let mut strips: Vec<Vec<&mut [f32]>> =
        (0..strip_count).map(|_| Vec::with_capacity(m)).collect();
    for row in c.chunks_mut(n) {
        for (strip, columns) in strips.iter_mut().zip(row.chunks_mut(cols_per_strip)) {
            strip.push(columns);
        }
    }
    strips
        .into_par_iter()
        .enumerate()
        .for_each(|(index, mut output)| {
            let start = index * cols_per_strip;
            let columns = cols_per_strip.min(n - start);
            #[cfg(test)]
            GENERIC_BORROWED_COLS_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            gemm_block(
                a,
                GemmBPanel {
                    values: &b[start..],
                    row_stride: n,
                    columns,
                },
                output.as_mut_slice(),
                m,
                k,
            );
        });
}

/// Compute `c_block[rows,n] = a_block[rows,k] @ b[k,n]` (overwrite) for one row
/// block, blocking over K and register-tiling MR x NR.
pub(super) fn gemm_block<O: GemmOutputRows + ?Sized>(
    a: &[f32],
    b: GemmBPanel<'_>,
    c: &mut O,
    rows: usize,
    k: usize,
) {
    let n = b.columns;
    for row in 0..rows {
        c.row_mut(row).fill(0.0);
    }
    let mut kk = 0;
    while kk < k {
        let kc = KC.min(k - kk);
        let mut i = 0;
        while i < rows {
            let mr = MR.min(rows - i);
            let mut j = 0;
            while j < n {
                let nr = NR.min(n - j);
                micro_kernel(a, b, c, k, i, j, kk, kc, mr, nr);
                j += NR;
            }
            i += MR;
        }
        kk += KC;
    }
}

/// Accumulate an `mr x nr` (≤ `MR x NR`) tile of C over the K-panel
/// `[kk, kk+kc)`, adding into the existing `c` contents.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn micro_kernel<O: GemmOutputRows + ?Sized>(
    a: &[f32],
    b: GemmBPanel<'_>,
    c: &mut O,
    k: usize,
    i: usize,
    j: usize,
    kk: usize,
    kc: usize,
    mr: usize,
    nr: usize,
) {
    let mut acc = [[0.0f32; NR]; MR];
    for p in kk..kk + kc {
        let brow = &b.values[p * b.row_stride + j..p * b.row_stride + j + nr];
        for (ii, acc_row) in acc.iter_mut().enumerate().take(mr) {
            let aik = a[(i + ii) * k + p];
            for (jj, acc_v) in acc_row.iter_mut().enumerate().take(nr) {
                *acc_v += aik * brow[jj];
            }
        }
    }
    for (ii, acc_row) in acc.iter().enumerate().take(mr) {
        let c_row = &mut c.row_mut(i + ii)[j..j + nr];
        for (jj, cv) in c_row.iter_mut().enumerate().take(nr) {
            *cv += acc_row[jj];
        }
    }
}

/// Whether production serial projection reaches the portable native kernel.
/// Decode tiling uses this once outside the feature loop; reference and AVX2
/// routes keep their existing operand geometry and numerical reduction.
pub(in super::super) fn serial_projection_is_portable() -> bool {
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            !gemm_bt_avx2::available()
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            true
        }
    }
}

/// Compute one transposed-B product without entering the Rayon scheduler.
/// Used inside an already partitioned operation to keep scratch ownership and
/// task counts bounded rather than nesting parallel matrix multiplies.
pub(crate) fn gemm_bt_serial(
    a: &[f32],
    bt: &[f32],
    c: &mut [f32],
    rows: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    let backend = CpuBackend::Generic;
    gemm_bt_serial_with_backend(a, bt, c, rows, k, n, backend)
}

/// Explicit serial native/reference boundary for projection controls.
/// Native backends use the runtime-detected built-in NT kernel; this is the
/// native serial boundary. Resolve the backend outside a column loop:
/// this entry does not read environment variables or enter a scheduler.
/// Accelerate/XNNPACK require a separate whole-matrix dispatch and are rejected
/// here rather than silently creating nested library parallelism.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn gemm_bt_serial_with_backend(
    a: &[f32],
    bt: &[f32],
    c: &mut [f32],
    rows: usize,
    k: usize,
    n: usize,
    backend: CpuBackend,
) -> Result<()> {
    match backend {
        CpuBackend::Generic => (),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuBackend::SimdX86 => (),

        #[allow(unreachable_patterns)]
        other => {
            return Err(EpError::KernelFailed(format!(
                "serial transposed GEMM backend {other:?} cannot guarantee caller-owned serial execution here; select Generic native compute "
            )));
        }
    };
    if rows.checked_mul(k) != Some(a.len())
        || n.checked_mul(k) != Some(bt.len())
        || rows.checked_mul(n) != Some(c.len())
    {
        return Err(EpError::KernelFailed(format!(
            "serial transposed GEMM geometry mismatch: A={} B={} C={} for rows={rows}, k={k}, n={n}; supply exact contiguous matrix extents",
            a.len(),
            bt.len(),
            c.len()
        )));
    }
    if rows == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        c.fill(0.0);
        return Ok(());
    }
    gemm_bt_block(a, bt, c, rows, k, n);
    Ok(())
}

/// Layout-aware 2-D GEMM: `c[m,n] = a[m,k] * bt[n,k]ᵀ` (overwrite), i.e.
/// `c[i][j] = Σ_p a[i*k + p] * bt[j*k + p]`.
///
/// `a` is `m*k` row-major, **`bt` is `n*k` row-major** — B stored transposed as
/// `[n][k]` — and `c` is `m*n` row-major. This is exactly the layout MoE expert
/// weights already have (`[out_features][in_features]`), so the caller never has
/// to materialize the `[k][n]` copy that plain [`gemm_with_backend`] would need. It is also a
/// *better* layout for the dot-product formulation: both operands are contiguous
/// along `k`, so the inner loop is a pure contiguous dot product.
///
/// Short products stay on the calling thread. Larger ones use row blocks across the
/// process Rayon pool, or column strips when `m` is smaller than the pool. The
/// per-block inner kernel dispatches to an AVX2+FMA path at runtime (with a
/// portable scalar fallback), mirroring the softmax kernel's structure. Result
/// is bit-plausible against a scalar reference within f32 tolerance.
pub(crate) fn gemm_bt(
    a: &[f32],
    bt: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    // Short projections measured by bench_expert_projection_dispatch cost
    // less than a pool handoff. Count an empty dot as one output store.
    // Keep x86 row-band boundaries where a four-row tile changes
    // reduction order relative to the remainder dot kernel.
    const SERIAL_MAC_LIMIT: usize = 64 * 1024;
    let serial_safe = !cfg!(any(target_arch = "x86", target_arch = "x86_64")) || m < 4;
    if serial_safe && m.saturating_mul(n).saturating_mul(k.max(1)) <= SERIAL_MAC_LIMIT {
        gemm_bt_block(a, bt, c, m, k, n);
        return Ok(());
    }
    let threads = rayon::current_num_threads();
    if threads > 1 && m < threads && n > 1 {
        gemm_bt_col_parallel(a, bt, c, m, k, n, threads);
        return Ok(());
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if threads > 1 && gemm_bt_prefers_packed(m, k, n) && gemm_bt_packed_mt_fits(m, k, threads) {
        gemm_bt_panel_parallel(a, bt, c, m, k, n, threads);
        return Ok(());
    }
    let mc = if threads <= 1 {
        // The packed kernel pays a per-panel pack that is repaid across the row
        // bands sweeping it, so hand the single-threaded driver the whole row
        // extent instead of capping at `MAX_MC` — one pack for `m` rows rather
        // than `m.div_ceil(MAX_MC)` packs of 64 rows each.
        if gemm_bt_prefers_packed(m, k, n) {
            m
        } else {
            MAX_MC.min(m)
        }
    } else {
        let target_tasks = threads.saturating_mul(2);
        let rows = m.div_ceil(target_tasks).clamp(1, MAX_MC);
        if rows == 1 {
            1
        } else {
            rows.div_ceil(MR).saturating_mul(MR).min(MAX_MC)
        }
    };
    // Parallelize over disjoint row blocks of `c`; each block reads shared,
    // immutable `a`/`bt`. `for_each_init` opens one worker-lane span per worker
    // rather than reopening it per block, matching [`gemm_generic`].
    c.par_chunks_mut(mc * n).enumerate().for_each_init(
        || crate::trace::worker_span("MatMul.gemm_bt.row_block"),
        |_span, (blk, c_block)| {
            let i0 = blk * mc;
            let rows = c_block.len() / n; // last block may be short
            let a_block = &a[i0 * k..i0 * k + rows * k];
            gemm_bt_block(a_block, bt, c_block, rows, k, n);
        },
    );
    Ok(())
}

/// Column-strip parallel counterpart of [`gemm_bt`], selected when `m` is below
/// the pool size so row-block parallelism would under-fill it. Unlike
/// [`gemm_generic_col_parallel`], no strided B copy is needed: a strip of output
/// columns `[j0, j0+strip)` is exactly the contiguous `bt` rows
/// `bt[j0*k .. (j0+strip)*k]`, so each task borrows its slice directly and only
/// the small result scatter is serial.
pub(super) fn gemm_bt_col_parallel(
    a: &[f32],
    bt: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
) {
    let cols_per_strip = n.div_ceil(threads).max(1);
    let strips: Vec<(usize, usize)> = (0..n)
        .step_by(cols_per_strip)
        .map(|j0| (j0, cols_per_strip.min(n - j0)))
        .collect();
    let results: Vec<(usize, usize, Vec<f32>)> = strips
        .into_par_iter()
        .map(|(j0, strip_n)| {
            let bt_strip = &bt[j0 * k..(j0 + strip_n) * k];
            let mut c_strip = vec![0.0f32; m * strip_n];
            gemm_bt_block(a, bt_strip, &mut c_strip, m, k, strip_n);
            (j0, strip_n, c_strip)
        })
        .collect();
    for (j0, strip_n, c_strip) in results {
        for row in 0..m {
            c[row * n + j0..row * n + j0 + strip_n]
                .copy_from_slice(&c_strip[row * strip_n..row * strip_n + strip_n]);
        }
    }
}

/// Raw pointer to `c` wrapped so Rayon can hand disjoint column panels to
/// worker threads. Each panel writes a disjoint set of columns of every row, so
/// no two tasks touch the same element — the `Send`/`Sync` impls are sound
/// given that invariant, which [`gemm_bt_panel_parallel`] upholds. Same pattern
/// and same argument as `x86_sgemm::CPtr`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(super) struct PanelCPtr(*mut f32);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe impl Send for PanelCPtr {}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
unsafe impl Sync for PanelCPtr {}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl PanelCPtr {
    /// Take `self` by value so a closure captures the whole wrapper rather than
    /// its raw field, which is what the `Send`/`Sync` impls are written for.
    #[inline]
    pub(super) fn as_ptr(self) -> *mut f32 {
        self.0
    }
}

/// Multi-threaded packed `gemm_bt`: the column panel is the unit of work, so
/// each panel is packed exactly once by whichever thread owns it.
///
/// This is the single-threaded packed algorithm with its outer loop handed to
/// the pool, and it is the multi-threaded packed path that measured well. The
/// obvious alternative — pack a panel serially and parallelise the row bands
/// under it — shares one pack across threads but pays a fork-join per panel and
/// makes the pack a partly serial term; measured across
/// `{phi35, qwen3, mixtral} x {96,148,256,365} rows x {2..32} threads` it lost
/// to the unpacked driver at every panel width tried (geomean 0.61-1.04, worse
/// the wider the pool). Distributing whole panels instead keeps the pack fully
/// parallel and the sweep barrier-free.
///
/// Ownership of the panel buffer is per-worker and explicit:
///
/// * **Identity** — the buffer is created by `for_each_init`, so it belongs to
///   one worker lane of one invocation. Nothing is shared between calls, cached,
///   or held in a static, so concurrent sessions cannot collide.
/// * **Capacity** — it is allocated once per lane at exactly `nc*k` and reused
///   across the panels that lane draws, never regrown. A final short panel uses
///   a prefix; the sweep is told how many micro-panels are live, so it never
///   reads past it.
/// * **No duplicate pack** — a lane packs only panels it owns, and panel
///   indices are disjoint across lanes, so the total pack work is exactly
///   `n16*k` element moves however many threads run. Reusing one buffer per
///   lane is what keeps that true without allocating per panel.
///
/// Both remainders (`n % PNR` columns, `m % PMR` rows) are swept after the
/// panels, in one parallel pass over output rows.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) fn gemm_bt_panel_parallel(
    a: &[f32],
    bt: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
) {
    use gemm_bt_avx2 as kern;
    use rayon::prelude::*;
    let pmr = kern::band_rows();
    let pnr = kern::panel_stride();
    let n16 = n - n % pnr;
    let r6 = m - m % pmr;
    let nc = gemm_bt_panel_width(k, n16, threads);
    let panels = n16.div_ceil(nc);

    let cp = PanelCPtr(c.as_mut_ptr());
    (0..panels).into_par_iter().for_each_init(
        || {
            (
                vec![0.0f32; nc * k],
                crate::trace::worker_span("MatMul.gemm_bt.panel"),
            )
        },
        |(packed, _span), pi| {
            let c_ptr = cp.as_ptr();
            let j0 = pi * nc;
            let jend = (j0 + nc).min(n16);
            // SAFETY: `available()` is checked by the caller. `bt` holds `n*k`
            // floats and `jend <= n16 <= n`; `packed` is `nc*k` long and
            // `jend - j0 <= nc`.
            unsafe { kern::pack_panel(bt.as_ptr(), packed.as_mut_ptr(), k, j0, jend) };
            // SAFETY: `a` holds `m*k` floats and `r6 <= m`. This task writes
            // only columns `j0..jend` of `c`, which no other panel index
            // covers, and the row and column remainders are swept afterwards,
            // so the aliasing `PanelCPtr` allows is never realised.
            unsafe {
                kern::sweep_band(
                    a.as_ptr(),
                    packed.as_ptr(),
                    c_ptr,
                    r6,
                    k,
                    n,
                    j0,
                    (jend - j0) / pnr,
                )
            };
        },
    );

    if n16 < n || r6 < m {
        c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
            // Rows the panels covered need only their column tail; rows past
            // the band extent were never touched and need the whole row.
            let start = if i < r6 { n16 } else { 0 };
            if start < n {
                // SAFETY: `available()` is checked by the caller. `a` holds
                // `m*k` floats and `i < m`; `bt` holds `n*k`; `c_row` is this
                // closure's exclusive row of `n` floats.
                unsafe {
                    kern::dot_row_tail(
                        a.as_ptr().add(i * k),
                        bt.as_ptr(),
                        c_row.as_mut_ptr(),
                        k,
                        n,
                        start,
                    )
                }
            }
        });
    }
}

/// Panel width for [`gemm_bt_panel_parallel`]: wide enough to keep the pack
/// amortised, narrow enough that there is a panel for every thread.
///
/// The single-threaded width is a pure cache choice — as much of `b` as fits
/// beside the sweeping `a` band in a private L2. On a pool it is also the unit
/// of parallelism, so a `b` that would be two L2-sized panels cannot occupy
/// eight threads. Splitting `n16` evenly across the pool and taking whichever
/// is narrower keeps both properties.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) fn gemm_bt_panel_width(k: usize, n16: usize, threads: usize) -> usize {
    let pnr = gemm_bt_avx2::panel_stride();
    let cache = gemm_bt_avx2::panel_cols(k, n16, gemm_bt_avx2::PANEL_BYTES);
    let even = (n16 / threads.max(1) / pnr) * pnr;
    cache.min(even.max(pnr))
}

/// Whether this shape will reach the packed micro-kernel inside
/// [`gemm_bt_block`]. Used by [`gemm_bt`] to widen the single-threaded row block
/// so the pack is amortized once over the whole row extent; always `false` where
/// the packed kernel does not exist (non-x86, or x86 without AVX2+FMA).
pub(super) fn gemm_bt_prefers_packed(rows: usize, k: usize, n: usize) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        gemm_bt_avx2::available() && gemm_bt_avx2::packed_is_profitable(rows, k, n)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (rows, k, n);
        false
    }
}

/// Whether the multi-threaded packed driver is the right choice for this shape.
///
/// Two independent conditions, both measured on the
/// `{phi35, qwen3, mixtral} x {96,148,256,365} rows x {2,4,8,16,32} threads`
/// grid:
///
/// * **A band for every thread.** The unpacked driver slices `m` into `MR`-row
///   blocks and can keep more threads busy on a short `m` than a `PMR`-row band
///   sweep can, so packing there would trade a real loss (idle cores) for a
///   speculative win.
/// * **Enough `k` to amortise a panel.** Below `k = 2048` the packed path lost
///   on that grid (`mixtral` `k=1024` at 0.90-1.02, `qwen3` `k=768` at
///   0.59-1.09) while every `k >= 2048` shape won. The threshold is where one
///   micro-panel reaches a quarter of the panel budget
///   (`PANEL_BYTES / (PNR * 4 * 4)`): a short `k` makes each micro-panel cheap
///   enough that the per-panel costs — the pack loop, the rayon task, the
///   `nc*k` buffer — stop being amortised, and the unpacked kernel's strided
///   `b` reads are already cache-resident at that size, so there is little left
///   for the pack to buy. Admitting `k >= 1024` scored marginally better on the
///   grid geomean (1.194 vs 1.177) but turned `mixtral`'s first GEMM into a
///   consistent small loss, which is the wrong trade for a shape that is always
///   on the critical path.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) fn gemm_bt_packed_mt_fits(m: usize, k: usize, threads: usize) -> bool {
    k >= gemm_bt_avx2::PANEL_BYTES / (gemm_bt_avx2::panel_stride() * 16)
        && m / gemm_bt_avx2::band_rows() >= threads
}

/// Compute `c[rows,n] = a[rows,k] * bt[n,k]ᵀ` (overwrite) for one row block,
/// dispatching to the AVX2+FMA kernel when the host supports it.
pub(super) fn gemm_bt_block(a: &[f32], bt: &[f32], c: &mut [f32], rows: usize, k: usize, n: usize) {
    #[cfg(test)]
    SERIAL_PROJECTION_ROUTES.with(|routes| {
        let (native, reference) = routes.get();
        routes.set((native + 1, reference));
    });
    if rows == 0 || n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if gemm_bt_avx2::available() {
            // SAFETY: the branch proves the running CPU has AVX2+FMA. `a` is
            // `rows*k`, `bt` is `n*k`, `c` is `rows*n`, all row-major, so every
            // pointer either kernel forms from `(rows, k, n)` is in bounds.
            unsafe {
                if gemm_bt_avx2::packed_is_profitable(rows, k, n) {
                    gemm_bt_avx2::block_packed(a.as_ptr(), bt.as_ptr(), c.as_mut_ptr(), rows, k, n);
                } else {
                    gemm_bt_avx2::block(a.as_ptr(), bt.as_ptr(), c.as_mut_ptr(), rows, k, n);
                }
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if (rows >= 4 || n >= 4) && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime NEON detection and the caller's exact matrix extents;
        // each tile reads immutable inputs and exclusively overwrites its C tile.
        unsafe { gemm_bt_neon::block(a, bt, c, rows, k, n) };
        return;
    }
    gemm_bt_block_portable(a, bt, c, rows, k, n);
}

#[cfg(all(test, target_arch = "aarch64"))]
pub(in super::super) fn serial_neon_calls() -> usize {
    gemm_bt_neon::block_calls()
}
