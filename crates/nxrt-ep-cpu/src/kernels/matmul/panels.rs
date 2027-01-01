/// Portable NT micro-tiles vectorize across independent outputs, not K.
/// Each output retains the original left-to-right f32 accumulation order.
/// Four rows/columns provide independent chains without fast-math, heap
/// scratch, nested scheduling or an optional ISA.
pub(super) fn gemm_bt_block_portable(
    a: &[f32],
    bt: &[f32],
    c: &mut [f32],
    rows: usize,
    k: usize,
    n: usize,
) {
    let full_rows = rows / 4 * 4;
    let full_cols = n / 4 * 4;
    for i in (0..full_rows).step_by(4) {
        let ar = std::array::from_fn::<_, 4, _>(|lane| &a[(i + lane) * k..(i + lane + 1) * k]);
        for j in (0..full_cols).step_by(4) {
            let br = std::array::from_fn::<_, 4, _>(|lane| &bt[(j + lane) * k..(j + lane + 1) * k]);
            let mut acc = [[0.0f32; 4]; 4];
            for p in 0..k {
                let av = [ar[0][p], ar[1][p], ar[2][p], ar[3][p]];
                let bv = [br[0][p], br[1][p], br[2][p], br[3][p]];
                for (ii, sum) in acc.iter_mut().enumerate() {
                    for jj in 0..4 {
                        sum[jj] += av[ii] * bv[jj];
                    }
                }
            }
            for (ii, sum) in acc.iter().enumerate() {
                c[(i + ii) * n + j..(i + ii) * n + j + 4].copy_from_slice(sum);
            }
        }
        for j in full_cols..n {
            let br = &bt[j * k..(j + 1) * k];
            let mut acc = [0.0f32; 4];
            for p in 0..k {
                let b = br[p];
                for ii in 0..4 {
                    acc[ii] += ar[ii][p] * b;
                }
            }
            for ii in 0..4 {
                c[(i + ii) * n + j] = acc[ii];
            }
        }
    }
    for i in full_rows..rows {
        let ar = &a[i * k..(i + 1) * k];
        let cr = &mut c[i * n..(i + 1) * n];
        for j in (0..full_cols).step_by(4) {
            let br = std::array::from_fn::<_, 4, _>(|lane| &bt[(j + lane) * k..(j + lane + 1) * k]);
            let mut acc = [0.0f32; 4];
            for p in 0..k {
                let a = ar[p];
                for jj in 0..4 {
                    acc[jj] += a * br[jj][p];
                }
            }
            cr[j..j + 4].copy_from_slice(&acc);
        }
        for j in full_cols..n {
            let br = &bt[j * k..(j + 1) * k];
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += ar[p] * br[p];
            }
            cr[j] = sum;
        }
    }
}

/// AVX2+FMA inner kernel for [`gemm_bt`]: `c[i][j] = Σ_p a[i][p] * bt[j][p]` on
/// eight `k`-lanes at once. Runtime-detected exactly like the softmax kernel,
/// with `loadu`/`storeu`-style unaligned access (no alignment assumed) and a
/// scalar tail for `k % 8`.
///
/// Interior `4×2` tiles of `c` are held in eight `__m256` accumulators (four
/// A rows × two B rows), reusing each loaded B vector across the four rows and
/// each loaded A vector across the two columns; the eight independent
/// accumulators hide FMA latency. Edge rows (`rows % 4`, which includes the
/// `m == 1` decode case) and the odd trailing column (`n % 2`) fall to a
/// four-accumulator contiguous dot product — itself a good GEMV.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod gemm_bt_avx2 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// Runtime detection: AVX2 (256-bit float ops) and FMA (the accumulation).
    #[inline]
    pub fn available() -> bool {
        crate::isa::avx2_fma()
    }

    /// Horizontal sum of the eight lanes.
    ///
    /// # Safety
    /// AVX must be available (implied by AVX2 on the calling path).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// Contiguous dot product `Σ_{p<k} a[p] * b[p]` with four independent
    /// accumulators (32-wide unroll) to hide FMA latency, then a scalar tail.
    ///
    /// # Safety
    /// AVX2+FMA available; `a` and `b` are each valid for `k` f32 reads.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn dot(a: *const f32, b: *const f32, k: usize) -> f32 {
        unsafe {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut p = 0usize;
            while p + 32 <= k {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(p)), _mm256_loadu_ps(b.add(p)), acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.add(p + 8)),
                    _mm256_loadu_ps(b.add(p + 8)),
                    acc1,
                );
                acc2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.add(p + 16)),
                    _mm256_loadu_ps(b.add(p + 16)),
                    acc2,
                );
                acc3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.add(p + 24)),
                    _mm256_loadu_ps(b.add(p + 24)),
                    acc3,
                );
                p += 32;
            }
            while p + 8 <= k {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(p)), _mm256_loadu_ps(b.add(p)), acc0);
                p += 8;
            }
            let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            let mut sum = hsum(acc);
            while p < k {
                sum += *a.add(p) * *b.add(p);
                p += 1;
            }
            sum
        }
    }

    /// One interior `4×2` tile: `c[i+ii][j+jj] = Σ_p a[i+ii][p] * bt[j+jj][p]`
    /// for `ii<4`, `jj<2`, held in eight `__m256` accumulators over the full
    /// `k`-loop and finished with a scalar tail (`k % 8`). Each B vector is
    /// reused across the four A rows and each A vector across the two B rows, so
    /// the tile issues eight independent FMAs per eight-lane step — enough
    /// in-flight accumulators to hide FMA latency — and pays exactly one
    /// horizontal reduction per output cell. Because the reduction is along `k`
    /// (the SIMD lanes hold `k`-partials, not `C`-partials), `k` is *not* cache
    /// blocked here; the reuse of a large `bt` is instead recovered by column
    /// blocking in [`block`], which keeps one reduction per tile.
    ///
    /// # Safety
    /// AVX2+FMA available. Rows `i..i+4` of `a` (`a` is `_*k`), rows `j..j+2` of
    /// `bt` (`bt` is `_*k`) and elements `(i+ii)*n + j+jj` of `c` are all valid.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile_4x2(
        a: *const f32,
        bt: *const f32,
        c: *mut f32,
        k: usize,
        n: usize,
        i: usize,
        j: usize,
    ) {
        unsafe {
            let a0 = a.add(i * k);
            let a1 = a.add((i + 1) * k);
            let a2 = a.add((i + 2) * k);
            let a3 = a.add((i + 3) * k);
            let b0 = bt.add(j * k);
            let b1 = bt.add((j + 1) * k);

            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();

            let mut p = 0usize;
            while p + 8 <= k {
                let vb0 = _mm256_loadu_ps(b0.add(p));
                let vb1 = _mm256_loadu_ps(b1.add(p));
                let va = _mm256_loadu_ps(a0.add(p));
                c00 = _mm256_fmadd_ps(va, vb0, c00);
                c01 = _mm256_fmadd_ps(va, vb1, c01);
                let va = _mm256_loadu_ps(a1.add(p));
                c10 = _mm256_fmadd_ps(va, vb0, c10);
                c11 = _mm256_fmadd_ps(va, vb1, c11);
                let va = _mm256_loadu_ps(a2.add(p));
                c20 = _mm256_fmadd_ps(va, vb0, c20);
                c21 = _mm256_fmadd_ps(va, vb1, c21);
                let va = _mm256_loadu_ps(a3.add(p));
                c30 = _mm256_fmadd_ps(va, vb0, c30);
                c31 = _mm256_fmadd_ps(va, vb1, c31);
                p += 8;
            }

            let mut s00 = hsum(c00);
            let mut s01 = hsum(c01);
            let mut s10 = hsum(c10);
            let mut s11 = hsum(c11);
            let mut s20 = hsum(c20);
            let mut s21 = hsum(c21);
            let mut s30 = hsum(c30);
            let mut s31 = hsum(c31);
            while p < k {
                let x0 = *b0.add(p);
                let x1 = *b1.add(p);
                let y0 = *a0.add(p);
                s00 += y0 * x0;
                s01 += y0 * x1;
                let y1 = *a1.add(p);
                s10 += y1 * x0;
                s11 += y1 * x1;
                let y2 = *a2.add(p);
                s20 += y2 * x0;
                s21 += y2 * x1;
                let y3 = *a3.add(p);
                s30 += y3 * x0;
                s31 += y3 * x1;
                p += 1;
            }

            *c.add(i * n + j) = s00;
            *c.add(i * n + j + 1) = s01;
            *c.add((i + 1) * n + j) = s10;
            *c.add((i + 1) * n + j + 1) = s11;
            *c.add((i + 2) * n + j) = s20;
            *c.add((i + 2) * n + j + 1) = s21;
            *c.add((i + 3) * n + j) = s30;
            *c.add((i + 3) * n + j + 1) = s31;
        }
    }

    /// Rows per micro-tile in the packed kernel: six `a` rows are broadcast
    /// against two `b` vectors, so twelve of the sixteen `ymm` registers hold
    /// accumulators and the remaining four cover the two `b` loads plus the
    /// rotating broadcast.
    const PMR: usize = 6;
    /// Columns per micro-tile in the packed kernel: two eight-lane vectors.
    const PNR: usize = 16;
    /// Target bytes for one packed `b` panel: sized to sit in a core's private
    /// L2 alongside the `PMR`-row `a` band that sweeps against it. It is a
    /// target, not a bound — one micro-panel is `PNR*k*4` bytes and the `nc`
    /// floor below never goes narrower than that, so `k > 8192` overshoots the
    /// budget. Real MoE `k` (≤ 6400 across the benchmarked experts) stays
    /// inside it.
    pub const PANEL_BYTES: usize = 512 * 1024;
    /// Row bands a packed panel must be swept by before the pack pays for
    /// itself. Packing a column panel costs `nc*k` strided element moves that
    /// are repaid only across the `rows/PMR` bands that reuse it, so a row
    /// block with too few bands pays the transpose and never earns it back.
    ///
    /// The value is chosen so that [`PACK_MIN_ROWS`] lands above `MAX_MC`,
    /// which keeps the *row-block* driver — whose blocks would each re-pack the
    /// same panel — on the unpacked path by construction, single- or
    /// multi-threaded. Threads reach the packed kernel through
    /// `gemm_bt_panel_parallel` instead, which hands whole column
    /// panels to the pool so each is still packed exactly once.
    const PACK_MIN_BANDS: usize = 12;
    /// Fewest rows the packed kernel will accept, i.e. [`PACK_MIN_BANDS`] full
    /// micro-tile bands.
    ///
    /// The gate is on the **row block**, not on `m`, and it deliberately sits
    /// above [`super::super::MAX_MC`]. The row-block driver slices `m` into blocks
    /// capped at `MAX_MC` and each block packs independently, so a block that
    /// could pack would re-pack a panel its neighbours already built; keeping
    /// the bar above that cap makes "the panel is packed once per sweep" a
    /// structural property rather than a lucky one. The row-block driver
    /// therefore reaches the packed kernel only single-threaded, where it is
    /// handed the whole row extent and there are no neighbours. The
    /// multi-threaded packed path is `gemm_bt_panel_parallel`, which
    /// is selected before the row-block driver and distributes whole column
    /// panels, so no panel is packed twice there either.
    const PACK_MIN_ROWS: usize = PMR * PACK_MIN_BANDS;
    const _: () = assert!(
        PACK_MIN_ROWS > super::super::MAX_MC,
        "the packed kernel must stay out of the row-block driver's blocks, \
         which are capped at MAX_MC and would each re-pack the same panel"
    );

    /// Whether the packed kernel is worth its pack cost for this shape.
    #[inline]
    pub fn packed_is_profitable(rows: usize, k: usize, n: usize) -> bool {
        rows >= PACK_MIN_ROWS && n >= PNR && k >= 8
    }

    /// Columns per packed panel for this `k`, given a byte budget: a multiple of
    /// [`PNR`], never wider than the tiled column extent `n16`, never narrower
    /// than one micro-panel.
    #[inline]
    pub fn panel_cols(k: usize, n16: usize, panel_bytes: usize) -> usize {
        let bytes_per_col = k.saturating_mul(4).max(1);
        let mut nc = (panel_bytes / bytes_per_col / PNR) * PNR;
        if nc < PNR {
            nc = PNR;
        }
        if nc > n16 {
            nc = n16;
        }
        nc
    }

    /// Rows per micro-tile band, exposed so drivers can cut row blocks on a
    /// band boundary.
    #[inline]
    pub fn band_rows() -> usize {
        PMR
    }

    /// Columns per packed micro-panel, exposed for the same reason.
    #[inline]
    pub fn panel_stride() -> usize {
        PNR
    }

    /// Sweep one row block against an already-packed panel.
    ///
    /// `a` and `c` point at the block's own first row, so the caller may hand
    /// over a sub-slice; `n` is still the full output row stride and `j0` the
    /// panel's absolute first column. `rows` must be a multiple of [`PMR`] —
    /// the caller owns the row remainder, because with a shared panel the
    /// remainder is not per-block work.
    ///
    /// # Safety
    /// AVX2+FMA available. `a` is valid for `rows*k` reads, `panel` for
    /// `sub_panels*k*PNR` reads, and rows `0..rows`, columns
    /// `j0..j0+sub_panels*PNR` of `c` (row stride `n`) are writable.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sweep_band(
        a: *const f32,
        panel: *const f32,
        c: *mut f32,
        rows: usize,
        k: usize,
        n: usize,
        j0: usize,
        sub_panels: usize,
    ) {
        unsafe {
            let mut i = 0usize;
            while i + PMR <= rows {
                for s in 0..sub_panels {
                    micro_6x16(a, panel.add(s * k * PNR), c, k, n, i, j0 + s * PNR);
                }
                i += PMR;
            }
        }
    }

    /// Fill columns `j0..n` of one output row with plain dot products.
    ///
    /// The shared-pack driver owns both remainders (the `n % PNR` column tail
    /// and the `m % PMR` row tail) because with one panel shared by the pool
    /// neither is per-block work; this is the unit it parallelises them over.
    ///
    /// # Safety
    /// AVX2+FMA available. `a_row` is valid for `k` reads, `bt` for `n*k`
    /// reads, and `c_row` for `n` writes.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_row_tail(
        a_row: *const f32,
        bt: *const f32,
        c_row: *mut f32,
        k: usize,
        n: usize,
        j0: usize,
    ) {
        unsafe {
            for j in j0..n {
                *c_row.add(j) = dot(a_row, bt.add(j * k), k);
            }
        }
    }

    /// Copy `bt` rows `j0..jend` into micro-panel-major order:
    /// `packed[s*k*PNR + p*PNR + t] = bt[(j0 + s*PNR + t)*k + p]`.
    ///
    /// The kernel then reads each micro-panel as one contiguous `k*PNR` run, so
    /// the `b` side of the inner loop is two sequential cache lines per `k` step
    /// instead of the `k`-strided gather the unpacked layout would force. This
    /// is the only transpose in the path, it is bounded by the panel (not the
    /// whole expert bank), and it is reused by every row band in the sweep.
    ///
    /// # Safety
    /// `bt` is valid for `(jend)*k` reads; `packed` is valid for
    /// `(jend - j0) * k` writes; `jend - j0` is a multiple of [`PNR`].
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn pack_panel(bt: *const f32, packed: *mut f32, k: usize, j0: usize, jend: usize) {
        unsafe {
            let sub_panels = (jend - j0) / PNR;
            for s in 0..sub_panels {
                let dst = packed.add(s * k * PNR);
                for t in 0..PNR {
                    let src = bt.add((j0 + s * PNR + t) * k);
                    for p in 0..k {
                        *dst.add(p * PNR + t) = *src.add(p);
                    }
                }
            }
        }
    }

    /// One `PMR x PNR` micro-tile against a packed `b` micro-panel.
    ///
    /// Unlike [`tile_4x2`], the SIMD lanes hold `c` columns rather than `k`
    /// partials, so there is **no horizontal reduction at all** — the twelve
    /// accumulators are stored straight out. Per `k` step the tile issues two
    /// contiguous vector loads plus six broadcasts against twelve FMAs (1.5
    /// FMAs per load, against `tile_4x2`'s 1.33), which is what closes the gap
    /// to a packed-panel reference GEMM on prefill-shaped `m`.
    ///
    /// # Safety
    /// AVX2+FMA available. Rows `i..i+PMR` of `a` (`a` is `_*k`) are readable,
    /// `panel` is valid for `k*PNR` reads, and columns `j..j+PNR` of rows
    /// `i..i+PMR` of `c` (`c` is `_*n`) are writable.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn micro_6x16(
        a: *const f32,
        panel: *const f32,
        c: *mut f32,
        k: usize,
        n: usize,
        i: usize,
        j: usize,
    ) {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); 12];
            let a0 = a.add(i * k);
            for p in 0..k {
                let b0 = _mm256_loadu_ps(panel.add(p * PNR));
                let b1 = _mm256_loadu_ps(panel.add(p * PNR + 8));
                for r in 0..PMR {
                    let av = _mm256_set1_ps(*a0.add(r * k + p));
                    acc[2 * r] = _mm256_fmadd_ps(av, b0, acc[2 * r]);
                    acc[2 * r + 1] = _mm256_fmadd_ps(av, b1, acc[2 * r + 1]);
                }
            }
            for r in 0..PMR {
                let row = c.add((i + r) * n + j);
                _mm256_storeu_ps(row, acc[2 * r]);
                _mm256_storeu_ps(row.add(8), acc[2 * r + 1]);
            }
        }
    }

    /// Packed-panel counterpart of [`block`], selected by
    /// [`packed_is_profitable`].
    ///
    /// Loop order is column panel -> row band -> micro-panel, so one packed `b`
    /// panel is built once and swept by every row band before it is evicted.
    /// The row remainder (`rows % PMR`) and the column remainder (`n % PNR`) run
    /// as full-`k` [`dot`]s, which is the same code the unpacked path uses for
    /// its edges and needs no packing to be efficient.
    ///
    /// # Safety
    /// AVX2+FMA available. `a` is valid for `rows*k` reads, `bt` for `n*k`
    /// reads, and `c` for `rows*n` writes, all row-major.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn block_packed(
        a: *const f32,
        bt: *const f32,
        c: *mut f32,
        rows: usize,
        k: usize,
        n: usize,
    ) {
        unsafe {
            let n16 = n - n % PNR;
            let r6 = rows - rows % PMR;

            let nc = panel_cols(k, n16, PANEL_BYTES);

            let mut packed = vec![0.0f32; nc * k];
            let mut j0 = 0usize;
            while j0 < n16 {
                let jend = (j0 + nc).min(n16);
                pack_panel(bt, packed.as_mut_ptr(), k, j0, jend);
                sweep_band(a, packed.as_ptr(), c, r6, k, n, j0, (jend - j0) / PNR);
                j0 = jend;
            }

            // Column remainder for the rows the micro-tile covered.
            for i in 0..r6 {
                for j in n16..n {
                    *c.add(i * n + j) = dot(a.add(i * k), bt.add(j * k), k);
                }
            }
            // Row remainder, all columns.
            for i in r6..rows {
                for j in 0..n {
                    *c.add(i * n + j) = dot(a.add(i * k), bt.add(j * k), k);
                }
            }
        }
    }

    /// Compute `c[rows,n] = a[rows,k] * bt[n,k]ᵀ` (overwrite).
    ///
    /// Interior `4×2` tiles are swept **column-block first**: a panel of `NC_KB`
    /// KiB worth of `bt` columns (`nc` rows of the `[n][k]` matrix) is pinned in
    /// cache while all row bands reuse it, then the panel advances. Without this,
    /// each row band re-streams the whole `[n × k]` `bt` from DRAM, so for a
    /// `bt` larger than L3 (e.g. the 52 MiB Phi-3.5-MoE experts) large-token
    /// prefill becomes DRAM-bound and loses to a one-shot transpose+GEMM. The
    /// tile still reduces along `k` in one pass (one horizontal sum per cell),
    /// so — unlike K blocking — column blocking adds no reduction overhead. The
    /// odd trailing column (`n % 2`) and edge rows (`rows % 4`, incl. the
    /// `rows == 1` decode case) then run as full-`k` [`dot`]s.
    ///
    /// # Safety
    /// AVX2+FMA available. `a` is valid for `rows*k` reads, `bt` for `n*k`
    /// reads, and `c` for `rows*n` writes, all row-major.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn block(
        a: *const f32,
        bt: *const f32,
        c: *mut f32,
        rows: usize,
        k: usize,
        n: usize,
    ) {
        unsafe {
            let r4 = rows - rows % 4;
            let n2 = n - n % 2;

            // Column-block width: keep one `bt` panel near L2-resident so the
            // row-band sweep reuses it instead of re-reading all of `bt` per
            // band. Round down to an even count (the tile is 2 columns wide) and
            // keep at least one tile.
            const NC_KB: usize = 256;
            let bytes_per_col = k.saturating_mul(4).max(1);
            let mut nc = (NC_KB * 1024) / bytes_per_col;
            nc &= !1;
            if nc < 2 {
                nc = 2;
            }

            // Interior tiles: column panel outer, row band inner, so the pinned
            // `bt` panel is reused across every row band before it is evicted.
            let mut j0 = 0usize;
            while j0 < n2 {
                let jend = (j0 + nc).min(n2);
                let mut i = 0usize;
                while i < r4 {
                    let mut j = j0;
                    while j < jend {
                        tile_4x2(a, bt, c, k, n, i, j);
                        j += 2;
                    }
                    i += 4;
                }
                j0 = jend;
            }

            // Odd trailing column of the interior rows (single full-k dot each).
            if n2 < n {
                let mut i = 0usize;
                while i < r4 {
                    for ii in 0..4 {
                        *c.add((i + ii) * n + n2) = dot(a.add((i + ii) * k), bt.add(n2 * k), k);
                    }
                    i += 4;
                }
            }

            // Edge rows (`rows % 4`, incl. the `rows == 1` decode case): a
            // full-k dot for every column.
            let mut i = r4;
            while i < rows {
                for j in 0..n {
                    *c.add(i * n + j) = dot(a.add(i * k), bt.add(j * k), k);
                }
                i += 1;
            }
        }
    }
}
