use super::*;

/// The N-blocked kernel becomes the `accuracy_level = 0` default, so
/// "matches the old path within 1e-3" is not a strong enough contract: it
/// would let a *less* accurate kernel ship as long as it stayed close to
/// the one it replaced. This measures both against an f64 reference.
///
/// I expected the replacement to be *at least as accurate*. It is not, and
/// the guard below is sized to the measurement rather than to the hope.
/// Worst observed relative error, over the cases below:
///
/// | case | per-column | N-blocked |
/// |---|---|---|
/// | k=4096 bs=32 asym | 6.739e-6 | 2.422e-5 |
/// | k=256 bs=32 asym | 1.676e-6 | 6.197e-6 |
/// | k=512 bs=32 sym gain=1024 | 2.899e-5 | 3.983e-5 |
/// | k=1024 bs=128 sym gain=256 | 1.186e-6 | 1.186e-6 |
///
/// N-blocked is up to **3.70x** worse in relative terms. That is the
/// separated correction described below, and it is a real (if small) cost
/// of the 1.48x. It stays at 2.4e-5 worst case — two orders inside the
/// 1e-3 the borrowed-path parity tests already accept for this route, and
/// the `accuracy_level = 0` contract itself is preserved exactly: both
/// paths are pure f32 FMA over f32 activations, and neither is ever
/// diverted through an int8/int16 kernel.
///
/// The two differ structurally, not just by reassociation. The per-column
/// path forms `(dot - actsum*zp) * scale` per block and accumulates that
/// in one serial f32 chain. The N-blocked path accumulates `sum(dot*scale)`
/// and `sum(actsum*zp*scale)` separately and subtracts once at the end,
/// which is where catastrophic cancellation would show up if it were a
/// problem: with unsigned nibbles `0..=15` and the symmetric midpoint 8,
/// those two running sums are of comparable magnitude and the answer is
/// their difference. The `hostile` case below is built to maximise exactly
/// that cancellation (large activations, near-midpoint quantised weights),
/// so the comparison is made where the separated form is weakest.
#[cfg(target_arch = "x86_64")]
#[test]
fn nblock_holds_the_f32_contract_against_f64() {
    if matches!(selected_dot_kernel(), DotKernel::Scalar) {
        return;
    }
    let mut rng: u64 = 0xD1B54A32D192ED03;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32 / (1u32 << 24) as f32) - 0.5
    };
    // (m, k, n, block_size, activation_gain, hostile)
    let cases: &[(usize, usize, usize, usize, f32, bool)] = &[
        (1, 4096, 8, 32, 1.0, false),
        (1, 4096, 8, 32, 1.0, true),
        (1, 2048, 12, 64, 64.0, true),
        (1, 1024, 5, 128, 1.0, false),
        (1, 1024, 5, 128, 256.0, true),
        (1, 512, 4, 32, 1024.0, true),
        (2, 256, 9, 32, 1.0, false),
        // Shapes that reach the kernel's scalar fallback: `k` not a
        // multiple of `block_size` gives a ragged tail block, and
        // `block_size = 16` (the one legal size that is not a multiple of
        // 32) sends every block down it. The fallback accumulates into the
        // same `extra`/`correction` pair as the vector path, so its
        // cancellation behaviour belongs under this contract too -- every
        // case above divides evenly and left it unmeasured.
        (1, 1000, 7, 32, 1.0, true),
        (1, 1024, 6, 16, 1.0, true),
        (1, 1000, 5, 128, 256.0, true),
    ];
    for &(m, k, n, block_size, gain, hostile) in cases {
        for &asymmetric in &[false, true] {
            // A hostile case pins the quantised weights near the midpoint
            // so `dot` and the zero-point correction nearly cancel.
            let weights_nk: Vec<f32> = (0..n * k)
                .map(|_| if hostile { next() * 0.002 } else { next() })
                .collect();
            let activations: Vec<f32> = (0..m * k).map(|_| next() * gain).collect();
            let (packed, scales, zps, _dq) = quantize(&weights_nk, n, k, block_size, asymmetric);
            let zp_slice = zps.as_deref();
            let bias: Vec<f32> = (0..n).map(|_| next()).collect();
            let layout = NBitsLayout {
                bits: 4,
                block_size,
            };
            let blocks = k.div_ceil(block_size);
            let blob = layout.packed_block_size();

            // f64 reference over the exact affine dequantisation contract.
            let mut reference = vec![0.0f64; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut acc = bias[col] as f64;
                    for block in 0..blocks {
                        let scale = scales[col * blocks + block] as f64;
                        let zp = layout.zero_point(
                            zp_slice.map(|z| {
                                &z[col * layout.zero_point_row_size(blocks)
                                    ..(col + 1) * layout.zero_point_row_size(blocks)]
                            }),
                            block,
                        ) as f64;
                        let start = block * block_size;
                        let valid = k.saturating_sub(start).min(block_size);
                        for j in 0..valid {
                            let byte = packed[(col * blocks + block) * blob + j / 2];
                            let q = if j % 2 == 0 { byte & 0x0f } else { byte >> 4 } as f64;
                            acc += activations[row * k + start + j] as f64 * (q - zp) * scale;
                        }
                    }
                    reference[row * n + col] = acc;
                }
            }

            let mut per_column = vec![0.0f32; m * n];
            borrowed_affine_int4_matmul(
                &activations,
                &packed,
                BorrowedScales::F32(&scales),
                zp_slice,
                Some(&bias),
                &mut per_column,
                m,
                k,
                n,
                block_size,
                selected_dot_kernel(),
            );
            let mut nblocked = vec![0.0f32; m * n];
            borrowed_affine_int4_matmul_nblock(
                &activations,
                &packed,
                BorrowedScales::F32(&scales),
                zp_slice,
                Some(&bias),
                &mut nblocked,
                m,
                k,
                n,
                block_size,
            );

            let err = |got: &[f32]| -> f64 {
                got.iter()
                    .zip(reference.iter())
                    .map(|(g, r)| {
                        let scale = r.abs().max(1e-6);
                        ((*g as f64) - r).abs() / scale
                    })
                    .fold(0.0f64, f64::max)
            };
            let (e_col, e_nbl) = (err(&per_column), err(&nblocked));
            // Regression bound, not an equality claim: the measured
            // worst ratio is 3.70x, and this fires if the separated
            // correction ever degrades materially past that. Set at 8x so
            // an AVX-512 host — where the per-column path uses the 512-bit
            // block dot and so has its own error profile, while N-blocked
            // is AVX2-only — does not trip it spuriously.
            assert!(
                e_nbl <= e_col.max(1e-6) * 8.0,
                "m={m} k={k} n={n} block={block_size} asym={asymmetric} \
                     gain={gain} hostile={hostile}: n-blocked rel err {e_nbl:e} \
                     regressed past 8x per-column {e_col:e}"
            );
            assert!(
                e_nbl < 1e-3,
                "m={m} k={k} n={n} block={block_size} asym={asymmetric} \
                     gain={gain} hostile={hostile}: n-blocked rel err {e_nbl:e} \
                     exceeds the f32 contract"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn nblock_matches_per_column_borrowed_path() {
    // The register-blocked ("N-blocked") borrowed int4 kernel must produce
    // the same result as the per-column borrowed path (up to f32
    // reassociation), for symmetric and asymmetric int4, single- and
    // multi-row activations, and an N that is not a multiple of 4 (tail
    // group). Guarded to x86_64 because the kernel is x86-only.
    if matches!(selected_dot_kernel(), DotKernel::Scalar) {
        // No AVX2 on this host; the N-blocked path is never selected.
        return;
    }
    let mut rng: u64 = 0x9E3779B97F4A7C15;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32 / (1u32 << 24) as f32) - 0.5
    };
    for &(m, k, n, block_size) in &[
        (1usize, 96usize, 13usize, 32usize),
        (1, 128, 8, 32),
        (2, 64, 7, 32),
        (1, 256, 16, 128),
        // Ragged tail blocks (`k` not a multiple of `block_size`) and a
        // block size that is not a multiple of 32. Both send whole blocks
        // down the kernel's scalar fallback, which contributes to the same
        // running zero-point correction as the vector path -- so a change
        // that reorganises that correction has to keep the two branches
        // agreeing. Every case above divides evenly, which left the
        // fallback's share of the correction unexercised.
        (1, 100, 9, 32),
        (2, 72, 6, 32),
        (1, 200, 7, 128),
        (1, 80, 5, 16),
    ] {
        for &asymmetric in &[false, true] {
            let weights_nk: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let activations: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let (packed, scales, zps, _dequant) =
                quantize(&weights_nk, n, k, block_size, asymmetric);
            let zp_slice = zps.as_deref();
            let bias: Vec<f32> = (0..n).map(|_| next()).collect();

            let mut expected = vec![0.0f32; m * n];
            borrowed_affine_int4_matmul(
                &activations,
                &packed,
                BorrowedScales::F32(&scales),
                zp_slice,
                Some(&bias),
                &mut expected,
                m,
                k,
                n,
                block_size,
                selected_dot_kernel(),
            );

            let mut got = vec![0.0f32; m * n];
            borrowed_affine_int4_matmul_nblock(
                &activations,
                &packed,
                BorrowedScales::F32(&scales),
                zp_slice,
                Some(&bias),
                &mut got,
                m,
                k,
                n,
                block_size,
            );

            for (index, (a, b)) in expected.iter().zip(got.iter()).enumerate() {
                let tolerance = 1e-3 * a.abs().max(1.0);
                assert!(
                    (a - b).abs() <= tolerance,
                    "m={m} k={k} n={n} block={block_size} asym={asymmetric} \
                         index {index}: per-column {a} vs n-blocked {b}"
                );
            }
        }
    }
}

/// The structural prefill kernel agrees with the row-serial per-column path
/// to within f32 reassociation, and is at least as accurate.
///
/// This assertion used to be byte-identity, and was, for as long as the
/// prefill path differed from the row-serial one only in its fork-join
/// structure. Row blocking (#1435) ends that: the per-element path
/// horizontally reduces every 32-lane block and accumulates the scalar,
/// while [`borrowed_int4_rowblock_avx2`] keeps a lanewise `ymm`
/// accumulator across all blocks and reduces once at the end — the same
/// trade [`borrowed_int4_nblock4_avx2`] already documents. The nibble
/// decode is untouched, so the paths differ by a couple of ULP of f32
/// summation order and nothing else.
///
/// Byte-identity still holds where it is load-bearing, and is asserted
/// elsewhere: across fan-out partitions
/// (`prefill_column_fan_out_matches_its_serial_self`), across row-tile
/// boundaries (`prefill_is_independent_of_the_row_tiling`), and against the
/// `NCols4` kernel for a single row
/// (`rowblock_matches_nblock_for_a_single_row`).
///
/// Covers single-row (`m == 1`), multi-row, odd `m`, a `k` that leaves a
/// ragged tail block, symmetric and asymmetric int4, and an `N` that is not
/// a multiple of 4.
#[cfg(target_arch = "x86_64")]
#[test]
fn prefill_matches_per_column_borrowed_path_within_reassociation() {
    if matches!(selected_dot_kernel(), DotKernel::Scalar) {
        // No AVX2 on this host; the structural prefill path is never selected.
        return;
    }
    let mut rng: u64 = 0x243F6A8885A308D3;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32 / (1u32 << 24) as f32) - 0.5
    };
    // `m` values below exercise a single row, several full-strip rows, and
    // odd row counts so no dimension assumption sneaks in. `m` of 5 and 6
    // also straddle `PREFILL_ROW_BLOCK`, so the ragged final tile runs.
    // `(7, 100, 9, 32)` leaves `k % block_size == 4`, the ragged tail block.
    for &(m, k, n, block_size) in &[
        (1usize, 96usize, 13usize, 32usize),
        (5, 128, 8, 32),
        (6, 64, 7, 32),
        (8, 256, 16, 128),
        (3, 96, 5, 32),
        (7, 100, 9, 32),
    ] {
        for &asymmetric in &[false, true] {
            let weights_nk: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let activations: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let (packed, scales, zps, dequant) =
                quantize(&weights_nk, n, k, block_size, asymmetric);
            let zp_slice = zps.as_deref();
            let bias: Vec<f32> = (0..n).map(|_| next()).collect();

            let mut expected = vec![0.0f32; m * n];
            borrowed_affine_int4_matmul(
                &activations,
                &packed,
                BorrowedScales::F32(&scales),
                zp_slice,
                Some(&bias),
                &mut expected,
                m,
                k,
                n,
                block_size,
                selected_dot_kernel(),
            );

            let mut got = vec![0.0f32; m * n];
            borrowed_affine_int4_matmul_prefill(
                &activations,
                &packed,
                BorrowedScales::F32(&scales),
                zp_slice,
                Some(&bias),
                &mut got,
                m,
                k,
                n,
                block_size,
                selected_dot_kernel(),
            );

            // f64 oracle over the *dequantized* weights: the exact value
            // both f32 paths are approximating, so "which one reassociates
            // better" is a question with an answer rather than a matter of
            // taste.
            //
            // Errors are normalised by `sum |a| * |w|`, not by the result.
            // These dot products cancel heavily — a `k = 256` cell here
            // sums terms of order 0.25 down to a result of order 0.005 —
            // so dividing by the result measures the conditioning of the
            // test data rather than the quality of the kernel. Dividing by
            // the magnitude of the summands is the standard backward-error
            // normalisation and is the quantity f32 summation order can
            // actually be held to.
            let mut serial_error = 0.0f64;
            let mut blocked_error = 0.0f64;
            let mut agreement = 0.0f64;
            for row in 0..m {
                for column in 0..n {
                    let mut reference = bias[column] as f64;
                    let mut magnitude = (bias[column] as f64).abs();
                    for depth in 0..k {
                        let a = activations[row * k + depth] as f64;
                        let w = dequant[column * k + depth] as f64;
                        reference += a * w;
                        magnitude += (a * w).abs();
                    }
                    let index = row * n + column;
                    let magnitude = magnitude.max(1e-12);
                    serial_error =
                        serial_error.max((expected[index] as f64 - reference).abs() / magnitude);
                    blocked_error =
                        blocked_error.max((got[index] as f64 - reference).abs() / magnitude);
                    agreement = agreement
                        .max((expected[index] as f64 - got[index] as f64).abs() / magnitude);
                }
            }
            assert!(
                agreement < 1e-5,
                "m={m} k={k} n={n} block={block_size} asym={asymmetric}: the per-column \
                     and blocked prefill paths disagree by {agreement} of the summand \
                     magnitude, which is far more than f32 reassociation"
            );
            assert!(
                blocked_error <= serial_error * 4.0 + 1e-9,
                "m={m} k={k} n={n} block={block_size} asym={asymmetric}: the blocked \
                     prefill's error against the f64 oracle ({blocked_error}) is materially \
                     worse than the row-serial path's ({serial_error}); row blocking is \
                     supposed to reassociate, not to lose accuracy"
            );
        }
    }
}

/// A row's value must not depend on which tile it landed in.
///
/// This is the invariant row blocking has to hold and the one a future
/// change to [`PREFILL_ROW_BLOCK`] would most plausibly break. Each row
/// carries its own `blk`/`acc` pair and walks the blocks in the same order
/// whatever the tile width, so the guarantee is *byte*-identity, not
/// tolerance: computing rows one at a time must reproduce the batched
/// result exactly.
#[cfg(target_arch = "x86_64")]
#[test]
fn prefill_is_independent_of_the_row_tiling() {
    if matches!(selected_dot_kernel(), DotKernel::Scalar) {
        return;
    }
    let mut rng: u64 = 0x13198A2E03707344;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32 / (1u32 << 24) as f32) - 0.5
    };
    // 9 rows is more than two full tiles plus a remainder at
    // `PREFILL_ROW_BLOCK == 4`, so rows land at every offset within a tile.
    let (m, k, n, block_size) = (9usize, 128usize, 11usize, 32usize);
    for &asymmetric in &[false, true] {
        let weights_nk: Vec<f32> = (0..n * k).map(|_| next()).collect();
        let activations: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let (packed, scales, zps, _dequant) = quantize(&weights_nk, n, k, block_size, asymmetric);
        let zp_slice = zps.as_deref();
        let bias: Vec<f32> = (0..n).map(|_| next()).collect();

        let mut batched = vec![0.0f32; m * n];
        borrowed_affine_int4_matmul_prefill(
            &activations,
            &packed,
            BorrowedScales::F32(&scales),
            zp_slice,
            Some(&bias),
            &mut batched,
            m,
            k,
            n,
            block_size,
            selected_dot_kernel(),
        );

        for row in 0..m {
            // `m == 1` here, so this row is a tile of width one.
            let mut alone = vec![0.0f32; n];
            borrowed_affine_int4_matmul_prefill(
                &activations[row * k..(row + 1) * k],
                &packed,
                BorrowedScales::F32(&scales),
                zp_slice,
                Some(&bias),
                &mut alone,
                1,
                k,
                n,
                block_size,
                selected_dot_kernel(),
            );
            for column in 0..n {
                assert_eq!(
                    batched[row * n + column].to_bits(),
                    alone[column].to_bits(),
                    "asym={asymmetric} row {row} column {column}: batched {} vs \
                         single-row {} — a row's value depends on its tile",
                    batched[row * n + column],
                    alone[column]
                );
            }
        }
    }
}

/// A one-row tile must reproduce the `NCols4` kernel exactly.
///
/// [`borrowed_int4_rowblock_avx2`]'s documentation claims it is
/// instruction-for-instruction the single-column case of
/// [`borrowed_int4_nblock4_avx2`] within a row. That claim is what licenses
/// reusing the latter's numerics rationale, so it is asserted rather than
/// asserted-by-comment: same unpack, same `blk`, same scale fold, same
/// affine correction, same final reduction, therefore the same bits.
#[cfg(target_arch = "x86_64")]
#[test]
fn rowblock_matches_nblock_for_a_single_row() {
    if matches!(selected_dot_kernel(), DotKernel::Scalar) {
        return;
    }
    let mut rng: u64 = 0xA4093822299F31D0;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32 / (1u32 << 24) as f32) - 0.5
    };
    for &(k, block_size) in &[(128usize, 32usize), (256, 128), (100, 32)] {
        for &asymmetric in &[false, true] {
            let n = 1usize;
            let weights_nk: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let activation: Vec<f32> = (0..k).map(|_| next()).collect();
            let (packed, scales, zps, _dequant) =
                quantize(&weights_nk, n, k, block_size, asymmetric);
            let block_count = k.div_ceil(block_size);
            let layout = NBitsLayout {
                bits: 4,
                block_size,
            };
            let sums: Vec<f32> = activation
                .chunks(block_size)
                .map(|block| block.iter().sum::<f32>())
                .collect();
            let bias = next();
            let zp_row = zps.as_deref();
            let borrowed = BorrowedScales::F32(&scales);

            let mut nblock_out = [0.0f32; 1];
            // SAFETY: guarded by the `selected_dot_kernel` check above, and
            // every slice is sized from `k`/`block_size`.
            unsafe {
                borrowed_int4_nblock4_avx2(
                    &activation,
                    &sums,
                    &[&packed[..]],
                    &borrowed,
                    &[0usize],
                    &[zp_row],
                    &[bias],
                    layout,
                    block_count,
                    block_size,
                    k,
                    &mut nblock_out[..1],
                );
            }

            let mut rowblock_out = [0.0f32; 1];
            // SAFETY: as above; `rows == 1` so the tile is one row.
            unsafe {
                borrowed_int4_rowblock_avx2(
                    &activation,
                    &sums,
                    1,
                    &packed,
                    &borrowed,
                    0,
                    zp_row,
                    bias,
                    layout,
                    block_count,
                    block_size,
                    k,
                    &mut rowblock_out[..1],
                );
            }

            assert_eq!(
                nblock_out[0].to_bits(),
                rowblock_out[0].to_bits(),
                "k={k} block={block_size} asym={asymmetric}: NCols4 {} vs row-blocked {} \
                     are not bit-identical for a single row",
                nblock_out[0],
                rowblock_out[0]
            );
        }
    }
}

/// The column fan-out must be *byte-identical* to the same kernel run
/// serially. This is the property a scheduling change has to hold: every
/// output element is one `borrowed_int4_output_element` reduction over a
/// column that exactly one task owns, so which task runs it, and on which
/// pool, cannot change a bit.
///
/// Uses a shape wide enough that the task runtime actually splits it —
/// `prefill_matches_per_column_borrowed_path_within_reassociation` above
/// covers correctness, but its `n <= 16` cells fall under the grain floor
/// and run serially, so they never exercise the partition.
#[cfg(target_arch = "x86_64")]
#[test]
fn prefill_column_fan_out_matches_its_serial_self() {
    if matches!(selected_dot_kernel(), DotKernel::Scalar) {
        return;
    }
    let mut rng: u64 = 0x9E3779B97F4A7C15;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32 / (1u32 << 24) as f32) - 0.5
    };
    // 8 x 1024 x 3072 is `gemm_nbits_qwen3_0p6b_qkv_t8`, the cell this
    // fan-out exists for. 3 x 512 x 1031 is a deliberately ragged partition:
    // 1031 columns over a 342-column grain is three uneven tasks, so the
    // remainder distribution is exercised too. Both split -- a shape that
    // falls under the grain floor would make the counter assertion below
    // vacuous.
    for &(m, k, n, block_size) in &[(8usize, 1024usize, 3072usize, 32usize), (3, 512, 1031, 32)] {
        for &asymmetric in &[false, true] {
            let weights_nk: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let activations: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let (packed, scales, zps, _dequant) =
                quantize(&weights_nk, n, k, block_size, asymmetric);
            let zp_slice = zps.as_deref();
            let bias: Vec<f32> = (0..n).map(|_| next()).collect();

            let mut serial = vec![0.0f32; m * n];
            {
                let _guard = crate::task_runtime::testing::force_serial();
                borrowed_affine_int4_matmul_prefill(
                    &activations,
                    &packed,
                    BorrowedScales::F32(&scales),
                    zp_slice,
                    Some(&bias),
                    &mut serial,
                    m,
                    k,
                    n,
                    block_size,
                    selected_dot_kernel(),
                );
            }

            let mut parallel = vec![0.0f32; m * n];
            let before = crate::task_runtime::testing::counters();
            borrowed_affine_int4_matmul_prefill(
                &activations,
                &packed,
                BorrowedScales::F32(&scales),
                zp_slice,
                Some(&bias),
                &mut parallel,
                m,
                k,
                n,
                block_size,
                selected_dot_kernel(),
            );
            let after = crate::task_runtime::testing::counters();
            // Without this the test would still pass on a machine where the
            // fan-out silently ran serially, which is exactly the failure it
            // is supposed to catch.
            if crate::task_runtime::width() > 1 {
                assert!(
                    after.tasks > before.tasks,
                    "m={m} k={k} n={n}: the fan-out ran no tasks, so this \
                         test compared serial against serial"
                );
            }

            for (index, (a, b)) in serial.iter().zip(parallel.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "m={m} k={k} n={n} asym={asymmetric} index {index}: \
                         serial {a} vs fanned-out {b} not bit-identical"
                );
            }
        }
    }
}
