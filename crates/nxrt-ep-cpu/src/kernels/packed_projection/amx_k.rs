//! AMX-INT8 tile kernels for persistent rows8 `Q4_K`, `Q5_K` and `Q6_K`
//! weights against `Q8_K` activations.
//!
//! One call covers 16 output features (two adjacent rows8 groups) and up to 16
//! activation rows. Each K-quant super-block is split into its scaled
//! sub-blocks (8 x 32 for `Q4_K`/`Q5_K`, 16 x 16 for `Q6_K`); every sub-block is
//! one `tdpbssd` whose A tile is the activation codes read in place at the row
//! stride and whose B tile is the sub-block's weights widened to bytes. The
//! rows8 layouts already store 4 consecutive K values per feature lane, which
//! is AMX's VNNI B-tile layout, so widening is a mask (and high-bit merge).
//!
//! The per-sub-block `i32` tiles are folded with the weight scales in exact
//! integer arithmetic and combined in `f32` with the same expression as the
//! scalar rows8 references, so every output is bit-identical to them.

use super::q5_k_rows8::{Q5_K_ROWS8_BYTES, QH_OFFSET as Q5_QH_OFFSET};
use super::q6_k_rows8::{Q6_K_ROWS8_BYTES, QH_OFFSET as Q6_QH_OFFSET, QL_OFFSET as Q6_QL_OFFSET};
use super::q8_k::{
    ACTIVATION_BYTES, ActivationBlock, Q4_K_ROWS8_BYTES, ROWS8, ROWS8_MINS, ROWS8_QUANTS,
    ROWS8_SCALES, activation_scale, activation_sum,
};
use crate::amx::{TileConfig, TileSession};
use nxrt_quantization::q8_k::CODES_OFFSET;
use std::arch::asm;
use std::arch::x86_64::*;

/// Output features per call (two rows8 groups).
pub(super) const FEATURES: usize = 2 * ROWS8;
/// Activation rows per call.
pub(super) const MAX_ROWS: usize = 16;
/// Fewest activation rows worth a tile. Below this the per-sub-block tile store
/// and integer rescale cost more than the AVX-512 VNNI GEMM tiles they replace.
pub(super) const MIN_ROWS: usize = 8;

const MAX_SUBS: usize = 16;
/// Every B tile slot holds up to `32 / 4` rows of `FEATURES * 4` bytes.
const B_SLOT: usize = 8 * FEATURES * 4;
const C_ROW_BYTES: usize = FEATURES * 4;
const C_SLOT: usize = MAX_ROWS * C_ROW_BYTES;

/// A K-quant rows8 layout the tile kernel understands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KTile {
    Q4K,
    Q5K,
    Q6K,
}

impl KTile {
    fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => Q4_K_ROWS8_BYTES,
            Self::Q5K => Q5_K_ROWS8_BYTES,
            Self::Q6K => Q6_K_ROWS8_BYTES,
        }
    }

    /// Sub-blocks per super-block, each with its own weight scale.
    fn subs(self) -> usize {
        match self {
            Self::Q4K | Self::Q5K => 8,
            Self::Q6K => 16,
        }
    }

    /// Elements per sub-block (the K of one `tdpbssd`).
    fn sub_k(self) -> usize {
        256 / self.subs()
    }
}

#[repr(C, align(64))]
struct BTiles([u8; MAX_SUBS * B_SLOT]);

#[repr(C, align(64))]
struct CTiles([i32; MAX_SUBS * MAX_ROWS * FEATURES]);

/// AMX tiles for one K-quant rows8 format, bound to the creating thread.
pub(super) struct AmxK {
    tiles: TileSession,
    format: KTile,
}

impl AmxK {
    /// `None` unless the host has AVX-512 VNNI and OS-enabled AMX-INT8, and
    /// no other tile session is live on this thread.
    pub(super) fn new(format: KTile) -> Option<Self> {
        if !super::rows8_common::has_avx512_vnni() {
            return None;
        }
        TileSession::new().map(|tiles| Self { tiles, format })
    }

    /// The session in `slot`, opened for `format` on first use. A refused
    /// open clears `format`, so the caller falls back for the rest of the
    /// strip; strips without an eligible tile never touch AMX state.
    pub(super) fn lazy<'a>(
        slot: &'a mut Option<Self>,
        format: &mut Option<KTile>,
    ) -> Option<&'a mut Self> {
        if slot.is_none()
            && let Some(format) = format.take()
        {
            *slot = Self::new(format);
        }
        slot.as_mut()
    }

    /// `out[r][f]` = dot of activation row `r` (`activations[r * stride..]`)
    /// with feature `f`, where features `0..8` come from rows8 group `g0` and
    /// `8..16` from `g1`. Rows at or beyond `rows` are zero.
    pub(super) fn rows16(
        &mut self,
        g0: &[u8],
        g1: &[u8],
        activations: &[u8],
        stride: usize,
        rows: usize,
    ) -> [[f32; FEATURES]; MAX_ROWS] {
        let block_bytes = self.format.block_bytes();
        let blocks = g0.len() / block_bytes;
        let extent = (rows.checked_sub(1))
            .and_then(|r| r.checked_mul(stride))
            .and_then(|o| o.checked_add(blocks * ACTIVATION_BYTES));
        assert!(
            rows <= MAX_ROWS
                && g0.len() == blocks * block_bytes
                && g1.len() == g0.len()
                && stride >= blocks * ACTIVATION_BYTES
                && extent.is_some_and(|extent| extent <= activations.len()),
            "AMX {:?} tile: {rows} rows (1..={MAX_ROWS}) at stride {stride} over {} activation bytes must cover {blocks} super-blocks for rows8 groups of {} and {} bytes",
            self.format,
            activations.len(),
            g0.len(),
            g1.len()
        );
        // SAFETY: `new` verified AVX-512 VNNI and AMX-INT8 and bound the tile
        // session to this thread; the assertion above bounds every tile load.
        unsafe {
            rows16_tiles(
                &mut self.tiles,
                self.format,
                g0,
                g1,
                activations,
                stride,
                rows,
            )
        }
    }
}

fn configure(tiles: &mut TileSession, rows: usize, sub_k: usize) {
    // tmm0/tmm3: C (rows x 16 i32); tmm1/tmm4: A (rows x sub_k codes);
    // tmm2/tmm5: B (sub_k / 4 x 64 bytes). Two sets overlap consecutive subs.
    tiles.configure((rows | sub_k << 8) as u64, || {
        let mut config = TileConfig::new();
        for (c, a, b) in [(0, 1, 2), (3, 4, 5)] {
            config = config.tile(c, rows, C_ROW_BYTES).tile(a, rows, sub_k).tile(
                b,
                sub_k / 4,
                FEATURES * 4,
            );
        }
        config
    });
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store_b_row(b_tiles: &mut BTiles, sub: usize, row: usize, value: __m512i) {
    // SAFETY: `sub < MAX_SUBS` and `row < 8`, so the 64-byte row lies inside
    // `b_tiles` at a 64-byte aligned offset.
    unsafe {
        _mm512_store_si512(
            b_tiles
                .0
                .as_mut_ptr()
                .add(sub * B_SLOT + row * FEATURES * 4)
                .cast(),
            value,
        )
    }
}

/// `[group0 32 bytes | group1 32 bytes]` at `offset` of both blocks.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_pair(block0: &[u8], block1: &[u8], offset: usize) -> __m512i {
    // SAFETY: callers pass offsets of 32-byte rows inside each rows8 block.
    unsafe {
        _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_loadu_si256(block0[offset..][..32].as_ptr().cast())),
            _mm256_loadu_si256(block1[offset..][..32].as_ptr().cast()),
        )
    }
}

/// Byte mask (`0x10` where set) from two 32-bit `Q5_K` high-bit masks.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn q5_high_bits(block0: &[u8], block1: &[u8], offset: usize) -> __m512i {
    let m0 = u32::from_le_bytes(block0[offset..][..4].try_into().unwrap());
    let m1 = u32::from_le_bytes(block1[offset..][..4].try_into().unwrap());
    _mm512_and_si512(
        _mm512_movm_epi8(u64::from(m0) | u64::from(m1) << 32),
        _mm512_set1_epi8(0x10),
    )
}

/// Widen one super-block of both groups into per-sub-block B tiles.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn build_b_tiles(format: KTile, block0: &[u8], block1: &[u8], b_tiles: &mut BTiles) {
    let nibbles = _mm512_set1_epi8(0x0f);
    match format {
        KTile::Q4K | KTile::Q5K => {
            for pair in 0..4 {
                for t in 0..8 {
                    let packed =
                        unsafe { load_pair(block0, block1, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                    let mut lo = _mm512_and_si512(packed, nibbles);
                    let mut hi = _mm512_and_si512(_mm512_srli_epi16::<4>(packed), nibbles);
                    if format == KTile::Q5K {
                        let mask = |sub: usize| Q5_QH_OFFSET + (sub * 8 + t) * 4;
                        lo = _mm512_or_si512(lo, unsafe {
                            q5_high_bits(block0, block1, mask(2 * pair))
                        });
                        hi = _mm512_or_si512(hi, unsafe {
                            q5_high_bits(block0, block1, mask(2 * pair + 1))
                        });
                    }
                    unsafe {
                        store_b_row(b_tiles, 2 * pair, t, lo);
                        store_b_row(b_tiles, 2 * pair + 1, t, hi);
                    }
                }
            }
        }
        KTile::Q6K => {
            let twos = _mm512_set1_epi8(0x03);
            for half in 0..2 {
                for t in 0..8 {
                    let ql0 = unsafe {
                        load_pair(block0, block1, Q6_QL_OFFSET + (half * 2 * 8 + t) * 32)
                    };
                    let ql1 = unsafe {
                        load_pair(block0, block1, Q6_QL_OFFSET + ((half * 2 + 1) * 8 + t) * 32)
                    };
                    let qh =
                        unsafe { load_pair(block0, block1, Q6_QH_OFFSET + (half * 8 + t) * 32) };
                    let high = |shift: u32| {
                        let bits = match shift {
                            0 => qh,
                            2 => _mm512_srli_epi16::<2>(qh),
                            4 => _mm512_srli_epi16::<4>(qh),
                            _ => _mm512_srli_epi16::<6>(qh),
                        };
                        _mm512_slli_epi16::<4>(_mm512_and_si512(bits, twos))
                    };
                    let q = [
                        _mm512_or_si512(_mm512_and_si512(ql0, nibbles), high(0)),
                        _mm512_or_si512(_mm512_and_si512(ql1, nibbles), high(2)),
                        _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(ql0), nibbles),
                            high(4),
                        ),
                        _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(ql1), nibbles),
                            high(6),
                        ),
                    ];
                    // Quadrant `j` of half `h` covers codes `128h + 32j ..`; its
                    // first 16 (t < 4) and last 16 (t >= 4) elements are
                    // sub-blocks `8h + 2j` and `8h + 2j + 1`.
                    for (j, q) in q.into_iter().enumerate() {
                        unsafe { store_b_row(b_tiles, 8 * half + 2 * j + t / 4, t % 4, q) };
                    }
                }
            }
        }
    }
}

/// Sixteen `u8`/`i8` per-feature bytes (`group0[8] | group1[8]`) widened to `i32`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn feature_bytes(block0: &[u8], block1: &[u8], offset: usize, signed: bool) -> __m512i {
    // SAFETY: `offset` addresses 8 per-lane bytes inside each rows8 block.
    let bytes = unsafe {
        _mm_unpacklo_epi64(
            _mm_loadl_epi64(block0[offset..][..8].as_ptr().cast()),
            _mm_loadl_epi64(block1[offset..][..8].as_ptr().cast()),
        )
    };
    if signed {
        _mm512_cvtepi8_epi32(bytes)
    } else {
        _mm512_cvtepu8_epi32(bytes)
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn feature_f32(block0: &[u8], block1: &[u8], offset: usize) -> __m512 {
    // SAFETY: `offset` addresses 8 per-lane `f32`s inside each rows8 block.
    unsafe {
        _mm512_castpd_ps(_mm512_insertf64x4::<1>(
            _mm512_castpd256_pd512(_mm256_castps_pd(_mm256_loadu_ps(
                block0[offset..][..32].as_ptr().cast(),
            ))),
            _mm256_castps_pd(_mm256_loadu_ps(block1[offset..][..32].as_ptr().cast())),
        ))
    }
}

/// # Safety
/// AVX-512F/BW/VL/VNNI must be available, `tiles` must be this thread's live
/// session, and `activations` must cover `rows` rows of `blocks` super-blocks
/// at `stride` (checked by [`AmxK::rows16`]).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
unsafe fn rows16_tiles(
    tiles: &mut TileSession,
    format: KTile,
    g0: &[u8],
    g1: &[u8],
    activations: &[u8],
    stride: usize,
    rows: usize,
) -> [[f32; FEATURES]; MAX_ROWS] {
    let mut out = [[0f32; FEATURES]; MAX_ROWS];
    if rows == 0 {
        return out;
    }
    let block_bytes = format.block_bytes();
    let subs = format.subs();
    let sub_k = format.sub_k();
    configure(tiles, rows, sub_k);
    let mut b_tiles = BTiles([0; MAX_SUBS * B_SLOT]);
    let mut c_tiles = CTiles([0; MAX_SUBS * MAX_ROWS * FEATURES]);
    let mut sums = [_mm512_setzero_ps(); MAX_ROWS];
    for (index, (block0, block1)) in g0
        .chunks_exact(block_bytes)
        .zip(g1.chunks_exact(block_bytes))
        .enumerate()
    {
        unsafe { build_b_tiles(format, block0, block1, &mut b_tiles) };
        let a = activations[index * ACTIVATION_BYTES + CODES_OFFSET..].as_ptr();
        // SAFETY: tiles are configured for `rows` x `sub_k`. Sub-block `s`
        // loads `rows` rows of `sub_k` codes at `a + s * sub_k` (inside each
        // row's 256 codes, within the asserted extent), B slot `s` of
        // `b_tiles`, and stores `rows` rows into C slot `s` of `c_tiles`.
        unsafe {
            asm!(
                "2:",
                "tileloadd tmm1, [{a} + {stride}*1]",
                "tileloadd tmm2, [{b} + {row}*1]",
                "tileloadd tmm4, [{a2} + {stride}*1]",
                "tileloadd tmm5, [{b} + {row}*1 + {b_slot}]",
                "tilezero tmm0",
                "tilezero tmm3",
                "tdpbssd tmm0, tmm1, tmm2",
                "tdpbssd tmm3, tmm4, tmm5",
                "tilestored [{c} + {row}*1], tmm0",
                "tilestored [{c} + {row}*1 + {c_slot}], tmm3",
                "add {a}, {a_step}",
                "add {a2}, {a_step}",
                "add {b}, {b_slot} * 2",
                "add {c}, {c_slot} * 2",
                "dec {pairs}",
                "jnz 2b",
                a = inout(reg) a => _,
                a2 = inout(reg) a.add(sub_k) => _,
                b = inout(reg) b_tiles.0.as_ptr() => _,
                c = inout(reg) c_tiles.0.as_mut_ptr() => _,
                pairs = inout(reg) subs / 2 => _,
                a_step = in(reg) 2 * sub_k,
                stride = in(reg) stride,
                row = in(reg) C_ROW_BYTES,
                b_slot = const B_SLOT,
                c_slot = const C_SLOT,
                out("tmm0") _,
                out("tmm1") _,
                out("tmm2") _,
                out("tmm3") _,
                out("tmm4") _,
                out("tmm5") _,
                options(nostack),
            );
        }
        let q6 = format == KTile::Q6K;
        let scales: [__m512i; MAX_SUBS] = std::array::from_fn(|sub| {
            if sub >= subs {
                return _mm512_setzero_si512();
            }
            let offset = if q6 {
                32 + 8 * sub
            } else {
                ROWS8_SCALES + 8 * sub
            };
            unsafe { feature_bytes(block0, block1, offset, q6) }
        });
        let mins: [__m512i; 8] = std::array::from_fn(|sub| {
            if q6 {
                _mm512_setzero_si512()
            } else {
                unsafe { feature_bytes(block0, block1, ROWS8_MINS + 8 * sub, false) }
            }
        });
        let d = unsafe { feature_f32(block0, block1, 0) };
        let dmin = if q6 {
            _mm512_setzero_ps()
        } else {
            unsafe { feature_f32(block0, block1, 32) }
        };
        for (row, sum) in sums.iter_mut().enumerate().take(rows) {
            let activation: &ActivationBlock = activations
                [row * stride + index * ACTIVATION_BYTES..][..ACTIVATION_BYTES]
                .try_into()
                .unwrap();
            let dots = |sub: usize| unsafe {
                // SAFETY: C slot `sub`, row `row`, 64-byte aligned.
                _mm512_load_si512(
                    c_tiles
                        .0
                        .as_ptr()
                        .add((sub * MAX_ROWS + row) * FEATURES)
                        .cast(),
                )
            };
            let d_act = _mm512_set1_ps(activation_scale(activation));
            let mut scaled = _mm512_setzero_si512();
            let term = if q6 {
                for (sb, &scale) in scales.iter().enumerate() {
                    let centered = _mm512_sub_epi32(
                        dots(sb),
                        _mm512_set1_epi32(activation_sum(activation, sb) << 5),
                    );
                    scaled = _mm512_add_epi32(scaled, _mm512_mullo_epi32(centered, scale));
                }
                _mm512_mul_ps(_mm512_mul_ps(d_act, d), _mm512_cvtepi32_ps(scaled))
            } else {
                let mut minimum = _mm512_setzero_si512();
                for sub in 0..8 {
                    scaled = _mm512_add_epi32(scaled, _mm512_mullo_epi32(dots(sub), scales[sub]));
                    let bsum = activation_sum(activation, 2 * sub)
                        + activation_sum(activation, 2 * sub + 1);
                    minimum = _mm512_add_epi32(
                        minimum,
                        _mm512_mullo_epi32(mins[sub], _mm512_set1_epi32(bsum)),
                    );
                }
                _mm512_sub_ps(
                    _mm512_mul_ps(_mm512_mul_ps(d_act, d), _mm512_cvtepi32_ps(scaled)),
                    _mm512_mul_ps(_mm512_mul_ps(d_act, dmin), _mm512_cvtepi32_ps(minimum)),
                )
            };
            *sum = _mm512_add_ps(*sum, term);
        }
    }
    for (target, sum) in out.iter_mut().zip(sums).take(rows) {
        // SAFETY: `target` holds 16 f32s.
        unsafe { _mm512_storeu_ps(target.as_mut_ptr(), sum) };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::packed_projection::q5_k_rows8::{
        q5_k_rows8_bytes, q5_k_rows8_scalar, repack_q5_k_rows8,
    };
    use crate::kernels::packed_projection::q6_k_rows8::{
        q6_k_rows8_bytes, q6_k_rows8_scalar, repack_q6_k_rows8,
    };
    use crate::kernels::packed_projection::q8_k::{
        QK_K, q4_k_rows8_bytes, q4_k_rows8_scalar, quantize_row, repack_q4_k_rows8,
    };

    /// Raw GGUF block bytes and the byte offset of each block's `d` (and
    /// `dmin`, when present) `f16`.
    fn raw_layout(format: KTile) -> (usize, &'static [usize]) {
        match format {
            KTile::Q4K => (144, &[0, 2]),
            KTile::Q5K => (176, &[0, 2]),
            KTile::Q6K => (210, &[208]),
        }
    }

    fn weights(format: KTile, rows: usize, blocks: usize, extreme: bool, seed: u64) -> Vec<u8> {
        let (bytes, scales) = raw_layout(format);
        let mut state = seed | 1;
        let mut out: Vec<u8> = (0..rows * blocks * bytes)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if extreme { 0xff } else { state as u8 }
            })
            .collect();
        for block in out.chunks_exact_mut(bytes) {
            if extreme && format == KTile::Q6K {
                // The signed sub-block scales at their largest magnitudes.
                for (i, scale) in block[192..208].iter_mut().enumerate() {
                    *scale = if i % 2 == 0 { 0x80 } else { 0x7f };
                }
            }
            for (i, &at) in scales.iter().enumerate() {
                let value = half::f16::from_f32(0.004 + 0.003 * i as f32);
                block[at..at + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
        out
    }

    fn repack(format: KTile, raw: &[u8], k: usize, n: usize) -> Vec<u8> {
        let bytes = match format {
            KTile::Q4K => q4_k_rows8_bytes(k, n),
            KTile::Q5K => q5_k_rows8_bytes(k, n),
            KTile::Q6K => q6_k_rows8_bytes(k, n),
        };
        let mut out = vec![0; bytes.unwrap()];
        match format {
            KTile::Q4K => repack_q4_k_rows8(raw, k, n, &mut out),
            KTile::Q5K => repack_q5_k_rows8(raw, k, n, &mut out),
            KTile::Q6K => repack_q6_k_rows8(raw, k, n, &mut out),
        }
        .unwrap();
        out
    }

    fn scalar(format: KTile, group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
        match format {
            KTile::Q4K => q4_k_rows8_scalar(group, activations),
            KTile::Q5K => q5_k_rows8_scalar(group, activations),
            KTile::Q6K => q6_k_rows8_scalar(group, activations),
        }
    }

    /// Every row count, a padded stride, an activation buffer that ends at the
    /// last row's data, and saturated weights/scales/codes (where the integer
    /// folds are closest to overflow) must match the scalar rows8 reference
    /// bit for bit.
    #[test]
    fn amx_rows16_is_bit_identical_to_scalar_rows8() {
        if AmxK::new(KTile::Q4K).is_none() {
            eprintln!("skipped: host lacks AVX-512 VNNI or OS-enabled AMX-INT8");
            return;
        }
        for format in [KTile::Q4K, KTile::Q5K, KTile::Q6K] {
            let mut amx = AmxK::new(format).expect("AMX was available for Q4_K");
            assert!(
                AmxK::new(format).is_none(),
                "a second tile session on one thread must be refused"
            );
            for (blocks, extreme) in [(1usize, false), (3, false), (2, true)] {
                let k = blocks * QK_K;
                let raw = weights(format, FEATURES, blocks, extreme, 7 + blocks as u64);
                let rows8 = repack(format, &raw, k, FEATURES);
                let (g0, g1) = rows8.split_at(rows8.len() / 2);
                let row_bytes = blocks * ACTIVATION_BYTES;
                let stride = row_bytes + ACTIVATION_BYTES;
                let mut activations = vec![0u8; (MAX_ROWS - 1) * stride + row_bytes];
                for row in 0..MAX_ROWS {
                    let x: Vec<f32> = (0..k)
                        .map(|i| match (extreme, row % 2) {
                            // Saturated codes of one sign per row, so every
                            // sub-block dot and fold is at its largest.
                            (true, 0) => 1.,
                            (true, _) => -1.,
                            (false, _) => ((i * 31 + row * 17) % 97) as f32 / 9. - 5.,
                        })
                        .collect();
                    quantize_row(row, &x, &mut activations[row * stride..][..row_bytes]).unwrap();
                }
                for rows in 1..=MAX_ROWS {
                    let used = &activations[..(rows - 1) * stride + row_bytes];
                    let dots = amx.rows16(g0, g1, used, stride, rows);
                    for (row, dots) in dots.iter().enumerate() {
                        let act = &activations[row * stride..][..row_bytes];
                        let want: Vec<f32> = if row < rows {
                            [g0, g1]
                                .iter()
                                .flat_map(|g| scalar(format, g, act))
                                .collect()
                        } else {
                            vec![0.; FEATURES]
                        };
                        for (feature, (got, want)) in dots.iter().zip(&want).enumerate() {
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "{format:?} blocks={blocks} extreme={extreme} rows={rows} row={row} feature={feature}"
                            );
                        }
                    }
                }
            }
            drop(amx);
            assert!(
                AmxK::new(format).is_some(),
                "dropping a session frees the thread"
            );
        }
    }
}
