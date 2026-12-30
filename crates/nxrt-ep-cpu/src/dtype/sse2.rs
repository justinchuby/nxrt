//! SSE2 baseline for processors without AVX2/F16C.
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
fn select(mask: __m128i, yes: __m128i, no: __m128i) -> __m128i {
    // SAFETY: this module is built only for SSE2 targets.
    unsafe { _mm_or_si128(_mm_and_si128(mask, yes), _mm_andnot_si128(mask, no)) }
}

/// Caller supplies src.len() writable f32 slots, disjoint from src.
pub(crate) unsafe fn widen<const BF: bool, const QUIET: bool>(src: &[u16], dst: *mut f32) {
    // SAFETY: each unaligned iteration reads four halves and stores four floats.
    unsafe {
        let mut i = 0;
        while i + 4 <= src.len() {
            let h = _mm_unpacklo_epi16(
                _mm_loadl_epi64(src.as_ptr().add(i).cast()),
                _mm_setzero_si128(),
            );
            let bits = if BF {
                _mm_slli_epi32::<16>(h)
            } else {
                let mag = _mm_and_si128(h, _mm_set1_epi32(0x7fff));
                let sign = _mm_slli_epi32::<16>(_mm_and_si128(h, _mm_set1_epi32(0x8000)));
                let normal = _mm_add_epi32(_mm_slli_epi32::<13>(mag), _mm_set1_epi32(112 << 23));
                let special = _mm_add_epi32(normal, _mm_set1_epi32(112 << 23));
                let sub = _mm_mul_ps(_mm_cvtepi32_ps(mag), _mm_set1_ps(f32::from_bits(103 << 23)));
                let value = select(
                    _mm_cmpgt_epi32(mag, _mm_set1_epi32(0x7bff)),
                    special,
                    normal,
                );
                _mm_or_si128(
                    sign,
                    select(
                        _mm_cmpgt_epi32(_mm_set1_epi32(1024), mag),
                        _mm_castps_si128(sub),
                        value,
                    ),
                )
            };
            let quiet = if QUIET {
                let mag = _mm_and_si128(bits, _mm_set1_epi32(i32::MAX));
                _mm_or_si128(
                    bits,
                    _mm_and_si128(
                        _mm_cmpgt_epi32(mag, _mm_set1_epi32(0x7f800000)),
                        _mm_set1_epi32(1 << 22),
                    ),
                )
            } else {
                bits
            };
            _mm_storeu_ps(dst.add(i), _mm_castsi128_ps(quiet));
            i += 4;
        }
        for &h in &src[i..] {
            let f = if !BF {
                half::f16::from_bits(h).to_f32()
            } else if QUIET {
                half::bf16::from_bits(h).to_f32()
            } else {
                f32::from_bits(u32::from(h) << 16)
            };
            dst.add(i).write(f);
            i += 1;
        }
    }
}

/// Caller supplies src.len() writable u16 slots, disjoint from src.
pub(super) unsafe fn narrow<const BF: bool>(src: &[f32], dst: *mut u16) {
    // SAFETY: each iteration reads four floats and stores four halves.
    unsafe {
        let mut i = 0;
        while i + 4 <= src.len() {
            let bits = _mm_castps_si128(_mm_loadu_ps(src.as_ptr().add(i)));
            let mag = _mm_and_si128(bits, _mm_set1_epi32(i32::MAX));
            let nan = _mm_cmpgt_epi32(mag, _mm_set1_epi32(0x7f800000));
            let out = if BF {
                let high = _mm_srli_epi32::<16>(bits);
                let bias = _mm_add_epi32(
                    _mm_set1_epi32(0x7fff),
                    _mm_and_si128(high, _mm_set1_epi32(1)),
                );
                select(
                    nan,
                    _mm_or_si128(high, _mm_set1_epi32(64)),
                    _mm_srli_epi32::<16>(_mm_add_epi32(bits, bias)),
                )
            } else {
                let sign = _mm_and_si128(_mm_srli_epi32::<16>(bits), _mm_set1_epi32(0x8000));
                let bias = _mm_add_epi32(
                    _mm_set1_epi32(4095),
                    _mm_and_si128(_mm_srli_epi32::<13>(mag), _mm_set1_epi32(1)),
                );
                let rounded = _mm_sub_epi32(
                    _mm_srli_epi32::<13>(_mm_add_epi32(mag, bias)),
                    _mm_set1_epi32(112 << 10),
                );
                let finite = select(
                    _mm_cmpgt_epi32(mag, _mm_set1_epi32(0x477fefff)),
                    _mm_set1_epi32(0x7c00),
                    rounded,
                );
                let payload = _mm_or_si128(
                    _mm_set1_epi32(0x7e00),
                    _mm_and_si128(_mm_srli_epi32::<13>(mag), _mm_set1_epi32(1023)),
                );
                let value = select(nan, payload, finite);
                let tiny = _mm_cmpgt_epi32(_mm_set1_epi32(113 << 23), mag);
                // Align the subnormal significand to a 2^-24 ULP and round
                // once. Mask other lanes before FP arithmetic (notably sNaN).
                let magic = _mm_set1_epi32(126 << 23);
                let sub = _mm_sub_epi32(
                    _mm_castps_si128(_mm_add_ps(
                        _mm_castsi128_ps(_mm_and_si128(tiny, mag)),
                        _mm_castsi128_ps(magic),
                    )),
                    magic,
                );
                _mm_or_si128(sign, select(tiny, sub, value))
            };
            let extended = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(out));
            _mm_storel_epi64(dst.add(i).cast(), _mm_packs_epi32(extended, extended));
            i += 4;
        }
        for &v in &src[i..] {
            dst.add(i).write(if BF {
                half::bf16::from_f32(v).to_bits()
            } else {
                half::f16::from_f32(v).to_bits()
            });
            i += 1;
        }
    }
}

#[test]
fn exhaustive_storage_and_rounding_boundaries() {
    let src: Vec<_> = (0..=u16::MAX).collect();
    for bf in [false, true] {
        let mut wide = vec![0.; src.len()];
        // SAFETY: destinations are sized to their respective inputs.
        unsafe {
            if bf {
                widen::<true, true>(&src, wide.as_mut_ptr());
            } else {
                widen::<false, true>(&src, wide.as_mut_ptr());
            }
        }
        let mut cases = vec![0., -0., 1.];
        for (&h, &f) in src.iter().zip(&wide) {
            let expected = if bf {
                half::bf16::from_bits(h).to_f32()
            } else {
                half::f16::from_bits(h).to_f32()
            };
            assert_eq!(f.to_bits(), expected.to_bits());
            for offset in [0, 4095, 4096, 4097, 32767, 32768, 32769] {
                cases.push(f32::from_bits((u32::from(h) << 16) + offset));
            }
        }
        let mut bits = vec![0; cases.len()];
        // SAFETY: one output per case.
        unsafe {
            if bf {
                narrow::<true>(&cases, bits.as_mut_ptr());
            } else {
                narrow::<false>(&cases, bits.as_mut_ptr());
            }
        }
        for (v, h) in cases.into_iter().zip(bits) {
            let expected = if bf {
                half::bf16::from_f32(v).to_bits()
            } else {
                half::f16::from_f32(v).to_bits()
            };
            assert_eq!(h, expected, "bf16={bf}, bits={:x}", v.to_bits());
        }
    }
}
