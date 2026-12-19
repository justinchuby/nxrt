//! Float64-subtract, Float32-square distances without a native GPU double type.

use super::{Builder, Result, Value};
use crate::region::word_cast_shader::F64_WORDS_TO_F32_BITS;

pub(super) fn distances(
    builder: &mut Builder<'_>,
    input: Value,
    rows: i32,
    features: i32,
    supports: i32,
    vectors: &[f32],
) -> Result<Value> {
    let vectors: Vec<_> = vectors
        .iter()
        .flat_map(|&value| {
            let bits = (-f64::from(value)).to_bits();
            [bits as i32, (bits >> 32) as i32]
        })
        .collect();
    let vectors = builder.word_constant([1, 1, supports * features, 2], &vectors)?;
    let code = [START, ADD_BINARY64, F64_WORDS_TO_F32_BITS, END]
        .concat()
        .replace("FEATURE_COUNT", &features.to_string());
    builder.named_shader(
        [(c"input", input), (c"vectors", vectors)],
        [1, 1, rows, supports],
        &code,
    )
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int prototype = 4 * slice + lane;
    if (prototype >= args.output.Channels()) continue;
    float distance = 0.0f;
    for (int channel = 0; channel < FEATURE_COUNT; ++channel) {
      int4 a_words = args.input.Read(row * FEATURE_COUNT + channel, 0, 0);
      int4 b_words = args.vectors.Read(prototype * FEATURE_COUNT + channel, 0, 0);
"#;

// The support word has already been negated. Keep three rounding bits when
// aligning significands, round the sum to binary64, then narrow to binary32.
const ADD_BINARY64: &str = r#"
      uint a_lo = ucl::Reinterpret<int, uint>(a_words.x);
      uint a_hi = ucl::Reinterpret<int, uint>(a_words.y);
      uint b_lo = ucl::Reinterpret<int, uint>(b_words.x);
      uint b_hi = ucl::Reinterpret<int, uint>(b_words.y);
      uint a_mag = a_hi & 0x7fffffffu;
      uint b_mag = b_hi & 0x7fffffffu;
      if (a_mag < b_mag || (a_mag == b_mag && a_lo < b_lo)) {
        uint temp = a_lo; a_lo = b_lo; b_lo = temp;
        temp = a_hi; a_hi = b_hi; b_hi = temp;
        temp = a_mag; a_mag = b_mag; b_mag = temp;
      }
      bool subtract = ((a_hi ^ b_hi) >> 31u) != 0u;
      uint sum_hi = a_hi & 0x80000000u;
      uint sum_lo = 0u;
      if (a_mag >= 0x7ff00000u) {
        bool invalid = a_mag != 0x7ff00000u || a_lo != 0u ||
                       (subtract && b_mag == 0x7ff00000u);
        sum_hi |= invalid ? 0x7ff80000u : 0x7ff00000u;
      } else {
        uint a_exp = a_mag >> 20u;
        uint b_exp = b_mag >> 20u;
        a_hi = (a_mag & 0x000fffffu) | (a_exp != 0u ? 0x00100000u : 0u);
        b_hi = (b_mag & 0x000fffffu) | (b_exp != 0u ? 0x00100000u : 0u);
        a_hi = (a_hi << 3u) | (a_lo >> 29u);
        b_hi = (b_hi << 3u) | (b_lo >> 29u);
        a_lo <<= 3u;
        b_lo <<= 3u;
        uint exponent = max(a_exp, 1u);
        uint shift = exponent - max(b_exp, 1u);
        if (shift >= 64u) {
          b_lo = (b_hi | b_lo) != 0u ? 1u : 0u;
          b_hi = 0u;
        } else if (shift > 32u) {
          uint k = shift - 32u;
          b_lo = (b_hi >> k) | ((b_lo != 0u || (b_hi << (32u - k)) != 0u) ? 1u : 0u);
          b_hi = 0u;
        } else if (shift == 32u) {
          b_lo = b_hi | (b_lo != 0u ? 1u : 0u);
          b_hi = 0u;
        } else if (shift != 0u) {
          uint carry = b_lo << (32u - shift);
          b_lo = (b_lo >> shift) | (b_hi << (32u - shift)) | (carry != 0u ? 1u : 0u);
          b_hi >>= shift;
        }
        uint hi;
        uint lo;
        if (subtract) {
          lo = a_lo - b_lo;
          hi = a_hi - b_hi - (a_lo < b_lo ? 1u : 0u);
          if ((hi | lo) == 0u) {
            sum_hi = 0u;
            exponent = 1u;
          }
          while (exponent > 1u && hi < 0x00800000u) {
            hi = (hi << 1u) | (lo >> 31u);
            lo <<= 1u;
            exponent -= 1u;
          }
        } else {
          lo = a_lo + b_lo;
          hi = a_hi + b_hi + (lo < a_lo ? 1u : 0u);
          if (hi >= 0x01000000u) {
            lo = (lo >> 1u) | (hi << 31u) | (lo & 1u);
            hi >>= 1u;
            exponent += 1u;
          }
        }
        uint remainder = lo & 7u;
        lo = (lo >> 3u) | (hi << 29u);
        hi >>= 3u;
        if (remainder > 4u || (remainder == 4u && (lo & 1u) != 0u)) {
          lo += 1u;
          if (lo == 0u) hi += 1u;
        }
        if (hi >= 0x00200000u) {
          exponent += 1u;
          hi = 0x00100000u;
        }
        if (exponent >= 2047u) {
          sum_hi |= 0x7ff00000u;
        } else {
          if (hi < 0x00100000u) exponent = 0u;
          sum_hi |= (exponent << 20u) | (hi & 0x000fffffu);
          sum_lo = lo;
        }
      }
      int4 words = ucl::Init<int4>(0);
      words.x = ucl::Reinterpret<uint, int>(sum_lo);
      words.y = ucl::Reinterpret<uint, int>(sum_hi);
"#;

const END: &str = r#"
      float diff = ucl::Reinterpret<uint, float>(narrowed);
      distance += diff * diff;
    }
    result[lane] = distance;
  }
  args.output.Write(result, row, 0, slice, 0);
}
"#;
