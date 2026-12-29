//! Exact GPU conversions between packed host words and FP32 graph values.

use super::builder::WordFormat;

/// Extract a raw FP16/BF16 lane from a flat word buffer without rounding.
pub(crate) fn half_bits(port: &str, idx: &str) -> String {
    format!(
        "(ucl::Reinterpret<int, uint>(args.{port}.Read(0, 0, ({idx}) / 8)[(({idx}) / 2) % 4]) >> ucl::Convert<uint>(16 * (({idx}) % 2))) & 65535u"
    )
}

pub(crate) fn packed(width: i32, format: WordFormat, unpack: bool) -> ([i32; 3], String) {
    let code = match (unpack, format) {
        (true, WordFormat::BFloat16) => [UNPACK, UNPACK_BF16, UNPACK_END].concat(),
        (true, WordFormat::Float16) => [UNPACK, UNPACK_F16, UNPACK_END].concat(),
        (true, WordFormat::Float8E4M3Fn) => [UNPACK_F8, UNPACK_F8E4M3, UNPACK_END].concat(),
        (false, WordFormat::BFloat16) => [PACK, PACK_VALUE, PACK_BF16, PACK_END].concat(),
        (false, WordFormat::Float16) => [PACK, PACK_VALUE, PACK_F16, PACK_END].concat(),
        (false, WordFormat::Float8E4M3Fn) => {
            [PACK_F8, PACK_VALUE, PACK_F8E4M3, PACK_F8_END].concat()
        }
    };
    crate::packed_codecs::word_program(width as usize, &[&code])
}

/// Read both broadcast operands directly from their original word buffers.
/// The only rounding boundary is the store to the declared result type.
pub(crate) fn packed_binary(
    shape: &crate::BroadcastShape,
    format: WordFormat,
    metal: bool,
    op: u32,
) -> crate::Result<([i32; 3], String)> {
    let symbol = match op {
        crate::ADD_CODE => "+",
        crate::SUB_CODE => "-",
        crate::MUL_CODE => "*",
        _ => {
            return Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "unsupported packed arithmetic opcode {op}"
            )));
        }
    };
    let (unpack, pack) = match format {
        WordFormat::Float16 => (UNPACK_F16, PACK_F16),
        WordFormat::BFloat16 => (UNPACK_BF16, PACK_BF16),
        WordFormat::Float8E4M3Fn => {
            return Err(nxrt_ep_api::EpError::KernelFailed(
                "packed arithmetic requires FP16 or BF16 storage".into(),
            ));
        }
    };
    let count = shape.output_bhwc.iter().product::<i32>();
    let words = (count as usize).div_ceil(2);
    let offset = |dims: [i32; 4]| {
        if dims == shape.output_bhwc {
            "index".to_owned()
        } else {
            let mut stride = 1;
            let mut output_stride = 1;
            let mut expr = String::from("0");
            for (&input, output) in dims.iter().zip(shape.output_bhwc).rev() {
                if input != 1 {
                    expr.push_str(&format!(
                        " + ((index / {output_stride}) % {input}) * {stride}"
                    ));
                }
                stride *= input;
                output_stride *= output;
            }
            expr
        }
    };
    // With complete output slices, each source either provides eight
    // contiguous halves or broadcasts a single lane across the whole slice.
    if metal && format == WordFormat::Float16 && shape.output_bhwc[3] % 8 == 0 {
        let read = |port: &str, dims: [i32; 4]| {
            let index = offset(dims);
            if dims[3] == 1 {
                // 0x00010001 copies the raw half into both lanes of a word.
                let bits = half_bits(port, &index);
                format!("int4(as_type<int>(({bits}) * 65537u))")
            } else {
                format!("args.{port}.Read(0, 0, ({index}) / 8)")
            }
        };
        let body = format!(
            r#"
  int index = slice * 8;
  int4 lhs = {};
  int4 rhs = {};
  int4 result;
  for (int i = 0; i < 4; ++i) {{
    float2 a = float2(as_type<half2>(lhs[i]));
    float2 b = float2(as_type<half2>(rhs[i]));
    result[i] = as_type<int>(half2(a {symbol} b));
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#,
            read("left", shape.left),
            read("right", shape.right)
        );
        return Ok(crate::packed_codecs::word_program(words, &[&body]));
    }
    let load = |name: &str, dims: [i32; 4]| {
        let offset = offset(dims);
        format!(
            r#"
      float {name}_value;
      {{
        int i = {offset};
        int src_word = i / 2;
        uint raw = ucl::Reinterpret<int, uint>(args.{name}.Read(0, 0, src_word / 4)[src_word % 4]);
        uint bits = (raw >> ucl::Convert<uint>(16 * (i % 2))) & 0xffffu;
        {unpack}
        {name}_value = ucl::Reinterpret<uint, float>(widened);
      }}
"#
        )
    };
    // Only the last packed word can have an unused lane. Subtract before
    // doubling so an odd i32::MAX element count remains representable.
    let limit = if count % 2 == 0 {
        "args.output.Channels() * 2"
    } else {
        "(args.output.Channels() - 1) * 2 + 1"
    };
    Ok(crate::packed_codecs::word_program(
        words,
        &[
            &PACK.replace("args.src.Channels()", limit),
            &load("left", shape.left),
            &load("right", shape.right),
            &PACK_VALUE.replace(
                "args.src.Read(0, 0, index / 4)[index % 4]",
                &format!("left_value {symbol} right_value"),
            ),
            pack,
            PACK_END,
        ],
    ))
}

// Produce one packed vector at an already-validated aligned slice. The
// same integer rounding routine is used by the standalone FP16 Cast.
pub(crate) fn pack_f16_scatter_slice() -> String {
    let read = PACK_VALUE.replace(
        "args.src.Read(0, 0, index / 4)[index % 4]",
        "args.values.Read(0, 0, 2 * source_slice + index / 4)[index % 4]",
    );
    format!(
        r#"
    for (int lane = 0; lane < 4; ++lane) {{
      uint packed_bits = 0u;
      for (int part = 0; part < 2; ++part) {{
        int index = lane * 2 + part;
        {read}
        {PACK_F16}
        packed_bits |= narrowed << ucl::Convert<uint>(16 * part);
      }}
      replacement[lane] = ucl::Reinterpret<uint, int>(packed_bits);
    }}
"#
    )
}

/// Produce one packed `int4` slice (16 `Float8E4M3FN` bytes) from 4 consecutive
/// FP32 `float4` slices at `4 * source_slice + 0..4`.
pub(crate) fn pack_f8e4m3_scatter_slice() -> String {
    let read = PACK_VALUE.replace(
        "args.src.Read(0, 0, index / 4)[index % 4]",
        "args.values.Read(0, 0, 4 * source_slice + index / 4)[index % 4]",
    );
    format!(
        r#"
    for (int lane = 0; lane < 4; ++lane) {{
      uint packed_bits = 0u;
      for (int part = 0; part < 4; ++part) {{
        int index = lane * 4 + part;
        {read}
        {PACK_F8E4M3}
        packed_bits |= narrowed << ucl::Convert<uint>(8 * part);
      }}
      replacement[lane] = ucl::Reinterpret<uint, int>(packed_bits);
    }}
"#
    )
}

/// Inline Metal helper expression: decode a `uint` containing 4 `Float8E4M3FN`
/// bytes into a `half4` via branchless `ushort4` vector arithmetic (exact for
/// all 256 codes including subnormals, +/-0, +/-448, and NaN).
pub(crate) fn unpack_f8e4m3_u32_to_half4_expr(word_expr: &str) -> String {
    format!(
        "({{ uint _w = ({word_expr}); \
         ushort4 _b = ushort4(as_type<uchar4>(_w)); \
         ushort4 _sb = (_b & ushort4(0x80u)) << 8u; \
         ushort4 _e4 = (_b >> 3u) & ushort4(0x0fu); \
         ushort4 _m3 = _b & ushort4(0x07u); \
         ushort4 _sub = as_type<ushort4>(half4(_m3) * half4(0.001953125h)) | _sb; \
         ushort4 _norm = _sb | ((_e4 + ushort4(8u)) << 10u) | (_m3 << 7u); \
         ushort4 _bits = select(select(_norm, _sb | ushort4(0x7e00u), (_e4 == ushort4(15u)) & (_m3 == ushort4(7u))), _sub, _e4 == ushort4(0u)); \
         as_type<half4>(_bits); }})"
    )
}

pub(super) const I64_TO_F32: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.output.Width()) {
    return;
  }
  int4 words = args.source.Read(x, 0, 0);
  bool negative = words.y < 0;
  uint low = ucl::Reinterpret<int, uint>(words.x);
  uint high = ucl::Reinterpret<int, uint>(words.y);
  if (negative) {
    low = ~low + 1u;
    high = ~high;
    if (low == 0u) {
      high = high + 1u;
    }
  }
  uint guard_bit = 0u;
  uint sticky = 0u;
  float scale = 1.0f;
  while (high != 0u || low >= 16777216u) {
    sticky = sticky | guard_bit;
    guard_bit = low & 1u;
    low = (low >> 1u) | (high << 31u);
    high = high >> 1u;
    scale = scale * 2.0f;
  }
  low = low + (guard_bit & (sticky | (low & 1u)));
  float4 result;
  result.x = ucl::Convert<float>(low) * scale;
  if (negative) {
    result.x = -result.x;
  }
  result.y = 0.0f;
  result.z = 0.0f;
  result.w = 0.0f;
  args.output.Write(result, x, 0, 0);
}
"#;

// Add two binary64 values from `a_words.xy` and `b_words.xy` into `words.xy`.
// Alignment retains guard/round/sticky bits for one binary64 rounding.
pub(crate) const ADD_BINARY64: &str = include_str!("add_binary64.ucl");

// Divide `words.xy` by `divisor.xy`, rounding back into `words.xy`.
pub(crate) const DIVIDE_BINARY64: &str = include_str!("divide_binary64.ucl");

// Square root of a nonnegative binary64 value or NaN in `words.xy`.
pub(crate) const SQRT_BINARY64: &str = include_str!("sqrt_binary64.ucl");

// Widen the binary32 bit pattern `float_bits` into `b_words.xy`.
pub(crate) const F32_BITS_TO_F64_WORDS: &str = include_str!("widen_binary32.ucl");

pub(crate) const F64_WORDS_IS_POSITIVE: &str = r#"
    uint vote_hi = ucl::Reinterpret<int, uint>(words.y);
    uint vote_lo = ucl::Reinterpret<int, uint>(words.x);
    bool positive = (vote_hi | vote_lo) != 0u &&
        (vote_hi < 0x7ff00000u || (vote_hi == 0x7ff00000u && vote_lo == 0u));
"#;

// Multiply binary64 `words.xy` by binary64 `factor.xy`, rounding back into `words.xy`.
pub(crate) const MULTIPLY_BINARY64: &str = include_str!("multiply_binary64.ucl");

// Multiply binary64 `words.xy` by the binary32 bit pattern `multiplier`.
// Round to binary64 first, except for results already outside the Float32 range.
pub(crate) const MULTIPLY_BINARY64_BY_BINARY32: &str =
    include_str!("multiply_binary64_by_binary32.ucl");

// Read the FP64 bit pattern from `words.xy` and produce `narrowed` FP32 bits.
// Guard/sticky rounding happens once, including at the subnormal boundary.
pub(crate) const F64_WORDS_TO_F32_BITS: &str = r#"
    uint low = ucl::Reinterpret<int, uint>(words.x);
    uint high = ucl::Reinterpret<int, uint>(words.y);
    uint sign = high & 0x80000000u;
    uint exponent = (high >> 20u) & 0x7ffu;
    uint fraction_high = high & 0xfffffu;
    int power = ucl::Convert<int>(exponent) - 1023;
    uint narrowed = sign;
    if (exponent == 2047u) {
      narrowed |= 0x7f800000u;
      if ((fraction_high | low) != 0u) {
        narrowed |= 0x00400000u | (fraction_high << 3u) | (low >> 29u);
      }
    } else if (power > 127) {
      narrowed |= 0x7f800000u;
    } else if (power >= -150) {
      uint shift = ucl::Convert<uint>(29 + max(0, -126 - power));
      uint sig_high = fraction_high | 0x100000u;
      uint truncated;
      uint guard_bit;
      bool sticky;
      if (shift < 32u) {
        truncated = (sig_high << (32u - shift)) | (low >> shift);
        guard_bit = (low >> (shift - 1u)) & 1u;
        sticky = (low & ((1u << (shift - 1u)) - 1u)) != 0u;
      } else if (shift == 32u) {
        truncated = sig_high;
        guard_bit = low >> 31u;
        sticky = (low & 0x7fffffffu) != 0u;
      } else {
        uint high_shift = shift - 32u;
        truncated = sig_high >> high_shift;
        guard_bit = (sig_high >> (high_shift - 1u)) & 1u;
        sticky = low != 0u || (sig_high & ((1u << (high_shift - 1u)) - 1u)) != 0u;
      }
      truncated += guard_bit & ((sticky ? 1u : 0u) | (truncated & 1u));
      uint exponent_base = power >= -126 ? ucl::Convert<uint>(power + 126) << 23u : 0u;
      narrowed |= exponent_base + truncated;
    }
"#;

pub(super) fn f64_to_f32() -> String {
    [
        r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.output.Width()) return;
  int4 words = args.source.Read(x, 0, 0);
"#,
        F64_WORDS_TO_F32_BITS,
        r#"
  float4 result = ucl::Init<float4>(0.0f);
  result.x = ucl::Reinterpret<uint, float>(narrowed);
  args.output.Write(result, x, 0, 0);
}
"#,
    ]
    .concat()
}

const UNPACK: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int word = i / 2;
    uint packed_bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
    uint bits = (packed_bits >> ucl::Convert<uint>(16 * (i % 2))) & 0xffffu;
"#;

pub(crate) const UNPACK_BF16: &str = r#"    uint widened = bits << 16u;
"#;

pub(crate) const UNPACK_F16: &str = r#"
    uint fraction = bits & 0x03ffu;
    uint sign = (bits & 0x8000u) << 16u;
    uint exponent = (bits >> 10u) & 31u;
    uint widened = sign;
    if (exponent == 31u) {
      widened = sign | 0x7f800000u | (fraction << 13u);
      if (fraction != 0u) widened |= 0x00400000u;
    } else if (exponent != 0u) {
      widened = sign | ((exponent + 112u) << 23u) | (fraction << 13u);
    } else if (fraction != 0u) {
      // The smallest nonzero FP16 value is a normal FP32 value.
      uint power = 113u;
      while (fraction < 0x0400u) {
        fraction <<= 1u;
        power -= 1u;
      }
      widened = sign | (power << 23u) | ((fraction & 0x03ffu) << 13u);
    }
"#;

const UNPACK_END: &str = r#"
    result[lane] = ucl::Reinterpret<uint, float>(widened);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const PACK: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    uint packed_bits = 0u;
    for (int part = 0; part < 2; ++part) {
      int index = word * 2 + part;
      if (index >= args.src.Channels()) continue;
"#;

pub(crate) const PACK_VALUE: &str = r#"
      uint bits = ucl::Reinterpret<float, uint>(args.src.Read(0, 0, index / 4)[index % 4]);
      uint exponent = (bits >> 23u) & 0xffu;
      uint fraction = bits & 0x007fffffu;
"#;

pub(crate) const PACK_BF16: &str = r#"
      uint narrowed = (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
      if (exponent == 255u && fraction != 0u) { narrowed = (bits >> 16u) | 0x0040u; }
"#;

pub(crate) const PACK_F16: &str = r#"
      uint sign = (bits >> 16u) & 0x8000u;
      uint narrowed = sign;
      int power = ucl::Convert<int>(exponent) - 127;
      if (exponent == 255u) {
        narrowed |= 0x7c00u;
        if (fraction != 0u) { narrowed |= 0x0200u | (fraction >> 13u); }
      } else if (power > 15) {
        narrowed |= 0x7c00u;
      } else if (power >= -25) {
        uint shift = ucl::Convert<uint>(13 + max(0, -14 - power));
        uint significand = fraction | 0x00800000u;
        uint halfway = 1u << (shift - 1u);
        uint truncated = significand >> shift;
        uint remainder = significand & ((1u << shift) - 1u);
        if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
          truncated += 1u;
        }
        uint exponent_base = 0u;
        if (power >= -14) { exponent_base = ucl::Convert<uint>(power + 14) << 10u; }
        narrowed |= exponent_base + truncated;
      }
"#;

const PACK_END: &str = r#"
      packed_bits |= narrowed << ucl::Convert<uint>(16 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(packed_bits);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const UNPACK_F8: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int word = i / 4;
    uint packed_bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
    uint bits = (packed_bits >> ucl::Convert<uint>(8 * (i % 4))) & 0xffu;
"#;

const UNPACK_F8E4M3: &str = r#"
    uint sign = (bits & 0x80u) << 24u;
    uint exp4 = (bits >> 3u) & 0x0fu;
    uint mant = bits & 0x07u;
    uint widened = sign;
    if (exp4 == 15u && mant == 7u) {
      widened = sign | 0x7fc00000u;
    } else if (exp4 != 0u) {
      widened = sign | ((exp4 + 120u) << 23u) | (mant << 20u);
    } else if (mant != 0u) {
      uint power = 121u;
      while (mant < 8u) {
        mant <<= 1u;
        power -= 1u;
      }
      widened = sign | (power << 23u) | ((mant & 7u) << 20u);
    }
"#;

const PACK_F8: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    uint packed_bits = 0u;
    for (int part = 0; part < 4; ++part) {
      int index = word * 4 + part;
      if (index >= args.src.Channels()) continue;
"#;

const PACK_F8E4M3: &str = r#"
      uint sign = (bits >> 24u) & 0x80u;
      uint narrowed = sign;
      int power = ucl::Convert<int>(exponent) - 127;
      if (exponent == 255u) {
        narrowed |= (fraction != 0u) ? 0x7fu : 0x7eu;
      } else if (power > 8) {
        narrowed |= 0x7eu;
      } else if (power >= -10) {
        uint shift = ucl::Convert<uint>(20 + max(0, -6 - power));
        uint significand = fraction | 0x00800000u;
        uint halfway = 1u << (shift - 1u);
        uint truncated = significand >> shift;
        uint remainder = significand & ((1u << shift) - 1u);
        if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
          truncated += 1u;
        }
        uint exponent_base = 0u;
        if (power >= -6) { exponent_base = ucl::Convert<uint>(power + 6) << 3u; }
        uint mag = exponent_base + truncated;
        if (mag > 0x7eu) { mag = 0x7eu; }
        narrowed |= mag;
      }
"#;

const PACK_F8_END: &str = r#"
      packed_bits |= narrowed << ucl::Convert<uint>(8 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(packed_bits);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

#[test]
fn packed_programs_reuse_source_at_row_and_plane_boundaries() {
    use crate::elementary_contrib::packed_swish_source;
    let programs = |words| {
        [
            packed(words, WordFormat::Float16, true),
            packed(words, WordFormat::BFloat16, false),
            packed_swish_source(words, "half", 1f32.to_bits()),
        ]
    };
    let reference = programs(1);
    for (words, expected) in [
        (1, [1, 1, 1]),
        (4096, [1024, 1, 1]),
        (4097, [1024, 2, 1]),
        (4194304, [1024, 1024, 1]),
        (4194305, [1024, 1024, 2]),
    ] {
        for ((grid, code), (_, original)) in programs(words).iter().zip(&reference) {
            assert_eq!(*grid, expected);
            assert_eq!(code, original);
            assert!(code.contains("slice >= args.output.Slices()"));
        }
    }
}

#[test]
fn packed_arithmetic_specializes_only_the_unused_lane_for_equal_shapes() {
    let source = |count| {
        let shape = crate::broadcast_shape(&[[count], [count]]).unwrap();
        packed_binary(&shape, WordFormat::BFloat16, false, crate::ADD_CODE)
            .unwrap()
            .1
    };
    assert_eq!(source(2), source(8194));
    assert_eq!(source(1), source(8193));
    assert_ne!(source(8193), source(8194));
}
