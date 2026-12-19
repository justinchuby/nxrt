//! Float64 norms over raw device words.

use nxrt_ep_api::Result;
use nxrt_ep_ops::ml_preprocess::Norm;

use crate::region::{
    builder::{Builder, Value},
    word_cast_shader::{ADD_BINARY64, F64_WORDS_TO_F32_BITS},
};

const DIVIDE_BINARY64: &str = include_str!("../../region/divide_binary64_to_binary32.ucl");
const SQUARE_BINARY64: &str = include_str!("../../region/square_binary64.ucl");
// The L2 sum supplies a nonnegative value or NaN.
const SQRT_BINARY64: &str = include_str!("../../region/sqrt_binary64.ucl");

pub(super) fn emit(
    builder: &mut Builder<'_>,
    input: Value,
    rows: i32,
    features: i32,
    kind: &Norm,
) -> Result<Value> {
    let reduction = match kind {
        Norm::Max => MAX.into(),
        Norm::L1 => [
            SUM_START,
            "words.y &= 0x7fffffff;\n",
            TERM_END,
            ADD_BINARY64,
            SUM_END,
            NORM_WRITE,
        ]
        .concat(),
        Norm::L2 => [
            SUM_START,
            SQUARE_BINARY64,
            TERM_END,
            ADD_BINARY64,
            SUM_END,
            SQRT_BINARY64,
            NORM_WRITE,
        ]
        .concat(),
    }
    .replace("FEATURE_COUNT", &features.to_string());
    let norm =
        builder.named_word_shader([(c"source", input)], [1, 1, rows, 2], None, &reduction)?;
    let divide = [
        DIVIDE_START,
        DIVIDE_BINARY64,
        F64_WORDS_TO_F32_BITS,
        DIVIDE_END,
    ]
    .concat();
    builder.named_shader(
        [(c"source", input), (c"norms", norm)],
        [1, 1, rows, features],
        &divide,
    )
}

const MAX: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  uint high = 0xfff00000u;
  uint low = 0u;
  for (int channel = 0; channel < FEATURE_COUNT; ++channel) {
    int4 words = args.source.Read(row * FEATURE_COUNT + channel, 0, 0);
    uint hi = ucl::Reinterpret<int, uint>(words.y);
    uint lo = ucl::Reinterpret<int, uint>(words.x);
    uint magnitude = hi & 0x7fffffffu;
    if (magnitude > 0x7ff00000u || (magnitude == 0x7ff00000u && lo != 0u)) {
      high = hi;
      low = lo;
      break;
    }
    uint prior = high & 0x7fffffffu;
    bool negative = (hi >> 31u) != 0u;
    bool prior_negative = (high >> 31u) != 0u;
    bool better;
    if (negative != prior_negative) {
      better = !negative;
    } else if (negative) {
      better = magnitude < prior || (magnitude == prior && lo < low);
    } else {
      better = magnitude > prior || (magnitude == prior && lo > low);
    }
    if (better) {
      high = hi;
      low = lo;
    }
  }
  int4 result = ucl::Init<int4>(0);
  result.x = ucl::Reinterpret<uint, int>(low);
  result.y = ucl::Reinterpret<uint, int>(high);
  args.output.Write(result, row, 0, 0);
}
"#;

const SUM_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  int4 a_words = ucl::Init<int4>(0);
  for (int channel = 0; channel < FEATURE_COUNT; ++channel) {
    int4 b_words;
    {
      int4 words = args.source.Read(row * FEATURE_COUNT + channel, 0, 0);
"#;

const TERM_END: &str = r#"
      b_words = words;
    }
"#;

const SUM_END: &str = r#"
    a_words = words;
  }
  int4 words = a_words;
"#;

const NORM_WRITE: &str = r#"
  args.output.Write(words, row, 0, 0);
}
"#;

const DIVIDE_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int features = args.output.Channels();
  int4 norm = args.norms.Read(row, 0, 0);
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int feature = 4 * slice + lane;
    if (feature >= features) continue;
    int4 words = args.source.Read(row * features + feature, 0, 0);
"#;

const DIVIDE_END: &str = r#"
    result[lane] = ucl::Reinterpret<uint, float>(narrowed);
  }
  args.output.Write(result, row, 0, slice);
}
"#;
