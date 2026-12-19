//! Float64-subtract, Float32-square distances without a native GPU double type.

use super::{Builder, Result, Value};
use crate::region::word_cast_shader::{ADD_BINARY64, F64_WORDS_TO_F32_BITS};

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

const END: &str = r#"
      float diff = ucl::Reinterpret<uint, float>(narrowed);
      distance += diff * diff;
    }
    result[lane] = distance;
  }
  args.output.Write(result, row, 0, slice, 0);
}
"#;
