use super::{Builder, LIMIT, Result, Value, error};
use crate::region::word_cast_shader::{ADD_BINARY64, F64_WORDS_TO_F32_BITS, MULTIPLY_BINARY64};

pub(super) fn validate(features: usize, columns: usize) -> Result<()> {
    const MAX_FEATURES: usize = 65_536;
    if features > MAX_FEATURES || (features + 1).saturating_mul(columns) > LIMIT / 4 {
        return Err(error(format_args!(
            "FP64 projection [{columns}, {features}] exceeds the {MAX_FEATURES}-feature or packed coefficient limit; reduce projection size or use a provider with native FP64"
        )));
    }
    Ok(())
}

pub(super) fn emit(
    builder: &mut Builder<'_>,
    input: Value,
    [rows, features, columns]: [i32; 3],
    weights: &[f32],
    bias: Option<&[f32]>,
    one_class: bool,
) -> Result<Value> {
    let width = features as usize;
    let parameters: Vec<_> = (0..columns as usize)
        .flat_map(|column| {
            let start = column * width;
            weights[start..start + width]
                .iter()
                .copied()
                .chain([bias.map_or(0.0, |bias| bias[column])])
                .flat_map(|value| {
                    let bits = f64::from(value).to_bits();
                    [bits as i32, (bits >> 32) as i32]
                })
        })
        .collect();
    let parameters = builder.word_constant([1, 1, columns * (features + 1), 2], &parameters)?;
    let body = if features == 0 {
        // A zero-width input binds a one-word zero placeholder.
        ["a_words.y |= args.input.Read(0, 0, 0).x;\n", BIAS].concat()
    } else {
        [
            DOT_START,
            MULTIPLY_BINARY64,
            DOT_PRODUCT,
            ADD_BINARY64,
            DOT_END,
            BIAS,
        ]
        .concat()
    };
    let finish = if one_class {
        ONE_CLASS
    } else {
        &[
            F64_WORDS_TO_F32_BITS,
            "result[lane] = ucl::Reinterpret<uint, float>(narrowed);\n",
        ]
        .concat()
    };
    let code = [START, &body, ADD_BINARY64, finish, END]
        .concat()
        .replace("FEATURE_COUNT", &features.to_string());
    builder.named_shader(
        [(c"input", input), (c"parameters", parameters)],
        [1, 1, rows, columns],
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
    int column = 4 * slice + lane;
    if (column >= args.output.Channels()) continue;
    int base = column * (FEATURE_COUNT + 1);
    int4 a_words = ucl::Init<int4>(0);
    // Match the reference dot product's negative-zero sum identity.
    a_words.y = ucl::Reinterpret<uint, int>(0x80000000u);
"#;

const DOT_START: &str = r#"
    for (int channel = 0; channel < FEATURE_COUNT; ++channel) {
      int4 b_words;
      {
        int4 words = args.input.Read(row * FEATURE_COUNT + channel, 0, 0);
        int4 factor = args.parameters.Read(base + channel, 0, 0);
"#;

const DOT_PRODUCT: &str = r#"
        b_words = words;
      }
"#;

const DOT_END: &str = r#"
      a_words = words;
    }
"#;

const BIAS: &str = "int4 b_words = args.parameters.Read(base + FEATURE_COUNT, 0, 0);\n";

const ONE_CLASS: &str = r#"
    uint hi = ucl::Reinterpret<int, uint>(words.y);
    uint lo = ucl::Reinterpret<int, uint>(words.x);
    bool positive = (hi | lo) != 0u && (hi < 0x7ff00000u || (hi == 0x7ff00000u && lo == 0u));
    result[lane] = positive ? 1.0f : -1.0f;
"#;

const END: &str = r#"
  }
  args.output.Write(result, row, 0, slice, 0);
}
"#;
