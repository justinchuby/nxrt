use super::{Builder, LIMIT, Result, SvmModel, Value, error};
use crate::region::word_cast_shader::{ADD_BINARY64, F64_WORDS_TO_F32_BITS, MULTIPLY_BINARY64};

pub(super) fn validate(
    rows: Option<usize>,
    features: usize,
    columns: usize,
    supports: usize,
) -> Result<()> {
    if supports == 0 {
        return validate_width(features, columns);
    }
    validate_width(features, supports)?;
    validate_width(supports, 1)?;
    if rows.is_some_and(|rows| rows.saturating_mul(supports) > LIMIT / 4) {
        return Err(error(format_args!(
            "FP64 SVM support scores exceed packed indexing capacity for {supports} supports; reduce batch size"
        )));
    }
    Ok(())
}

fn validate_width(features: usize, columns: usize) -> Result<()> {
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
    intercepts: Option<&[f32]>,
    svm: Option<&SvmModel>,
) -> Result<Value> {
    let (input, features, sum_identity) = if let Some(svm) = svm
        && svm.supports != 0
    {
        let supports = svm.supports as i32;
        let dots = support_dots(builder, input, [rows, features, supports], &svm.vectors)?;
        // The reference blends the support responses from positive zero, not the dot identity.
        (dots, supports, "")
    } else {
        (input, features, NEGATIVE_ZERO)
    };
    let rho = svm.map(|svm| [svm.rho]);
    let bias = rho.as_ref().map(|rho| rho.as_slice()).or(intercepts);
    let width = features as usize;
    let parameters: Vec<_> = (0..columns as usize)
        .flat_map(|column| {
            let start = column * width;
            weights[start..start + width]
                .iter()
                .copied()
                .chain([bias.map_or(0.0, |bias| bias[column])])
                .flat_map(widen)
        })
        .collect();
    let parameters = builder.word_constant([1, 1, columns * (features + 1), 2], &parameters)?;
    let body = ordered_dot(features);
    let finish = if svm.is_some_and(|svm| svm.one_class) {
        ONE_CLASS
    } else {
        &[
            F64_WORDS_TO_F32_BITS,
            "result[lane] = ucl::Reinterpret<uint, float>(narrowed);\n",
        ]
        .concat()
    };
    let code = [START, sum_identity, &body, BIAS, ADD_BINARY64, finish, END]
        .concat()
        .replace("FEATURE_COUNT", &features.to_string());
    builder.named_shader(
        [(c"input", input), (c"parameters", parameters)],
        [1, 1, rows, columns],
        &code,
    )
}

fn support_dots(
    builder: &mut Builder<'_>,
    input: Value,
    [rows, features, supports]: [i32; 3],
    vectors: &[f32],
) -> Result<Value> {
    let mut inputs = vec![(c"input", input)];
    if features != 0 {
        let words: Vec<_> = vectors.iter().copied().flat_map(widen).collect();
        let parameters = builder.word_constant([1, 1, features * supports, 2], &words)?;
        inputs.push((c"parameters", parameters));
    }
    let body = ordered_dot(features);
    let code = [SUPPORT_START, NEGATIVE_ZERO, &body, SUPPORT_END]
        .concat()
        .replace("FEATURE_COUNT", &features.to_string())
        .replace("SUPPORT_COUNT", &supports.to_string());
    builder.named_word_shader(inputs, [1, 1, rows * supports, 2], None, &code)
}

fn widen(value: f32) -> [i32; 2] {
    let bits = f64::from(value).to_bits();
    [bits as i32, (bits >> 32) as i32]
}

fn ordered_dot(features: i32) -> String {
    if features == 0 {
        // A zero-width input binds a one-word zero placeholder.
        "a_words.y |= args.input.Read(0, 0, 0).x;\n".into()
    } else {
        [
            DOT_START,
            MULTIPLY_BINARY64,
            DOT_PRODUCT,
            ADD_BINARY64,
            DOT_END,
        ]
        .concat()
    }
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
"#;

const SUPPORT_START: &str = r#"
MAIN_FUNCTION($0) {
  int index = ucl::GetGlobalId<0>();
  if (index >= args.output.Width()) return;
  int row = index / SUPPORT_COUNT;
  int base = (index % SUPPORT_COUNT) * FEATURE_COUNT;
  int4 a_words = ucl::Init<int4>(0);
"#;

const SUPPORT_END: &str = "args.output.Write(a_words, index, 0, 0);\n}\n";
const NEGATIVE_ZERO: &str = "a_words.y = ucl::Reinterpret<uint, int>(0x80000000u);\n";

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
