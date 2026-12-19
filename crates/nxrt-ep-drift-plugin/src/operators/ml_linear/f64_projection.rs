use nxrt_ir::{linear_regressor::Transform, svm_regressor::KernelKind};

use super::{Builder, LIMIT, Result, SvmModel, Value, error};
use crate::region::builder::word_grid;
use crate::region::word_cast_shader::{
    ADD_BINARY64, F64_WORDS_IS_POSITIVE, F64_WORDS_TO_F32_BITS, MULTIPLY_BINARY64,
};
use crate::score_shader::wide;

pub(super) fn uses_packed_scores(transform: Transform, one_class: bool) -> bool {
    !one_class && !matches!(transform, Transform::None)
}

pub(super) fn validate(
    rows: Option<usize>,
    features: usize,
    columns: usize,
    supports: usize,
    packed_scores: bool,
) -> Result<()> {
    if packed_scores && rows.is_some_and(|rows| rows.saturating_mul(columns) > LIMIT / 2) {
        return Err(error(format_args!(
            "FP64 transformed scores exceed packed indexing capacity for {columns} columns; reduce batch size"
        )));
    }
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
    transform: Transform,
) -> Result<Value> {
    let (input, features, sum_identity) = if let Some(svm) = svm
        && svm.supports != 0
    {
        let supports = svm.supports as i32;
        let responses = support_responses(builder, input, [rows, features, supports], svm)?;
        // The reference blends the support responses from positive zero, not the dot identity.
        (responses, supports, "")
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
    let body = ordered_reduction(features, false);
    let one_class = svm.is_some_and(|svm| svm.one_class);
    if uses_packed_scores(transform, one_class) {
        let elements = rows * columns;
        let [gx, gy, gz] = word_grid(elements as usize * 2);
        let output_words = elements * 2;
        let code = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  for (int j = 0; j < 4; j += 2) {{
    int i = slice * 4 + j;
    if (i >= {output_words}) break;
    int row = (i / 2) / {columns};
    int column = (i / 2) % {columns};
    int base = column * (FEATURE_COUNT + 1);
    int4 a_words = ucl::Init<int4>(0);
    {sum_identity}
    {body}
    {BIAS}
    {ADD_BINARY64}
    result[j] = words.x;
    result[j + 1] = words.y;
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#,
        )
        .replace("FEATURE_COUNT", &features.to_string());
        let raw = builder.named_word_shader(
            [(c"input", input), (c"parameters", parameters)],
            [1, 1, 1, output_words],
            Some([gx, gy, gz]),
            &code,
        )?;
        let transformed = match transform {
            Transform::None => raw,
            Transform::Logistic => {
                wide::elementwise(builder, raw, elements, &wide::logistic_in_place("words"))?
            }
            Transform::Probit => {
                wide::elementwise(builder, raw, elements, &wide::probit_in_place("words"))?
            }
            Transform::Softmax | Transform::SoftmaxZero => wide::softmax(
                builder,
                raw,
                elements,
                columns,
                matches!(transform, Transform::SoftmaxZero),
            )?,
        };
        return wide::narrow(builder, transformed, elements);
    }
    let finish = if one_class {
        &[
            F64_WORDS_IS_POSITIVE,
            "result[lane] = positive ? 1.0f : -1.0f;\n",
        ]
        .concat()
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

fn support_responses(
    builder: &mut Builder<'_>,
    input: Value,
    [rows, features, supports]: [i32; 3],
    svm: &SvmModel,
) -> Result<Value> {
    let mut inputs = vec![(c"input", input)];
    if features != 0 {
        let words: Vec<_> = svm.vectors.iter().copied().flat_map(widen).collect();
        let parameters = builder.word_constant([1, 1, features * supports, 2], &words)?;
        inputs.push((c"parameters", parameters));
    }
    let (squared_distance, initial, response) = match svm.kind {
        KernelKind::Linear => (false, NEGATIVE_ZERO, String::new()),
        KernelKind::Rbf => (
            true,
            "",
            [
                wide::affine_in_place("a_words", -f64::from(svm.parameters[0]), None),
                wide::exponential_in_place("a_words"),
            ]
            .concat(),
        ),
        KernelKind::Sigmoid => (
            false,
            NEGATIVE_ZERO,
            [
                wide::affine_in_place(
                    "a_words",
                    f64::from(svm.parameters[0]),
                    Some(f64::from(svm.parameters[1])),
                ),
                wide::tanh_in_place("a_words"),
            ]
            .concat(),
        ),
        KernelKind::Polynomial => (
            false,
            NEGATIVE_ZERO,
            [
                wide::affine_in_place(
                    "a_words",
                    f64::from(svm.parameters[0]),
                    Some(f64::from(svm.parameters[1])),
                ),
                wide::power_in_place("a_words", f64::from(svm.parameters[2])),
            ]
            .concat(),
        ),
    };
    let body = ordered_reduction(features, squared_distance);
    let (predicates, cleanup) = if matches!(svm.kind, KernelKind::Polynomial) {
        (wide::PREDICATES, wide::PREDICATE_CLEANUP)
    } else {
        ("", "")
    };
    let code = [
        "MAIN_FUNCTION($0) {\n",
        predicates,
        SUPPORT_START,
        initial,
        &body,
        &response,
        SUPPORT_END,
        cleanup,
        "}\n",
    ]
    .concat()
    .replace("FEATURE_COUNT", &features.to_string())
    .replace("SUPPORT_COUNT", &supports.to_string());
    builder.named_word_shader(inputs, [1, 1, rows * supports, 2], None, &code)
}

fn widen(value: f32) -> [i32; 2] {
    let bits = f64::from(value).to_bits();
    [bits as i32, (bits >> 32) as i32]
}

fn ordered_reduction(features: i32, squared_distance: bool) -> String {
    if features == 0 {
        // A zero-width input binds a one-word zero placeholder.
        "a_words.y |= args.input.Read(0, 0, 0).x;\n".into()
    } else {
        let terms = if squared_distance {
            [DELTA_START, ADD_BINARY64, DELTA_END].concat()
        } else {
            "int4 words = feature_words;\nint4 factor = support_words;\n".into()
        };
        [
            DOT_START,
            &terms,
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
  int index = ucl::GetGlobalId<0>();
  if (index >= args.output.Width()) return;
  int row = index / SUPPORT_COUNT;
  int base = (index % SUPPORT_COUNT) * FEATURE_COUNT;
  int4 a_words = ucl::Init<int4>(0);
"#;

const SUPPORT_END: &str = "args.output.Write(a_words, index, 0, 0);\n";
const NEGATIVE_ZERO: &str = "a_words.y = ucl::Reinterpret<uint, int>(0x80000000u);\n";

const DOT_START: &str = r#"
    for (int channel = 0; channel < FEATURE_COUNT; ++channel) {
      int4 b_words;
      {
        int4 feature_words = args.input.Read(row * FEATURE_COUNT + channel, 0, 0);
        int4 support_words = args.parameters.Read(base + channel, 0, 0);
"#;

const DELTA_START: &str = r#"
        int4 delta;
        {
          int4 a_words = feature_words;
          int4 b_words = support_words;
          b_words.y ^= ucl::Reinterpret<uint, int>(0x80000000u);
"#;

const DELTA_END: &str = r#"
          delta = words;
        }
        int4 words = delta;
        int4 factor = delta;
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

const END: &str = r#"
  }
  args.output.Write(result, row, 0, slice, 0);
}
"#;
