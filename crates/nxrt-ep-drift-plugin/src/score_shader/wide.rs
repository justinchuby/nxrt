use nxrt_ep_api::Result;
use nxrt_ep_ops::score_transform::SOFTMAX_ZERO_EPSILON;

use crate::region::builder::{Builder, Value, word_grid};
use crate::region::word_cast_shader::{
    ADD_BINARY64, DIVIDE_BINARY64, F32_BITS_TO_F64_WORDS, F64_WORDS_TO_F32_BITS, MULTIPLY_BINARY64,
};

mod logarithm;
mod power;
mod probit;
pub(crate) use power::in_place as power_in_place;
pub(crate) use probit::in_place as probit_in_place;

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

pub(crate) const PREDICATES: &str = r#"
#define NXRT_F64_MAG_HI(a) ((a).y & 0x7fffffff)
#define NXRT_F64_LOW(a) ucl::Reinterpret<int, uint>((a).x)
#define NXRT_F64_NAN(a) (NXRT_F64_MAG_HI(a) > 0x7ff00000 || (NXRT_F64_MAG_HI(a) == 0x7ff00000 && (a).x != 0))
#define NXRT_F64_BOTH_ZERO(a, b) (((a).x | (b).x | NXRT_F64_MAG_HI(a) | NXRT_F64_MAG_HI(b)) == 0)
#define NXRT_F64_BITS_LESS(a, b) ((a).y < (b).y || ((a).y == (b).y && NXRT_F64_LOW(a) < NXRT_F64_LOW(b)))
#define NXRT_F64_EQUAL(a, b) (!NXRT_F64_NAN(a) && !NXRT_F64_NAN(b) && (((a).x == (b).x && (a).y == (b).y) || NXRT_F64_BOTH_ZERO(a, b)))
#define NXRT_F64_LESS(a, b) (!NXRT_F64_NAN(a) && !NXRT_F64_NAN(b) && !NXRT_F64_BOTH_ZERO(a, b) && (((a).y < 0) != ((b).y < 0) ? (a).y < 0 : (a).y < 0 ? NXRT_F64_BITS_LESS(b, a) : NXRT_F64_BITS_LESS(a, b)))
"#;

pub(crate) const PREDICATE_CLEANUP: &str = r#"
#undef NXRT_F64_MAG_HI
#undef NXRT_F64_LOW
#undef NXRT_F64_NAN
#undef NXRT_F64_BOTH_ZERO
#undef NXRT_F64_BITS_LESS
#undef NXRT_F64_EQUAL
#undef NXRT_F64_LESS
"#;

fn words(value: f64) -> String {
    let bits = value.to_bits();
    format!(
        "ucl::Init<int4>(ucl::Reinterpret<uint, int>({}u), ucl::Reinterpret<uint, int>({}u), 0, 0)",
        bits as u32,
        bits >> 32,
    )
}

fn add(output: &str, a: &str, b: &str) -> String {
    format!("{{ int4 a_words = {a}; int4 b_words = {b}; {ADD_BINARY64}\n{output} = words; }}")
}

fn multiply(output: &str, lhs: &str, rhs: &str) -> String {
    format!("{{ int4 words = {lhs}; int4 factor = {rhs}; {MULTIPLY_BINARY64}\n{output} = words; }}")
}

fn divide(output: &str, numerator: &str, denominator: &str) -> String {
    format!(
        "{{ int4 nxrt_div_num = {numerator}; int4 nxrt_div_den = {denominator};\n\
         int4 nxrt_div_result;\n\
         {{ int4 words = nxrt_div_num; int4 divisor = nxrt_div_den; {DIVIDE_BINARY64}\n\
         nxrt_div_result = words; }}\n{output} = nxrt_div_result; }}"
    )
}

fn subtract(output: &str, a: &str, b: &str) -> String {
    add(
        output,
        a,
        &format!("ucl::Init<int4>({b}.x, {b}.y ^ ucl::Reinterpret<uint, int>(0x80000000u), 0, 0)"),
    )
}

const EXPONENTIAL_ORDER: usize = 16;

fn reciprocal_factorials() -> Vec<String> {
    (0..=EXPONENTIAL_ORDER)
        .scan(1u64, |factorial, i| {
            *factorial *= (i as u64).max(1);
            Some(words(1.0 / *factorial as f64))
        })
        .collect()
}

fn exponential() -> String {
    let coefficients = reciprocal_factorials();
    // The high part has enough trailing zero bits for exact multiplication by
    // the small integer exponent. The low part restores the reduction's precision.
    let ln2_hi = words(LN2_HI);
    let ln2_lo = words(LN2_LO);
    let scale_hi = "ucl::Init<int4>(0, (1023 + primary_scale) << 20, 0, 0)";
    let scale_lo = "ucl::Init<int4>(0, (1023 - k - primary_scale) << 20, 0, 0)";
    format!(
        r#"
int4 exp_value = ucl::Init<int4>(0);
uint magnitude_hi = ucl::Reinterpret<int, uint>(value.y) & 0x7fffffffu;
if (magnitude_hi < 0x40880000u) {{
  int k;
  {{
    int4 words = value;
    words.y &= 0x7fffffff;
    {F64_WORDS_TO_F32_BITS}
    // Float32 only chooses a power of two; the residual uses the original bits.
    k = ucl::Convert<int>(ucl::Reinterpret<uint, float>(narrowed) * 1.4426950408889634f + 0.5f);
  }}
  k = value.y < 0 ? k : -k;
  uint float_bits = ucl::Reinterpret<float, uint>(ucl::Convert<float>(k));
  {F32_BITS_TO_F64_WORDS}
  int4 exponent = b_words;
  int4 residual = value;
  int4 term;
  {reduce_hi}
  {subtract_hi}
  {reduce_lo}
  {subtract_lo}
  // Evaluate exp on the reduced interval by Horner's rule.
  const int4 coefficients[{count}] = {{ {coefficients} }};
  exp_value = coefficients[{EXPONENTIAL_ORDER}];
  for (int i = {EXPONENTIAL_ORDER} - 1; i >= 0; --i) {{
    {next_term}
    {next_sum}
  }}
  // Apply two powers of two so subnormals round only at the final scale.
  int primary_scale = max(-1022, min(-k, 1023));
  {apply_lo}
  {apply_hi}
}} else if (magnitude_hi > 0x7ff00000u || (magnitude_hi == 0x7ff00000u && value.x != 0)) {{
  exp_value.y = 0x7ff80000;
}} else if (value.y >= 0) {{
  exp_value.y = 0x7ff00000;
}}
"#,
        reduce_hi = multiply("term", "exponent", &ln2_hi),
        subtract_hi = add("residual", "residual", "term"),
        reduce_lo = multiply("term", "exponent", &ln2_lo),
        subtract_lo = add("residual", "residual", "term"),
        count = coefficients.len(),
        coefficients = coefficients.join(", "),
        next_term = multiply("term", "exp_value", "residual"),
        next_sum = add("exp_value", "term", "coefficients[i]"),
        apply_lo = multiply("exp_value", "exp_value", scale_lo),
        apply_hi = multiply("exp_value", "exp_value", scale_hi),
    )
}

pub(crate) fn exponential_in_place(slot: &str) -> String {
    format!(
        "{{ int4 value = {slot};\n{}\n{slot} = exp_value; }}",
        exponential()
    )
}

pub(crate) fn affine_in_place(slot: &str, scale: f64, bias: Option<f64>) -> String {
    let scaled = multiply("affine_value", slot, &words(scale));
    let centered = bias.map_or_else(String::new, |bias| {
        add("affine_value", "affine_value", &words(bias))
    });
    format!("{{ int4 affine_value;\n{scaled}\n{centered}\n{slot} = affine_value; }}")
}

pub(crate) fn tanh_in_place(slot: &str) -> String {
    let coefficients = reciprocal_factorials();
    format!(
        r#"
{{
  int4 value = {slot};
  int sign = value.y & ucl::Reinterpret<uint, int>(0x80000000u);
  uint magnitude = ucl::Reinterpret<int, uint>(value.y & 0x7fffffff);
  // At this magnitude the cubic term is smaller than half an ulp.
  if (magnitude >= 0x3e400000u) {{
    value.y &= 0x7fffffff;
    {scale}
    int4 numerator;
    int4 denominator;
    if (magnitude < 0x3fd00000u) {{
      // Form expm1(-2|x|) without subtracting nearly equal numbers.
      const int4 coefficients[{EXPONENTIAL_ORDER}] = {{ {coefficients} }};
      int4 sum = coefficients[{EXPONENTIAL_ORDER} - 1];
      int4 term;
      for (int i = {EXPONENTIAL_ORDER} - 2; i >= 0; --i) {{
        {next_term}
        {next_sum}
      }}
      {expm1}
      {small_numerator}
      {small_denominator}
    }} else {{
      {exp}
      {large_numerator}
      {large_denominator}
    }}
    int4 result;
    {ratio}
    result.y |= sign;
    {slot} = result;
  }}
}}
"#,
        scale = multiply("value", "value", &words(-2.0)),
        coefficients = coefficients[1..].join(", "),
        next_term = multiply("term", "sum", "value"),
        next_sum = add("sum", "term", "coefficients[i]"),
        expm1 = multiply("term", "sum", "value"),
        small_numerator = multiply("numerator", "term", &words(-1.0)),
        small_denominator = add("denominator", &words(2.0), "term"),
        exp = exponential(),
        large_numerator = subtract("numerator", &words(1.0), "exp_value"),
        large_denominator = add("denominator", &words(1.0), "exp_value"),
        ratio = divide("result", "numerator", "denominator"),
    )
}

pub(crate) fn logistic_in_place(slot: &str) -> String {
    let one = words(1.0);
    format!(
        r#"
{{
  int4 value = {slot};
  bool negative = value.y < 0;
  value.y |= ucl::Reinterpret<uint, int>(0x80000000u);
  {exponential}
  int4 divisor;
  {add_one}
  int4 numerator = negative ? exp_value : {one};
  {normalize}
}}
"#,
        exponential = exponential(),
        add_one = add("divisor", "exp_value", &one),
        normalize = divide(slot, "numerator", "divisor"),
    )
}

pub(crate) fn elementwise(
    builder: &mut Builder<'_>,
    scores: Value,
    elements: i32,
    expression: &str,
) -> Result<Value> {
    let output_words = elements * 2;
    let [gx, gy, gz] = word_grid(output_words as usize);
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  {PREDICATES}
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int4 packed = args.scores.Read(0, 0, slice);
  for (int j = 0; j < 4; j += 2) {{
    if (slice * 4 + j >= {output_words}) break;
    int4 words = ucl::Init<int4>(packed[j], packed[j + 1], 0, 0);
    {expression}
    packed[j] = words.x;
    packed[j + 1] = words.y;
  }}
  args.output.Write(packed, 0, 0, slice);
  {PREDICATE_CLEANUP}
}}
"#,
    );
    builder.named_word_shader(
        [(c"scores", scores)],
        [1, 1, 1, output_words],
        Some([gx, gy, gz]),
        &source,
    )
}

pub(crate) fn narrow(builder: &mut Builder<'_>, scores: Value, elements: i32) -> Result<Value> {
    let [gx, gy, gz] = word_grid(elements as usize);
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  float4 packed = ucl::Init<float4>(0.0f);
  for (int j = 0; j < 4; ++j) {{
    int i = slice * 4 + j;
    if (i >= {elements}) break;
    int4 wide = args.scores.Read(0, 0, i / 2);
    int lane = 2 * (i % 2);
    int4 words = ucl::Init<int4>(wide[lane], wide[lane + 1], 0, 0);
    {F64_WORDS_TO_F32_BITS}
    packed[j] = ucl::Reinterpret<uint, float>(narrowed);
  }}
  args.output.Write(packed, 0, 0, slice);
}}
"#,
    );
    builder.named_shader_grid(
        [(c"scores", scores)],
        [1, 1, 1, elements],
        Some([gx, gy, gz]),
        &source,
    )
}

pub(crate) fn softmax(
    builder: &mut Builder<'_>,
    scores: Value,
    elements: i32,
    targets: i32,
    mask_zero: bool,
) -> Result<Value> {
    let rows = elements / targets;
    let row_shape = [1, 1, rows, 2];
    let width = targets * 2;
    let output_words = elements * 2;
    let flat = [1, 1, 1, output_words];
    let [gx, gy, gz] = word_grid(output_words as usize);
    let cutoff = SOFTMAX_ZERO_EPSILON.to_bits();
    let activity = if mask_zero {
        format!(
            "(NXRT_F64_MAG_HI(value) > {high} || (NXRT_F64_MAG_HI(value) == {high} && NXRT_F64_LOW(value) > {low}u))",
            high = cutoff >> 32,
            low = cutoff as u32,
        )
    } else {
        "true".into()
    };
    let maximum = format!(
        r#"
MAIN_FUNCTION($0) {{
  {PREDICATES}
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  int4 maximum = {negative_infinity};
  for (int j = 0; j < {width}; j += 2) {{
    int i = row * {width} + j;
    int4 vector = args.scores.Read(0, 0, i / 4);
    int4 value = ucl::Init<int4>(vector[i % 4], vector[i % 4 + 1], 0, 0);
    if (NXRT_F64_NAN(value)) {{
      maximum = {positive_infinity};
      break;
    }}
    if ({activity} && NXRT_F64_LESS(maximum, value)) maximum = value;
  }}
  args.output.Write(maximum, row, 0, 0);
  {PREDICATE_CLEANUP}
}}
"#,
        negative_infinity = words(f64::NEG_INFINITY),
        positive_infinity = words(f64::INFINITY),
    );
    let maximum = builder.named_word_shader([(c"scores", scores)], row_shape, None, &maximum)?;
    let exponential = format!(
        r#"
MAIN_FUNCTION($0) {{
  {PREDICATES}
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int4 vector = args.scores.Read(0, 0, slice);
  int4 result = ucl::Init<int4>(0);
  for (int j = 0; j < 4; j += 2) {{
    int i = slice * 4 + j;
    if (i >= {output_words}) break;
    int4 maximum = args.maximum.Read(i / {width}, 0, 0);
    if (NXRT_F64_MAG_HI(maximum) >= 0x7ff00000) {{
      result[j + 1] = 0x7ff80000;
      continue;
    }}
    int4 value = ucl::Init<int4>(vector[j], vector[j + 1], 0, 0);
    if (!{activity}) continue;
    maximum.y ^= ucl::Reinterpret<uint, int>(0x80000000u);
    {subtract}
    {exp}
    result[j] = exp_value.x;
    result[j + 1] = exp_value.y;
  }}
  args.output.Write(result, 0, 0, slice);
  {PREDICATE_CLEANUP}
}}
"#,
        subtract = add("value", "value", "maximum"),
        exp = exponential(),
    );
    let terms = builder.named_word_shader(
        [(c"scores", scores), (c"maximum", maximum)],
        flat,
        Some([gx, gy, gz]),
        &exponential,
    )?;
    let sum = format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  if (row >= args.output.Width()) return;
  int4 sum = ucl::Init<int4>(0);
  for (int j = 0; j < {width}; j += 2) {{
    int i = row * {width} + j;
    int4 vector = args.terms.Read(0, 0, i / 4);
    int4 value = ucl::Init<int4>(vector[i % 4], vector[i % 4 + 1], 0, 0);
    {accumulate}
  }}
  args.output.Write(sum, row, 0, 0);
}}
"#,
        accumulate = add("sum", "sum", "value"),
    );
    let sums = builder.named_word_shader([(c"terms", terms)], row_shape, None, &sum)?;
    let divide = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int4 vector = args.terms.Read(0, 0, slice);
  int4 result = ucl::Init<int4>(0);
  for (int j = 0; j < 4; j += 2) {{
    int i = slice * 4 + j;
    if (i >= {output_words}) break;
    int4 divisor = args.sums.Read(i / {width}, 0, 0);
    int4 words = ucl::Init<int4>(vector[j], vector[j + 1], 0, 0);
    {DIVIDE_BINARY64}
    result[j] = words.x;
    result[j + 1] = words.y;
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#,
    );
    builder.named_word_shader(
        [(c"terms", terms), (c"sums", sums)],
        flat,
        Some([gx, gy, gz]),
        &divide,
    )
}
