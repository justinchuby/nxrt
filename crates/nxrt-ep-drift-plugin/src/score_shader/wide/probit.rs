use std::{convert::Infallible, fmt::Write};

use nxrt_ir::ml_probit::{self, Binary, Unary};

use super::{LN2_HI, LN2_LO, add, divide, multiply, subtract, words};
use crate::region::word_cast_shader::{F32_BITS_TO_F64_WORDS, SQRT_BINARY64};

struct Shader {
    source: String,
    next: usize,
}

impl Shader {
    fn variable(&mut self, dtype: &str) -> String {
        let name = format!("probit_{}", self.next);
        self.next += 1;
        writeln!(self.source, "{dtype} {name};").unwrap();
        name
    }

    fn emit(&mut self, statement: &str) {
        self.source.push_str(statement);
        self.source.push('\n');
    }
}

impl ml_probit::Builder<f64> for Shader {
    type Value = String;
    type Error = Infallible;

    fn constant(&mut self, value: f64) -> Result<String, Infallible> {
        let output = self.variable("int4");
        self.emit(&format!("{output} = {};", words(value)));
        Ok(output)
    }

    fn unary(&mut self, op: Unary, input: &String) -> Result<String, Infallible> {
        let output = self.variable("int4");
        self.emit(&match op {
            Unary::Log => log_positive(input, &output),
            Unary::Sqrt => {
                format!("{{ int4 words = {input}; {SQRT_BINARY64}\n{output} = words; }}")
            }
        });
        Ok(output)
    }

    fn binary(&mut self, op: Binary, left: &String, right: &String) -> Result<String, Infallible> {
        let output = self.variable(if matches!(op, Binary::Less | Binary::Equal) {
            "bool"
        } else {
            "int4"
        });
        self.emit(&match op {
            Binary::Add => add(&output, left, right),
            Binary::Sub => subtract(&output, left, right),
            Binary::Mul => multiply(&output, left, right),
            Binary::Div => divide(&output, left, right),
            Binary::Less => format!("{output} = NXRT_F64_LESS({left}, {right});"),
            Binary::Equal => format!("{output} = NXRT_F64_EQUAL({left}, {right});"),
        });
        Ok(output)
    }

    fn select(
        &mut self,
        condition: &String,
        yes: &String,
        no: &String,
    ) -> Result<String, Infallible> {
        let output = self.variable("int4");
        self.emit(&format!("{output} = {condition} ? {yes} : {no};"));
        Ok(output)
    }
}

pub(crate) fn in_place(slot: &str) -> String {
    let mut shader = Shader {
        source: "{\n".into(),
        next: 0,
    };
    let output =
        ml_probit::lower_wide(&mut shader, &slot.to_owned()).unwrap_or_else(|error| match error {});
    shader.emit(&format!("{slot} = {output};\n}}"));
    shader.source
}

fn log_positive(input: &str, output: &str) -> String {
    const ORDER: usize = 14;
    let coefficients: Vec<_> = (0..=ORDER)
        .map(|term| words(1.0 / (2 * term + 1) as f64))
        .collect();
    let one = words(1.0);
    let two = words(2.0);
    format!(
        r#"
{{
  uint hi = ucl::Reinterpret<int, uint>({input}.y);
  uint lo = NXRT_F64_LOW({input});
  if (((hi & 0x7fffffffu) | lo) == 0u) {{
    {output} = {negative_infinity};
  }} else if ({input}.y < 0 || NXRT_F64_NAN({input})) {{
    {output} = {nan};
  }} else if (hi == 0x7ff00000u) {{
    {output} = {input};
  }} else {{
  int exponent = ucl::Convert<int>(hi >> 20u) - 1023;
  hi &= 0xfffffu;
  if (exponent == -1023) {{
    exponent = -1022;
    while (hi < 0x100000u) {{
      hi = (hi << 1u) | (lo >> 31u);
      lo <<= 1u;
      exponent -= 1;
    }}
    hi &= 0xfffffu;
  }}
  int4 mantissa = ucl::Init<int4>(ucl::Reinterpret<uint, int>(lo), ucl::Reinterpret<uint, int>(0x3ff00000u | hi), 0, 0);
  if (NXRT_F64_LESS({sqrt_two}, mantissa)) {{
    mantissa.y -= 0x100000;
    exponent += 1;
  }}
  int4 numerator;
  int4 denominator;
  int4 z;
  int4 zz;
  {numer}
  {denom}
  {ratio}
  {square}
  // With the mantissa near one, the atanh series converges rapidly.
  const int4 coefficients[{count}] = {{ {coefficients} }};
  int4 sum = coefficients[{ORDER}];
  int4 term;
  for (int i = {ORDER} - 1; i >= 0; --i) {{
    {next_term}
    {next_sum}
  }}
  {multiply_z}
  {twice}
  uint float_bits = ucl::Reinterpret<float, uint>(ucl::Convert<float>(exponent));
  {F32_BITS_TO_F64_WORDS}
  int4 k = b_words;
  int4 hi_product;
  int4 lo_product;
  {multiply_hi}
  {multiply_lo}
  {add_lo}
  {combine}
  }}
}}
"#,
        negative_infinity = words(f64::NEG_INFINITY),
        nan = words(f64::NAN),
        sqrt_two = words(std::f64::consts::SQRT_2),
        numer = subtract("numerator", "mantissa", &one),
        denom = add("denominator", "mantissa", &one),
        ratio = divide("z", "numerator", "denominator"),
        square = multiply("zz", "z", "z"),
        count = coefficients.len(),
        coefficients = coefficients.join(", "),
        next_term = multiply("term", "sum", "zz"),
        next_sum = add("sum", "term", "coefficients[i]"),
        multiply_z = multiply("term", "sum", "z"),
        twice = multiply("sum", "term", &two),
        multiply_hi = multiply("hi_product", "k", &words(LN2_HI)),
        multiply_lo = multiply("lo_product", "k", &words(LN2_LO)),
        add_lo = add("term", "sum", "lo_product"),
        combine = add(output, "term", "hi_product"),
    )
}
