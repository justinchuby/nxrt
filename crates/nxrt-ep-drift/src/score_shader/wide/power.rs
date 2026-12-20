use super::{divide, exponential_in_place, logarithm, multiply, words};

pub(crate) fn in_place(slot: &str, degree: f64) -> String {
    let one = words(1.0);
    if degree == 0.0 {
        return format!("{slot} = {one};");
    }
    if degree == 1.0 {
        return String::new();
    }
    let nan = words(f64::NAN);
    let infinity = words(f64::INFINITY);
    let zero = words(0.0);
    if degree.is_nan() {
        return format!("{slot} = NXRT_F64_EQUAL({slot}, {one}) ? {one} : {nan};");
    }
    if degree.is_infinite() {
        let (below_one, above_one) = if degree.is_sign_positive() {
            (zero, infinity)
        } else {
            (infinity, zero)
        };
        return format!(
            r#"
{{
  int4 magnitude = {slot};
  magnitude.y &= 0x7fffffff;
  {slot} = NXRT_F64_NAN(magnitude) ? {nan} : NXRT_F64_EQUAL(magnitude, {one}) ? {one}
      : NXRT_F64_LESS(magnitude, {one}) ? {below_one} : {above_one};
}}
"#,
        );
    }
    let integral = degree.fract() == 0.0;
    let odd = integral && degree.abs() % 2.0 == 1.0;
    let (at_zero, at_infinity) = if degree > 0.0 {
        (zero, infinity)
    } else {
        (infinity, zero)
    };
    // Cover the binary64 overflow and underflow exponents without the error
    // from multiplying a rounded logarithm, e.g. for 2^1024 and 2^-1075.
    let finite_power = if integral && degree.abs() <= 2048.0 {
        integer_power(degree as i32)
    } else {
        [
            "int4 logarithm;".into(),
            logarithm::shader("magnitude", "logarithm"),
            multiply("result", "logarithm", &words(degree)),
            exponential_in_place("result"),
        ]
        .join("\n")
    };
    format!(
        r#"
{{
  int4 magnitude = {slot};
  bool negative = magnitude.y < 0;
  int sign = {odd} ? magnitude.y & ucl::Reinterpret<uint, int>(0x80000000u) : 0;
  magnitude.y &= 0x7fffffff;
  int4 result;
  if (NXRT_F64_NAN(magnitude)) {{
    result = {nan};
  }} else if ((magnitude.x | magnitude.y) == 0) {{
    result = {at_zero};
  }} else if (magnitude.y == 0x7ff00000) {{
    result = {at_infinity};
  }} else if (negative && !{integral}) {{
    result = {nan};
  }} else if (NXRT_F64_EQUAL(magnitude, {one})) {{
    result = {one};
  }} else {{
    {finite_power}
  }}
  result.y |= sign;
  {slot} = result;
}}
"#,
    )
}

fn integer_power(degree: i32) -> String {
    let one = words(1.0);
    let initial = if degree < 0 {
        format!(
            "int4 integer_base;\n{}",
            divide("integer_base", &one, "magnitude")
        )
    } else {
        "int4 integer_base = magnitude;".into()
    };
    format!(
        r#"
{initial}
result = {one};
for (uint power = {exponent}u; power != 0u; power >>= 1u) {{
  if ((power & 1u) != 0u) {{ {combine} }}
  if (power > 1u) {{ {square} }}
}}
"#,
        exponent = degree.unsigned_abs(),
        combine = multiply("result", "result", "integer_base"),
        square = multiply("integer_base", "integer_base", "integer_base"),
    )
}
