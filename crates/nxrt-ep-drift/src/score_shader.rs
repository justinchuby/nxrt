use nxrt_ep_api::Result;
use nxrt_ep_ops::score_transform::{PROBIT_SHADER, SOFTMAX_ZERO_EPSILON};

use super::region::builder::{Builder, ReductionPrimitive as Reduce, Value};

pub(crate) mod wide;

pub(super) fn probit_header() -> String {
    format!(
        r#"
#define NXRT_SCORE_VALUE float
#define NXRT_SCORE_ISNAN(value) ((ucl::Reinterpret<float, uint>(value) & 0x7fffffffu) > 0x7f800000u)
#define NXRT_SCORE_INF ucl::Reinterpret<uint, float>(0x7f800000u)
#define NXRT_SCORE_NAN ucl::Reinterpret<uint, float>(0x7fc00000u)
#define NXRT_SCORE_LOG(value) log(value)
#define NXRT_SCORE_SQRT(value) sqrt(value)
{PROBIT_SHADER}
"#
    )
}

pub(super) const PROBIT_CLEANUP: &str = r#"
#undef NXRT_PROBIT
#undef NXRT_PROBIT_A
#undef NXRT_PROBIT_PI
#undef NXRT_SCORE_VALUE
#undef NXRT_SCORE_ISNAN
#undef NXRT_SCORE_INF
#undef NXRT_SCORE_NAN
#undef NXRT_SCORE_LOG
#undef NXRT_SCORE_SQRT
"#;

pub(super) fn softmax_zero(builder: &mut Builder<'_>, scores: Value) -> Result<Value> {
    let active = format!("!(fabs(value[lane]) <= {SOFTMAX_ZERO_EPSILON:e}f)");
    // Keep masked lanes finite for Drift's max reduction; they never enter the sum.
    let masked = row_shader(
        builder,
        scores,
        None,
        &format!("result[lane] = {active} ? value[lane] : -3.402823466e+38f;"),
    )?;
    let maximum = builder.reduce(masked, Reduce::Maximum, 8)?;
    let exp = row_shader(
        builder,
        scores,
        Some((c"stat", maximum)),
        &format!("result[lane] = {active} ? exp(value[lane] - stat) : 0.0f;"),
    )?;
    let sum = builder.reduce(exp, Reduce::Sum, 8)?;
    row_shader(
        builder,
        exp,
        Some((c"stat", sum)),
        "result[lane] = stat == 0.0f ? ucl::Reinterpret<uint, float>(0x7fc00000u) : value[lane] / stat;",
    )
}

pub(super) fn row_shader(
    builder: &mut Builder<'_>,
    data: Value,
    stat: Option<(&'static std::ffi::CStr, Value)>,
    expression: &str,
) -> Result<Value> {
    let mut inputs = vec![(c"data", data)];
    let mut shader = String::from(TRANSFORM_START);
    if let Some(stat) = stat {
        inputs.push(stat);
        shader.push_str("float stat = args.stat.Read(row, 0, 0).x;\n");
    }
    shader.push_str("for (int lane = 0; lane < 4; ++lane) {\n");
    shader.push_str(expression);
    shader.push_str("\n}\nargs.output.Write(result, row, 0, s);\n}\n");
    builder.named_shader(inputs, data.shape(), &shader)
}

const TRANSFORM_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int s = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || s >= args.output.Slices()) return;
  float4 value = args.data.Read(row, 0, s);
  float4 result = ucl::Init<float4>(0.0f);
"#;
