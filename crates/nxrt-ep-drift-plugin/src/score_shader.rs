use nxrt_ep_ops::score_transform::PROBIT_SHADER;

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
