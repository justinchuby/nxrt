// Same approximation as score_transform::probit, with the backend's scalar
// precision, math functions, and nonfinite literals.
#ifdef NXRT_SCORE_DOUBLE
#define NXRT_PROBIT_A 0.147
#define NXRT_PROBIT_PI 3.141592653589793
#else
#define NXRT_PROBIT_A 0.147f
#define NXRT_PROBIT_PI 3.141592653589793f
#endif
#define NXRT_PROBIT(input, output) do { \
  const NXRT_SCORE_VALUE p = (input); \
  if (NXRT_SCORE_ISNAN(p) || p < 0.0f || p > 1.0f) { \
    (output) = NXRT_SCORE_NAN; \
  } else if (p == 0.0f) { \
    (output) = -NXRT_SCORE_INF; \
  } else if (p == 1.0f) { \
    (output) = NXRT_SCORE_INF; \
  } else { \
    const NXRT_SCORE_VALUE z = 2.0f * p - 1.0f; \
    const NXRT_SCORE_VALUE zz = z * z; \
    const NXRT_SCORE_VALUE logarithm = zz < 0.0001f ? -zz * (1.0f + 0.5f * zz) \
      : zz < 0.25f ? NXRT_SCORE_LOG(1.0f - zz) : NXRT_SCORE_LOG(4.0f * p * (1.0f - p)); \
    const NXRT_SCORE_VALUE v = 2.0f / (NXRT_PROBIT_PI * NXRT_PROBIT_A) + 0.5f * logarithm; \
    const NXRT_SCORE_VALUE offset = -logarithm / NXRT_PROBIT_A; \
    const NXRT_SCORE_VALUE root = NXRT_SCORE_SQRT(v * v + offset); \
    const NXRT_SCORE_VALUE square = v >= 0.0f ? offset / (root + v) : root - v; \
    const NXRT_SCORE_VALUE quantile = NXRT_SCORE_SQRT(2.0f * square); \
    (output) = z < 0.0f ? -quantile : quantile; \
  } \
} while (false)
