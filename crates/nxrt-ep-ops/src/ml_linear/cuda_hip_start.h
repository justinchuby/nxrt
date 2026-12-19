#define NXRT_SCORE_VALUE double
#define NXRT_SCORE_DOUBLE
#define NXRT_SCORE_NAN __longlong_as_double(0x7ff8000000000000ll)
#define NXRT_SCORE_INF __longlong_as_double(0x7ff0000000000000ll)
#define NXRT_SCORE_ISNAN(x) \
  (((unsigned long long)__double_as_longlong(x) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull)
#define NXRT_SCORE_LOG(x) log(x)
#define NXRT_SCORE_SQRT(x) sqrt(x)
#define NXRT_SCORE_EXP(x) exp(x)
#define NXRT_SCORE_DEVICE __device__ __forceinline__
