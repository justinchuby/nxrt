using uint = unsigned int;
#define NXRT_TREE_FP64
#define NXRT_TREE_WORD(i) (program[(i)])
#define NXRT_TREE_FEATURE(i) NXRT_TREE_LOAD(sample[(i)])

#ifdef NXRT_TREE_HALF
__device__ __forceinline__ double nxrt_tree_load_half(unsigned short value) {
  const uint sign = (static_cast<uint>(value) & 0x8000u) << 16u;
  const uint exp16 = (value >> 10u) & 31u;
  uint fraction = value & 1023u;
  uint exp32 = 0u;
  if (exp16 != 0u) {
    exp32 = exp16 == 31u ? 255u : exp16 + 112u;
  } else if (fraction != 0u) {
    exp32 = 113u;
    while ((fraction & 1024u) == 0u) {
      fraction <<= 1u;
      --exp32;
    }
    fraction &= 1023u;
  }
  return static_cast<double>(__uint_as_float(sign | (exp32 << 23u) | (fraction << 13u)));
}

#define NXRT_TREE_STORAGE unsigned short
#define NXRT_TREE_LOAD(x) nxrt_tree_load_half(x)
#define NXRT_TREE_STORE(x) nxrt_pack_f64<15, 10>(x)
#define NXRT_TREE_ROUND(x) NXRT_TREE_LOAD(NXRT_TREE_STORE(x))
#define NXRT_TREE_ADD(a, b) ((a) = NXRT_TREE_ROUND((a) + (b)))
#define NXRT_TREE_VALUE double
#define NXRT_TREE_REAL(lo, hi) static_cast<double>(__uint_as_float(lo))
#define NXRT_TREE_NAN(x) \
  (((unsigned long long)__double_as_longlong(x) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull)
#define NXRT_TREE_MAX 65504.0
#define NXRT_TREE_NEG_INF static_cast<double>(__uint_as_float(0xff800000u))
#define NXRT_TREE_REAL_WORDS 1u
#define NXRT_TREE_EXP(x) exp(x)
#define NXRT_SCORE_DOUBLE
#define NXRT_SCORE_NAN static_cast<double>(__uint_as_float(0x7fc00000u))
#define NXRT_SCORE_LOG(x) log(x)
#define NXRT_SCORE_SQRT(x) sqrt(x)
#define NXRT_TREE_ZERO_EPS static_cast<double>(1.0e-7f)
#elif defined(NXRT_TREE_DOUBLE)
#define NXRT_TREE_VALUE double
#define NXRT_TREE_REAL(lo, hi) \
  __longlong_as_double((long long)(((unsigned long long)(hi) << 32u) | (lo)))
#define NXRT_TREE_NAN(x) \
  (((unsigned long long)__double_as_longlong(x) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull)
#define NXRT_TREE_MAX 1.7976931348623157e308
#define NXRT_TREE_NEG_INF NXRT_TREE_REAL(0u, 0xfff00000u)
#define NXRT_TREE_REAL_WORDS 2u
#define NXRT_TREE_EXP(x) exp(x)
#define NXRT_SCORE_DOUBLE
#define NXRT_SCORE_NAN NXRT_TREE_REAL(0u, 0x7ff80000u)
#define NXRT_SCORE_LOG(x) log(x)
#define NXRT_SCORE_SQRT(x) sqrt(x)
#define NXRT_TREE_ZERO_EPS 1.0e-7
#else
#define NXRT_TREE_VALUE float
#define NXRT_TREE_REAL(lo, hi) __uint_as_float(lo)
#define NXRT_TREE_NAN(x) ((__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u)
#define NXRT_TREE_MAX 3.402823466e+38f
#define NXRT_TREE_NEG_INF __uint_as_float(0xff800000u)
#define NXRT_TREE_REAL_WORDS 1u
#define NXRT_TREE_EXP(x) expf(x)
#define NXRT_SCORE_NAN __uint_as_float(0x7fc00000u)
#define NXRT_SCORE_LOG(x) logf(x)
#define NXRT_SCORE_SQRT(x) sqrtf(x)
#define NXRT_TREE_ZERO_EPS 1.0e-7f
#endif
#ifndef NXRT_TREE_STORAGE
#define NXRT_TREE_STORAGE NXRT_TREE_VALUE
#define NXRT_TREE_LOAD(x) (x)
#define NXRT_TREE_STORE(x) (x)
#define NXRT_TREE_ROUND(x) static_cast<NXRT_TREE_VALUE>(x)
#endif
#define NXRT_SCORE_VALUE NXRT_TREE_VALUE
#define NXRT_SCORE_ISNAN(x) NXRT_TREE_NAN(x)
#define NXRT_SCORE_INF (-NXRT_TREE_NEG_INF)
#define NXRT_SCORE_DEVICE __device__ __forceinline__
#define NXRT_SCORE_EXP(x) NXRT_TREE_EXP(x)

__device__ __forceinline__ NXRT_TREE_VALUE nxrt_tree_score(
    const NXRT_TREE_STORAGE* sample, const uint* program, unsigned long long target) {
