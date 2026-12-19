#if !defined(NXRT_GROUP_HIP)
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#else
#pragma clang fp contract(off)
#endif

template <typename Acc, typename T>
__device__ Acc group_load(T value) { return static_cast<Acc>(value); }
template <typename T>
__device__ T group_store(double value) { return static_cast<T>(value); }

#if defined(NXRT_GROUP_HIP)
struct GroupHalf { unsigned short bits; };
struct GroupBfloat { unsigned short bits; };

// Integer rounding avoids a Float32 intermediate and a dependence on vendor half headers.
template <int BIAS, int FRACTION>
__device__ unsigned short group_pack_f64(double value) {
  const auto bits = __builtin_bit_cast(unsigned long long, value);
  const unsigned short sign = static_cast<unsigned short>((bits >> 48) & 0x8000u);
  const unsigned short infinity = static_cast<unsigned short>((2 * BIAS + 1) << FRACTION);
  const auto fraction = bits & ((1ull << 52) - 1);
  const int exponent = static_cast<int>((bits >> 52) & 2047u) - 1023;
  if (exponent == 1024) {
    const unsigned short payload = fraction == 0 ? 0
        : static_cast<unsigned short>((fraction >> (52 - FRACTION)) | (1u << (FRACTION - 1)));
    return sign | infinity | payload;
  }
  if (exponent > BIAS) return sign | infinity;
  if (exponent < -BIAS - FRACTION) return sign;
  const int min_normal = 1 - BIAS;
  const int shift = 52 - FRACTION + (exponent < min_normal ? min_normal - exponent : 0);
  const auto significand = (1ull << 52) | fraction;
  const auto truncated = significand >> shift;
  const auto halfway = 1ull << (shift - 1);
  const auto remainder = significand & ((1ull << shift) - 1);
  const auto rounded = truncated + (remainder > halfway || (remainder == halfway && (truncated & 1u)));
  const auto exponent_base = exponent >= min_normal ? (exponent + BIAS - 1) << FRACTION : 0;
  return sign | static_cast<unsigned short>(exponent_base + rounded);
}

template <typename Acc>
__device__ Acc group_load(GroupHalf value) {
  return static_cast<Acc>(__builtin_bit_cast(_Float16, value.bits));
}
template <typename Acc>
__device__ Acc group_load(GroupBfloat value) {
  return static_cast<Acc>(__builtin_bit_cast(float, static_cast<unsigned int>(value.bits) << 16));
}
template <> __device__ GroupHalf group_store<GroupHalf>(double value) { return {group_pack_f64<15, 10>(value)}; }
template <> __device__ GroupBfloat group_store<GroupBfloat>(double value) { return {group_pack_f64<127, 7>(value)}; }
#else
using GroupHalf = __half;
using GroupBfloat = __nv_bfloat16;
template <typename Acc>
__device__ Acc group_load(__half value) { return static_cast<Acc>(__half2float(value)); }
template <typename Acc>
__device__ Acc group_load(__nv_bfloat16 value) { return static_cast<Acc>(__bfloat162float(value)); }
template <> __device__ __half group_store<__half>(double value) { return __double2half(value); }
template <> __device__ __nv_bfloat16 group_store<__nv_bfloat16>(double value) { return __double2bfloat16(value); }
#endif

template <typename Acc> __device__ Acc group_inv_std(Acc variance);
#if defined(NXRT_GROUP_HIP)
template <> __device__ float group_inv_std(float variance) { return 1.0f / __builtin_sqrtf(variance); }
template <> __device__ double group_inv_std(double variance) { return 1.0 / __builtin_sqrt(variance); }
__device__ float group_sqrt_float(float variance) { return __builtin_sqrtf(variance); }
__device__ double group_mul_double(double x, double y) { return x * y; }
__device__ double group_add_double(double x, double y) { return x + y; }
#else
template <> __device__ float group_inv_std(float variance) { return rsqrtf(variance); }
template <> __device__ double group_inv_std(double variance) { return 1.0 / sqrt(variance); }
__device__ float group_sqrt_float(float variance) { return sqrtf(variance); }
__device__ double group_mul_double(double x, double y) { return __dmul_rn(x, y); }
__device__ double group_add_double(double x, double y) { return __dadd_rn(x, y); }
#endif

template <typename Acc, bool DIVIDE>
__device__ Acc group_scale(Acc variance) {
  return DIVIDE ? static_cast<Acc>(group_sqrt_float(static_cast<float>(variance))) : group_inv_std(variance);
}

template <typename T, typename Acc, bool TYPED_AFFINE>
__device__ T group_affine(Acc value, T scale, T bias) {
  if (TYPED_AFFINE) {
    const double normalized = group_load<double>(group_store<T>(static_cast<double>(value)));
    const T scaled = group_store<T>(group_mul_double(normalized, group_load<double>(scale)));
    return group_store<T>(group_add_double(group_load<double>(scaled), group_load<double>(bias)));
  }
  return group_store<T>(value * group_load<Acc>(scale) + group_load<Acc>(bias));
}

template <int STASH, typename Acc>
__device__ Acc round_group_value(Acc value) {
  if (STASH == 10) return group_load<Acc>(group_store<GroupHalf>(static_cast<double>(value)));
  if (STASH == 16) return group_load<Acc>(group_store<GroupBfloat>(static_cast<double>(value)));
  return value;
}

template <typename Acc, int STASH, typename T>
__device__ Acc load_group_value(T value) {
  // Round Float64 directly to the stash format; a Float32 intermediate can double-round.
  return STASH == 0 ? group_load<Acc>(value)
                    : static_cast<Acc>(round_group_value<STASH>(group_load<double>(value)));
}

template <typename Acc> __device__ Acc add_square(Acc sum, Acc value) {
  return sum + value * value;
}
template <> __device__ double add_square(double sum, double value) {
  return group_add_double(sum, group_mul_double(value, value));
}

// Low-stash statistics follow the schema's rounded E[X^2] - E[X]^2.
// The ordinary FLOAT/DOUBLE path keeps its centered variance reduction.
template <typename T, typename Acc, int STASH, bool TYPED_AFFINE, bool DIVIDE>
__device__ void normalize_group(
    const T* x, const T* scale, const T* bias, T* y,
    unsigned long long group_size, unsigned long long spatial,
    unsigned long long channels_per_group, unsigned long long num_groups,
    int per_channel, float epsilon, Acc* sums, Acc* squares) {
  const unsigned long long flat_group = blockIdx.x;
  const unsigned long long base = flat_group * group_size;
  Acc sum = 0;
  for (unsigned long long offset = threadIdx.x; offset < group_size; offset += blockDim.x) {
    sum += load_group_value<Acc, STASH>(x[base + offset]);
  }
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride != 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sums[threadIdx.x] += sums[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const Acc mean = round_group_value<STASH>(sums[0] / static_cast<Acc>(group_size));
  Acc square = 0;
  for (unsigned long long offset = threadIdx.x; offset < group_size; offset += blockDim.x) {
    const Acc value = load_group_value<Acc, STASH>(x[base + offset]);
    if (STASH == 0) {
      square = add_square(square, value - mean);
    } else {
      square += round_group_value<STASH>(value * value);
    }
  }
  squares[threadIdx.x] = square;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride != 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      squares[threadIdx.x] += squares[threadIdx.x + stride];
    }
    __syncthreads();
  }
  Acc variance = round_group_value<STASH>(squares[0] / static_cast<Acc>(group_size));
  if (STASH != 0) variance = round_group_value<STASH>(variance - round_group_value<STASH>(mean * mean));
  const Acc stabilized = round_group_value<STASH>(variance + round_group_value<STASH>(static_cast<Acc>(epsilon)));
  const Acc scale_norm = round_group_value<STASH>(group_scale<Acc, DIVIDE>(stabilized));
  const unsigned long long group = flat_group % num_groups;
  for (unsigned long long offset = threadIdx.x; offset < group_size; offset += blockDim.x) {
    const unsigned long long channel_in_group = offset / spatial;
    const unsigned long long affine =
        per_channel ? group * channels_per_group + channel_in_group : group;
    const Acc centered = round_group_value<STASH>(load_group_value<Acc, STASH>(x[base + offset]) - mean);
    const Acc value = round_group_value<STASH>(DIVIDE ? centered / scale_norm : centered * scale_norm);
    y[base + offset] = group_affine<T, Acc, TYPED_AFFINE>(value, scale[affine], bias[affine]);
  }
}

#if defined(NXRT_GROUP_HIP)
template <typename T, bool TYPED_FLOAT_AFFINE>
__device__ void dispatch_group_normalization(
    const void* input, const void* scale, const void* bias, void* output,
    unsigned long long group_size, unsigned long long spatial,
    unsigned long long channels_per_group, unsigned long long num_groups,
    int per_channel, float epsilon, int stash, float* scratch32, double* scratch64) {
#define LAUNCH_GROUP(ACC, STASH, AFFINE, DIVIDE, SCRATCH) \
  normalize_group<T, ACC, STASH, AFFINE, DIVIDE>( \
      static_cast<const T*>(input), static_cast<const T*>(scale), \
      static_cast<const T*>(bias), static_cast<T*>(output), \
      group_size, spatial, channels_per_group, num_groups, per_channel, epsilon, SCRATCH, SCRATCH + 256)
  switch (stash) {
    case 1: LAUNCH_GROUP(float, 0, TYPED_FLOAT_AFFINE, TYPED_FLOAT_AFFINE, scratch32); break;
    case 10: LAUNCH_GROUP(float, 10, true, true, scratch32); break;
    case 11: LAUNCH_GROUP(double, 0, true, false, scratch64); break;
    case 16: LAUNCH_GROUP(float, 16, true, true, scratch32); break;
  }
#undef LAUNCH_GROUP
}

extern "C" __global__ void group_normalization(
    const void* input, const void* scale, const void* bias, void* output,
    unsigned long long group_size, unsigned long long spatial,
    unsigned long long channels_per_group, unsigned long long num_groups,
    int per_channel, float epsilon, int storage, int stash) {
  __shared__ float scratch32[512];
  __shared__ double scratch64[512];
#define DISPATCH_GROUP(TYPE, AFFINE) \
  dispatch_group_normalization<TYPE, AFFINE>(input, scale, bias, output, group_size, spatial, \
      channels_per_group, num_groups, per_channel, epsilon, stash, scratch32, scratch64)
  switch (storage) {
    case 1: DISPATCH_GROUP(float, false); break;
    case 10: DISPATCH_GROUP(GroupHalf, true); break;
    case 11: DISPATCH_GROUP(double, true); break;
    case 16: DISPATCH_GROUP(GroupBfloat, true); break;
  }
#undef DISPATCH_GROUP
}
#else
#define DEFINE_NORMALIZE_GROUP(TYPE, ACC, STASH, TYPED_AFFINE, DIVIDE, SUFFIX) \
extern "C" __global__ void normalize_group_##SUFFIX( \
    const TYPE* x, const TYPE* scale, const TYPE* bias, TYPE* y, \
    unsigned long long group_size, unsigned long long spatial, \
    unsigned long long channels_per_group, unsigned long long num_groups, \
    int per_channel, float epsilon) { \
  __shared__ ACC sums[256]; \
  __shared__ ACC squares[256]; \
  normalize_group<TYPE, ACC, STASH, TYPED_AFFINE, DIVIDE>( \
      x, scale, bias, y, group_size, spatial, channels_per_group, num_groups, per_channel, epsilon, sums, squares); \
}

DEFINE_NORMALIZE_GROUP(float, float, 0, false, false, f32)
DEFINE_NORMALIZE_GROUP(__half, float, 0, false, false, f16)
DEFINE_NORMALIZE_GROUP(__nv_bfloat16, float, 0, false, false, bf16)
DEFINE_NORMALIZE_GROUP(double, double, 0, true, false, f64)
DEFINE_NORMALIZE_GROUP(__half, float, 0, true, true, f16_float_stash)
DEFINE_NORMALIZE_GROUP(__nv_bfloat16, float, 0, true, true, bf16_float_stash)
DEFINE_NORMALIZE_GROUP(double, float, 0, true, true, f64_float_stash)

#define DEFINE_EXTRA_STASHES(TYPE, SUFFIX) \
  DEFINE_NORMALIZE_GROUP(TYPE, float, 10, true, true, SUFFIX##_f16_stash) \
  DEFINE_NORMALIZE_GROUP(TYPE, float, 16, true, true, SUFFIX##_bf16_stash)

DEFINE_EXTRA_STASHES(float, f32)
DEFINE_EXTRA_STASHES(__half, f16)
DEFINE_EXTRA_STASHES(__nv_bfloat16, bf16)
DEFINE_EXTRA_STASHES(double, f64)
DEFINE_NORMALIZE_GROUP(float, double, 0, true, false, f32_double_stash)
DEFINE_NORMALIZE_GROUP(__half, double, 0, true, false, f16_double_stash)
DEFINE_NORMALIZE_GROUP(__nv_bfloat16, double, 0, true, false, bf16_double_stash)
#endif
