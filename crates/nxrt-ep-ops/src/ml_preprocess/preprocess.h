using u64 = unsigned long long;
using u32 = unsigned int;
// ONNX tensor element types, passed only after the binding has been validated.
constexpr u32 F32 = 1u, I32 = 6u, I64 = 7u, F64 = 11u;

template <typename T>
__device__ T feature(const void* input, u64 i, u32 dtype) {
  if (dtype == F64) return (T)static_cast<const double*>(input)[i];
  if (dtype == I64) return (T)static_cast<const long long*>(input)[i];
  if (dtype == I32) return (T)static_cast<const int*>(input)[i];
  return (T)static_cast<const float*>(input)[i];
}

__device__ bool nan_bits(float x) { return (__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u; }
__device__ bool nan_bits(double x) { return ((u64)__double_as_longlong(x) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull; }
__device__ float root(float x) { return sqrtf(x); }
__device__ double root(double x) { return sqrt(x); }

template <typename T>
__device__ void normalize(
    const void* input, float* output, u64 row, u64 width, u64 mode, u32 dtype) {
  const u64 start = row * width;
  T norm = mode == 1u ? feature<T>(input, start, dtype) : (T)0;
  for (u64 j = 0; j < width; ++j) {
    const T x = feature<T>(input, start + j, dtype);
    if (mode == 1u) {
      if (x > norm || nan_bits(x)) norm = x;
    } else if (mode == 2u) {
      norm += x < (T)0 ? -x : x;
    } else {
      // Round the square in the input's compute precision before summing.
      volatile T square = x * x;
      norm += square;
    }
  }
  if (mode == 3u) norm = root(norm);
  for (u64 j = 0; j < width; ++j) {
    const T x = feature<T>(input, start + j, dtype);
    output[start + j] = (float)(norm == (T)0 ? x : x / norm);
  }
}

template <typename U>
__device__ bool missing_float(U value, U sentinel, U magnitude_mask, U inf) {
  const U magnitude = sentinel & magnitude_mask;
  if (magnitude == 0) return (value & magnitude_mask) == 0;
  if (magnitude > inf) return (value & magnitude_mask) > inf;
  return value == sentinel;
}

extern "C" __global__ void ml_preprocess(
    const void* input, void* output, const u64* args, u64 n, u64 width, u32 dtype) {
  const u64 start = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  const u64 stride = (u64)gridDim.x * blockDim.x;
  const u64 mode = args[0];
  if (mode >= 1u && mode <= 3u) {
    for (u64 row = start; row < n / width; row += stride) {
      if (dtype == F64) normalize<double>(input, static_cast<float*>(output), row, width, mode, dtype);
      else normalize<float>(input, static_cast<float*>(output), row, width, mode, dtype);
    }
    return;
  }
  for (u64 i = start; i < n; i += stride) {
    if (mode == 0u) {
      const float threshold = __uint_as_float((u32)args[1]);
      if (dtype == F64) {
        static_cast<double*>(output)[i] = static_cast<const double*>(input)[i] > (double)threshold;
      } else if (dtype == F32) {
        static_cast<float*>(output)[i] = static_cast<const float*>(input)[i] > threshold;
      } else {
        const u64 bound_mode = args[dtype == I64 ? 4 : 2];
        const long long bound = (long long)args[dtype == I64 ? 5 : 3];
        const bool set = bound_mode == 1u || (bound_mode == 0u && feature<long long>(input, i, dtype) > bound);
        if (dtype == I64) static_cast<long long*>(output)[i] = set;
        else static_cast<int*>(output)[i] = set;
      }
    } else if (mode == 4u) {
      const u64 column = i % width;
      const float offset = __uint_as_float((u32)args[3u + column % args[1]]);
      const float scale = __uint_as_float((u32)args[3u + args[1] + column % args[2]]);
      static_cast<float*>(output)[i] = dtype == F64
          ? (float)((feature<double>(input, i, dtype) - (double)offset) * (double)scale)
          : (feature<float>(input, i, dtype) - offset) * scale;
    } else {
      const u64 replacement = args[3u + (i % width) % args[2]];
      if (dtype == F64 || dtype == I64) {
        const u64 value = static_cast<const u64*>(input)[i];
        const u64 sentinel = dtype == F64
            ? (u64)__double_as_longlong((double)__uint_as_float((u32)args[1]))
            : args[1];
        const bool replace = dtype == F64
            ? missing_float(value, sentinel, 0x7fffffffffffffffull, 0x7ff0000000000000ull)
            : value == sentinel;
        const u64 bits = dtype == F64
            ? (u64)__double_as_longlong((double)__uint_as_float((u32)replacement))
            : replacement;
        static_cast<u64*>(output)[i] = replace ? bits : value;
      } else {
        const u32 value = static_cast<const u32*>(input)[i];
        const u32 sentinel = (u32)args[1];
        const bool replace = dtype == F32
            ? missing_float(value, sentinel, 0x7fffffffu, 0x7f800000u)
            : value == sentinel;
        static_cast<u32*>(output)[i] = replace ? (u32)replacement : value;
      }
    }
  }
}
