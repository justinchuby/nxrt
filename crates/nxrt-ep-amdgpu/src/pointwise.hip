struct Broadcast {
  unsigned long long dims[NXRT_POINTWISE_MAX_RANK];
  unsigned long long strides[NXRT_POINTWISE_MAX_INPUTS][NXRT_POINTWISE_MAX_RANK];
  unsigned long long rank;
};

__device__ static float absolute(float x) { return __builtin_fabsf(x); }
__device__ static double absolute(double x) { return __builtin_fabs(x); }

#ifdef NXRT_POINTWISE_DEVICE_MATH
extern "C" __device__ float __ocml_exp_f32(float);
extern "C" __device__ double __ocml_exp_f64(double);
extern "C" __device__ float __ocml_log_f32(float);
extern "C" __device__ double __ocml_log_f64(double);
extern "C" __device__ float __ocml_sqrt_f32(float);
extern "C" __device__ double __ocml_sqrt_f64(double);

__device__ static float exponential(float x) { return __ocml_exp_f32(x); }
__device__ static double exponential(double x) { return __ocml_exp_f64(x); }

template <typename T>
__device__ static T sigmoid(T x) {
  const T e = exponential(-absolute(x));
  return x < 0 ? e / (T(1) + e) : T(1) / (T(1) + e);
}

extern "C" __global__ void pointwise_math(
    const void* input, const void*, const void*, void* output, unsigned long long count,
    unsigned int kind, Broadcast) {
  for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < count; i += (unsigned long long)gridDim.x * blockDim.x) {
    if (kind == NXRT_SIGMOID_F32 || kind == NXRT_LOG_F32 || kind == NXRT_SQRT_F32) {
      const float x = static_cast<const float*>(input)[i];
      static_cast<float*>(output)[i] = kind == NXRT_SIGMOID_F32 ? sigmoid(x)
                                    : kind == NXRT_LOG_F32 ? __ocml_log_f32(x)
                                    : __ocml_sqrt_f32(x);
    } else if (kind == NXRT_SIGMOID_F64 || kind == NXRT_LOG_F64 || kind == NXRT_SQRT_F64) {
      const double x = static_cast<const double*>(input)[i];
      static_cast<double*>(output)[i] = kind == NXRT_SIGMOID_F64 ? sigmoid(x)
                                     : kind == NXRT_LOG_F64 ? __ocml_log_f64(x)
                                     : __ocml_sqrt_f64(x);
    }
  }
}
#else

template <typename T>
__device__ static void select(
    const void* condition, const void* yes, const void* no, void* output,
    unsigned long long i, const unsigned long long* offset) {
  static_cast<T*>(output)[i] = static_cast<const unsigned char*>(condition)[offset[0]]
      ? static_cast<const T*>(yes)[offset[1]] : static_cast<const T*>(no)[offset[2]];
}

extern "C" __global__ void pointwise(
    const void* input, const void* rhs, const void* third, void* output, unsigned long long count,
    unsigned int kind, Broadcast layout) {
  for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < count; i += (unsigned long long)gridDim.x * blockDim.x) {
    if (kind == NXRT_DENSE_ADD_F32) {
      static_cast<float*>(output)[i] =
          static_cast<const float*>(input)[i] + static_cast<const float*>(rhs)[i];
      continue;
    }
    if (kind == NXRT_ADD_F32_LEFT_VECTOR || kind == NXRT_ADD_F32_RIGHT_VECTOR) {
      const auto column = i % layout.dims[0];
      const bool vector_on_left = kind == NXRT_ADD_F32_LEFT_VECTOR;
      static_cast<float*>(output)[i] = static_cast<const float*>(input)[vector_on_left ? column : i]
          + static_cast<const float*>(rhs)[vector_on_left ? i : column];
      continue;
    }
    if (kind == NXRT_CAST_F64) {
      static_cast<float*>(output)[i] = static_cast<float>(static_cast<const double*>(input)[i]);
      continue;
    }
    if (kind == NXRT_CAST_I32) {
      static_cast<float*>(output)[i] = static_cast<float>(static_cast<const int*>(input)[i]);
      continue;
    }
    if (kind == NXRT_CAST_I64) {
      static_cast<float*>(output)[i] = static_cast<float>(static_cast<const long long*>(input)[i]);
      continue;
    }
    if (kind == NXRT_CAST_F32_TO_F16) {
      static_cast<_Float16*>(output)[i] = static_cast<_Float16>(static_cast<const float*>(input)[i]);
      continue;
    }
    if (kind == NXRT_CAST_F16_TO_F32) {
      static_cast<float*>(output)[i] = static_cast<float>(static_cast<const _Float16*>(input)[i]);
      continue;
    }
    if (kind == NXRT_ABS_F32) {
      static_cast<float*>(output)[i] = absolute(static_cast<const float*>(input)[i]);
      continue;
    }
    if (kind == NXRT_ABS_F64) {
      static_cast<double*>(output)[i] = absolute(static_cast<const double*>(input)[i]);
      continue;
    }
    auto remaining = i;
    unsigned long long offset[NXRT_POINTWISE_MAX_INPUTS] = {};
    const bool ternary = kind == NXRT_WHERE_F32 || kind == NXRT_WHERE_F64;
    for (auto d = layout.rank; d > 0; --d) {
      const auto axis = d - 1;
      const auto coordinate = remaining % layout.dims[axis];
      remaining /= layout.dims[axis];
      offset[0] += coordinate * layout.strides[0][axis];
      offset[1] += coordinate * layout.strides[1][axis];
      if (ternary) offset[2] += coordinate * layout.strides[2][axis];
    }
    if (kind == NXRT_WHERE_F32) {
      select<float>(input, rhs, third, output, i, offset);
    } else if (kind == NXRT_WHERE_F64) {
      select<double>(input, rhs, third, output, i, offset);
    } else if (kind == NXRT_ADD_F64 || kind == NXRT_DIV_F64 || kind == NXRT_SUB_F64 ||
               kind == NXRT_LESS_F64 || kind == NXRT_MUL_F64 || kind == NXRT_EQUAL_F64) {
      const double x = static_cast<const double*>(input)[offset[0]];
      const double y = static_cast<const double*>(rhs)[offset[1]];
      if (kind == NXRT_LESS_F64 || kind == NXRT_EQUAL_F64) {
        static_cast<unsigned char*>(output)[i] = kind == NXRT_LESS_F64 ? x < y : x == y;
      } else {
        static_cast<double*>(output)[i] = kind == NXRT_ADD_F64 ? x + y
                                        : kind == NXRT_SUB_F64 ? x - y
                                        : kind == NXRT_MUL_F64 ? x * y : x / y;
      }
    } else {
      const float x = static_cast<const float*>(input)[offset[0]];
      const float y = static_cast<const float*>(rhs)[offset[1]];
      if (kind == NXRT_LESS_F32 || kind == NXRT_EQUAL_F32) {
        static_cast<unsigned char*>(output)[i] = kind == NXRT_LESS_F32 ? x < y : x == y;
      } else {
        static_cast<float*>(output)[i] = kind == NXRT_ADD_F32 ? x + y
                                      : kind == NXRT_SUB_F32 ? x - y
                                      : kind == NXRT_MUL_F32 ? x * y : x / y;
      }
    }
  }
}
#endif
