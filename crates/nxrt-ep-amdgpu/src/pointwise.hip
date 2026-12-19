struct Broadcast {
  unsigned long long dims[NXRT_POINTWISE_MAX_RANK];
  unsigned long long left[NXRT_POINTWISE_MAX_RANK];
  unsigned long long right[NXRT_POINTWISE_MAX_RANK];
  unsigned long long rank;
};

extern "C" __global__ void pointwise(
    const void* input, const void* rhs, void* output, unsigned long long count,
    unsigned int kind, Broadcast layout) {
  for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < count; i += (unsigned long long)gridDim.x * blockDim.x) {
    if (kind == NXRT_DENSE_ADD_F32) {
      static_cast<float*>(output)[i] =
          static_cast<const float*>(input)[i] + static_cast<const float*>(rhs)[i];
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
    auto remaining = i;
    unsigned long long a = 0, b = 0;
    for (auto d = layout.rank; d > 0; --d) {
      const auto axis = d - 1;
      const auto coordinate = remaining % layout.dims[axis];
      remaining /= layout.dims[axis];
      a += coordinate * layout.left[axis];
      b += coordinate * layout.right[axis];
    }
    if (kind == NXRT_ADD_F64 || kind == NXRT_DIV_F64) {
      const double x = static_cast<const double*>(input)[a];
      const double y = static_cast<const double*>(rhs)[b];
      static_cast<double*>(output)[i] = kind == NXRT_ADD_F64 ? x + y : x / y;
    } else {
      const float x = static_cast<const float*>(input)[a];
      const float y = static_cast<const float*>(rhs)[b];
      static_cast<float*>(output)[i] = kind == NXRT_ADD_F32 ? x + y : x / y;
    }
  }
}
