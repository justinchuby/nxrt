__device__ double nxrt_regression_score(
    const void* input, const float* weights, unsigned long long row,
    unsigned long long target, unsigned long long features,
    unsigned long long targets, unsigned int dtype) {
  const auto dst_weights = target * features;
  const auto src = row * features;
  const float bias = weights[targets * features + target];
  if (dtype == 11) { // DOUBLE
    double sum = 0.0;
    for (unsigned long long i = 0; i < features; ++i) {
      sum += ((const double*)input)[src + i] * (double)weights[dst_weights + i];
    }
    return sum + (double)bias;
  }
  float sum = 0.0f;
  for (unsigned long long i = 0; i < features; ++i) {
    const auto index = src + i;
    const float value = dtype == 1 ? ((const float*)input)[index]
        : dtype == 7 ? (float)((const long long*)input)[index]
        : (float)((const int*)input)[index];
    sum += value * weights[dst_weights + i];
  }
  return (double)(sum + bias);
}

extern "C" __global__ void ml_linear_regressor(
    const void* input, float* output, const float* weights,
    unsigned long long rows, unsigned long long features, unsigned long long targets,
    unsigned int dtype, unsigned int transform) {
  if (transform != 2u && transform != 3u) {
    const auto lanes = rows * targets;
    for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < lanes; i += (unsigned long long)gridDim.x * blockDim.x) {
      double score = nxrt_regression_score(input, weights, i / targets, i % targets, features, targets, dtype);
      if (transform == 1u) {
        const double e = exp(-fabs(score));
        score = (score >= 0.0 ? 1.0 : e) / (1.0 + e);
      } else if (transform == 4u) {
        NXRT_PROBIT(score, score);
      }
      output[i] = (float)score;
    }
    return;
  }
  extern __shared__ double scores[];
  const bool zero_mask = transform == 3u;
  const double cutoff = dtype == 11 ? 1.0e-7 : (double)1.0e-7f;
  for (auto row = (unsigned long long)blockIdx.x; row < rows; row += gridDim.x) {
    for (auto target = (unsigned long long)threadIdx.x; target < targets; target += blockDim.x) {
      scores[target] = nxrt_regression_score(input, weights, row, target, features, targets, dtype);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      double maximum = -NXRT_SCORE_INF;
      for (unsigned long long target = 0; target < targets; ++target) {
        const auto score = scores[target];
        const bool masked = zero_mask && score >= -cutoff && score <= cutoff;
        if (!masked && score > maximum) maximum = score;
      }
      nxrt_score_softmax(scores, targets, maximum, zero_mask, cutoff);
    }
    __syncthreads();
    for (auto target = (unsigned long long)threadIdx.x; target < targets; target += blockDim.x) {
      output[row * targets + target] = (float)scores[target];
    }
    __syncthreads();
  }
}
