__device__ double nxrt_linear_score(
    const void* input, const float* weights, unsigned long long row,
    unsigned long long target, unsigned long long features,
    unsigned long long targets, unsigned int dtype, bool preserve_double) {
  const auto dst_weights = target * features;
  const auto src = row * features;
  const float bias = weights[targets * features + target];
  if (dtype == 11 && preserve_double) { // DOUBLE regression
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
        : dtype == 11 ? (float)((const double*)input)[index]
        : dtype == 7 ? (float)((const long long*)input)[index]
        : (float)((const int*)input)[index];
    sum += value * weights[dst_weights + i];
  }
  return (double)(sum + bias);
}

__device__ double nxrt_linear_post(double score, unsigned int transform) {
  if (transform == 1u) {
    const double e = exp(-fabs(score));
    score = (score >= 0.0 ? 1.0 : e) / (1.0 + e);
  } else if (transform == 4u) {
    NXRT_PROBIT(score, score);
  }
  return score;
}

extern "C" __global__ void ml_linear(
    const void* input, float* output, const float* weights,
    long long* label_output, const long long* labels,
    unsigned long long rows, unsigned long long features, unsigned long long scored,
    unsigned long long columns, unsigned int dtype, unsigned int transform) {
  const bool classify = label_output != nullptr;
  const bool normalize = transform == 2u || transform == 3u;
  const auto stride = (unsigned long long)gridDim.x * blockDim.x;
  const auto start = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (classify && scored == 1) {
    for (auto row = start; row < rows; row += stride) {
      const auto margin = nxrt_linear_score(input, weights, row, 0, features, 1, dtype, false);
      label_output[row] = labels[margin > 0.0 ? 1 : 0];
      // The legacy binary schema expands a single margin after choosing the label.
      output[row * columns] = transform == 1u ? (float)nxrt_linear_post(-margin, transform) : (float)(1.0 - margin);
      output[row * columns + 1] = transform == 1u ? (float)nxrt_linear_post(margin, transform) : (float)margin;
    }
    return;
  }
  if (!classify && !normalize) {
    const auto lanes = rows * scored;
    for (auto i = start; i < lanes; i += stride) {
      const auto score = nxrt_linear_score(input, weights, i / scored, i % scored, features, scored, dtype, true);
      output[i] = (float)nxrt_linear_post(score, transform);
    }
    return;
  }
  extern __shared__ double scores[];
  const bool zero_mask = transform == 3u;
  const double cutoff = !classify && dtype == 11 ? 1.0e-7 : (double)1.0e-7f;
  for (auto row = (unsigned long long)blockIdx.x; row < rows; row += gridDim.x) {
    auto* out = output + row * columns;
    for (auto target = (unsigned long long)threadIdx.x; target < scored; target += blockDim.x) {
      const auto score = nxrt_linear_score(input, weights, row, target, features, scored, dtype, !classify);
      if (normalize) scores[target] = score;
      else out[target] = (float)score;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      if (classify) {
        unsigned long long winner = 0;
        double best = normalize ? scores[0] : (double)out[0];
        for (unsigned long long target = 1; target < scored; ++target) {
          const auto score = normalize ? scores[target] : (double)out[target];
          if (score > best) { best = score; winner = target; }
        }
        label_output[row] = labels[winner];
      }
      if (normalize) {
        double maximum = -NXRT_SCORE_INF;
        for (unsigned long long target = 0; target < scored; ++target) {
          const auto score = scores[target];
          const bool masked = zero_mask && score >= -cutoff && score <= cutoff;
          if (!masked && score > maximum) maximum = score;
        }
        nxrt_score_softmax(scores, scored, maximum, zero_mask, cutoff);
      }
    }
    __syncthreads();
    for (auto target = (unsigned long long)threadIdx.x; target < scored; target += blockDim.x) {
      if (normalize) out[target] = (float)scores[target];
      else if (transform != 0u) out[target] = (float)nxrt_linear_post(out[target], transform);
    }
    __syncthreads();
  }
}
