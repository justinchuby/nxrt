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
    const float value = nxrt_ml_input<float>(input, src + i, dtype);
    sum += value * weights[dst_weights + i];
  }
  return (double)(sum + bias);
}

__device__ double nxrt_projection_score(
    const void* input, const float* weights, unsigned long long row,
    unsigned long long target, unsigned long long features, unsigned long long scored,
    unsigned long long supports, unsigned int dtype, unsigned int kernel_kind,
    bool preserve_double) {
  if (supports == 0) {
    return nxrt_linear_score(input, weights, row, target, features, scored, dtype, preserve_double);
  }
  return dtype == 11
      ? nxrt_svm_margin<double>(input, weights, row, features, supports, dtype, kernel_kind)
      : nxrt_svm_margin<float>(input, weights, row, features, supports, dtype, kernel_kind);
}

__device__ double nxrt_linear_post(double score, unsigned int transform) {
  if (transform == 1u) {
    const double e = exp(-fabs(score));
    score = (score >= 0.0 ? 1.0 : e) / (1.0 + e);
  } else if (transform == 4u) {
    NXRT_PROBIT(score, score);
  } else if (transform == 5u) { // One-class SVM bypasses the ONNX post-transform.
    score = score > 0.0 ? 1.0 : -1.0;
  }
  return score;
}

extern "C" __global__ void ml_linear(
    const void* input, float* output, const float* weights,
    long long* label_output, const long long* labels,
    unsigned long long rows, unsigned long long features, unsigned long long scored,
    unsigned long long columns, unsigned long long supports, unsigned int dtype,
    unsigned int transform, unsigned int kernel_kind) {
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
      const auto score = nxrt_projection_score(
          input, weights, i / scored, i % scored, features, scored, supports, dtype, kernel_kind, true);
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
      const auto score = nxrt_projection_score(
          input, weights, row, target, features, scored, supports, dtype, kernel_kind, !classify);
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
