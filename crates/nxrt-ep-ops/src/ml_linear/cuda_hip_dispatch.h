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

__device__ void nxrt_linear_normalize(double* scores, unsigned long long count, bool zero_mask, double cutoff) {
  double maximum = -NXRT_SCORE_INF;
  for (auto target = 0ull; target < count; ++target) {
    const auto score = scores[target];
    const bool masked = zero_mask && score >= -cutoff && score <= cutoff;
    if (!masked && score > maximum) maximum = score;
  }
  nxrt_score_softmax(scores, count, maximum, zero_mask, cutoff);
}

__device__ void nxrt_svm_classify(
    const void* input, float* output, const float* weights, long long* label_output,
    const long long* labels, unsigned long long rows, unsigned long long features,
    unsigned long long columns, unsigned long long supports, unsigned long long classes,
    unsigned int dtype, unsigned int transform, unsigned int kernel_kind,
    bool calibrated, double* raw) {
  const auto pairs = classes * (classes - 1) / 2;
  const auto raw_count = pairs > classes ? pairs : classes;
  auto* responses = (float*)(raw + raw_count);
  auto* votes = (unsigned int*)(responses + supports);
  auto* q = (float*)(votes + classes);
  const auto* rho = weights + (classes - 1) * supports;
  const auto* vectors = rho + pairs;
  const auto* ranges = (const unsigned int*)(vectors + supports * features);
  const auto* parameters = (const float*)(ranges + classes + 1);
  const auto* calibration = parameters + 3;
  for (auto row = (unsigned long long)blockIdx.x; row < rows; row += gridDim.x) {
    for (auto k = (unsigned long long)threadIdx.x; k < supports; k += blockDim.x) {
      responses[k] = nxrt_svm_response<float>(
          input, vectors + k * features, row * features, features, dtype, kernel_kind, parameters);
    }
    __syncthreads();
    for (auto first = (unsigned long long)threadIdx.x; first + 1 < classes; first += blockDim.x) {
      auto pair = first * (2 * classes - first - 1) / 2;
      for (auto second = first + 1; second < classes; ++second, ++pair) {
        double sum = 0.0;
        for (auto k = ranges[first]; k < ranges[first + 1]; ++k) {
          sum += (double)(weights[(second - 1) * supports + k] * responses[k]);
        }
        for (auto k = ranges[second]; k < ranges[second + 1]; ++k) {
          sum += (double)(weights[first * supports + k] * responses[k]);
        }
        raw[pair] = sum + (double)rho[pair];
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      for (auto i = 0ull; i < classes; ++i) votes[i] = 0;
      auto pair = 0ull;
      for (auto first = 0ull; first < classes; ++first) {
        for (auto second = first + 1; second < classes; ++second, ++pair) {
          ++votes[raw[pair] > 0.0 ? first : second];
          raw[pair] = (double)(float)raw[pair];
        }
      }
      auto winner = 0ull;
      for (auto i = 1ull; i < classes; ++i) if (votes[i] > votes[winner]) winner = i;
      label_output[row] = labels[winner];
      if (calibrated) {
        auto* qp = q + classes * classes;
        nxrt_svm_calibrate(raw, classes, calibration, q, qp, qp + classes);
      }
      if (!calibrated && classes == 2) {
        const auto margin = raw[0];
        raw[0] = transform == 0u ? -margin
            : transform == 1u ? nxrt_linear_post(-margin, transform) : 1.0 - margin;
        raw[1] = transform == 1u ? nxrt_linear_post(margin, transform) : margin;
      } else if (transform == 2u || transform == 3u) {
        nxrt_linear_normalize(raw, columns, transform == 3u, (double)1.0e-7f);
      } else if (transform != 0u) {
        for (auto i = 0ull; i < columns; ++i) raw[i] = nxrt_linear_post(raw[i], transform);
      }
    }
    __syncthreads();
    for (auto i = (unsigned long long)threadIdx.x; i < columns; i += blockDim.x) {
      output[row * columns + i] = (float)raw[i];
    }
    __syncthreads();
  }
}

extern "C" __global__ void ml_linear(
    const void* input, float* output, const float* weights,
    long long* label_output, const long long* labels,
    unsigned long long rows, unsigned long long features, unsigned long long scored,
    unsigned long long columns, unsigned long long supports, unsigned int dtype,
    unsigned int transform, unsigned int kernel_kind, unsigned long long classes,
    unsigned int classifier_policy) {
  const bool classify = label_output != nullptr;
  extern __shared__ double scores[];
  if (classify && supports > 0) {
    nxrt_svm_classify(input, output, weights, label_output, labels, rows, features, columns,
                      supports, classes, dtype, transform, kernel_kind, classifier_policy == 3u, scores);
    return;
  }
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
        if ((classifier_policy == 1u && best >= 0.5) || (classifier_policy == 2u && best > 0.0)) {
          winner = 1;
        }
        label_output[row] = labels[winner];
      }
      if (normalize) {
        nxrt_linear_normalize(scores, scored, zero_mask, cutoff);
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
