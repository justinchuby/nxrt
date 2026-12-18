extern "C" __global__ void tree_ensemble(
    const float* input, float* output, const uint* program,
    unsigned long long lanes, unsigned long long features, unsigned long long targets) {
  const auto stride = (unsigned long long)gridDim.x * blockDim.x;
  const auto start = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if ((program[1] & 8u) == 0u) {
    for (auto i = start; i < lanes; i += stride) {
      const auto row = i / targets;
      const float* sample = features == 0 ? input : input + row * features;
      output[i] = nxrt_tree_score(sample, program, i % targets);
    }
    return;
  }
  // One thread owns a row, so the final score buffer can also hold the logits.
  for (auto row = start; row < lanes / targets; row += stride) {
    const float* sample = features == 0 ? input : input + row * features;
    float* scores = output + row * targets;
    float maximum = __uint_as_float(0xff800000u);
    for (unsigned long long target = 0; target < targets; ++target) {
      const float score = nxrt_tree_score(sample, program, target);
      scores[target] = score;
      if (score > maximum) maximum = score;
    }
    float sum = 0.0f;
    for (unsigned long long target = 0; target < targets; ++target) {
      scores[target] = expf(scores[target] - maximum);
      sum += scores[target];
    }
    for (unsigned long long target = 0; target < targets; ++target) {
      scores[target] /= sum;
    }
  }
}
