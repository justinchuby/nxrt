extern "C" __global__ void tree_ensemble(
    const NXRT_TREE_VALUE* input, NXRT_TREE_VALUE* output, const uint* program,
    unsigned long long lanes, unsigned long long features, unsigned long long targets) {
  const auto stride = (unsigned long long)gridDim.x * blockDim.x;
  const auto start = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool zero_mask = (program[1] & 32u) != 0u;
  if ((program[1] & 8u) == 0u && !zero_mask) {
    for (auto i = start; i < lanes; i += stride) {
      const auto row = i / targets;
      const NXRT_TREE_VALUE* sample = features == 0 ? input : input + row * features;
      output[i] = nxrt_tree_score(sample, program, i % targets);
    }
    return;
  }
  // One thread owns a row, so the final score buffer can also hold the logits.
  for (auto row = start; row < lanes / targets; row += stride) {
    const NXRT_TREE_VALUE* sample = features == 0 ? input : input + row * features;
    NXRT_TREE_VALUE* scores = output + row * targets;
    NXRT_TREE_VALUE maximum = NXRT_TREE_NEG_INF;
    for (unsigned long long target = 0; target < targets; ++target) {
      const NXRT_TREE_VALUE score = nxrt_tree_score(sample, program, target);
      scores[target] = score;
      const bool masked = zero_mask && score >= -NXRT_TREE_ZERO_EPS && score <= NXRT_TREE_ZERO_EPS;
      if (!masked && score > maximum) maximum = score;
    }
    NXRT_TREE_VALUE sum = 0.0f;
    for (unsigned long long target = 0; target < targets; ++target) {
      const NXRT_TREE_VALUE score = scores[target];
      const bool masked = zero_mask && score >= -NXRT_TREE_ZERO_EPS && score <= NXRT_TREE_ZERO_EPS;
      const NXRT_TREE_VALUE value = masked ? 0.0f : NXRT_TREE_EXP(score - maximum);
      scores[target] = value;
      sum += value;
    }
    for (unsigned long long target = 0; target < targets; ++target) {
      scores[target] /= sum;
    }
  }
}
