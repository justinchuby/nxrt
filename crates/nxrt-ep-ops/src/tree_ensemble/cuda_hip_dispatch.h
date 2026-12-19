extern "C" __global__ void tree_ensemble(
    const NXRT_TREE_STORAGE* input, NXRT_TREE_STORAGE* output, const uint* program,
    unsigned long long lanes, unsigned long long features, unsigned long long targets) {
  const auto stride = (unsigned long long)gridDim.x * blockDim.x;
  const auto start = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool zero_mask = (program[1] & 32u) != 0u;
  if ((program[1] & 8u) == 0u && !zero_mask) {
    for (auto i = start; i < lanes; i += stride) {
      const auto row = i / targets;
      const NXRT_TREE_STORAGE* sample = features == 0 ? input : input + row * features;
      output[i] = NXRT_TREE_STORE(nxrt_tree_score(sample, program, i % targets));
    }
    return;
  }
  // One thread owns a row, so the final score buffer can also hold the logits.
  for (auto row = start; row < lanes / targets; row += stride) {
    const NXRT_TREE_STORAGE* sample = features == 0 ? input : input + row * features;
    NXRT_TREE_STORAGE* scores = output + row * targets;
    NXRT_TREE_VALUE maximum = NXRT_TREE_NEG_INF;
    for (unsigned long long target = 0; target < targets; ++target) {
      const NXRT_TREE_VALUE score = nxrt_tree_score(sample, program, target);
      scores[target] = NXRT_TREE_STORE(score);
      const bool masked = zero_mask && score >= -NXRT_TREE_ZERO_EPS && score <= NXRT_TREE_ZERO_EPS;
      if (!masked && score > maximum) maximum = score;
    }
#ifdef NXRT_TREE_HALF
    // Keep the original half logits in the output, not half-rounded exponentials.
    double sum = 0.0;
    for (unsigned long long target = 0; target < targets; ++target) {
      const double score = NXRT_TREE_LOAD(scores[target]);
      sum += nxrt_score_softmax_weight(score, maximum, zero_mask, NXRT_TREE_ZERO_EPS);
    }
    for (unsigned long long target = 0; target < targets; ++target) {
      const double score = NXRT_TREE_LOAD(scores[target]);
      scores[target] = NXRT_TREE_STORE(
          nxrt_score_softmax_weight(score, maximum, zero_mask, NXRT_TREE_ZERO_EPS) / sum);
    }
#else
    nxrt_score_softmax(scores, targets, maximum, zero_mask, NXRT_TREE_ZERO_EPS);
#endif
  }
}
