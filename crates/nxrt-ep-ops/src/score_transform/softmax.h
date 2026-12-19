NXRT_SCORE_DEVICE void nxrt_score_softmax(
    NXRT_SCORE_VALUE* scores, unsigned long long targets, NXRT_SCORE_VALUE maximum,
    bool zero_mask, NXRT_SCORE_VALUE cutoff) {
  NXRT_SCORE_VALUE sum = 0.0f;
  for (unsigned long long target = 0; target < targets; ++target) {
    const NXRT_SCORE_VALUE score = scores[target];
    const bool masked = zero_mask && score >= -cutoff && score <= cutoff;
    const NXRT_SCORE_VALUE value = masked ? 0.0f : NXRT_SCORE_EXP(score - maximum);
    scores[target] = value;
    sum += value;
  }
  for (unsigned long long target = 0; target < targets; ++target) {
    scores[target] /= sum;
  }
}
