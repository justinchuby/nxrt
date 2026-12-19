NXRT_SCORE_DEVICE NXRT_SCORE_VALUE nxrt_score_softmax_weight(
    NXRT_SCORE_VALUE score, NXRT_SCORE_VALUE maximum, bool zero_mask, NXRT_SCORE_VALUE cutoff) {
  const bool masked = zero_mask && score >= -cutoff && score <= cutoff;
  return masked ? 0.0f : NXRT_SCORE_EXP(score - maximum);
}

NXRT_SCORE_DEVICE void nxrt_score_softmax(
    NXRT_SCORE_VALUE* scores, unsigned long long targets, NXRT_SCORE_VALUE maximum,
    bool zero_mask, NXRT_SCORE_VALUE cutoff) {
  NXRT_SCORE_VALUE sum = 0.0f;
  for (unsigned long long target = 0; target < targets; ++target) {
    const NXRT_SCORE_VALUE value =
        nxrt_score_softmax_weight(scores[target], maximum, zero_mask, cutoff);
    scores[target] = value;
    sum += value;
  }
  for (unsigned long long target = 0; target < targets; ++target) {
    scores[target] /= sum;
  }
}
