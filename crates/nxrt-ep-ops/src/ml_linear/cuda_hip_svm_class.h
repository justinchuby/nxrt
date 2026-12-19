__device__ void nxrt_svm_calibrate(
    double* margins, unsigned long long classes, const float* calibration,
    float* q, float* qp, float* p) {
  const auto pairs = classes * (classes - 1) / 2;
  const auto floor = calibration[2 * pairs];
  const auto tolerance = calibration[2 * pairs + 1];
  const auto iterations = (unsigned int)calibration[2 * pairs + 2];
  for (auto i = 0ull; i < classes; ++i) q[i * classes + i] = 0.0f;
  auto pair = 0ull;
  for (auto i = 0ull; i < classes; ++i) {
    for (auto j = i + 1; j < classes; ++j) {
      const auto logit = (double)(calibration[pair] * (float)margins[pair] + calibration[pairs + pair]);
      if (NXRT_SCORE_ISNAN(logit)) {
        for (auto k = 0ull; k < classes; ++k) margins[k] = NXRT_SCORE_NAN;
        return;
      }
      const auto exponential = exp(-fabs(logit));
      const float r = fminf(1.0f - floor, fmaxf(floor, (float)((logit >= 0.0 ? exponential : 1.0) / (1.0 + exponential))));
      const float reverse = 1.0f - r;
      q[i * classes + i] += reverse * reverse;
      q[j * classes + j] += r * r;
      q[i * classes + j] = q[j * classes + i] = -r * reverse;
      ++pair;
    }
  }
  for (auto i = 0ull; i < classes; ++i) p[i] = 1.0f / (float)classes;
  for (unsigned int iteration = 0; iteration < iterations; ++iteration) {
    float pqp = 0.0f;
    for (auto i = 0ull; i < classes; ++i) {
      qp[i] = 0.0f;
      for (auto j = 0ull; j < classes; ++j) qp[i] += q[i * classes + j] * p[j];
      pqp += p[i] * qp[i];
    }
    float residual = 0.0f;
    for (auto i = 0ull; i < classes; ++i) residual = fmaxf(residual, fabsf(qp[i] - pqp));
    if (residual < tolerance) break;
    for (auto i = 0ull; i < classes; ++i) {
      const float diagonal = q[i * classes + i];
      const float diff = (pqp - qp[i]) / diagonal;
      const float scale = 1.0f + diff;
      p[i] += diff;
      pqp = (pqp + diff * (diff * diagonal + 2.0f * qp[i])) / (scale * scale);
      for (auto j = 0ull; j < classes; ++j) {
        qp[j] = (qp[j] + diff * q[i * classes + j]) / scale;
        p[j] /= scale;
      }
    }
  }
  for (auto i = 0ull; i < classes; ++i) margins[i] = (double)p[i];
}
