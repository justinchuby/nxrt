  constexpr int PT = D / 32;
  const float scale = as_type<float>(SCALE);
  uint lane = thread_index_in_simdgroup;
  int kvh = threadgroup_position_in_grid.x, blk = threadgroup_position_in_grid.y;
  int batch = q_shape[0], hkv = k_shape[1], n = k_shape[2], hq = hkv * G;
  const int64_t ks = k_strides[2], vs = v_strides[2], kd = k_strides[3], vd = v_strides[3];
  for (int b = 0; b < batch; b++) {
    float qv[G][PT], o[G][PT], m[G], s[G];
    for (int g = 0; g < G; g++) {
      auto qp = q + b * q_strides[0] + (kvh * G + g) * q_strides[1] + lane * PT * q_strides[3];
      for (int j = 0; j < PT; j++) {
        qv[g][j] = scale * float(qp[j * q_strides[3]]);
        o[g][j] = 0;
      }
      m[g] = -3.402823466e38f;
      s[g] = 0;
    }
    if (blk == 0) {
      auto kp = kn + b * kn_strides[0] + kvh * kn_strides[1] + lane * PT * kn_strides[3];
      auto vp = vn + b * vn_strides[0] + kvh * vn_strides[1] + lane * PT * vn_strides[3];
      float kr[PT], vr[PT];
      for (int j = 0; j < PT; j++) {
        kr[j] = float(kp[j * kn_strides[3]]);
        vr[j] = float(vp[j * vn_strides[3]]);
      }
      for (int g = 0; g < G; g++) {
        float score = 0;
        for (int j = 0; j < PT; j++) score += qv[g][j] * kr[j];
        m[g] = simd_sum(score);
        s[g] = 1;
        for (int j = 0; j < PT; j++) o[g][j] = vr[j];
      }
    }
    auto kb = k + b * k_strides[0] + kvh * k_strides[1] + lane * PT * kd;
    auto vb = v + b * v_strides[0] + kvh * v_strides[1] + lane * PT * vd;
#define ACCUMULATE(KD, VD)                                                     \
    for (int i = blk; i < n; i += BLOCKS) {                                    \
      T kr[PT], vr[PT];                                                        \
      for (int j = 0; j < PT; j++) kr[j] = kb[i * ks + j * (KD)];              \
      for (int j = 0; j < PT; j++) vr[j] = vb[i * vs + j * (VD)];              \
      for (int g = 0; g < G; g++) {                                            \
        float score = 0;                                                       \
        for (int j = 0; j < PT; j++) score += qv[g][j] * float(kr[j]);         \
        score = simd_sum(score);                                               \
        float mx = max(m[g], score);                                           \
        float f = fast::exp(m[g] - mx), e = fast::exp(score - mx);             \
        m[g] = mx;                                                             \
        s[g] = s[g] * f + e;                                                   \
        for (int j = 0; j < PT; j++) o[g][j] = o[g][j] * f + e * float(vr[j]); \
      }                                                                        \
    }
    if (kd == 1 && vd == 1) {
      ACCUMULATE(1, 1)
    } else {
      ACCUMULATE(kd, vd)
    }
#undef ACCUMULATE
    for (int g = 0; g < G; g++) {
      int row = (b * hq + kvh * G + g) * BLOCKS + blk;
      if (lane == 0) {
        sums[row] = s[g];
        maxs[row] = m[g];
      }
      for (int j = 0; j < PT; j++) part[row * D + lane * PT + j] = o[g][j];
    }
  }
