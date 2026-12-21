  constexpr int RPS = 4;
  constexpr int WPC = BITS / 2;
  constexpr int VPW = 32 / BITS;
  constexpr uint MASK = (1u << BITS) - 1u;
  const int words = K * BITS / 32, groups = K / GROUP;
  uint lane = thread_index_in_simdgroup;
  uint row0 = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * RPS;
  int rows = x_shape[0];
  for (int m = 0; m < rows; m++) {
    float acc[RPS] = {0, 0, 0, 0};
    for (int c = lane; c < K / 16; c += 32) {
      float xv[16];
      for (int j = 0; j < 16; j++) xv[j] = float(x[m * K + c * 16 + j]);
      int g = (c * 16) / GROUP;
      for (int r = 0; r < RPS; r++) {
        uint row = row0 + r;
        if (row >= N) break;
        P s = scales[row * groups + g], b = biases[row * groups + g];
        float a = 0;
        for (int wi = 0; wi < WPC; wi++) {
          uint v = w[row * words + c * WPC + wi];
          for (int j = 0; j < VPW; j++) {
            uint8_t d = (v >> (BITS * j)) & MASK;
            a += xv[wi * VPW + j] * float(static_cast<T>(s * d + b));
          }
        }
        acc[r] += a;
      }
    }
    for (int r = 0; r < RPS; r++) {
      float t = simd_sum(acc[r]);
      if (lane == 0 && row0 + r < N) y[m * N + row0 + r] = static_cast<T>(t);
    }
  }
