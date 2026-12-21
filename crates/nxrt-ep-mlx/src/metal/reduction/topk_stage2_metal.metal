
  const uint tid = thread_position_in_threadgroup.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;

  const uint N = (uint)x_shape[1];
  const uint total = (uint)NUM_PARTS * (uint)K;
  const size_t in_base = (size_t)row * (size_t)total;
  const size_t row_base = (size_t)row * (size_t)N;

  uint keys[S2_PER_THREAD];
  uint idxs[S2_PER_THREAD];
  #pragma unroll
  for (int j = 0; j < S2_PER_THREAD; ++j) {
    uint c = (uint)j * 256u + tid;
    if (c < total) {
      keys[j] = part_keys[in_base + (size_t)c];
      idxs[j] = part_idxs[in_base + (size_t)c];
    } else {
      keys[j] = 0u;
      idxs[j] = 0xFFFFFFFFu;
    }
  }

  threadgroup uint tg_keys[8];
  threadgroup uint tg_idxs[8];
  threadgroup uint tg_win_idx;

  const size_t out_base = (size_t)row * (size_t)K;
  for (uint r = 0; r < (uint)K; ++r) {
    uint best_k = 0u;
    uint best_i = 0xFFFFFFFFu;
    int best_j = 0;
    #pragma unroll
    for (int j = 0; j < S2_PER_THREAD; ++j) {
      uint kj = keys[j];
      uint ij = idxs[j];
      if (kj > best_k || (kj == best_k && ij < best_i)) {
        best_k = kj;
        best_i = ij;
        best_j = j;
      }
    }
    uint sg_k = simd_max(best_k);
    uint sg_i = simd_min(best_k == sg_k ? best_i : 0xFFFFFFFFu);
    if (lane == 0u) {
      tg_keys[sg] = sg_k;
      tg_idxs[sg] = sg_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      uint k8 = lane < 8u ? tg_keys[lane] : 0u;
      uint i8 = lane < 8u ? tg_idxs[lane] : 0xFFFFFFFFu;
      uint wk = simd_max(k8);
      uint wi = simd_min(k8 == wk ? i8 : 0xFFFFFFFFu);
      if (lane == 0u) {
        tg_win_idx = wi;
        out_vals[out_base + (size_t)r] = x[row_base + (size_t)wi];
        out_idxs[out_base + (size_t)r] = (int64_t)wi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (best_i == tg_win_idx && best_k != 0u) {
      keys[best_j] = 0u;
      idxs[best_j] = 0xFFFFFFFFu;
    }
  }
