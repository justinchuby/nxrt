
  const uint tid = thread_position_in_threadgroup.x;
  const uint part = threadgroup_position_in_grid.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint lane = tid & 31u;
  const uint sg = tid >> 5u;

  const uint N = (uint)x_shape[1];
  const uint P = (uint)NUM_PARTS;
  const uint chunk = (N + P - 1u) / P;
  const uint start = part * chunk;
  const uint end = min(start + chunk, N);
  const size_t row_base = (size_t)row * (size_t)N;

  uint keys[PER_THREAD];
  uint idxs[PER_THREAD];
  #pragma unroll
  for (int j = 0; j < PER_THREAD; ++j) {
    uint c = start + (uint)j * 256u + tid;
    if (c < end) {
      keys[j] = float_to_ordered_key(x[row_base + (size_t)c]);
      idxs[j] = c;
    } else {
      keys[j] = 0u;
      idxs[j] = 0xFFFFFFFFu;
    }
  }

  threadgroup uint tg_keys[8];
  threadgroup uint tg_idxs[8];
  threadgroup uint tg_win_idx;

  const size_t out_base = ((size_t)row * (size_t)P + (size_t)part) * (size_t)K;
  for (uint r = 0; r < (uint)K; ++r) {
    uint best_k = 0u;
    uint best_i = 0xFFFFFFFFu;
    int best_j = 0;
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j) {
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
        part_keys[out_base + (size_t)r] = wk;
        part_idxs[out_base + (size_t)r] = wi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (best_i == tg_win_idx && best_k != 0u) {
      keys[best_j] = 0u;
      idxs[best_j] = 0xFFFFFFFFu;
    }
  }
