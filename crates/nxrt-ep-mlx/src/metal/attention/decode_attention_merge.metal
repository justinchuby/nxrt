  constexpr int PT = D / 32;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  int head = threadgroup_position_in_grid.x, batch = part_shape[0], hq = part_shape[1];
  threadgroup float red[32 * 32];
  for (int b = 0; b < batch; b++) {
    int row = b * hq + head;
    float mx = -3.402823466e38f;
    for (int i = lane; i < BLOCKS; i += 32) mx = max(mx, maxs[row * BLOCKS + i]);
    mx = simd_max(mx);
    float total = 0;
    for (int i = lane; i < BLOCKS; i += 32) {
      total += fast::exp(maxs[row * BLOCKS + i] - mx) * sums[row * BLOCKS + i];
    }
    total = simd_sum(total);
    float o[PT];
    for (int j = 0; j < PT; j++) o[j] = 0;
    for (int i = sg; i < BLOCKS; i += 32) {
      float f = fast::exp(maxs[row * BLOCKS + i] - mx);
      for (int j = 0; j < PT; j++) o[j] += f * part[(row * BLOCKS + i) * D + lane * PT + j];
    }
    for (int j = 0; j < PT; j++) {
      red[sg * 32 + lane] = o[j];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float t = simd_sum(red[lane * 32 + sg]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) out[row * D + sg * PT + j] = static_cast<T>(t / total);
    }
  }
