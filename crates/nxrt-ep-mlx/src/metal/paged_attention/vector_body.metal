
    constexpr int BN = 32, BD = 32, E = D / BD;
    uint h = threadgroup_position_in_grid.x;
    uint row = TWO_PASS ? thread_position_in_threadgroup.y : threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint partition = TWO_PASS ? threadgroup_position_in_grid.z : sg;
    uint kh = h / (H / KV);
    int past = position[0], nq = position[1];
    int total = past + (CAUSAL ? int(row) + 1 : nq);
    int start = WINDOW > 0 ? max(0, past + int(row) - (WINDOW - 1)) : 0;
    int base_i = (start / PARTITIONS) * PARTITIONS + int(partition);
    if (base_i < start) base_i += PARTITIONS;
    float q[E], o[E];
    for (int j = 0; j < E; ++j) {
        q[j] = as_type<float>(SCALE_BITS) * float(query[(h * nq + row) * D + lane * E + j]);
        o[j] = 0.0f;
    }
    float maximum = -FLT_MAX, sum = 0.0f;
    for (int i = base_i; i < total; i += PARTITIONS) {
        size_t offset = 0;
        int source_row = i - past;
        if (i < past) {
            int physical = table[position[3] * position[2] + i / BLOCK];
            int slot = physical * BLOCK + i % BLOCK;
            offset = (size_t(slot) * KV + kh) * D;
            for (int j = 0; j < position[4]; ++j)
                if (position[j + 5] == slot)
                    source_row = j;
        }
        bool patched = source_row >= 0;
        float score = 0.0f;
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            float k = !patched ? float(keys[offset + d]) : float(new_key[(kh * nq + source_row) * D + d]);
            score += q[j] * k;
        }
        score = simd_sum(score);
        float next = max(maximum, score);
        float factor = fast::exp(maximum - next), weight = fast::exp(score - next);
        maximum = next;
        sum = sum * factor + weight;
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            float v = !patched ? float(values[offset + d]) : float(new_value[(kh * nq + source_row) * D + d]);
            o[j] = o[j] * factor + weight * v;
        }
    }
