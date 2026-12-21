
    constexpr int BN = 32, BD = 32, E = D / BD;
    uint h = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    int nq = position[1];
    size_t base = (h * nq + row) * PARTITIONS;
    float o[E] = {0};
    threadgroup float outputs[BN * BD];
    float sum = 0.0f, maximum = -FLT_MAX;
    for (int b = 0; b < PARTITIONS / BN; ++b)
        maximum = max(maximum, maxima[base + lane + BN * b]);
    maximum = simd_max(maximum);
    for (int b = 0; b < PARTITIONS / BN; ++b) {
        float factor = fast::exp(maxima[base + lane + BN * b] - maximum);
        sum += factor * sums[base + lane + BN * b];
    }
    sum = simd_sum(sum);
    for (int b = 0; b < PARTITIONS / BN; ++b) {
        float factor = fast::exp(maxima[base + sg + BN * b] - maximum);
        for (int j = 0; j < E; ++j)
            o[j] += factor * partials[(base + sg + BN * b) * D + lane * E + j];
    }
    for (int j = 0; j < E; ++j) {
        outputs[lane * BD + sg] = o[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[j] = simd_sum(outputs[sg * BD + lane]);
        o[j] = sum == 0.0f ? o[j] : o[j] / sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0)
        for (int j = 0; j < E; ++j)
            output[(h * nq + row) * D + sg * E + j] = T(o[j]);
