
    size_t index = (h * nq + row) * PARTITIONS + partition;
    if (lane == 0) {
        partial_sums[index] = sum;
        partial_maxima[index] = maximum;
    }
    for (int j = 0; j < E; ++j)
        output[index * D + lane * E + j] = o[j];
