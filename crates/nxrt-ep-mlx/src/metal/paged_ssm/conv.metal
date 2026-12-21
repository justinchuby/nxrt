
    uint c = thread_position_in_grid.x % C;
    uint b = thread_position_in_grid.x / C;
    if (b >= B) return;
    int start = offsets[b], end = offsets[b + 1];
    if (offsets[0] != 0 || offsets[B] != N ||
        start < 0 || end < start || end > N) return;
    // CAPTURE_INIT
    for (int t = start; t < end; ++t) {
        // CAPTURE_STEP
        float sum = BIAS ? float(bias[c]) : 0.0f;
        for (int j = 0; j < K; ++j) {
            int local = t - start - (K - 1 - j) * D;
            float x = local >= 0 ? float(input[(start + local) * C + c])
                                : float(initial[(b * C + c) * L + L + local]);
            sum += x * float(weight[c * K + j]);
        }
        if (SILU) sum = sum / (1.0f + precise::exp(-sum));
        output[t * C + c] = T(sum);
    }
    for (int j = 0; j < L; ++j) {
        int local = end - start - L + j;
        final[(b * C + c) * L + j] = local >= 0
            ? input[(start + local) * C + c]
            : initial[(b * C + c) * L + L + local];
    }
