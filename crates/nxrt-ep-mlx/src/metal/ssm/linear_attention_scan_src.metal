
    size_t column = thread_position_in_grid.x / 32;
    if (column >= size_t(B) * H * DV) { return; }
    uint lane = thread_position_in_grid.x % 32;
    uint vi = column % DV;
    size_t bh = column / DV;
    uint bi = bh / H;
    uint hi = bh % H;
    S state[(DK + 31) / 32];
    for (uint j = 0; j < (DK + 31) / 32; ++j) {
        uint ki = lane + j * 32;
        if (ki < DK) {
            state[j] = initial[(bh * DK + ki) * DV + vi];
            for (int w = 0; w < WINDOW - TIME; ++w) {
                present[((size_t(w) * B * H + bh) * DK + ki) * DV + vi] = S(0);
            }
        }
    }
    for (uint t = 0; t < TIME; ++t) {
        size_t kt = (bh * TIME + t) * DK;
        float retrieval = 0.0f;
        for (uint j = 0; j < (DK + 31) / 32; ++j) {
            uint ki = lane + j * 32;
            if (ki < DK) {
                if (DECAY) {
                    size_t gi = SCALAR_DECAY ? bh * TIME + t : kt + ki;
                    S gate = S(precise::exp(float(decay[gi])));
                    state[j] = S(float(state[j]) * float(gate));
                }
                retrieval += float(key[kt + ki]) * float(state[j]);
            }
        }
        S delta = value[(bh * TIME + t) * DV + vi];
        if (BETA) {
            S retrieved = S(simd_sum(retrieval));
            S difference = S(float(delta) - float(retrieved));
            delta = S(float(beta[bh * TIME + t]) * float(difference));
        }
        for (uint j = 0; j < (DK + 31) / 32; ++j) {
            uint ki = lane + j * 32;
            if (ki < DK) {
                S outer = S(float(key[kt + ki]) * float(delta));
                state[j] = S(float(state[j]) + float(outer));
                int w = int(t) - (TIME - WINDOW);
                if (WINDOW > 0 && w >= 0) {
                    present[((size_t(w) * B * H + bh) * DK + ki) * DV + vi] = state[j];
                }
            }
        }
        for (uint q = 0; q < HQ / H; ++q) {
            uint qh = hi * (HQ / H) + q;
            size_t qt = ((size_t(bi) * HQ + qh) * TIME + t) * DK;
            float readout = 0.0f;
            for (uint j = 0; j < (DK + 31) / 32; ++j) {
                uint ki = lane + j * 32;
                if (ki < DK) {
                    readout += float(query[qt + ki]) * float(state[j]);
                }
            }
            S result = S(simd_sum(readout));
            if (lane == 0) {
                output[((size_t(bi) * TIME + t) * HQ + qh) * DV + vi] = result;
            }
        }
    }
    if (WINDOW == 0) {
        for (uint j = 0; j < (DK + 31) / 32; ++j) {
            uint ki = lane + j * 32;
            if (ki < DK) {
                present[(bh * DK + ki) * DV + vi] = state[j];
            }
        }
    }
