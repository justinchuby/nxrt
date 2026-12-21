
    size_t column = thread_position_in_grid.x / 32;
    if (column >= size_t(B) * H * DV) { return; }
    uint lane = thread_position_in_grid.x % 32;
    uint vi = column % DV;
    size_t bh = column / DV;
    uint bi = bh / H;
    uint hi = bh % H;
    float state[(DK + 31) / 32];
    for (uint j = 0; j < (DK + 31) / 32; ++j) {
        uint ki = lane + j * 32;
        if (ki < DK) {
            state[j] = float(initial[(bh * DK + ki) * DV + vi]);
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
                    float gate = precise::exp(float(decay[gi]));
                    state[j] *= gate;
                }
                retrieval += key[kt + ki] * state[j];
            }
        }
        float delta = value[(bh * TIME + t) * DV + vi];
        if (BETA) {
            delta = beta[bh * TIME + t] * (delta - simd_sum(retrieval));
        }
        for (uint j = 0; j < (DK + 31) / 32; ++j) {
            uint ki = lane + j * 32;
            if (ki < DK) {
                float outer = key[kt + ki] * delta;
                state[j] += outer;
                int w = int(t) - (TIME - WINDOW);
                if (WINDOW > 0 && w >= 0) {
                    present[((size_t(w) * B * H + bh) * DK + ki) * DV + vi] = S(state[j]);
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
                    readout += query[qt + ki] * state[j];
                }
            }
            O result = O(simd_sum(readout) * scale);
            if (lane == 0) {
                output[((size_t(bi) * TIME + t) * HQ + qh) * DV + vi] = result;
            }
        }
    }
    if (WINDOW == 0) {
        for (uint j = 0; j < (DK + 31) / 32; ++j) {
            uint ki = lane + j * 32;
            if (ki < DK) {
                present[(bh * DK + ki) * DV + vi] = S(state[j]);
            }
        }
    }
