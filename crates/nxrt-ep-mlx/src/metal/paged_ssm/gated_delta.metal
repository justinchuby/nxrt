
    size_t column = thread_position_in_grid.x / 32;
    uint lane = thread_position_in_grid.x % 32;
    if (column >= size_t(B) * H * V) return;
    uint vi = column % V, h = (column / V) % H, b = column / (V * H);
    uint kh = h / (H / HQ);
    int start = offsets[b], end = offsets[b + 1];
    if (offsets[0] != 0 || offsets[B] != N ||
        start < 0 || end < start || end > N) return;
    float state[(K + 31) / 32];
    for (uint j = 0; j < (K + 31) / 32; ++j) {
        uint ki = lane + 32 * j;
        state[j] = ki < K ? initial[column * K + ki] : 0.0f;
    }
    // CAPTURE_INIT
    for (int t = start; t < end; ++t) {
        float q[(K + 31) / 32], k[(K + 31) / 32];
        float rq = 1.0f, rk = 1.0f, g = 1.0f;
        if (PREPARED) {
            for (uint j = 0; j < (K + 31) / 32; ++j) {
                uint ki = lane + 32 * j;
                q[j] = ki < K ? normalized_qk[(size_t(t) * HQ + kh) * K + ki] : 0.0f;
                k[j] = ki < K ? normalized_qk[((size_t(N) + t) * HQ + kh) * K + ki] : 0.0f;
            }
            g = gates_rates[size_t(t) * H + h];
        } else {
            float nq = 0.0f, nk = 0.0f;
            for (uint j = 0; j < (K + 31) / 32; ++j) {
                uint ki = lane + 32 * j;
                q[j] = ki < K ? float(qkv[size_t(t) * WIDTH + kh * K + ki]) : 0.0f;
                k[j] = ki < K ? float(qkv[size_t(t) * WIDTH + HQ * K + kh * K + ki]) : 0.0f;
                nq += q[j] * q[j];
                nk += k[j] * k[j];
            }
            rq = NORM ? rsqrt(simd_sum(nq) + 1e-12f) : 1.0f;
            rk = NORM ? rsqrt(simd_sum(nk) + 1e-12f) : 1.0f;
            if (DECAY) {
                float x = decay[t * H + h];
                if (SOFTPLUS) {
                    x += dt_bias[h];
                    x = -precise::exp(a_log[h]) *
                        (max(x, 0.0f) + precise::log(1.0f + precise::exp(-abs(x))));
                }
                g = precise::exp(x);
            }
        }
        float retrieval = 0.0f;
        for (uint j = 0; j < (K + 31) / 32; ++j) {
            k[j] *= rk;
            state[j] *= g;
            retrieval += k[j] * state[j];
        }
        float delta = float(qkv[size_t(t) * WIDTH + 2 * HQ * K + h * V + vi]);
        if (RETRIEVE) delta -= simd_sum(retrieval);
        if (BETA) {
            float rate = PREPARED ? gates_rates[(size_t(N) + t) * H + h] : beta[t * H + h];
            if (!PREPARED && SIGMOID) rate = 1.0f / (1.0f + precise::exp(-rate));
            delta *= rate;
        }
        // CAPTURE_STEP
        float readout = 0.0f;
        for (uint j = 0; j < (K + 31) / 32; ++j) {
            uint ki = lane + 32 * j;
            if (ki < K) {
                state[j] += k[j] * delta;
                readout += q[j] * rq * state[j];
            }
        }
        float result = simd_sum(readout);
        if (lane == 0) output[(size_t(t) * H + h) * V + vi] =
            T(result * as_type<float>(uint(SCALE_BITS)));
    }
    for (uint j = 0; j < (K + 31) / 32; ++j) {
        uint ki = lane + 32 * j;
        if (ki < K) final[column * K + ki] = state[j];
    }
