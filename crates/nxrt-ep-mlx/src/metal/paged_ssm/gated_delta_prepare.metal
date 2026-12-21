
    uint lane = thread_position_in_grid.x % 32;
    uint index = thread_position_in_grid.x / 32;
    if (index >= size_t(N) * H) return;
    uint h = index % H, t = index / H;
    if (h < HQ) {
        float q[(K + 31) / 32], k[(K + 31) / 32];
        float nq = 0.0f, nk = 0.0f;
        for (uint j = 0; j < (K + 31) / 32; ++j) {
            uint ki = lane + 32 * j;
            q[j] = ki < K ? float(qkv[size_t(t) * WIDTH + h * K + ki]) : 0.0f;
            k[j] = ki < K ? float(qkv[size_t(t) * WIDTH + HQ * K + h * K + ki]) : 0.0f;
            nq += q[j] * q[j];
            nk += k[j] * k[j];
        }
        float rq = NORM ? rsqrt(simd_sum(nq) + 1e-12f) : 1.0f;
        float rk = NORM ? rsqrt(simd_sum(nk) + 1e-12f) : 1.0f;
        for (uint j = 0; j < (K + 31) / 32; ++j) {
            uint ki = lane + 32 * j;
            if (ki < K) {
                output[(size_t(t) * HQ + h) * K + ki] = q[j] * rq;
                output[((size_t(N) + t) * HQ + h) * K + ki] = k[j] * rk;
            }
        }
    }
    if (lane == 0) {
        float g = 1.0f;
        if (DECAY) {
            float x = decay[t * H + h];
            if (SOFTPLUS) {
                x += dt_bias[h];
                x = -precise::exp(a_log[h]) *
                    (max(x, 0.0f) + precise::log(1.0f + precise::exp(-abs(x))));
            }
            g = precise::exp(x);
        }
        final[size_t(t) * H + h] = g;
        float rate = BETA ? beta[t * H + h] : 1.0f;
        if (BETA && SIGMOID) rate = 1.0f / (1.0f + precise::exp(-rate));
        final[(size_t(N) + t) * H + h] = rate;
    }
