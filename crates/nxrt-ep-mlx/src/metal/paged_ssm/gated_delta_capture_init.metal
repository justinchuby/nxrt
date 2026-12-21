
    int captured = (ACTIVE && active[0] == 0) ? 0
        : max(0, min(min(counts[b], CAP), end - start));
    size_t base = size_t(b) * CAP * (H + HQ * K + H * V);
    for (int i = 0; i < CAP; ++i) {
        if (vi == 0 && lane == 0) updates[base + i * H + h] = 0.0f;
        if (vi == 0 && h == kh * (H / HQ)) {
            for (uint j = 0; j < (K + 31) / 32; ++j) {
                uint ki = lane + 32 * j;
                if (ki < K) updates[base + CAP * H + (i * HQ + kh) * K + ki] = 0.0f;
            }
        }
        if (lane == 0) updates[base + CAP * (H + HQ * K) + (i * H + h) * V + vi] = 0.0f;
    }
