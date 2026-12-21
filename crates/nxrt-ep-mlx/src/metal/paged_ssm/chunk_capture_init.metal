
    int captured = (ACTIVE && active[0] == 0) ? 0
        : max(0, min(min(counts[b], CAP), end - start));
    size_t capsule_base = size_t(b) * CAP * (H + HQ * K + H * V);
    for (int i = 0; i < CAP; ++i) {
        if (vb == 0 && lane == 0) updates[capsule_base + i * H + h] = 0.0f;
        if (vb == 0 && h == kh * (H / HQ)) {
            for (uint ki = lane; ki < K; ki += 32)
                updates[capsule_base + CAP * H + (i * HQ + kh) * K + ki] = 0.0f;
        }
        if (lane < 8)
            updates[capsule_base + CAP * (H + HQ * K) + (i * H + h) * V + vb + lane] = 0.0f;
    }
