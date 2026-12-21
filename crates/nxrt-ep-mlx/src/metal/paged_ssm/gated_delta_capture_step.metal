
    int slot = t - start;
    if (slot < captured) {
        if (vi == 0 && lane == 0) updates[base + slot * H + h] = g;
        if (vi == 0 && h == kh * (H / HQ)) {
            for (uint j = 0; j < (K + 31) / 32; ++j) {
                uint ki = lane + 32 * j;
                if (ki < K) updates[base + CAP * H + (slot * HQ + kh) * K + ki] = k[j];
            }
        }
        if (lane == 0) updates[base + CAP * (H + HQ * K) + (slot * H + h) * V + vi] = delta;
    }
