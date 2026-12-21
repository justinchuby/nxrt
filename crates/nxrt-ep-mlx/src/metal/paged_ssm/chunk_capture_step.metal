
    int slot = t - start + fm;
    if (slot < captured) {
        if (vb == 0 && fn == 0)
            updates[capsule_base + slot * H + h] = gates_rates[size_t(t + fm) * H + h];
        if (vb == 0 && h == kh * (H / HQ)) {
            for (uint ki = 0; ki < K; ki += 8) {
                size_t src = ((size_t(N) + t + fm) * HQ + kh) * K + ki + fn;
                size_t dst = capsule_base + CAP * H + (slot * HQ + kh) * K + ki + fn;
                updates[dst] = normalized_qk[src];
                updates[dst + 1] = normalized_qk[src + 1];
            }
        }
        size_t dst = capsule_base + CAP * (H + HQ * K) + (slot * H + h) * V + vb + fn;
        updates[dst] = delta.thread_elements()[0];
        updates[dst + 1] = delta.thread_elements()[1];
    }
