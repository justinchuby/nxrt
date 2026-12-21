
    int captured = max(0, min(min(counts[b], CAP), end - start));
    for (int i = 0; i < CAP; ++i) updates[(size_t(b) * CAP + i) * C + c] = T(0);
