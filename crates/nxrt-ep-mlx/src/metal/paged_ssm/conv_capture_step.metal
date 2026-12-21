
    if (t - start < captured)
        updates[(size_t(b) * CAP + t - start) * C + c] = input[size_t(t) * C + c];
