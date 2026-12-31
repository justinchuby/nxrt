
    size_t out = thread_position_in_grid.x / 32;
    uint lane = thread_position_in_grid.x % 32;
    if (out >= size_t(M) * S * N) { return; }
    uint col = out % N;
    size_t route = out / N;
    uint row = route / S;
    uint expert = GROUPED ? uint(indices[route]) : 0;
    float sum = 0.0f;
    float hi = 0.0f;
    float lo = 0.0f;
    bool compensated = true;
    int isum = 0;
    for (uint k = lane; k < K; k += 32) {
        uint xr = TRANS_A ? k : row;
        uint xc = TRANS_A ? row : k;
        uint wr = TRANS_B ? col : k;
        uint wc = TRANS_B ? k : col;
        size_t xp = size_t(xr / XD0) * XS0 + size_t(xc / XD1) * XS1;
        size_t wp = size_t(expert / WD0) * WS0 + size_t(wr / WD1) * WS1
                  + size_t(wc / WD2) * WS2;
        size_t xi = TRANS_A ? size_t(k) * M + row : size_t(row) * K + k;
        size_t wi = TRANS_B ? (size_t(expert) * N + col) * K + k
                           : (size_t(expert) * K + k) * N + col;
        int aq = 0;
        int az = 0;
        if (X_QUANT) {
            aq = X_PACKED ? ((int(x[xi / 2]) >> (4 * (xi % 2))) & 15) : int(x[xi]);
            aq = X_PACKED == 2 ? (aq ^ 8) - 8 : aq;
            if (X_ZERO) {
                az = X_PACKED ? ((int(xzero[xp / 2]) >> (4 * (xp % 2))) & 15) : int(xzero[xp]);
                az = X_PACKED == 2 ? (az ^ 8) - 8 : az;
            }
        }
        int bq = W_PACKED ? ((int(w[wi / 2]) >> (4 * (wi % 2))) & 15) : int(w[wi]);
        bq = W_PACKED == 2 ? (bq ^ 8) - 8 : bq;
        int bz = 0;
        if (W_ZERO) {
            bz = W_PACKED ? ((int(wzero[wp / 2]) >> (4 * (wp % 2))) & 15) : int(wzero[wp]);
            bz = W_PACKED == 2 ? (bz ^ 8) - 8 : bz;
        }
        int a = aq - az;
        int b = bq - bz;
        if (INTEGER) {
            isum += a * b;
        } else {
            // Separate, precise FP32 DQ rounding occurs before the dot, never outside it.
            float ax = X_QUANT ? precise::fma(mlx_x_code(aq) - mlx_x_code(az), xscale[xp], 0.0f)
                               : float(x[xi]);
            float bw = precise::fma(mlx_w_code(bq) - mlx_w_code(bz), wscale[wp], 0.0f);
            sum = precise::fma(ax, bw, sum);
            if ((X_PACKED || W_PACKED) && compensated) {
                float product = precise::fma(ax, bw, 0.0f);
                float residual = precise::fma(ax, bw, -product);
                float2 pair = mlx_qdq_two_sum(hi, product);
                float correction = precise::fma(1.0f, lo,
                    precise::fma(1.0f, pair.y, residual));
                compensated = isfinite(ax) && isfinite(bw) && isfinite(product)
                    && isfinite(residual) && isfinite(pair.x) && isfinite(correction);
                hi = pair.x;
                lo = correction;
            }
        }
    }
    isum = simd_sum(isum);
    sum = simd_sum(sum);
    if ((X_PACKED || W_PACKED) && !INTEGER) {
        // Retain the original IEEE path if any compensated or original partial overflows.
        bool valid = simd_all(compensated) && isfinite(sum);
        for (uint offset = 16; offset != 0; offset /= 2) {
            float other_hi = simd_shuffle_down(hi, offset);
            float other_lo = simd_shuffle_down(lo, offset);
            if (valid && lane < offset) {
                float2 pair = mlx_qdq_two_sum(hi, other_hi);
                float correction = precise::fma(1.0f, lo,
                    precise::fma(1.0f, other_lo, pair.y));
                valid = isfinite(pair.x) && isfinite(correction);
                hi = pair.x;
                lo = correction;
            }
            valid = simd_all(valid);
        }
        float result = precise::fma(1.0f, hi, lo);
        valid = simd_all(valid && isfinite(result));
        if (valid) { sum = result; }
    }
    if (INTEGER) {
        size_t xp = TRANS_A ? size_t(row / XD1) * XS1 : size_t(row / XD0) * XS0;
        size_t wp = size_t(expert / WD0) * WS0
                  + (TRANS_B ? size_t(col / WD1) * WS1 : size_t(col / WD2) * WS2);
        sum = (float(isum) * xscale[xp]) * wscale[wp];
    }
    if (lane == 0) { y[out] = sum; }
