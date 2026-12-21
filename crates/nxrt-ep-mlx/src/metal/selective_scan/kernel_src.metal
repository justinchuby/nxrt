
    uint gid = thread_position_in_grid.x;
    uint BD = (uint)B * (uint)D;
    if (gid >= BD) { return; }
    uint bi = gid / (uint)D;
    uint di = gid % (uint)D;

    float h[NSTATE];
    float aloc[NSTATE];
    uint hbase = bi * (uint)D * (uint)NSTATE + di * (uint)NSTATE;
    for (uint n = 0; n < (uint)NSTATE; ++n) {
        h[n] = h0[hbase + n];
        aloc[n] = a[di * (uint)NSTATE + n];
    }

    for (uint i = 0; i < (uint)T; ++i) {
        uint t = IN_REVERSE ? ((uint)T - 1u - i) : i;
        uint o = OUT_REVERSE ? ((uint)T - 1u - i) : i;
        uint od = t * BD + bi * (uint)D + di;
        uint ob = t * (uint)B * (uint)NSTATE + bi * (uint)NSTATE;
        float dtv = dt[od];
        float dxv = dtv * x[od];
        float acc = 0.0f;
        for (uint n = 0; n < (uint)NSTATE; ++n) {
            float dA = precise::exp(dtv * aloc[n]);
            h[n] = dA * h[n] + dxv * bmat[ob + n];
            acc += h[n] * cmat[ob + n];
        }
        y[o * BD + bi * (uint)D + di] = acc;
    }

    for (uint n = 0; n < (uint)NSTATE; ++n) { hout[hbase + n] = h[n]; }
