
    constexpr int D = 256, KV = 4, H = 24, BLOCK = 256, E = D / 32;
    uint h = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint kh = h / (H / KV);
    size_t q_base = (size_t(h) * NQ + row) * D;
    if (OVERLAY_MODE != 0) {
        if (need_kulisch[size_t(h) * NQ + row] == 0) {
            for (int j = 0; j < E; ++j) {
                uint d = lane * E + j;
                output[q_base + d] = T(sdpa_out[q_base + d]);
            }
            return;
        }
    }
    float scale_val = as_type<float>(SCALE_BITS);

    bool local_bad = ort_is_nan_bits(scale_val)
        || ort_is_inf_bits(scale_val)
        || ort_is_subnormal_bits(scale_val)
        || (!ort_is_zero_bits(scale_val) && (fabs(scale_val) < 1e-10f || fabs(scale_val) > 1e10f));
    float qv[E];
    float ks[E];
    float vs[E];
    float local_max_vs = 0.0f;
    float local_l1 = 0.0f;
    for (int j = 0; j < E; ++j) {
        uint d = lane * E + j;
        float q_d = float(query[q_base + d]);
        float ks_d = key_scales[kh * D + d];
        float vs_d = value_scales[kh * D + d];
        qv[j] = q_d;
        ks[j] = ks_d;
        vs[j] = vs_d;
        if (((as_type<uint>(q_d) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(q_d)
            || fabs(q_d) > 1e10f) {
            local_bad = true;
        }
        if (((as_type<uint>(ks_d) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(ks_d)
            || (!ort_is_zero_bits(ks_d) && (fabs(ks_d) < 1e-10f || fabs(ks_d) > 1e10f))) {
            local_bad = true;
        }
        if (((as_type<uint>(vs_d) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(vs_d)
            || (!ort_is_zero_bits(vs_d) && fabs(vs_d) < 1e-30f)) {
            local_bad = true;
        } else {
            local_max_vs = max(local_max_vs, fabs(vs_d));
        }
        float prod = (q_d * ks_d) * scale_val;
        if (((as_type<uint>(prod) & 0x7FFFFFFFu) >= 0x7F800000u)
            || ort_is_subnormal_bits(prod)
            || (!ort_is_zero_bits(q_d) && !ort_is_zero_bits(ks_d)
                && !ort_is_zero_bits(scale_val)
                && (ort_is_zero_bits(prod) || fabs(prod) < 1e-35f))) {
            local_bad = true;
        }
        local_l1 += fabs(prod);
    }
    float max_vs = simd_max(local_max_vs);
    float row_l1 = 127.0f * simd_sum(local_l1);
    if (max_vs > 0.5f || row_l1 > 2048.0f || (row_l1 * max_vs) > 256.0f) {
        local_bad = true;
    }
    if (OVERLAY_MODE == 0 && !simd_any(local_bad)) {
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            output[q_base + d] = T(float(sdpa_out[q_base + d]) * vs[j]);
        }
        return;
    }

    int past = position[0];
    int total = past + int(row) + 1;
    size_t table_base = size_t(position[1]) * table_shape[1];
    float out_hi[E] = {};
    float out_lo[E] = {};
    int out_exp[E] = {};
    float max_term_log2[E] = {};
    uchar has_nz_term[E] = {};
    uchar v_flags[E] = {};
    threadgroup uint max_acc_tg[20];
    threadgroup uint min_acc_tg[20];
    if (lane == 0) {
        ort_kulisch_store_tg(max_acc_tg, ort_kulisch_neg_inf());
        ort_kulisch_store_tg(min_acc_tg, ort_kulisch_pos_inf());
    }
    float sum_hi = 0.0f;
    float sum_lo = 0.0f;
    int sum_exp = 0;
    bool has_nan = false;
    bool s_nan = ort_is_nan_bits(scale_val);
    bool s_inf = ort_is_inf_bits(scale_val);
    bool s_neg = (as_type<uint>(scale_val) & 0x80000000u) != 0u;
    int es = 0;
    float ms_abs = (!s_nan && !s_inf && !ort_is_zero_bits(scale_val))
        ? fabs(ort_unpack_finite_f32(scale_val, es))
        : 0.0f;

    for (int token = 0; token < total; ++token) {
        bool from_cache = token < past;
        size_t kv_off;
        if (from_cache) {
            int page = table[table_base + token / BLOCK];
            kv_off = ((size_t(page) * BLOCK + token % BLOCK) * KV + kh) * D;
        } else {
            kv_off = (size_t(token - past) * KV + kh) * D;
        }
        float v[E];
        bool l_nan = false;
        bool l_pinf = false;
        bool l_ninf = false;
        bool l_fin = false;
        long acc[19] = {};
        for (int j = 0; j < E; ++j) {
            uint d = lane * E + j;
            int ki = from_cache ? int(keys[kv_off + d]) : int(new_key[kv_off + d]);
            v[j] = from_cache ? float(values[kv_off + d]) : float(new_value[kv_off + d]);
            float q_d = qv[j];
            float ks_d = ks[j];
            bool c_nan = s_nan || ort_is_nan_bits(ks_d) || ort_is_nan_bits(q_d);
            bool c_inf = s_inf || ort_is_inf_bits(ks_d) || ort_is_inf_bits(q_d);
            bool c_zero = ort_is_zero_bits(scale_val) || ort_is_zero_bits(ks_d)
                || ort_is_zero_bits(q_d) || (ki == 0);
            if (c_nan || (c_inf && c_zero)) {
                l_nan = true;
            } else if (c_inf) {
                uint sign = (as_type<uint>(scale_val) ^ as_type<uint>(ks_d)
                             ^ as_type<uint>(q_d) ^ ((ki < 0) ? 0x80000000u : 0u))
                    & 0x80000000u;
                if (sign != 0u) {
                    l_ninf = true;
                } else {
                    l_pinf = true;
                }
            } else if (!c_zero) {
                ort_kulisch_add_term(acc, q_d, ks_d, ki);
                l_fin = true;
            }
        }
        bool g_nan = simd_any(l_nan);
        bool g_pinf = simd_any(l_pinf);
        bool g_ninf = simd_any(l_ninf);
        bool g_fin = simd_any(l_fin);
        if (has_nan || g_nan || (g_pinf && g_ninf)) {
            has_nan = true;
            continue;
        }
        if (g_ninf) {
            for (int j = 0; j < E; ++j) {
                v_flags[j] |= 1u;
            }
            continue;
        }
        if (!g_pinf && g_fin) {
            for (int i = 0; i < 19; ++i) {
                acc[i] = ort_simd_sum_long(acc[i]);
            }
        }
        float l_span_nat = 0.0f;
        float l_diff_hi = 0.0f;
        float l_diff_lo = 0.0f;
        float l_prev_diff_hi = 0.0f;
        float l_prev_diff_lo = 0.0f;
        int l_flags = 0;
        if (lane == 0) {
            OrtKulisch dot_k = g_pinf
                ? ort_kulisch_pos_inf()
                : (g_fin ? ort_kulisch_from_acc(acc, s_neg) : ort_kulisch_zero());
            OrtKulisch prev_max_k = ort_kulisch_load_tg(max_acc_tg);
            OrtKulisch prev_min_k = ort_kulisch_load_tg(min_acc_tg);
            OrtKulisch next_max_k = ort_kulisch_gt(dot_k, prev_max_k) ? dot_k : prev_max_k;
            OrtKulisch next_min_k = ort_kulisch_lt(dot_k, prev_min_k) ? dot_k : prev_min_k;
            bool next_max_fin = ort_kulisch_is_finite(next_max_k);
            bool next_min_fin = ort_kulisch_is_finite(next_min_k);
            l_span_nat = (next_max_fin && next_min_fin)
                ? ort_kulisch_diff_f32(next_max_k, next_min_k, ms_abs, es)
                : 0.0f;
            float2 l_diff = ort_kulisch_diff_df(dot_k, next_max_k, ms_abs, es);
            l_diff_hi = l_diff.x;
            l_diff_lo = l_diff.y;
            bool prev_is_neg_inf = ort_kulisch_is_neg_inf(prev_max_k);
            float2 l_prev_diff = prev_is_neg_inf
                ? float2(0.0f, 0.0f)
                : ort_kulisch_diff_df(prev_max_k, next_max_k, ms_abs, es);
            l_prev_diff_hi = l_prev_diff.x;
            l_prev_diff_lo = l_prev_diff.y;
            l_flags = (next_max_fin ? 1 : 0) | (next_min_fin ? 2 : 0)
                | (prev_is_neg_inf ? 4 : 0)
                | (ort_kulisch_eq(prev_max_k, next_max_k) ? 8 : 0);
            ort_kulisch_store_tg(max_acc_tg, next_max_k);
            ort_kulisch_store_tg(min_acc_tg, next_min_k);
        }
        float span_nat = simd_broadcast(l_span_nat, 0);
        float2 diff_df = float2(
            simd_broadcast(l_diff_hi, 0),
            simd_broadcast(l_diff_lo, 0));
        float2 prev_diff_df = float2(
            simd_broadcast(l_prev_diff_hi, 0),
            simd_broadcast(l_prev_diff_lo, 0));
        int flags = simd_broadcast(l_flags, 0);
        bool next_max_fin = (flags & 1) != 0;
        bool next_min_fin = (flags & 2) != 0;
        bool prev_is_neg_inf = (flags & 4) != 0;
        bool prev_eq_next = (flags & 8) != 0;
        if (ort_is_nan_bits(diff_df.x) || ort_is_nan_bits(diff_df.y)) {
            has_nan = true;
            continue;
        }
        bool zero_weight = (diff_df.x < -745.133219f)
            || (next_max_fin && next_min_fin && span_nat > 745.133219f);
        for (int j = 0; j < E; ++j) {
            v_flags[j] |= zero_weight
                ? 1u
                : ((v[j] > 0.0f) ? 2u : ((v[j] < 0.0f) ? 4u : 1u));
        }
        float w_hi = 0.0f;
        float w_lo = 0.0f;
        int w_exp = 0;
        ort_exp_scaled_df(diff_df, w_hi, w_lo, w_exp);
        if (prev_is_neg_inf) {
            sum_hi = w_hi;
            sum_lo = w_lo;
            sum_exp = w_exp;
            for (int j = 0; j < E; ++j) {
                out_hi[j] = 0.0f;
                out_lo[j] = 0.0f;
                out_exp[j] = 0;
                if (!ort_is_zero_bits(w_hi) && v[j] != 0.0f) {
                    max_term_log2[j] = float(w_exp) + log2(w_hi * fabs(v[j]));
                    has_nz_term[j] = 1u;
                } else {
                    max_term_log2[j] = 0.0f;
                    has_nz_term[j] = 0u;
                }
                ort_exp_df_add_scaled_f32(out_hi[j], out_lo[j], out_exp[j], w_hi, w_lo, w_exp, v[j]);
            }
        } else {
            if (!prev_eq_next) {
                if (ort_is_nan_bits(prev_diff_df.x) || ort_is_nan_bits(prev_diff_df.y)) {
                    has_nan = true;
                    continue;
                }
                float f_hi = 0.0f;
                float f_lo = 0.0f;
                int f_exp = 0;
                ort_exp_scaled_df(prev_diff_df, f_hi, f_lo, f_exp);
                ort_exp_df_mul_df(sum_hi, sum_lo, sum_exp, f_hi, f_lo, f_exp);
                float shift_log2 = prev_diff_df.x * 1.4426950408889634f;
                for (int j = 0; j < E; ++j) {
                    ort_exp_df_mul_df(out_hi[j], out_lo[j], out_exp[j], f_hi, f_lo, f_exp);
                    if (has_nz_term[j] != 0u) {
                        max_term_log2[j] += shift_log2;
                    }
                }
            }
            ort_exp_df_add(sum_hi, sum_lo, sum_exp, w_hi, w_lo, w_exp);
            for (int j = 0; j < E; ++j) {
                if (!ort_is_zero_bits(w_hi) && v[j] != 0.0f) {
                    float t_log2 = float(w_exp) + log2(w_hi * fabs(v[j]));
                    max_term_log2[j] = (has_nz_term[j] != 0u)
                        ? max(max_term_log2[j], t_log2)
                        : t_log2;
                    if (has_nz_term[j] < 3u) {
                        has_nz_term[j] += 1u;
                    }
                }
                ort_exp_df_add_scaled_f32(out_hi[j], out_lo[j], out_exp[j], w_hi, w_lo, w_exp, v[j]);
                if (!ort_is_zero_bits(out_hi[j]) && !ort_is_nan_bits(out_hi[j])) {
                    float o_log2 = float(out_exp[j]) + log2(fabs(out_hi[j]));
                    max_term_log2[j] = (has_nz_term[j] != 0u)
                        ? max(max_term_log2[j], o_log2)
                        : o_log2;
                }
            }
        }
    }

    if (has_nan || ort_is_nan_bits(sum_hi) || ort_is_inf_bits(sum_hi) || !(sum_hi > 0.0f)) {
        for (int j = 0; j < E; ++j) {
            output[q_base + lane * E + j] = T(as_type<float>(0x7FC00000u));
        }
        return;
    }

    // Detect severe PV cancellation on any finite nonzero value_scales dim and replay
    // only those dims with exact 320-bit fixed-point exp(-|diff|) and a 448-bit Kulisch
    // superaccumulator against the final exact max.
    constexpr float CANCEL_THRESH = (sizeof(T) == 2) ? 20.0f : 14.0f;
    bool need_kulisch_j[E] = {};
    bool any_need_kulisch = false;
    for (int j = 0; j < E; ++j) {
        float vs_d = vs[j];
        if (!ort_is_nan_bits(vs_d) && !ort_is_inf_bits(vs_d) && !ort_is_zero_bits(vs_d)
            && !ort_is_nan_bits(out_hi[j]) && !ort_is_nan_bits(out_lo[j])
            && has_nz_term[j] >= 2u && max_term_log2[j] > -350.0f) {
            if (ort_is_zero_bits(out_hi[j])
                || (max_term_log2[j] - (float(out_exp[j]) + log2(fabs(out_hi[j])))
                    > CANCEL_THRESH)) {
                need_kulisch_j[j] = true;
                any_need_kulisch = true;
            }
        }
    }
    if (simd_any(any_need_kulisch)) {
        for (int j = 0; j < E; ++j) {
            if (!simd_any(need_kulisch_j[j])) {
                continue;
            }
            OrtPvKulisch kacc = {};
            uint dj = lane * E + j;
            for (int token = 0; token < total; ++token) {
                bool from_cache = token < past;
                size_t kv_off;
                if (from_cache) {
                    int page = table[table_base + token / BLOCK];
                    kv_off = ((size_t(page) * BLOCK + token % BLOCK) * KV + kh) * D;
                } else {
                    kv_off = (size_t(token - past) * KV + kh) * D;
                }
                bool l_ninf = false;
                bool l_fin = false;
                long acc[19] = {};
                for (int jj = 0; jj < E; ++jj) {
                    uint d = lane * E + jj;
                    int ki = from_cache ? int(keys[kv_off + d]) : int(new_key[kv_off + d]);
                    float q_d = qv[jj];
                    float ks_d = ks[jj];
                    bool c_inf = s_inf || ort_is_inf_bits(ks_d) || ort_is_inf_bits(q_d);
                    bool c_zero = ort_is_zero_bits(scale_val) || ort_is_zero_bits(ks_d)
                        || ort_is_zero_bits(q_d) || (ki == 0);
                    if (c_inf && !c_zero) {
                        uint sign = (as_type<uint>(scale_val) ^ as_type<uint>(ks_d)
                                     ^ as_type<uint>(q_d) ^ ((ki < 0) ? 0x80000000u : 0u))
                            & 0x80000000u;
                        if (sign != 0u) {
                            l_ninf = true;
                        }
                    } else if (!c_zero) {
                        ort_kulisch_add_term(acc, q_d, ks_d, ki);
                        l_fin = true;
                    }
                }
                if (simd_any(l_ninf)) {
                    continue;
                }
                bool g_fin = simd_any(l_fin);
                if (g_fin) {
                    for (int i = 0; i < 19; ++i) {
                        acc[i] = ort_simd_sum_long(acc[i]);
                    }
                }
                uint l_ws[12] = {};
                int l_has_w = 0;
                if (lane == 0) {
                    OrtKulisch dot_k = g_fin
                        ? ort_kulisch_from_acc(acc, s_neg)
                        : ort_kulisch_zero();
                    l_has_w = ort_kulisch_exp_neg_diff(
                        dot_k,
                        ort_kulisch_load_tg(max_acc_tg),
                        ms_abs,
                        es,
                        l_ws) ? 1 : 0;
                }
                if (simd_broadcast(l_has_w, 0) == 0) {
                    continue;
                }
                uint ws[12];
                for (int i = 0; i < 12; ++i) {
                    ws[i] = simd_broadcast(l_ws[i], 0);
                }
                if (need_kulisch_j[j]) {
                    int vj = from_cache
                        ? int(values[kv_off + dj])
                        : int(new_value[kv_off + dj]);
                    ort_pv_kulisch_add_int8(kacc, ws, vj);
                }
            }
            if (need_kulisch_j[j]) {
                ort_pv_kulisch_to_exp_df(kacc, out_hi[j], out_lo[j], out_exp[j]);
            }
        }
    }

    float inv_sum_hi = 0.0f;
    float inv_sum_lo = 0.0f;
    int inv_sum_exp = 0;
    ort_exp_df_inv(sum_hi, sum_lo, sum_exp, inv_sum_hi, inv_sum_lo, inv_sum_exp);
    float ln_sum = (float(sum_exp) + log2(sum_hi)) * 0.69314718f;
    float min_minus_max_l = 0.0f;
    if (lane == 0) {
        min_minus_max_l = ort_kulisch_diff_f32(
            ort_kulisch_load_tg(min_acc_tg),
            ort_kulisch_load_tg(max_acc_tg),
            ms_abs,
            es);
    }
    float min_minus_max = simd_broadcast(min_minus_max_l, 0);
    bool underflow_any = min_minus_max - ln_sum < -745.133219f;
    for (int j = 0; j < E; ++j) {
        uint d = lane * E + j;
        float vs_d = vs[j];
        if (ort_is_nan_bits(vs_d)) {
            output[q_base + d] = T(as_type<float>(0x7FC00000u));
        } else if (ort_is_inf_bits(vs_d)) {
            uchar vf = v_flags[j] | (underflow_any ? 1u : 0u);
            if (vf == 0u || (vf & 1u) != 0u || (vf & 6u) == 6u) {
                output[q_base + d] = T(as_type<float>(0x7FC00000u));
            } else if ((vf & 2u) != 0u) {
                output[q_base + d] = T(vs_d);
            } else {
                output[q_base + d] = T(-vs_d);
            }
        } else {
            int e_vs = 0;
            float m_vs = ort_unpack_finite_f32(vs_d, e_vs);
            if (ort_is_nan_bits(out_hi[j]) || ort_is_nan_bits(out_lo[j])) {
                output[q_base + d] = T(as_type<float>(0x7FC00000u));
            } else if (ort_is_zero_bits(m_vs) || ort_is_zero_bits(out_hi[j])) {
                output[q_base + d] = T(0.0f);
            } else {
                float r_hi = out_hi[j];
                float r_lo = out_lo[j];
                int r_exp = out_exp[j];
                ort_exp_df_mul_df(r_hi, r_lo, r_exp, inv_sum_hi, inv_sum_lo, inv_sum_exp);
                ort_exp_df_mul_df(r_hi, r_lo, r_exp, m_vs, 0.0f, e_vs);
                float res = ort_safe_ldexp(r_hi + r_lo, r_exp);
                output[q_base + d] = T(res);
            }
        }
    }
