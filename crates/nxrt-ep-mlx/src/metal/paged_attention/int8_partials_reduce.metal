
    constexpr int G = H / KV;
    uint h = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint d = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    size_t base = (size_t(h) * NQ + row) * PARTITIONS;
    float scale_val = as_type<float>(uint(SCALE_BITS));
    bool s_nan = ort_is_nan_bits(scale_val);
    bool s_inf = ort_is_inf_bits(scale_val);
    int es_scale = 0;
    float ms_scale_abs = (!s_nan && !s_inf && !ort_is_zero_bits(scale_val))
        ? fabs(ort_unpack_finite_f32(scale_val, es_scale))
        : 0.0f;

    threadgroup float max_tg;
    threadgroup float max_lo_tg;
    threadgroup int max_exp_tg;
    threadgroup uint max_acc_tg[20];
    threadgroup float inv_sum_hi_tg;
    threadgroup float inv_sum_lo_tg;
    threadgroup int inv_sum_exp_tg;
    threadgroup float sum_hi_tg;
    threadgroup int sum_exp_tg;
    threadgroup uint row_nan_tg;
    threadgroup uint row_exact_tg;
    threadgroup uchar sg_cancel_tg[8];

    if (sg == 0) {
        bool row_exact = (maxima_acc[base * 20 + 19] != ORT_KULISCH_FAST_SENTINEL);
        if (lane == 0) {
            row_exact_tg = row_exact ? 1u : 0u;
        }
        if (!row_exact) {
            OrtScore maximum = ort_score_neg_inf();
            bool local_nan = false;
            for (int p = int(lane); p < PARTITIONS; p += 32) {
                float sp_hi = sums[base + p];
                OrtScore mx = {maxima[base + p], maxima_lo[base + p], maxima_exp[base + p]};
                bool sp_nan = ort_is_nan_bits(sp_hi);
                bool mx_nan = ort_score_is_nan(mx);
                if (sp_nan || (!ort_is_zero_bits(sp_hi) && mx_nan)) {
                    local_nan = true;
                } else if (!ort_is_zero_bits(sp_hi) && ort_score_gt(mx, maximum)) {
                    maximum = mx;
                }
            }
            bool any_nan = simd_any(local_nan);
            ort_score_simd_max(maximum);
            bool max_fin = ort_score_is_finite(maximum);
            float s_hi = 0.0f;
            float s_lo = 0.0f;
            int s_exp = 0;
            for (int p = int(lane); p < PARTITIONS; p += 32) {
                float sp_hi = sums[base + p];
                bool p_active = (!any_nan && !ort_is_zero_bits(sp_hi));
                if (p_active && max_fin) {
                    OrtScore mx = {maxima[base + p], maxima_lo[base + p], maxima_exp[base + p]};
                    if (!ort_score_is_neg_inf(mx)) {
                        float2 diff_df = ort_score_sub_df(mx, maximum);
                        if (ort_is_nan_bits(diff_df.x) || ort_is_nan_bits(diff_df.y)) {
                            any_nan = true;
                        } else if (diff_df.x > -100000.0f) {
                            float f_hi = 0.0f;
                            float f_lo = 0.0f;
                            int f_exp = 0;
                            ort_exp_scaled_df(diff_df, f_hi, f_lo, f_exp);
                            float t_hi = sp_hi;
                            float t_lo = sums_lo[base + p];
                            int t_exp = sums_exp[base + p];
                            ort_exp_df_mul_df(t_hi, t_lo, t_exp, f_hi, f_lo, f_exp);
                            ort_exp_df_add(s_hi, s_lo, s_exp, t_hi, t_lo, t_exp);
                        }
                    }
                }
            }
            any_nan = simd_any(any_nan);
            for (ushort off = 16; off > 0; off >>= 1) {
                float o_hi = simd_shuffle_down(s_hi, off);
                float o_lo = simd_shuffle_down(s_lo, off);
                int o_exp = simd_shuffle_down(s_exp, off);
                ort_exp_df_add(s_hi, s_lo, s_exp, o_hi, o_lo, o_exp);
            }
            if (lane == 0) {
                max_tg = maximum.hi;
                max_lo_tg = maximum.lo;
                max_exp_tg = maximum.exp;
                if (any_nan || ort_is_nan_bits(s_hi) || ort_is_inf_bits(s_hi) || !(s_hi > 0.0f)) {
                    row_nan_tg = 1u;
                    inv_sum_hi_tg = 0.0f;
                    inv_sum_lo_tg = 0.0f;
                    inv_sum_exp_tg = 0;
                    sum_hi_tg = 0.0f;
                    sum_exp_tg = 0;
                } else {
                    float inv_hi = 0.0f;
                    float inv_lo = 0.0f;
                    int inv_exp = 0;
                    ort_exp_df_inv(s_hi, s_lo, s_exp, inv_hi, inv_lo, inv_exp);
                    row_nan_tg = 0u;
                    inv_sum_hi_tg = inv_hi;
                    inv_sum_lo_tg = inv_lo;
                    inv_sum_exp_tg = inv_exp;
                    sum_hi_tg = s_hi;
                    sum_exp_tg = s_exp;
                }
            }
        } else {
            bool any_nan = false;
            if (lane == 0) {
                OrtKulisch max_k = ort_kulisch_neg_inf();
                for (int p = 0; p < PARTITIONS; ++p) {
                    float sp_hi = sums[base + p];
                    OrtKulisch mx = ort_kulisch_load(maxima_acc + (base + p) * 20);
                    bool sp_nan = ort_is_nan_bits(sp_hi);
                    bool mx_nan = ort_kulisch_is_nan(mx);
                    if (sp_nan || (!ort_is_zero_bits(sp_hi) && mx_nan)) {
                        any_nan = true;
                    } else if (!ort_is_zero_bits(sp_hi) && ort_kulisch_gt(mx, max_k)) {
                        max_k = mx;
                    }
                }
                ort_kulisch_store_tg(max_acc_tg, max_k);
                row_nan_tg = any_nan ? 1u : 0u;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            any_nan = (row_nan_tg != 0u);
            OrtKulisch max_k = ort_kulisch_load_tg(max_acc_tg);
            bool max_fin = ort_kulisch_is_finite(max_k);
            float s_hi = 0.0f;
            float s_lo = 0.0f;
            int s_exp = 0;
            for (int p = int(lane); p < PARTITIONS; p += 32) {
                float sp_hi = sums[base + p];
                bool p_active = (!any_nan && !ort_is_zero_bits(sp_hi));
                if (p_active && max_fin) {
                    OrtKulisch mx = ort_kulisch_load(maxima_acc + (base + p) * 20);
                    if (!ort_kulisch_is_neg_inf(mx)) {
                        float2 diff_df = ort_kulisch_diff_df(mx, max_k, ms_scale_abs, es_scale);
                        if (ort_is_nan_bits(diff_df.x) || ort_is_nan_bits(diff_df.y)) {
                            any_nan = true;
                        } else if (diff_df.x > -100000.0f) {
                            float f_hi = 0.0f;
                            float f_lo = 0.0f;
                            int f_exp = 0;
                            ort_exp_scaled_df(diff_df, f_hi, f_lo, f_exp);
                            float t_hi = sp_hi;
                            float t_lo = sums_lo[base + p];
                            int t_exp = sums_exp[base + p];
                            ort_exp_df_mul_df(t_hi, t_lo, t_exp, f_hi, f_lo, f_exp);
                            ort_exp_df_add(s_hi, s_lo, s_exp, t_hi, t_lo, t_exp);
                        }
                    }
                }
            }
            any_nan = simd_any(any_nan);
            for (ushort off = 16; off > 0; off >>= 1) {
                float o_hi = simd_shuffle_down(s_hi, off);
                float o_lo = simd_shuffle_down(s_lo, off);
                int o_exp = simd_shuffle_down(s_exp, off);
                ort_exp_df_add(s_hi, s_lo, s_exp, o_hi, o_lo, o_exp);
            }
            if (lane == 0) {
                if (any_nan || ort_is_nan_bits(s_hi) || ort_is_inf_bits(s_hi) || !(s_hi > 0.0f)) {
                    row_nan_tg = 1u;
                    inv_sum_hi_tg = 0.0f;
                    inv_sum_lo_tg = 0.0f;
                    inv_sum_exp_tg = 0;
                    sum_hi_tg = 0.0f;
                    sum_exp_tg = 0;
                } else {
                    float inv_hi = 0.0f;
                    float inv_lo = 0.0f;
                    int inv_exp = 0;
                    ort_exp_df_inv(s_hi, s_lo, s_exp, inv_hi, inv_lo, inv_exp);
                    row_nan_tg = 0u;
                    inv_sum_hi_tg = inv_hi;
                    inv_sum_lo_tg = inv_lo;
                    inv_sum_exp_tg = inv_exp;
                    sum_hi_tg = s_hi;
                    sum_exp_tg = s_exp;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vs = value_scales[(h / G) * D + d];
    bool vs_nan = ort_is_nan_bits(vs);
    bool vs_inf = ort_is_inf_bits(vs);
    if (row_nan_tg != 0u) {
        output[(size_t(h) * NQ + row) * D + d] = T(as_type<float>(0x7FC00000u));
        if (d == 0u) {
            need_kulisch[size_t(h) * NQ + row] = 0u;
        }
        return;
    }
    bool row_exact = (row_exact_tg != 0u);
    OrtScore maximum = {max_tg, max_lo_tg, max_exp_tg};
    OrtKulisch max_k = row_exact ? ort_kulisch_load_tg(max_acc_tg) : ort_kulisch_neg_inf();
    bool dim_cancel = false;
    if (vs_nan) {
        output[(size_t(h) * NQ + row) * D + d] = T(as_type<float>(0x7FC00000u));
    } else if (vs_inf) {
        bool seen_pos = false;
        bool seen_neg = false;
        bool inf_nan = false;
        float ln_sum = (float(sum_exp_tg) + log2(sum_hi_tg)) * 0.69314718f;
        for (int p = 0; p < PARTITIONS; ++p) {
            float val = partials[(base + p) * D + d];
            if (ort_is_nan_bits(val)) {
                inf_nan = true;
                break;
            }
            if (ort_is_zero_bits(sums[base + p])) {
                continue;
            }
            if (!ort_is_zero_bits(val)) {
                float min_diff = row_exact
                    ? ort_kulisch_diff_f32(
                          ort_kulisch_load(minima_acc + (base + p) * 20),
                          max_k,
                          ms_scale_abs,
                          es_scale)
                    : ort_score_sub_f32(
                          {minima[base + p], minima_lo[base + p], minima_exp[base + p]},
                          maximum);
                if (min_diff - ln_sum < -745.133219f) {
                    inf_nan = true;
                    break;
                }
                if (val > 0.0f) {
                    seen_pos = true;
                } else {
                    seen_neg = true;
                }
            }
        }
        if (inf_nan || (seen_pos && seen_neg) || (!seen_pos && !seen_neg)) {
            output[(size_t(h) * NQ + row) * D + d] = T(as_type<float>(0x7FC00000u));
        } else {
            output[(size_t(h) * NQ + row) * D + d] = T((seen_pos ? 1.0f : -1.0f) * vs);
        }
    } else {
        int e_vs = 0;
        float m_vs = ort_unpack_finite_f32(vs, e_vs);
        float res = 0.0f;
        bool val_nan = false;
        if (!ort_is_zero_bits(m_vs) && !ort_is_zero_bits(inv_sum_hi_tg)) {
            float acc_hi = 0.0f;
            float acc_lo = 0.0f;
            int acc_exp = 0;
            float max_part_log2 = 0.0f;
            bool has_nz_part = false;
            for (int p = 0; p < PARTITIONS; ++p) {
                float sp_hi = sums[base + p];
                if (!ort_is_zero_bits(sp_hi)) {
                    bool p_cancel = (partial_cancelled[base + p] != 0u);
                    float val_hi = partials[(base + p) * D + d];
                    float val_lo = partials_lo[(base + p) * D + d];
                    if (ort_is_nan_bits(val_hi) || ort_is_nan_bits(val_lo)) {
                        val_nan = true;
                        dim_cancel = false;
                        break;
                    }
                    if (p_cancel || !ort_is_zero_bits(val_hi)) {
                        float2 diff_df = row_exact
                            ? ort_kulisch_diff_df(
                                  ort_kulisch_load(maxima_acc + (base + p) * 20),
                                  max_k,
                                  ms_scale_abs,
                                  es_scale)
                            : ort_score_sub_df(
                                  {maxima[base + p], maxima_lo[base + p], maxima_exp[base + p]},
                                  maximum);
                        if (diff_df.x > -100000.0f) {
                            float f_hi = 0.0f;
                            float f_lo = 0.0f;
                            int f_exp = 0;
                            ort_exp_scaled_df(diff_df, f_hi, f_lo, f_exp);
                            if (p_cancel && !ort_is_zero_bits(f_hi)
                                && (f_exp - sum_exp_tg + e_vs >= -200)) {
                                dim_cancel = true;
                            }
                            if (!ort_is_zero_bits(val_hi)) {
                                int val_exp = partials_exp[(base + p) * D + d];
                                if (!ort_is_zero_bits(f_hi)
                                    && (val_exp + f_exp) - sum_exp_tg + e_vs >= -170) {
                                    ort_exp_df_mul_df(val_hi, val_lo, val_exp, f_hi, f_lo, f_exp);
                                    if (!ort_is_zero_bits(val_hi)) {
                                        float part_log2 = float(val_exp) + log2(fabs(val_hi));
                                        max_part_log2 = has_nz_part
                                            ? max(max_part_log2, part_log2)
                                            : part_log2;
                                        has_nz_part = true;
                                    }
                                    ort_exp_df_add(acc_hi, acc_lo, acc_exp, val_hi, val_lo, val_exp);
                                }
                            }
                        }
                    }
                }
            }
            constexpr float CANCEL_THRESH = (sizeof(T) == 2) ? 20.0f : 14.0f;
            if (!val_nan && has_nz_part && max_part_log2 > -350.0f) {
                if (ort_is_zero_bits(acc_hi)
                    || (max_part_log2 - (float(acc_exp) + log2(fabs(acc_hi))) > CANCEL_THRESH)) {
                    dim_cancel = true;
                }
            }
            if (!val_nan && !ort_is_zero_bits(acc_hi)) {
                ort_exp_df_mul_df(acc_hi, acc_lo, acc_exp, inv_sum_hi_tg, inv_sum_lo_tg, inv_sum_exp_tg);
                ort_exp_df_mul_df(acc_hi, acc_lo, acc_exp, m_vs, 0.0f, e_vs);
                res = ort_safe_ldexp(acc_hi + acc_lo, acc_exp);
            }
        }
        output[(size_t(h) * NQ + row) * D + d] =
            val_nan ? T(as_type<float>(0x7FC00000u)) : T(res);
    }
    bool sg_any = simd_any(dim_cancel);
    if (lane == 0u) {
        sg_cancel_tg[sg] = uchar(sg_any ? 1u : 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
        uchar any_c = 0u;
        for (int i = 0; i < 8; ++i) {
            any_c |= sg_cancel_tg[i];
        }
        need_kulisch[size_t(h) * NQ + row] = any_c;
    }
