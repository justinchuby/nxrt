
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

inline bool ort_is_nan_bits(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool ort_is_inf_bits(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

inline bool ort_is_zero_bits(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) == 0u;
}

inline bool ort_is_subnormal_bits(float x) {
    uint mag = as_type<uint>(x) & 0x7FFFFFFFu;
    return mag != 0u && mag < 0x00800000u;
}

inline float ort_unpack_finite_f32(float x, thread int& exp) {
    uint bits = as_type<uint>(x);
    uint sign = bits & 0x80000000u;
    uint mag = bits & 0x7FFFFFFFu;
    if (mag == 0u) {
        exp = 0;
        return as_type<float>(sign);
    }
    int raw_e = int(mag >> 23);
    uint mant = mag & 0x007FFFFFu;
    if (raw_e == 0) {
        int shift = int(clz(mant)) - 8;
        mant = (mant << uint(shift)) & 0x007FFFFFu;
        exp = -125 - shift;
    } else {
        exp = raw_e - 126;
    }
    return as_type<float>(sign | 0x3F000000u | mant);
}

inline float ort_safe_ldexp(float m, int exp) {
    if (ort_is_zero_bits(m) || ort_is_nan_bits(m) || ort_is_inf_bits(m)) {
        return m;
    }
    int em = 0;
    float fm = ort_unpack_finite_f32(m, em);
    uint fbits = as_type<uint>(fm);
    uint sign = fbits & 0x80000000u;
    uint mant = fbits & 0x007FFFFFu;
    int cexp = clamp(exp, -10000, 10000);
    int total_e = em + cexp;
    if (total_e > 128) {
        return as_type<float>(sign | 0x7F800000u);
    }
    if (total_e <= -126) {
        if (total_e < -149) {
            return as_type<float>(sign);
        }
        uint mant24 = 0x00800000u | mant;
        uint rshift = uint(-125 - total_e);
        uint sub = mant24 >> rshift;
        uint rem = mant24 & ((1u << rshift) - 1u);
        uint half_bit = 1u << (rshift - 1u);
        if (rem > half_bit || (rem == half_bit && (sub & 1u) != 0u)) {
            sub += 1u;
        }
        return as_type<float>(sign | sub);
    }
    return as_type<float>(sign | (uint(total_e + 126) << 23) | mant);
}

inline float2 ort_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

inline float2 ort_two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

inline void ort_df_add_df(thread float& hi, thread float& lo, float b_hi, float b_lo) {
    float2 s = ort_two_sum(hi, b_hi);
    float2 t = ort_two_sum(lo, b_lo);
    float2 c = ort_two_sum(s.x, s.y + t.x);
    float2 r = ort_two_sum(c.x, c.y + t.y);
    hi = r.x;
    lo = r.y;
}

inline void ort_df_add_prod(thread float& hi, thread float& lo, float a, float b) {
    float2 p = ort_two_prod(a, b);
    ort_df_add_df(hi, lo, p.x, p.y);
}

inline void ort_df_scale(thread float& hi, thread float& lo, float f) {
    float2 p = ort_two_prod(hi, f);
    float2 r = ort_two_sum(p.x, fma(lo, f, p.y));
    hi = r.x;
    lo = r.y;
}

inline void ort_df_scale_ldexp(thread float& hi, thread float& lo, float cf, int ck) {
    ort_df_scale(hi, lo, cf);
    hi = ort_safe_ldexp(hi, ck);
    lo = ort_safe_ldexp(lo, ck);
}

inline bool ort_df_gt(float a_hi, float a_lo, float b_hi, float b_lo) {
    return (a_hi > b_hi) || (a_hi == b_hi && a_lo > b_lo);
}

inline bool ort_df_lt(float a_hi, float a_lo, float b_hi, float b_lo) {
    return (a_hi < b_hi) || (a_hi == b_hi && a_lo < b_lo);
}

inline void ort_df_mul_df(thread float& a_hi, thread float& a_lo, float b_hi, float b_lo) {
    float2 p = ort_two_prod(a_hi, b_hi);
    float err = fma(a_hi, b_lo, fma(a_lo, b_hi, p.y));
    float2 r = ort_two_sum(p.x, err);
    a_hi = r.x;
    a_lo = r.y;
}

inline float2 ort_df_sub_df(float a_hi, float a_lo, float b_hi, float b_lo) {
    if (ort_is_nan_bits(a_hi) || ort_is_nan_bits(b_hi)) {
        return float2(as_type<float>(0x7FC00000u), 0.0f);
    }
    if (ort_is_inf_bits(a_hi) || ort_is_inf_bits(b_hi)) {
        return float2(a_hi - b_hi, 0.0f);
    }
    float diff_hi = a_hi - b_hi;
    if (ort_is_inf_bits(diff_hi)) {
        return float2(diff_hi, 0.0f);
    }
    float hi = a_hi;
    float lo = a_lo;
    ort_df_add_df(hi, lo, -b_hi, -b_lo);
    return float2(hi, lo);
}

inline float ort_df_sub_f32(float a_hi, float a_lo, float b_hi, float b_lo) {
    float2 d = ort_df_sub_df(a_hi, a_lo, b_hi, b_lo);
    return d.x + d.y;
}

// Extended-exponent double-float logit score: represents (hi + lo) * 2^exp.
// Normal scores (|x| < 2^120) use exp == 0; huge finite scores (|x| >= 2^120) store
// |hi| in [2^63, 2^64) with exp >= 57 so finite logits > FLT_MAX never overflow to +-inf.
struct OrtScore {
    float hi;
    float lo;
    int exp;
};

inline OrtScore ort_score_from_f32(float x) {
    return {x, 0.0f, 0};
}

inline OrtScore ort_score_neg_inf() {
    return {-INFINITY, 0.0f, 0};
}

inline OrtScore ort_score_pos_inf() {
    return {INFINITY, 0.0f, 0};
}

inline OrtScore ort_score_nan() {
    return {as_type<float>(0x7FC00000u), 0.0f, 0};
}

inline bool ort_score_is_nan(OrtScore s) {
    return ort_is_nan_bits(s.hi) || ort_is_nan_bits(s.lo);
}

inline bool ort_score_is_finite(OrtScore s) {
    return ((as_type<uint>(s.hi) & 0x7FFFFFFFu) < 0x7F800000u) && !ort_is_nan_bits(s.lo);
}

inline bool ort_score_is_neg_inf(OrtScore s) {
    return s.exp == 0 && s.hi == -INFINITY;
}

inline OrtScore ort_score_from_df_ldexp(float hi, float lo, int shift) {
    float2 norm = ort_two_sum(hi, lo);
    if (ort_is_nan_bits(norm.x) || ort_is_nan_bits(norm.y)) {
        return ort_score_nan();
    }
    if (ort_is_inf_bits(norm.x) || ort_is_zero_bits(norm.x)) {
        return {norm.x, 0.0f, 0};
    }
    int em = 0;
    (void)ort_unpack_finite_f32(norm.x, em);
    int cshift = clamp(shift, -10000, 10000);
    int total_e = em + cshift;
    if (total_e <= 120) {
        return {ort_safe_ldexp(norm.x, cshift), ort_safe_ldexp(norm.y, cshift), 0};
    }
    int extra = total_e - 64;
    int adj = 64 - em;
    return {ort_safe_ldexp(norm.x, adj), ort_safe_ldexp(norm.y, adj), extra};
}

inline bool ort_score_gt(OrtScore a, OrtScore b) {
    if (ort_score_is_nan(a) || ort_score_is_nan(b)) {
        return false;
    }
    if (!ort_score_is_finite(a) || !ort_score_is_finite(b)) {
        return a.hi > b.hi;
    }
    if (a.exp == b.exp) {
        return ort_df_gt(a.hi, a.lo, b.hi, b.lo);
    }
    if (a.exp > b.exp) {
        int diff_e = a.exp - b.exp;
        if (diff_e > 120) {
            return a.hi > 0.0f;
        }
        return ort_df_gt(
            a.hi, a.lo, ort_safe_ldexp(b.hi, -diff_e), ort_safe_ldexp(b.lo, -diff_e));
    }
    int diff_e = b.exp - a.exp;
    if (diff_e > 120) {
        return b.hi < 0.0f;
    }
    return ort_df_gt(
        ort_safe_ldexp(a.hi, -diff_e), ort_safe_ldexp(a.lo, -diff_e), b.hi, b.lo);
}

inline bool ort_score_lt(OrtScore a, OrtScore b) {
    return ort_score_gt(b, a);
}

inline bool ort_score_eq(OrtScore a, OrtScore b) {
    if (ort_score_is_nan(a) || ort_score_is_nan(b)) {
        return false;
    }
    if (!ort_score_is_finite(a) || !ort_score_is_finite(b)) {
        return a.hi == b.hi;
    }
    if (a.exp == b.exp) {
        return a.hi == b.hi && a.lo == b.lo;
    }
    if (a.exp > b.exp) {
        int diff_e = a.exp - b.exp;
        if (diff_e > 120) {
            return false;
        }
        return a.hi == ort_safe_ldexp(b.hi, -diff_e)
            && a.lo == ort_safe_ldexp(b.lo, -diff_e);
    }
    int diff_e = b.exp - a.exp;
    if (diff_e > 120) {
        return false;
    }
    return ort_safe_ldexp(a.hi, -diff_e) == b.hi
        && ort_safe_ldexp(a.lo, -diff_e) == b.lo;
}

inline float2 ort_score_sub_df(OrtScore a, OrtScore b) {
    if (ort_score_is_nan(a) || ort_score_is_nan(b)) {
        return float2(as_type<float>(0x7FC00000u), 0.0f);
    }
    if (!ort_score_is_finite(a) || !ort_score_is_finite(b)) {
        return float2(a.hi - b.hi, 0.0f);
    }
    float2 d;
    int shift;
    if (a.exp == b.exp) {
        d = ort_df_sub_df(a.hi, a.lo, b.hi, b.lo);
        shift = a.exp;
    } else if (a.exp > b.exp) {
        int diff_e = a.exp - b.exp;
        if (diff_e > 120) {
            return float2((a.hi > 0.0f) ? INFINITY : -INFINITY, 0.0f);
        }
        d = ort_df_sub_df(
            a.hi, a.lo, ort_safe_ldexp(b.hi, -diff_e), ort_safe_ldexp(b.lo, -diff_e));
        shift = a.exp;
    } else {
        int diff_e = b.exp - a.exp;
        if (diff_e > 120) {
            return float2((b.hi > 0.0f) ? -INFINITY : INFINITY, 0.0f);
        }
        d = ort_df_sub_df(
            ort_safe_ldexp(a.hi, -diff_e), ort_safe_ldexp(a.lo, -diff_e), b.hi, b.lo);
        shift = b.exp;
    }
    float r_hi = ort_safe_ldexp(d.x, shift);
    if (ort_is_inf_bits(r_hi) || ort_is_nan_bits(r_hi)) {
        return float2(r_hi, 0.0f);
    }
    return float2(r_hi, ort_safe_ldexp(d.y, shift));
}

inline float ort_score_sub_f32(OrtScore a, OrtScore b) {
    float2 d = ort_score_sub_df(a, b);
    return d.x + d.y;
}

inline void ort_score_simd_max(thread OrtScore& s) {
    for (ushort off = 16; off > 0; off >>= 1) {
        OrtScore o = {
            simd_shuffle_xor(s.hi, off),
            simd_shuffle_xor(s.lo, off),
            simd_shuffle_xor(s.exp, off),
        };
        if (ort_score_gt(o, s)) {
            s = o;
        }
    }
}

// Exact 19-limb fixed-point Kulisch superaccumulator covering the full
// FP32 query * FP32 key_scale * INT8 key dynamic range (bits [-320, +287]).
inline void ort_kulisch_add_term(thread long acc[19], float q_d, float ks_d, int ki) {
    uint bits_q = as_type<uint>(q_d);
    uint bits_ks = as_type<uint>(ks_d);
    uint exp_q_bits = (bits_q >> 23) & 0xFFu;
    uint frac_q = bits_q & 0x7FFFFFu;
    uint mant_q = (exp_q_bits == 0u) ? frac_q : ((1u << 23) | frac_q);
    int e_q = (exp_q_bits == 0u) ? -149 : (int(exp_q_bits) - 150);

    uint exp_ks_bits = (bits_ks >> 23) & 0xFFu;
    uint frac_ks = bits_ks & 0x7FFFFFu;
    uint mant_ks = (exp_ks_bits == 0u) ? frac_ks : ((1u << 23) | frac_ks);
    int e_ks = (exp_ks_bits == 0u) ? -149 : (int(exp_ks_bits) - 150);

    uint abs_k = uint(ki < 0 ? -ki : ki);
    ulong prod_u = (ulong(mant_q) * ulong(mant_ks)) * ulong(abs_k);
    int bit = e_q + e_ks + 320;
    int w = bit >> 5;
    uint sh = uint(bit & 31);
    ulong lo32 = (prod_u << sh) & 0xFFFFFFFFUL;
    ulong mid32 = (prod_u >> (32u - sh)) & 0xFFFFFFFFUL;
    ulong hi32 = (sh == 0u) ? 0UL : (prod_u >> (64u - sh));
    bool neg_term = ((((bits_q ^ bits_ks) & 0x80000000u) != 0u) != (ki < 0));
    long sgn = neg_term ? -1L : 1L;
    acc[w] += sgn * long(lo32);
    acc[w + 1] += sgn * long(mid32);
    acc[w + 2] += sgn * long(hi32);
}

inline long ort_simd_sum_long(long v) {
    for (ushort delta = 16; delta >= 1; delta >>= 1) {
        ulong u = as_type<ulong>(v);
        uint lo = simd_shuffle_xor(uint(u & 0xFFFFFFFFUL), delta);
        uint hi = simd_shuffle_xor(uint(u >> 32), delta);
        v += as_type<long>((ulong(hi) << 32) | ulong(lo));
    }
    return v;
}

inline OrtScore ort_kulisch_finalize(thread long acc[19], float ms, int es) {
    long carry = 0L;
    for (int i = 0; i < 18; ++i) {
        long v = acc[i] + carry;
        long rem = v & 0xFFFFFFFFL;
        acc[i] = rem;
        carry = (v - rem) >> 32;
    }
    acc[18] += carry;
    bool neg = acc[18] < 0L;
    if (neg) {
        long ncarry = 0L;
        for (int i = 0; i < 18; ++i) {
            long v = -acc[i] + ncarry;
            long rem = v & 0xFFFFFFFFL;
            acc[i] = rem;
            ncarry = (v - rem) >> 32;
        }
        acc[18] = -acc[18] + ncarry;
    }
    int top = -1;
    for (int i = 18; i >= 0; --i) {
        if (acc[i] != 0L) {
            top = i;
            break;
        }
    }
    if (top < 0) {
        return ort_score_from_f32(0.0f);
    }
    ulong w0 = ulong(acc[top]);
    ulong w1 = (top >= 1) ? ulong(acc[top - 1]) : 0UL;
    ulong w2 = (top >= 2) ? ulong(acc[top - 2]) : 0UL;
    uint s = uint(clz(w0));
    ulong top64;
    if (s >= 32u) {
        top64 = (w0 << s) | (w1 << (s - 32u)) | ((s == 32u) ? 0UL : (w2 >> (64u - s)));
    } else {
        top64 = (w0 << s) | ((s == 0u) ? 0UL : (w1 >> (32u - s)));
    }
    int exp_lsb = -320 + top * 32 - int(s);
    uint hi24 = uint(top64 >> 40);
    uint lo24 = uint((top64 >> 16) & 0xFFFFFFUL) + uint((top64 >> 15) & 1UL);
    float s_hi = ldexp(float(hi24), -24);
    float s_lo = ldexp(float(lo24), -48);
    int e_sum = exp_lsb + 64;
    if (neg) {
        s_hi = -s_hi;
        s_lo = -s_lo;
    }
    float2 p_hi = ort_two_prod(s_hi, ms);
    float2 r = ort_two_sum(p_hi.x, fma(s_lo, ms, p_hi.y));
    return ort_score_from_df_ldexp(r.x, r.y, e_sum + es);
}

constant uint ORT_KULISCH_FINITE = 0u;
constant uint ORT_KULISCH_POS_INF = 1u;
constant uint ORT_KULISCH_NEG_INF = 2u;
constant uint ORT_KULISCH_NAN = 3u;
constant uint ORT_KULISCH_FAST_SENTINEL = 0xFFFFFFFFu;

struct OrtKulisch {
    uint limbs[19];
    uint kind;
};

inline OrtKulisch ort_kulisch_zero() {
    OrtKulisch out;
    for (int i = 0; i < 19; ++i) {
        out.limbs[i] = 0u;
    }
    out.kind = ORT_KULISCH_FINITE;
    return out;
}

inline OrtKulisch ort_kulisch_neg_inf() {
    OrtKulisch out = ort_kulisch_zero();
    out.kind = ORT_KULISCH_NEG_INF;
    return out;
}

inline OrtKulisch ort_kulisch_pos_inf() {
    OrtKulisch out = ort_kulisch_zero();
    out.kind = ORT_KULISCH_POS_INF;
    return out;
}

inline OrtKulisch ort_kulisch_nan() {
    OrtKulisch out = ort_kulisch_zero();
    out.kind = ORT_KULISCH_NAN;
    return out;
}

inline OrtKulisch ort_kulisch_from_acc(thread long acc[19], bool negate) {
    long norm[19];
    long carry = 0L;
    for (int i = 0; i < 18; ++i) {
        long s = (negate ? -acc[i] : acc[i]) + carry;
        long lo = s & 0xFFFFFFFFL;
        carry = s >> 32;
        norm[i] = lo;
    }
    norm[18] = (negate ? -acc[18] : acc[18]) + carry;
    OrtKulisch out;
    for (int i = 0; i < 18; ++i) {
        out.limbs[i] = uint(ulong(norm[i]));
    }
    out.limbs[18] = as_type<uint>(int(norm[18]));
    out.kind = ORT_KULISCH_FINITE;
    return out;
}

inline OrtKulisch ort_kulisch_load(const device uint* src) {
    OrtKulisch out;
    for (int i = 0; i < 19; ++i) {
        out.limbs[i] = src[i];
    }
    out.kind = src[19];
    return out;
}

inline void ort_kulisch_store(device uint* dst, OrtKulisch v) {
    for (int i = 0; i < 19; ++i) {
        dst[i] = v.limbs[i];
    }
    dst[19] = v.kind;
}

inline OrtKulisch ort_kulisch_load_tg(const threadgroup uint* src) {
    OrtKulisch out;
    for (int i = 0; i < 19; ++i) {
        out.limbs[i] = src[i];
    }
    out.kind = src[19];
    return out;
}

inline void ort_kulisch_store_tg(threadgroup uint* dst, OrtKulisch v) {
    for (int i = 0; i < 19; ++i) {
        dst[i] = v.limbs[i];
    }
    dst[19] = v.kind;
}

inline bool ort_kulisch_is_nan(OrtKulisch v) {
    return v.kind == ORT_KULISCH_NAN;
}

inline bool ort_kulisch_is_finite(OrtKulisch v) {
    return v.kind == ORT_KULISCH_FINITE;
}

inline bool ort_kulisch_is_neg_inf(OrtKulisch v) {
    return v.kind == ORT_KULISCH_NEG_INF;
}

inline bool ort_kulisch_gt(OrtKulisch a, OrtKulisch b) {
    if (a.kind == ORT_KULISCH_NAN || b.kind == ORT_KULISCH_NAN) {
        return false;
    }
    if (a.kind != ORT_KULISCH_FINITE || b.kind != ORT_KULISCH_FINITE) {
        int ra = (a.kind == ORT_KULISCH_POS_INF) ? 1
            : ((a.kind == ORT_KULISCH_NEG_INF) ? -1 : 0);
        int rb = (b.kind == ORT_KULISCH_POS_INF) ? 1
            : ((b.kind == ORT_KULISCH_NEG_INF) ? -1 : 0);
        return ra > rb;
    }
    int ta = as_type<int>(a.limbs[18]);
    int tb = as_type<int>(b.limbs[18]);
    if (ta != tb) {
        return ta > tb;
    }
    for (int i = 17; i >= 0; --i) {
        if (a.limbs[i] != b.limbs[i]) {
            return a.limbs[i] > b.limbs[i];
        }
    }
    return false;
}

inline bool ort_kulisch_lt(OrtKulisch a, OrtKulisch b) {
    return ort_kulisch_gt(b, a);
}

inline bool ort_kulisch_eq(OrtKulisch a, OrtKulisch b) {
    if (a.kind == ORT_KULISCH_NAN || b.kind == ORT_KULISCH_NAN) {
        return false;
    }
    if (a.kind != b.kind) {
        return false;
    }
    if (a.kind != ORT_KULISCH_FINITE) {
        return true;
    }
    for (int i = 0; i < 19; ++i) {
        if (a.limbs[i] != b.limbs[i]) {
            return false;
        }
    }
    return true;
}

inline float2 ort_kulisch_diff_df(OrtKulisch a, OrtKulisch b, float ms_abs, int es) {
    if (a.kind == ORT_KULISCH_NAN || b.kind == ORT_KULISCH_NAN) {
        return float2(as_type<float>(0x7FC00000u), 0.0f);
    }
    if (a.kind != ORT_KULISCH_FINITE || b.kind != ORT_KULISCH_FINITE) {
        float fa = (a.kind == ORT_KULISCH_POS_INF) ? INFINITY
            : ((a.kind == ORT_KULISCH_NEG_INF) ? -INFINITY : 0.0f);
        float fb = (b.kind == ORT_KULISCH_POS_INF) ? INFINITY
            : ((b.kind == ORT_KULISCH_NEG_INF) ? -INFINITY : 0.0f);
        return float2(fa - fb, 0.0f);
    }
    if (ort_is_zero_bits(ms_abs)) {
        return float2(0.0f, 0.0f);
    }
    long diff[19];
    for (int i = 0; i < 18; ++i) {
        diff[i] = long(ulong(a.limbs[i])) - long(ulong(b.limbs[i]));
    }
    diff[18] = long(as_type<int>(a.limbs[18])) - long(as_type<int>(b.limbs[18]));
    OrtScore s = ort_kulisch_finalize(diff, ms_abs, es);
    if (ort_score_is_nan(s)) {
        return float2(as_type<float>(0x7FC00000u), 0.0f);
    }
    if (!ort_score_is_finite(s)) {
        return float2(s.hi, 0.0f);
    }
    if (s.exp > 0) {
        return float2(((as_type<uint>(s.hi) & 0x80000000u) != 0u) ? -INFINITY : INFINITY, 0.0f);
    }
    return float2(s.hi, s.lo);
}

inline float ort_kulisch_diff_f32(OrtKulisch a, OrtKulisch b, float ms_abs, int es) {
    float2 d = ort_kulisch_diff_df(a, b, ms_abs, es);
    return d.x + d.y;
}

// Normalized exponent-scaled double-float: (hi + lo) * 2^exp with |hi| in [0.5, 1) or exact zero.
inline void ort_exp_df_norm(thread float& hi, thread float& lo, thread int& exp) {
    float2 s = ort_two_sum(hi, lo);
    if (ort_is_nan_bits(s.x) || ort_is_nan_bits(s.y)) {
        hi = as_type<float>(0x7FC00000u);
        lo = 0.0f;
        exp = 0;
        return;
    }
    if (ort_is_inf_bits(s.x)) {
        hi = s.x;
        lo = 0.0f;
        exp = 0;
        return;
    }
    if (ort_is_zero_bits(s.x)) {
        hi = 0.0f;
        lo = 0.0f;
        exp = 0;
        return;
    }
    int e_s = 0;
    float m_hi = ort_unpack_finite_f32(s.x, e_s);
    float m_lo = ort_safe_ldexp(s.y, -e_s);
    hi = m_hi;
    lo = m_lo;
    exp += e_s;
}

inline void ort_exp_df_add(
    thread float& a_hi,
    thread float& a_lo,
    thread int& a_exp,
    float b_hi,
    float b_lo,
    int b_exp) {
    if (ort_is_nan_bits(a_hi) || ort_is_nan_bits(b_hi)) {
        a_hi = as_type<float>(0x7FC00000u);
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_inf_bits(a_hi) || ort_is_inf_bits(b_hi)) {
        if (ort_is_inf_bits(a_hi) && ort_is_inf_bits(b_hi)
            && ((as_type<uint>(a_hi) ^ as_type<uint>(b_hi)) & 0x80000000u) != 0u) {
            a_hi = as_type<float>(0x7FC00000u);
        } else {
            a_hi = ort_is_inf_bits(a_hi) ? a_hi : b_hi;
        }
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_zero_bits(b_hi)) {
        return;
    }
    if (ort_is_zero_bits(a_hi)) {
        a_hi = b_hi;
        a_lo = b_lo;
        a_exp = b_exp;
        return;
    }
    if (b_exp > a_exp) {
        float th = a_hi;
        float tl = a_lo;
        int te = a_exp;
        a_hi = b_hi;
        a_lo = b_lo;
        a_exp = b_exp;
        b_hi = th;
        b_lo = tl;
        b_exp = te;
    }
    int shift = a_exp - b_exp;
    if (shift > 60) {
        return;
    }
    float sb_hi = ort_safe_ldexp(b_hi, -shift);
    float sb_lo = ort_safe_ldexp(b_lo, -shift);
    ort_df_add_df(a_hi, a_lo, sb_hi, sb_lo);
    ort_exp_df_norm(a_hi, a_lo, a_exp);
}

inline void ort_exp_df_mul_df(
    thread float& a_hi,
    thread float& a_lo,
    thread int& a_exp,
    float b_hi,
    float b_lo,
    int b_exp) {
    if (ort_is_nan_bits(a_hi) || ort_is_nan_bits(b_hi)) {
        a_hi = as_type<float>(0x7FC00000u);
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_inf_bits(a_hi) || ort_is_inf_bits(b_hi)) {
        if (ort_is_zero_bits(a_hi) || ort_is_zero_bits(b_hi)) {
            a_hi = as_type<float>(0x7FC00000u);
        } else {
            uint sgn = (as_type<uint>(a_hi) ^ as_type<uint>(b_hi)) & 0x80000000u;
            a_hi = as_type<float>(sgn | 0x7F800000u);
        }
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_zero_bits(a_hi) || ort_is_zero_bits(b_hi)) {
        a_hi = 0.0f;
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    float2 p = ort_two_prod(a_hi, b_hi);
    float err = fma(a_hi, b_lo, fma(a_lo, b_hi, p.y));
    a_hi = p.x;
    a_lo = err;
    a_exp += b_exp;
    ort_exp_df_norm(a_hi, a_lo, a_exp);
}

inline void ort_exp_df_add_scaled_f32(
    thread float& a_hi,
    thread float& a_lo,
    thread int& a_exp,
    float w_hi,
    float w_lo,
    int w_exp,
    float v) {
    if (ort_is_nan_bits(v) || ort_is_nan_bits(w_hi)
        || (ort_is_inf_bits(w_hi) && ort_is_zero_bits(v))) {
        a_hi = as_type<float>(0x7FC00000u);
        a_lo = 0.0f;
        a_exp = 0;
        return;
    }
    if (ort_is_zero_bits(v) || ort_is_zero_bits(w_hi)) {
        return;
    }
    int e_v = 0;
    float m_v = ort_unpack_finite_f32(v, e_v);
    float t_hi = w_hi;
    float t_lo = w_lo;
    int t_exp = w_exp;
    ort_exp_df_mul_df(t_hi, t_lo, t_exp, m_v, 0.0f, e_v);
    ort_exp_df_add(a_hi, a_lo, a_exp, t_hi, t_lo, t_exp);
}

inline void ort_exp_df_inv(
    float a_hi,
    float a_lo,
    int a_exp,
    thread float& inv_hi,
    thread float& inv_lo,
    thread int& inv_exp) {
    float q1 = 1.0f / a_hi;
    float2 p = ort_two_prod(q1, a_hi);
    float rem = ((1.0f - p.x) - p.y) - q1 * a_lo;
    inv_hi = q1;
    inv_lo = rem * q1;
    inv_exp = -a_exp;
    ort_exp_df_norm(inv_hi, inv_lo, inv_exp);
}

// 48-bit accuracy exp(x.x + x.y) = (hi + lo) * 2^exp2_k with hi in [0.5, 1) (or 0 / inf / NaN).
inline void ort_exp_scaled_df(
    float2 x,
    thread float& hi,
    thread float& lo,
    thread int& exp2_k) {
    if (ort_is_nan_bits(x.x) || ort_is_nan_bits(x.y)) {
        hi = as_type<float>(0x7FC00000u);
        lo = 0.0f;
        exp2_k = 0;
        return;
    }
    if (ort_is_zero_bits(x.x) && ort_is_zero_bits(x.y)) {
        hi = 0.5f;
        lo = 0.0f;
        exp2_k = 1;
        return;
    }
    if (x.x <= -100000.0f) {
        hi = 0.0f;
        lo = 0.0f;
        exp2_k = 0;
        return;
    }
    if (x.x >= 100000.0f) {
        hi = INFINITY;
        lo = 0.0f;
        exp2_k = 0;
        return;
    }
    constexpr float ORT_LOG2E = 1.4426950408889634f;
    int k = int(rint(x.x * ORT_LOG2E));
    float fk = float(k);
    constexpr float LN2_HI = 6.931471825e-01f;
    constexpr float LN2_MID = -1.904654212e-09f;
    constexpr float LN2_LO = -8.783183739e-17f;
    float r_hi = x.x;
    float r_lo = x.y;
    float2 p1 = ort_two_prod(fk, LN2_HI);
    ort_df_add_df(r_hi, r_lo, -p1.x, -p1.y);
    float2 p2 = ort_two_prod(fk, LN2_MID);
    ort_df_add_df(r_hi, r_lo, -p2.x, -p2.y);
    ort_df_add_df(r_hi, r_lo, -(fk * LN2_LO), 0.0f);

    float e_hi = 1.0f;
    float e_lo = 0.0f;
    if (fabs(r_hi) < 1e-16f) {
        ort_df_add_df(e_hi, e_lo, r_hi, r_lo);
    } else {
        float p_hi = 1.605904437e-10f;
        float p_lo = -5.352526512e-18f;
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.087675588e-09f, 1.108283915e-16f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.505210794e-08f, 4.417623045e-16f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.755731998e-07f, -7.575112209e-15f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.755731884e-06f, 3.793571224e-14f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 2.480158764e-05f, -3.406996094e-13f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 1.984127011e-04f, -2.725596875e-12f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 1.388888923e-03f, -3.363109444e-11f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 8.333333768e-03f, -4.346172033e-10f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 4.166666791e-02f, -1.241763470e-09f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 1.666666716e-01f, -4.967053879e-09f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 5.000000000e-01f, 0.0f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(p_hi, p_lo, 1.0f, 0.0f);
        ort_df_mul_df(p_hi, p_lo, r_hi, r_lo);
        ort_df_add_df(e_hi, e_lo, p_hi, p_lo);
    }
    exp2_k = k;
    ort_exp_df_norm(e_hi, e_lo, exp2_k);
    hi = e_hi;
    lo = e_lo;
}

// Exact 320-bit fixed-point ln(2) = floor(ln(2) * 2^320), little-endian limbs ([0]=2^-320 .. [9]=2^-32).
constant uint ORT_LN2_320[10] = {
    0x6DEBAC98u, 0xE7B87620u, 0x8BAAFA2Bu, 0x8A0D175Bu, 0x7298B62Du,
    0x40F34326u, 0x03F2F6AFu, 0xC9E3B398u, 0xD1CF79ABu, 0xB17217F7u,
};

inline void ort_fp320_mul_11x10(
    const thread uint a[11],
    const thread uint b[10],
    thread uint out[11]) {
    ulong prod[22] = {};
    for (int i = 0; i < 11; ++i) {
        uint ai = a[i];
        if (ai == 0u) {
            continue;
        }
        for (int j = 0; j < 10; ++j) {
            ulong p = ulong(ai) * ulong(b[j]);
            prod[i + j] += p & 0xFFFFFFFFUL;
            prod[i + j + 1] += p >> 32;
        }
    }
    ulong carry = 0UL;
    for (int k = 0; k < 21; ++k) {
        ulong s = prod[k] + carry;
        prod[k] = s & 0xFFFFFFFFUL;
        carry = s >> 32;
    }
    carry = (prod[9] >> 31) & 1UL;
    for (int i = 0; i < 11; ++i) {
        ulong s = prod[i + 10] + carry;
        out[i] = uint(s & 0xFFFFFFFFUL);
        carry = s >> 32;
    }
}

inline void ort_fp320_mul_11x11(
    const thread uint a[11],
    const thread uint b[11],
    thread uint out[11]) {
    ulong prod[23] = {};
    for (int i = 0; i < 11; ++i) {
        uint ai = a[i];
        if (ai == 0u) {
            continue;
        }
        for (int j = 0; j < 11; ++j) {
            ulong p = ulong(ai) * ulong(b[j]);
            prod[i + j] += p & 0xFFFFFFFFUL;
            prod[i + j + 1] += p >> 32;
        }
    }
    ulong carry = 0UL;
    for (int k = 0; k < 22; ++k) {
        ulong s = prod[k] + carry;
        prod[k] = s & 0xFFFFFFFFUL;
        carry = s >> 32;
    }
    carry = (prod[9] >> 31) & 1UL;
    for (int i = 0; i < 11; ++i) {
        ulong s = prod[i + 10] + carry;
        out[i] = uint(s & 0xFFFFFFFFUL);
        carry = s >> 32;
    }
}

inline void ort_fp320_div_11_u32(thread uint a[11], uint d) {
    ulong rem = 0UL;
    for (int i = 10; i >= 0; --i) {
        ulong cur = (rem << 32) | ulong(a[i]);
        a[i] = uint(cur / ulong(d));
        rem = cur % ulong(d);
    }
}

inline bool ort_fp320_ge_11(const thread uint a[11], const thread uint b[11]) {
    for (int i = 10; i >= 0; --i) {
        if (a[i] != b[i]) {
            return a[i] > b[i];
        }
    }
    return true;
}

inline void ort_fp320_mul_ln2(uint k, thread uint out[11]) {
    ulong carry = 0UL;
    for (int i = 0; i < 10; ++i) {
        ulong s = ulong(ORT_LN2_320[i]) * ulong(k) + carry;
        out[i] = uint(s & 0xFFFFFFFFUL);
        carry = s >> 32;
    }
    out[10] = uint(carry);
}

inline void ort_fp320_sub_11(
    const thread uint a[11],
    const thread uint b[11],
    thread uint out[11]) {
    long borrow = 0L;
    for (int i = 0; i < 11; ++i) {
        long d = long(ulong(a[i])) - long(ulong(b[i])) - borrow;
        if (d < 0L) {
            d += 0x100000000L;
            borrow = 1L;
        } else {
            borrow = 0L;
        }
        out[i] = uint(ulong(d));
    }
}

// Compute exp(-x) for 0 <= x < 256 (x[0..9] frac at 2^-320..2^-32, x[10] integer)
// to >312 bits relative precision, shifted into ws[0..11] at base_bit = -352 (ws[11] at 2^0).
inline void ort_fp320_exp_neg(const thread uint x[11], thread uint ws[12]) {
    for (int i = 0; i < 12; ++i) {
        ws[i] = 0u;
    }
    bool is_zero = true;
    for (int i = 0; i < 11; ++i) {
        if (x[i] != 0u) {
            is_zero = false;
            break;
        }
    }
    if (is_zero) {
        ws[11] = 1u;
        return;
    }
    float x_approx = float(x[10]) + ldexp(float(x[9]), -32);
    int k_est = int(floor(x_approx * 1.4426950408889634f)) + 1;
    uint k = uint(clamp(k_est, 1, 370));
    uint kl[11];
    ort_fp320_mul_ln2(k, kl);
    while (!ort_fp320_ge_11(kl, x)) {
        k += 1u;
        ort_fp320_mul_ln2(k, kl);
    }
    uint t[11];
    ort_fp320_sub_11(kl, x, t);
    uint ln2_11[11];
    for (int i = 0; i < 10; ++i) {
        ln2_11[i] = ORT_LN2_320[i];
    }
    ln2_11[10] = 0u;
    while (k > 0u && ort_fp320_ge_11(t, ln2_11)) {
        k -= 1u;
        ort_fp320_sub_11(t, ln2_11, t);
    }
    // u = t / 64 in [0, ln(2)/64) < 2^-6.528; degree-32 Taylor has tail < 2^-329.
    uint u[10];
    for (int i = 0; i < 9; ++i) {
        u[i] = (t[i] >> 6) | (t[i + 1] << 26);
    }
    u[9] = t[9] >> 6;
    uint acc[11];
    for (int i = 0; i < 10; ++i) {
        acc[i] = 0u;
    }
    acc[10] = 1u;
    for (uint n = 32u; n >= 1u; --n) {
        uint tmp[11];
        ort_fp320_mul_11x10(acc, u, tmp);
        ort_fp320_div_11_u32(tmp, n);
        tmp[10] += 1u;
        for (int i = 0; i < 11; ++i) {
            acc[i] = tmp[i];
        }
    }
    for (int s = 0; s < 6; ++s) {
        uint tmp[11];
        ort_fp320_mul_11x11(acc, acc, tmp);
        for (int i = 0; i < 11; ++i) {
            acc[i] = tmp[i];
        }
    }
    // Shift acc (base_bit = -320) right by k into ws[0..11] (base_bit = -352).
    for (int i = 0; i < 11; ++i) {
        uint wi = acc[i];
        if (wi == 0u) {
            continue;
        }
        int rel = 32 * i + 32 - int(k);
        if (rel + 32 <= 0) {
            continue;
        }
        if (rel < 0) {
            ws[0] |= wi >> uint(-rel);
            continue;
        }
        int idx = rel >> 5;
        uint sh = uint(rel & 31);
        if (idx < 12) {
            ws[idx] |= wi << sh;
        }
        if (sh != 0u && idx + 1 < 12) {
            ws[idx + 1] |= wi >> (32u - sh);
        }
    }
}

// Compute exact 320-bit fixed-point exp(-((max_k - dot_k) * ms_abs * 2^es)) into ws[0..11]
// (base_bit = -352). Returns false when the weight is exact zero (dot_k = -Inf or diff >= 256).
inline bool ort_kulisch_exp_neg_diff(
    OrtKulisch dot_k,
    OrtKulisch max_k,
    float ms_abs,
    int es,
    thread uint ws[12]) {
    if (dot_k.kind != ORT_KULISCH_FINITE || max_k.kind != ORT_KULISCH_FINITE) {
        return false;
    }
    if (ort_is_zero_bits(ms_abs)) {
        for (int i = 0; i < 11; ++i) {
            ws[i] = 0u;
        }
        ws[11] = 1u;
        return true;
    }
    long borrow = 0L;
    uint u[19];
    for (int i = 0; i < 18; ++i) {
        long d = long(ulong(max_k.limbs[i])) - long(ulong(dot_k.limbs[i])) - borrow;
        if (d < 0L) {
            d += 0x100000000L;
            borrow = 1L;
        } else {
            borrow = 0L;
        }
        u[i] = uint(ulong(d));
    }
    long top_d = long(as_type<int>(max_k.limbs[18])) - long(as_type<int>(dot_k.limbs[18])) - borrow;
    if (top_d < 0L) {
        for (int i = 0; i < 11; ++i) {
            ws[i] = 0u;
        }
        ws[11] = 1u;
        return true;
    }
    u[18] = uint(ulong(top_d));
    // ms_abs is in [0.5, 1) from ort_unpack_finite_f32, so ms_abs * 2^es = m24 * 2^(es - 24).
    uint m24 = (as_type<uint>(ms_abs) & 0x7FFFFFu) | 0x800000u;
    ulong d_acc[11] = {};
    for (int i = 0; i < 19; ++i) {
        uint ui = u[i];
        if (ui == 0u) {
            continue;
        }
        ulong p = ulong(ui) * ulong(m24);
        int rel = 32 * i + es - 24;
        int top_bit = 63 - int(clz(p));
        if (rel + top_bit >= 328) {
            return false;
        }
        if (rel + 56 <= 0) {
            continue;
        }
        if (rel < 0) {
            p >>= uint(-rel);
            rel = 0;
        }
        int wi = rel >> 5;
        uint sh = uint(rel & 31);
        d_acc[wi] += (p << sh) & 0xFFFFFFFFUL;
        if (wi + 1 < 11) {
            d_acc[wi + 1] += (p >> (32u - sh)) & 0xFFFFFFFFUL;
        }
        if (sh != 0u && wi + 2 < 11) {
            d_acc[wi + 2] += p >> (64u - sh);
        }
    }
    uint x[11];
    ulong carry = 0UL;
    for (int i = 0; i < 10; ++i) {
        ulong s = d_acc[i] + carry;
        x[i] = uint(s & 0xFFFFFFFFUL);
        carry = s >> 32;
    }
    ulong top_x = d_acc[10] + carry;
    if (top_x >= 256UL) {
        return false;
    }
    x[10] = uint(top_x);
    ort_fp320_exp_neg(x, ws);
    return true;
}

// 448-bit signed Kulisch superaccumulator (14 limbs, base_bit = -352) for exact PV sums.
// Accumulates exact integer products int8_v * ws[0..11] with zero rounding residual so any
// exact cancellation (e.g. 3*w - 1*w - 2*w) yields bit-exact zero at every limb.
struct OrtPvKulisch {
    long limbs[14];
};

inline void ort_pv_kulisch_add_int8(
    thread OrtPvKulisch& acc,
    const thread uint ws[12],
    int v) {
    if (v == 0) {
        return;
    }
    long lv = long(v);
    for (int i = 0; i < 12; ++i) {
        uint wi = ws[i];
        if (wi == 0u) {
            continue;
        }
        long p = lv * long(ulong(wi));
        long lo = p & 0xFFFFFFFFL;
        acc.limbs[i] += lo;
        acc.limbs[i + 1] += (p - lo) >> 32;
    }
}

inline void ort_pv_kulisch_to_exp_df(
    OrtPvKulisch acc,
    thread float& out_hi,
    thread float& out_lo,
    thread int& out_exp) {
    long carry = 0L;
    uint mag[14];
    for (int i = 0; i < 13; ++i) {
        long v = acc.limbs[i] + carry;
        long lo = v & 0xFFFFFFFFL;
        mag[i] = uint(ulong(lo));
        carry = (v - lo) >> 32;
    }
    long top_signed = acc.limbs[13] + carry;
    bool neg = top_signed < 0L;
    mag[13] = uint(ulong(top_signed) & 0xFFFFFFFFUL);
    if (neg) {
        uint c = 1u;
        for (int i = 0; i < 14; ++i) {
            uint inv = ~mag[i];
            uint s = inv + c;
            c = (s < inv) ? 1u : 0u;
            mag[i] = s;
        }
    }
    int top = -1;
    for (int i = 13; i >= 0; --i) {
        if (mag[i] != 0u) {
            top = i;
            break;
        }
    }
    if (top < 0) {
        out_hi = 0.0f;
        out_lo = 0.0f;
        out_exp = 0;
        return;
    }
    uint lz = clz(mag[top]);
    int msb = top * 32 + int(31u - lz);
    uint w0 = mag[top];
    uint w1 = (top >= 1) ? mag[top - 1] : 0u;
    uint w2 = (top >= 2) ? mag[top - 2] : 0u;
    ulong top64;
    if (lz == 0u) {
        top64 = (ulong(w0) << 32) | ulong(w1);
    } else {
        top64 = (ulong(w0) << (32u + lz)) | (ulong(w1) << lz) | (ulong(w2) >> (32u - lz));
    }
    ulong mant48 = (top64 >> 16) + ((top64 >> 15) & 1ul);
    int exp_val = msb + 1 - 352;
    if (mant48 >= (1ul << 48)) {
        mant48 >>= 1;
        exp_val += 1;
    }
    uint hi24 = uint(mant48 >> 24);
    uint lo24 = uint(mant48 & 0xFFFFFFul);
    float hi_f = ldexp(float(hi24), -24);
    float lo_f = ldexp(float(lo24), -48);
    if (neg) {
        hi_f = -hi_f;
        lo_f = -lo_f;
    }
    ort_exp_df_norm(hi_f, lo_f, exp_val);
    out_hi = hi_f;
    out_lo = lo_f;
    out_exp = exp_val;
}
