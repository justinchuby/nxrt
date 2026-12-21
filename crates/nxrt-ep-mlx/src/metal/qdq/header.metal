
inline float2 mlx_qdq_two_sum(float a, float b) {
    float hi = precise::fma(1.0f, a, b);
    float bv = precise::fma(-1.0f, a, hi);
    float av = precise::fma(-1.0f, bv, hi);
    float br = precise::fma(-1.0f, bv, b);
    float ar = precise::fma(-1.0f, av, a);
    return float2(hi, precise::fma(1.0f, ar, br));
}
