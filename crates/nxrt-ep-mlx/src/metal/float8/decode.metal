
inline float mlx_fp8(uint b) {{
    uint e = (b >> {mantissa_bits}) & {exponent_mask}u;
    uint m = b & {mantissa_mask}u;
    float v = e == 0u ? float(m) * as_type<float>({subnormal}u)
                      : as_type<float>(((e + {rebias}u) << 23) | (m << {shift}));
    v = as_type<float>(as_type<uint>(v) | ((b & 0x80u) << 24));
    return {special};
}}
