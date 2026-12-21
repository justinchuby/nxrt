
inline float4 mlx_fp8x4(uint raw) {{
    uint lo = raw & 0x00ff00ffu, hi = (raw >> 8) & 0x00ff00ffu;
    float2 a = float2(as_type<half2>({lo})), c = float2(as_type<half2>({hi}));
    float4 v = float4(a.x, c.x, a.y, c.y);
    return {finish};
}}
