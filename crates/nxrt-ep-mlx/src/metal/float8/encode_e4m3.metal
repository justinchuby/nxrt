
inline uint mlx_e4m3_encode(float x) {
    uint sign = (as_type<uint>(x) >> 24) & 0x80u;
    if (isnan(x)) { return sign | 0x7fu; }
    float a = min(abs(x), 448.0f);
    uint code;
    if (a < 0.015625f) {
        code = uint(rint(a * 512.0f));
    } else {
        int e = int((as_type<uint>(a) >> 23) & 255u) - 127;
        uint mantissa = uint(rint(ldexp(a, 3 - e)));
        code = uint((e + 7) * 8) + mantissa - 8u;
    }
    return sign | min(code, 126u);
}
