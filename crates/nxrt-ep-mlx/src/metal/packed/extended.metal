// The fixed block layout is selected at compile time. Read little-endian
// fields bytewise since adjacent blocks need not have 32-bit alignment.
template<typename P>
inline uint mlx_read16(P p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}
template<typename P>
inline uint mlx_read32(P p) {
    return mlx_read16(p) | (mlx_read16(p + 2) << 16);
}
template<typename P>
inline float mlx_half_at(P p) {
    return float(as_type<half>(ushort(mlx_read16(p))));
}
template<typename P>
inline uint mlx_nibble(P p, uint i) {
    return (uint(p[i / 2]) >> (4 * (i % 2))) & 15u;
}
inline float mlx_scale(float d, float q) {
    return precise::fma(d, q, -0.0f);
}

// MLX binds short payloads in constant address space and larger banks in device space.
template<int FORMAT, int BLOCK, int BYTES, typename P>
inline float mlx_packed_value(P packed, size_t index) {
    auto b = packed + (index / BLOCK) * BYTES;
    uint i = uint(index % BLOCK);
    uint g = i / 32, v = i / 8, lane = v % 4, j = i % 8;
    if (FORMAT == 43) return mlx_fp8(uint(b[0]));
    if (FORMAT == 15) return mlx_scale(as_type<float>(mlx_read32(b)), float(char(b[4 + i])));
    if (FORMAT == 41) {
        float d = mlx_half_at(b);
        return ((b[2 + v] >> j) & 1) ? d : -d;
    }
    if (FORMAT == 42 || FORMAT == 35) {
        constexpr uint width = FORMAT == 42 ? 1 : 32;
        constexpr uint offset = FORMAT == 42 ? 2 : 0;
        uint byte = offset + (i / (4 * width)) * width + (i % width);
        int q = (b[byte] >> (2 * ((i / width) % 4))) & 3;
        return mlx_scale(mlx_half_at(b + (FORMAT == 42 ? 0 : 64)), float(q - 1));
    }
    if (FORMAT == 34) {
        uint start = i < 160 ? 0 : i < 240 ? 32 : 48;
        uint width = i < 160 ? 32 : i < 240 ? 16 : 4;
        uint pos = i - start * 5;
        constexpr uint powers[5] = {1,3,9,27,81};
        uint wrapped = (uint(b[start + pos % width]) * powers[pos / width]) & 255u;
        return mlx_scale(mlx_half_at(b + 52), float(int(wrapped * 3 / 256) - 1));
    }
    if (FORMAT == 39 || FORMAT == 40) {
        constexpr float fp4[8] = {0,1,2,3,4,6,8,12};
        uint q;
        float d;
        if (FORMAT == 39) {
            uint e = b[0];
            q = (b[1 + i % 16] >> (4 * (i / 16))) & 15;
            // Scale the two subnormal exponents as integers, even on devices
            // configured to flush floating point denormals to zero.
            if (e <= 1) {
                uint units = uint(fp4[q & 7]) << e;
                uint sign = q > 8 ? 0x80000000u : 0u;
                if (units < 4) return as_type<float>(sign | (units << 21));
                return (q > 8 ? -1.0f : 1.0f) * (float(units) * 0.25f) * as_type<float>(0x00800000u);
            }
            d = as_type<float>((e - 1) << 23);
        } else {
            uint s = b[i / 16], e = (s >> 3) & 15;
            d = s == 127 ? 0.0f : e == 0 ? float(s & 7) / 1024.0f
                : as_type<float>(((e + 119u) << 23) | ((s & 7u) << 20));
            q = (b[4 + (i / 16) * 8 + j] >> (4 * (v % 2))) & 15;
        }
        return mlx_scale(d, (q > 8 ? -1.0f : 1.0f) * fp4[q & 7]);
    }
    if (FORMAT == 20 || FORMAT == 23) {
        float d = mlx_half_at(b);
        if (FORMAT == 23) {
            uint scale = mlx_nibble(b + 4, g) | (((mlx_read16(b + 2) >> (g * 2)) & 3u) << 4);
            d = mlx_scale(d, float(int(scale) - 32));
        }
        uint q = (b[(FORMAT == 20 ? 2 : 8) + 16 * g + i % 16] >> (4 * ((i / 16) % 2))) & 15;
        return mlx_scale(d, float(mlx_iq_table[q]));
    }
    if (FORMAT == 19 || FORMAT == 29) {
        uint high, row;
        float scale;
        if (FORMAT == 19) {
            uint h = mlx_read16(b + 34 + 2 * g);
            high = ((h >> (lane * 3)) & 7) | ((h >> 12) & 8);
            row = b[2 + v];
            scale = mlx_scale(mlx_half_at(b), float(2 * ((h >> 12) & 7) + 1));
        } else {
            uint bits = 0;
            for (uint k = 0; k < 4; ++k) bits |= (uint(b[49 + k * 2]) >> 4) << (k * 4);
            uint s = mlx_read16(b + 48 + 2 * (g / 2)) >> (6 * (g % 2) + 3 * (lane / 2));
            scale = mlx_scale(float(as_type<half>(ushort(bits))), float(2 * (s & 7) + 1));
            row = b[v];
            high = mlx_nibble(b + 32, v);
        }
        row |= (high & 7) << 8;
        return mlx_scale(scale, float(mlx_iq_table[8 * row + j]) + ((high & 8) ? -0.125f : 0.125f));
    }
    // IQ2 / IQ3. The seven stored sign bits in XXS and IQ2_XS imply
    // an eighth parity bit. S blocks instead carry all eight signs.
    uint signs, row;
    float d = mlx_half_at(b);
    if (FORMAT == 16 || FORMAT == 18) {
        uint aux = mlx_read32(b + (FORMAT == 16 ? 6 + 8 * g : 66 + 4 * g));
        signs = (aux >> (7 * lane)) & 127;
        row = FORMAT == 16 ? b[2 + 8 * g + lane] : b[2 + i / 4];
        d = mlx_scale(d, 0.5f + float(aux >> 28)) * (FORMAT == 16 ? 0.25f : 0.5f);
    } else if (FORMAT == 17) {
        uint word = mlx_read16(b + 2 + 2 * v);
        row = word & 511;
        signs = word >> 9;
        d = mlx_scale(d, 0.5f + float(mlx_nibble(b + 66, v / 2))) * 0.25f;
    } else if (FORMAT == 22) {
        row = b[2 + v] | (((uint(b[66 + g]) >> (2 * lane)) & 3) << 8);
        signs = b[34 + v];
        d = mlx_scale(d, 0.5f + float(mlx_nibble(b + 74, v / 2))) * 0.25f;
    } else {
        row = b[2 + i / 4] | (((uint(b[66 + g]) >> ((i / 4) % 8)) & 1) << 8);
        signs = b[74 + v];
        d = mlx_scale(d, float(1 + 2 * mlx_nibble(b + 106, g)));
    }
    if (FORMAT == 16 || FORMAT == 17 || FORMAT == 18)
        signs |= (popcount(signs) & 1u) << 7;
    constexpr uint width = FORMAT == 18 || FORMAT == 21 ? 4 : 8;
    float value = mlx_scale(d, float(mlx_iq_table[row * width + i % width]));
    return ((signs >> j) & 1) ? -value : value;
}
