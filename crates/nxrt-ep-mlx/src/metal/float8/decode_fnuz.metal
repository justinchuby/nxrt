
inline float4 mlx_fp8x4(uint raw) {
    return float4(mlx_fp8(raw & 0xffu), mlx_fp8((raw >> 8) & 0xffu),
                  mlx_fp8((raw >> 16) & 0xffu), mlx_fp8(raw >> 24));
}
