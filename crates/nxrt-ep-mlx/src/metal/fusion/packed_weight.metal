
template <typename X, typename S, typename Z>
inline float mlx_weight_x(X x, S, Z, uint row, uint k) {{
    return float(x[size_t(row) * {k} + k]);
}}
template <typename W, typename S, typename Z>
inline float mlx_weight_w(W w, S, Z, uint expert, uint k, uint col) {{
    return mlx_packed_value<{format}, {block}, {bytes}>(w, {index});
}}
