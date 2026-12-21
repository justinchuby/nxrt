
#include <metal_simdgroup_matrix>
{decoder}
template <typename X, typename S, typename Z>
inline float mlx_weight_x(X x, S, Z, uint row, uint k) {{
    size_t i = {ta} ? size_t(k) * {m} + row : size_t(row) * {k} + k;
    return float(x[i]);
}}
template <typename W, typename S, typename Z>
inline float mlx_weight_w(W w, S scale, Z zero, uint expert, uint k, uint col) {{
    uint wr = {tb} ? col : k, wc = {tb} ? k : col;
    size_t p = size_t(expert / {wd0}) * {ws0} + size_t(wr / {wd1}) * {ws1}
             + size_t(wc / {wd2}) * {ws2};
    size_t i = {tb} ? (size_t(expert) * {n} + col) * {k} + k
                   : (size_t(expert) * {k} + k) * {n} + col;
    return {round_open}precise::fma(float({value} - ({wz} ? {zero} : {neutral})), scale[p], -0.0f){round_close};
}}
