// One lane per column. Adjacent lanes read adjacent bytes from the
// validated expert. No sorted route map or expanded bank is needed.
uint col = thread_position_in_grid.x;
uint route = thread_position_in_grid.y;
uint expert = uint(indices[route]);
size_t base = size_t(route / S) * K;
float acc = 0.0f;
for (uint k = 0; k < K; ++k) {
    float weight = mlx_weight_w(w, wscale, wzero, expert, k, col);
    acc = precise::fma(float(x[base + k]), weight, acc);
}
y[size_t(route) * N + col] = acc;
