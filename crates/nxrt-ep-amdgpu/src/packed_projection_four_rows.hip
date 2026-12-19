#if !defined(__gfx942__) || !defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE != 64
#error "Four-row Q5_0 projection is qualified only on gfx942 wave64"
#endif

extern "C" __global__ void packed_projection_four_rows(
    const float* activation, const unsigned char* weights, float* output,
    unsigned long long depth, unsigned long long width, unsigned long long outputs) {
    constexpr unsigned int rows_per_tile = 4;
    constexpr unsigned int lanes = 32;
    constexpr unsigned int block_bytes = 22;
    const unsigned int lane = threadIdx.x % lanes;
    const unsigned long long tile =
        (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) / lanes;
    if (tile >= outputs / rows_per_tile) return;

    const unsigned long long first_row = tile / width * rows_per_tile;
    const unsigned long long column = tile % width;
    const unsigned long long blocks_per_column = depth / lanes;
    const float* x = activation + first_row * depth;
    const unsigned char* packed = weights + column * blocks_per_column * block_bytes;
    // Reuse a decoded lane without reassociating any row's dot product.
    float sums[rows_per_tile] = {};
    for (unsigned long long block = 0; block < blocks_per_column; ++block) {
        const float value = packed_block32_value<true>(packed + block * block_bytes, lane);
        const unsigned long long k = block * lanes + lane;
#pragma unroll
        for (unsigned int row = 0; row < rows_per_tile; ++row) {
            sums[row] = __builtin_fmaf(x[row * depth + k], value, sums[row]);
        }
    }
#pragma unroll
    for (unsigned int row = 0; row < rows_per_tile; ++row) {
        float sum = sums[row];
        for (int step = 16; step != 0; step /= 2) sum += __shfl_down(sum, step, lanes);
        if (lane == 0) output[(first_row + row) * width + column] = sum;
    }
}
