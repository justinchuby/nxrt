#if !defined(__gfx942__) || !defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE != 64
#error "Four-row packed projection is qualified only on gfx942 wave64"
#endif

#ifdef NXRT_PACKED_Q6_K
#define NXRT_FOUR_ROWS_ENTRY packed_projection_four_rows_q6
#else
#define NXRT_FOUR_ROWS_ENTRY packed_projection_four_rows
#endif

#ifdef NXRT_PACKED_RETAINED
__device__ __forceinline__ void packed_projection_four_row_body(
#else
extern "C" __global__ void NXRT_FOUR_ROWS_ENTRY(
#endif
    const float* activation, const unsigned char* weights, float* output,
    unsigned long long depth, unsigned long long width, unsigned long long outputs) {
    constexpr unsigned int rows_per_tile = 4;
    constexpr unsigned int lanes = 32;
#ifdef NXRT_PACKED_Q6_K
    constexpr unsigned int block_width = 256;
    constexpr unsigned int block_bytes = 210;
#else
    constexpr unsigned int block_width = lanes;
    constexpr unsigned int block_bytes = 22;
#endif
    const unsigned int lane = threadIdx.x % lanes;
    const unsigned long long tile =
        (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) / lanes;
    if (tile >= outputs / rows_per_tile) return;

    const unsigned long long first_row = tile / width * rows_per_tile;
    const unsigned long long column = tile % width;
    const unsigned long long blocks_per_column = depth / block_width;
    const float* x = activation + first_row * depth;
    const unsigned char* packed = weights + column * blocks_per_column * block_bytes;
    // Reuse a decoded lane without reassociating any row's dot product.
    float sums[rows_per_tile] = {};
    for (unsigned long long block = 0; block < blocks_per_column; ++block) {
        const unsigned char* q = packed + block * block_bytes;
        for (unsigned int j = lane; j < block_width; j += lanes) {
#ifdef NXRT_PACKED_Q6_K
            const float value = q6_k_value(q, j);
#else
            const float value = packed_block32_value<true>(q, j);
#endif
            const unsigned long long k = block * block_width + j;
#pragma unroll
            for (unsigned int row = 0; row < rows_per_tile; ++row) {
                sums[row] = __builtin_fmaf(x[row * depth + k], value, sums[row]);
            }
        }
    }
#pragma unroll
    for (unsigned int row = 0; row < rows_per_tile; ++row) {
        float sum = sums[row];
        for (int step = 16; step != 0; step /= 2) sum += __shfl_down(sum, step, lanes);
        if (lane == 0) output[(first_row + row) * width + column] = sum;
    }
}

#ifdef NXRT_PACKED_RETAINED
#ifdef NXRT_PACKED_Q6_K
#define NXRT_RETAINED_ENTRY retained_packed_projection_q6
#else
#define NXRT_RETAINED_ENTRY retained_packed_projection_q5
#endif

// A retained node keeps its function address as the logical row count changes.
// The host supplies the matching grid and a uniform tiling flag per replay.
extern "C" __global__ void NXRT_RETAINED_ENTRY(
    const float* activation, const unsigned char* weights, float* output,
    unsigned long long depth, unsigned long long width, unsigned long long outputs,
    unsigned int four_rows) {
    if (four_rows) {
        packed_projection_four_row_body(activation, weights, output, depth, width, outputs);
    } else {
        packed_projection_row_body(activation, weights, output, depth, width, outputs);
    }
}
#endif
