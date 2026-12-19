using Index = unsigned long long;

template <typename T>
__device__ static void reduce_axis(
    const T* input, long long* output, Index slices, Index width, Index inner, bool last) {
    for (Index row = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < slices; row += static_cast<Index>(gridDim.x) * blockDim.x) {
        const Index base = (row / inner) * width * inner + row % inner;
        Index winner = 0;
        T best = input[base];
        for (Index i = 1; i < width; ++i) {
            const T value = input[base + i * inner];
            // Match the native scan, including a NaN in the initial position.
            if (value > best || (last && value == best)) {
                best = value;
                winner = i;
            }
        }
        output[row] = static_cast<long long>(winner);
    }
}

extern "C" __global__ void argmax(
    const void* input, long long* output, Index slices, Index width, Index inner,
    unsigned wide, unsigned select_last) {
    if (wide != 0) {
        reduce_axis(static_cast<const double*>(input), output, slices, width, inner, select_last != 0);
    } else {
        reduce_axis(static_cast<const float*>(input), output, slices, width, inner, select_last != 0);
    }
}
