#ifdef NXRT_ADD_VECTOR
extern "C" __global__ void add_fp32_vector(
    const float* lhs, const float* rhs, float* output, unsigned long long elements,
    unsigned long long width, int vector_on_left) {
    using U = unsigned long long;
    const U stride = static_cast<U>(blockDim.x) * gridDim.x;
    for (U i = static_cast<U>(blockIdx.x) * blockDim.x + threadIdx.x; i < elements; i += stride) {
        const U column = i % width;
        output[i] = lhs[vector_on_left ? column : i] + rhs[vector_on_left ? i : column];
    }
}
#else
extern "C" __global__ void add_fp32(
    const float* lhs, const float* rhs, float* output, unsigned long long elements) {
    using U = unsigned long long;
    const U stride = static_cast<U>(blockDim.x) * gridDim.x;
    for (U i = static_cast<U>(blockIdx.x) * blockDim.x + threadIdx.x; i < elements; i += stride)
        output[i] = lhs[i] + rhs[i];
}
#endif
