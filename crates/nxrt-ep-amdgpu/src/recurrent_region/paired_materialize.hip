extern "C" __device__ float __ocml_exp_f32(float);
extern "C" __device__ float __ocml_log1p_f32(float);

extern "C" __global__ void paired_materialize(
    const float* qkvz, const float* ba, const float* dt, const float* negative_a,
    float* x, float* z, float* beta, float* decay,
    unsigned long long rows, unsigned long long channels, unsigned long long values,
    unsigned long long heads) {
#pragma clang fp contract(off)
    const auto stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    const auto width = channels + values + heads;
    for (auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < rows * width; i += stride) {
        const auto row = i / width;
        const auto lane = i % width;
        if (lane < channels) {
            x[lane * rows + row] = qkvz[row * (channels + values) + lane];
        } else if (lane < channels + values) {
            z[row * values + lane - channels] = qkvz[row * (channels + values) + lane];
        } else {
            const auto head = lane - channels - values;
            const float b = ba[row * (2 * heads) + head];
            const float a = ba[row * (2 * heads) + heads + head] + dt[head];
            const bool positive = b >= 0.0f;
            const float e = __ocml_exp_f32(positive ? -b : b);
            beta[row * heads + head] = (positive ? 1.0f : e) / (1.0f + e);
            const float softplus = (a > 0.0f ? a : 0.0f) + __ocml_log1p_f32(__ocml_exp_f32(-__builtin_fabsf(a)));
            decay[row * heads + head] = softplus * negative_a[head];
        }
    }
}
