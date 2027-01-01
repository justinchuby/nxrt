
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float skip_ln_load(
    const void* data, size_t index, int dtype) {
    if (dtype == 0) return ((const float*)data)[index];
    if (dtype == 1) return __half2float(((const __half*)data)[index]);
    return __bfloat162float(((const __nv_bfloat16*)data)[index]);
}

__device__ __forceinline__ void skip_ln_store(
    void* data, size_t index, float value, int dtype) {
    if (dtype == 0) ((float*)data)[index] = value;
    else if (dtype == 1) ((__half*)data)[index] = __float2half_rn(value);
    else ((__nv_bfloat16*)data)[index] = __float2bfloat16_rn(value);
}

extern "C" __global__ void skip_layernorm(
    const void* input,
    const void* skip,
    const void* gamma,
    const void* beta,         // null when absent
    const void* bias,         // null when absent (per-channel, length norm_size)
    void*       y,
    void*       sum_out,      // null when not requested
    void*       mean_out,     // null when not requested
    void*       invstd_out,   // null when not requested
    const int    num_groups,
    const int    norm_size,
    const int    dtype,
    const int    gamma_dtype,
    const int    beta_dtype,
    const int    bias_dtype,
    const int    stat_dtype,
    const int    has_beta,
    const int    has_bias,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    // Residual sum s = input + skip (+ bias); stash in y and optionally sum_out.
    for (int j = tid; j < norm_size; j += nt) {
        float sv = skip_ln_load(input, base + j, dtype)
                 + skip_ln_load(skip, base + j, dtype);
        if (has_bias) sv += skip_ln_load(bias, j, bias_dtype);
        skip_ln_store(y, base + j, sv, dtype);
        if (sum_out) skip_ln_store(sum_out, base + j, sv, dtype);
    }
    __syncthreads();

    // Pass 1: mean of s.
    float s = 0.0f;
    for (int j = tid; j < norm_size; j += nt)
        s += skip_ln_load(y, base + j, dtype);
    red[tid] = s;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float mean = red[0] / (float)norm_size;
    __syncthreads();

    // Pass 2: population variance of s.
    float v = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        const float d = skip_ln_load(y, base + j, dtype) - mean;
        v += d * d;
    }
    red[tid] = v;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float var = red[0] / (float)norm_size;
    const float inv_std = 1.0f / sqrtf(var + epsilon);
    if (tid == 0) {
        if (mean_out)   skip_ln_store(mean_out, g, mean, stat_dtype);
        if (invstd_out) skip_ln_store(invstd_out, g, inv_std, stat_dtype);
    }
    __syncthreads();

    // Pass 3: normalize + affine (gamma / optional beta).
    for (int j = tid; j < norm_size; j += nt) {
        const float xhat = (skip_ln_load(y, base + j, dtype) - mean) * inv_std;
        float o = xhat * skip_ln_load(gamma, j, gamma_dtype);
        if (has_beta) o += skip_ln_load(beta, j, beta_dtype);
        skip_ln_store(y, base + j, o, dtype);
    }
}
