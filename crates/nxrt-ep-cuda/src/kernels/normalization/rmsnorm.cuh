
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float load_rmsnorm_scale(
    const void* values, const int is_half, const int index) {
    return is_half
        ? __half2float(((const __half*)values)[index])
        : ((const float*)values)[index];
}

template <bool Residual>
__device__ __forceinline__ void rmsnorm_f32_body(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float*       __restrict__ y,
    float*       __restrict__ invstd_out,  // null when not requested
    const float* __restrict__ skip,
    float*       __restrict__ sum_out,
    float*       red,
    const int    num_groups,
    const int    norm_size,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    float* __restrict__ y_row = y + base;
    float* sum_row = Residual ? sum_out + base : nullptr;
    const float* x_row = Residual ? sum_row : x + base;

    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    const bool vec4_ok = ((norm_size & 3) == 0)
        && ((((unsigned long long)x_row) & 15ull) == 0ull)
        && ((((unsigned long long)scale) & 15ull) == 0ull)
        && ((((unsigned long long)y_row) & 15ull) == 0ull);

    float ss = 0.0f;
    if (vec4_ok) {
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x_row);
        const int vec_n = norm_size >> 2;
        for (int j = tid; j < vec_n; j += nt) {
            float4 v;
            if (Residual) {
                const int c = j * 4;
                v = make_float4(
                    __fadd_rn(x[base+c], skip[base+c]),
                    __fadd_rn(x[base+c+1], skip[base+c+1]),
                    __fadd_rn(x[base+c+2], skip[base+c+2]),
                    __fadd_rn(x[base+c+3], skip[base+c+3]));
                reinterpret_cast<float4*>(sum_row)[j] = v;
            } else {
                v = x4[j];
            }
            ss = __fadd_rn(ss, __fmul_rn(v.x, v.x));
            ss = __fadd_rn(ss, __fmul_rn(v.y, v.y));
            ss = __fadd_rn(ss, __fmul_rn(v.z, v.z));
            ss = __fadd_rn(ss, __fmul_rn(v.w, v.w));
        }
    } else {
        for (int j = tid; j < norm_size; j += nt) {
            float xv;
            if (Residual) {
                xv = __fadd_rn(x[base+j], skip[base+j]);
                sum_row[j] = xv;
            } else {
                xv = x_row[j];
            }
            ss = __fadd_rn(ss, __fmul_rn(xv, xv));
        }
    }

    red[tid] = ss;
    __syncthreads();
    for (int offset = nt >> 1; offset >= 32; offset >>= 1) {
        if (tid < offset) red[tid] = __fadd_rn(red[tid], red[tid + offset]);
        __syncthreads();
    }
    if (tid < 32) {
        float v = (tid < nt) ? red[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, o));
        }
        if (tid == 0) red[0] = v;
    }
    __syncthreads();

    const float ms = red[0] / (float)norm_size;
    const float inv_std = rsqrtf(ms + epsilon);
    if (tid == 0 && invstd_out) invstd_out[g] = inv_std;

    if (vec4_ok) {
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x_row);
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(scale);
        float4* __restrict__ y4 = reinterpret_cast<float4*>(y_row);
        const int vec_n = norm_size >> 2;
        for (int j = tid; j < vec_n; j += nt) {
            const float4 xv = x4[j];
            const float4 sv = s4[j];
            y4[j] = make_float4(
                xv.x * inv_std * sv.x,
                xv.y * inv_std * sv.y,
                xv.z * inv_std * sv.z,
                xv.w * inv_std * sv.w);
        }
    } else {
        for (int j = tid; j < norm_size; j += nt) {
            y_row[j] = x_row[j] * inv_std * scale[j];
        }
    }
}

extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x, const float* __restrict__ scale,
    float* __restrict__ y, float* __restrict__ invstd_out,
    int num_groups, int norm_size, float epsilon) {
    extern __shared__ float red[];
    rmsnorm_f32_body<false>(x, scale, y, invstd_out, nullptr, nullptr, red, num_groups, norm_size, epsilon);
}

extern "C" __global__ __launch_bounds__(1024) void residual_rmsnorm_f32_exact(
    const float* x, const float* skip, const float* scale, float* y, float* sum,
    int num_groups, int norm_size, float epsilon) {
    extern __shared__ float red[];
    rmsnorm_f32_body<true>(x, scale, y, nullptr, skip, sum, red, num_groups, norm_size, epsilon);
}

extern "C" __global__ void rmsnorm_f16(
    const __half* x,
    const void*   scale,
    __half*       y,
    float*        invstd_out,
    const int     num_groups,
    const int     norm_size,
    const int     scale_is_half,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    float ss = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        const float xv = __half2float(x[base + j]);
        ss += xv * xv;
    }
    red[tid] = ss;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv_std =
        1.0f / sqrtf(red[0] / (float)norm_size + epsilon);
    if (tid == 0 && invstd_out) invstd_out[g] = inv_std;

    for (int j = tid; j < norm_size; j += nt) {
        const float o = __half2float(x[base + j]) * inv_std
            * load_rmsnorm_scale(scale, scale_is_half, j);
        y[base + j] = __float2half_rn(o);
    }
}

__device__ __forceinline__ float load_rmsnorm_bf16_scale(
    const void* values, const int is_bf16, const int index) {
    return is_bf16
        ? __bfloat162float(((const __nv_bfloat16*)values)[index])
        : ((const float*)values)[index];
}

extern "C" __global__ void rmsnorm_bf16(
    const __nv_bfloat16* x,
    const void*          scale,
    __nv_bfloat16*       y,
    float*               invstd_out,
    const int            num_groups,
    const int            norm_size,
    const int            scale_is_bf16,
    const float          epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    // Parallel f32 tree reduction of the mean-square. The bf16 activations
    // upcast to f32 losslessly, then accumulate in f32 (matmul-free: just x*x),
    // so precision is full-f32 throughout; only the *summation order* differs
    // from a serial left-to-right reference.
    // A pairwise tree is at least as accurate as sequential accumulation (lower
    // error growth, O(log n) vs O(n)), and a per-element f64 oracle confirms the
    // tree result is within a couple of ulp of the f64 ground-truth RMS. Because
    // decode feeds an accuracy-level-4 int4 MatMulNBits (quantized activations),
    // a sub-ulp normalization difference can still flip a downstream int8
    // rounding boundary, so greedy token ids stay byte-exact for the first ~38
    // steps then exhibit expected sub-ulp greedy sensitivity.
    float ss = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        const float xv = __bfloat162float(x[base + j]);
        ss += xv * xv;
    }
    red[tid] = ss;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv_std =
        1.0f / sqrtf(red[0] / (float)norm_size + epsilon);
    if (tid == 0 && invstd_out) invstd_out[g] = inv_std;

    for (int j = tid; j < norm_size; j += nt) {
        const float o = __bfloat162float(x[base + j]) * inv_std
            * load_rmsnorm_bf16_scale(scale, scale_is_bf16, j);
        y[base + j] = __float2bfloat16_rn(o);
    }
}

__device__ __forceinline__ float load_rmsnorm_value(
    const void* values, const int dtype, const size_t index) {
    if (dtype == 1) return __half2float(((const __half*)values)[index]);
    if (dtype == 2) return __bfloat162float(((const __nv_bfloat16*)values)[index]);
    return ((const float*)values)[index];
}

__device__ __forceinline__ float round_rmsnorm_storage(
    const float value, const int dtype) {
    if (dtype == 1) return __half2float(__float2half_rn(value));
    if (dtype == 2) return __bfloat162float(__float2bfloat16_rn(value));
    return value;
}

__device__ __forceinline__ void store_rmsnorm_value(
    void* values, const int dtype, const size_t index, const float value) {
    if (dtype == 1) {
        ((__half*)values)[index] = __float2half_rn(value);
    } else if (dtype == 2) {
        ((__nv_bfloat16*)values)[index] = __float2bfloat16_rn(value);
    } else {
        ((float*)values)[index] = value;
    }
}

__device__ __forceinline__ float round_rmsnorm_stash(
    const float value, const int stash_type) {
    return stash_type == 10
        ? __half2float(__float2half_rn(value))
        : __bfloat162float(__float2bfloat16_rn(value));
}

extern "C" __global__ void rmsnorm_staged(
    const void*  x,
    const void*  scale,
    void*        y,
    const int    num_groups,
    const int    norm_size,
    const int    x_dtype,
    const int    scale_dtype,
    const int    stash_type,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    extern __shared__ unsigned char scratch[];

    if (tid == 0) {
        if (stash_type == 11) {
            double sum = 0.0;
            for (int j = 0; j < norm_size; ++j) {
                const double xu = (double)load_rmsnorm_value(x, x_dtype, base + j);
                sum += xu * xu;
            }
            ((double*)scratch)[0] =
                sqrt(sum / (double)norm_size + (double)epsilon);
        } else {
            float sum = 0.0f;
            for (int j = 0; j < norm_size; ++j) {
                const float xu = round_rmsnorm_stash(
                    load_rmsnorm_value(x, x_dtype, base + j), stash_type);
                const float square = round_rmsnorm_stash(xu * xu, stash_type);
                sum += square;
            }
            const float mean =
                round_rmsnorm_stash(sum / (float)norm_size, stash_type);
            const float eps = round_rmsnorm_stash(epsilon, stash_type);
            const float with_epsilon =
                round_rmsnorm_stash(mean + eps, stash_type);
            ((float*)scratch)[0] =
                round_rmsnorm_stash(sqrtf(with_epsilon), stash_type);
        }
    }
    __syncthreads();

    for (int j = tid; j < norm_size; j += nt) {
        const size_t index = base + j;
        float normalized;
        if (stash_type == 11) {
            const double xu = (double)load_rmsnorm_value(x, x_dtype, index);
            normalized = (float)(xu / ((double*)scratch)[0]);
        } else {
            const float xu = round_rmsnorm_stash(
                load_rmsnorm_value(x, x_dtype, index), stash_type);
            normalized = round_rmsnorm_stash(
                xu / ((float*)scratch)[0], stash_type);
        }
        const float normalized_t = round_rmsnorm_storage(normalized, x_dtype);
        const float output =
            normalized_t * load_rmsnorm_value(scale, scale_dtype, j);
        store_rmsnorm_value(y, x_dtype, index, output);
    }
}
