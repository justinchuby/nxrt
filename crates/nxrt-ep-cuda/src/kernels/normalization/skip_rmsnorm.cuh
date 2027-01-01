
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float load_skip_val(
    const void* values, const int is_half, const int index) {
    return is_half
        ? __half2float(((const __half*)values)[index])
        : ((const float*)values)[index];
}

// Warp-shuffle tail of the launch-invariant `red[tid]` power-of-two tree.
//
// Precondition: `red[tid]` already holds this thread's fp32 partial and the
// caller has executed a `__syncthreads()`. `nt` is a power of two (the block
// size chosen by `reduction_launch_config`).
//
// The inter-warp offsets (>= 32) combine threads living in DIFFERENT warps, so
// they must stay in shared memory with a `__syncthreads()` barrier. Once the
// tree has collapsed to `offset == 32`, `red[0..31]` hold the 32 per-warp
// partial sums. The remaining offsets 16,8,4,2,1 pair lane `tid` with lane
// `tid+offset` ENTIRELY inside warp 0 — exactly the pairing and order that
// `__shfl_down_sync(0xffffffff, v, offset)` produces — so warp 0 finishes the
// reduction in registers, dropping 5 `__syncthreads` + 5 shared read/write
// rounds. The accumulation order (and `__fadd_rn` round-to-nearest fp32 add) is
// BIT-IDENTICAL to the full shared-memory tree; see the `warp_reduce` unit tests
// which assert byte-for-byte equality of the `y` output flag-off vs flag-on.
//
// After this returns, `red[0]` holds the total for every thread to read.
__device__ __forceinline__ float skip_rmsnorm_warp_tail(
    float* red, const int tid, const int nt) {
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
    return red[0];
}

template <bool DenseSkip, bool WarpTail>
__device__ __forceinline__ void skip_rmsnorm_f32_tpl(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,          // null when absent
    float*       y,
    float*       sum_out,       // null when not requested
    float*       mean_out,      // null when not requested (always zero)
    float*       invstd_out,    // null when not requested
    const unsigned long long* metadata,
    const int    rank,
    const int    num_groups,
    const int    norm_size,
    const int    has_bias,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const unsigned long long* shape = metadata;
    const unsigned long long* skip_strides = metadata + rank;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    float sum_squares = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        unsigned long long skip_index = (unsigned long long)base + j;
        if (!DenseSkip) {
            unsigned long long linear = skip_index;
            skip_index = 0;
            for (int d = rank - 1; d >= 0; --d) {
                const unsigned long long coord = linear % shape[d];
                linear /= shape[d];
                skip_index += coord * skip_strides[d];
            }
        }
        float sv = input[base + j] + skip[skip_index];
        if (has_bias) sv += bias[j];
        y[base + j] = sv;
        if (sum_out) sum_out[base + j] = sv;
        sum_squares = __fadd_rn(sum_squares, __fmul_rn(sv, sv));
    }

    // Fixed block tree: every thread owns the same strided subsequence, then
    // power-of-two offsets combine partials in a launch-invariant order. With
    // WarpTail, the intra-warp offsets (<= 16) finish via __shfl_down_sync in
    // registers — bit-identical pairing/order to the full shared tree.
    red[tid] = sum_squares;
    __syncthreads();
    float reduced;
    if (WarpTail) {
        reduced = skip_rmsnorm_warp_tail(red, tid, nt);
    } else {
        for (int offset = nt >> 1; offset > 0; offset >>= 1) {
            if (tid < offset) {
                red[tid] = __fadd_rn(red[tid], red[tid + offset]);
            }
            __syncthreads();
        }
        reduced = red[0];
    }
    const float inv_std = 1.0f / sqrtf(reduced / (float)norm_size + epsilon);
    if (tid == 0) {
        if (mean_out) mean_out[g] = 0.0f;
        if (invstd_out) invstd_out[g] = inv_std;
    }
    __syncthreads();
    for (int j = tid; j < norm_size; j += nt)
        y[base + j] = (y[base + j] * inv_std) * gamma[j];
}

extern "C" __global__ void skip_rmsnorm_f32_dense(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,
    float* y,
    float* sum_out,
    float* mean_out,
    float* invstd_out,
    const unsigned long long* metadata,
    const int rank,
    const int num_groups,
    const int norm_size,
    const int has_bias,
    const float epsilon)
{
    skip_rmsnorm_f32_tpl<true, false>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f32_dense_warp(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,
    float* y,
    float* sum_out,
    float* mean_out,
    float* invstd_out,
    const unsigned long long* metadata,
    const int rank,
    const int num_groups,
    const int norm_size,
    const int has_bias,
    const float epsilon)
{
    skip_rmsnorm_f32_tpl<true, true>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f32(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,
    float* y,
    float* sum_out,
    float* mean_out,
    float* invstd_out,
    const unsigned long long* metadata,
    const int rank,
    const int num_groups,
    const int norm_size,
    const int has_bias,
    const float epsilon)
{
    skip_rmsnorm_f32_tpl<false, false>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f32_warp(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,
    float* y,
    float* sum_out,
    float* mean_out,
    float* invstd_out,
    const unsigned long long* metadata,
    const int rank,
    const int num_groups,
    const int norm_size,
    const int has_bias,
    const float epsilon)
{
    skip_rmsnorm_f32_tpl<false, true>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, epsilon);
}

// ── bf16 fused Add→RMSNorm, byte-exact with standalone `Add(bf16)` +
// `rmsnorm_bf16`. Two invariants make it byte-exact:
//   (1) the residual sum is rounded to bf16 BEFORE the RMS reduction — exactly
//       what the standalone bf16 `Add` op writes (`__float2bfloat16_rn(
//       f32(input) + f32(skip))`), so the value stored to `y`/`sum_out` (the
//       residual reused by the next layer) is bit-identical, and the fp32
//       mean-square accumulates over the SAME bf16-rounded operand rmsnorm_bf16
//       would read back from DRAM;
//   (2) the reduction is the identical fixed block tree rmsnorm_bf16 uses
//       (strided per-thread partials over `blockDim.x` threads, then power-of-two
//       shared-memory combine), launched with the same NORM_BLOCK config, so the
//       summation ORDER matches bit-for-bit.
// gamma is only a final multiplicand (never in the fp32 variance), so an fp32 or
// bf16 gamma are both loaded at full precision.
__device__ __forceinline__ float load_skip_bf16_param(
    const void* values, const int is_bf16, const int index) {
    return is_bf16
        ? __bfloat162float(((const __nv_bfloat16*)values)[index])
        : ((const float*)values)[index];
}

template <bool WarpTail>
__device__ __forceinline__ void skip_rmsnorm_bf16_tpl(
    const __nv_bfloat16* input,
    const __nv_bfloat16* skip,
    const void*          gamma,
    const void*          bias,       // null when absent
    __nv_bfloat16*       y,
    __nv_bfloat16*       sum_out,    // null when not requested
    void*                mean_out,   // null when not requested (always zero)
    void*                invstd_out, // null when not requested
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_bf16,
    const int     bias_is_bf16,
    const int     stat_bf16_mask,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const unsigned long long* shape = metadata;
    const unsigned long long* skip_strides = metadata + rank;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    // Pass 1: residual sum (rounded to bf16, stored) + fp32 mean-square over the
    // rounded value. `ss += xv*xv` / `red[tid] += red[tid+off]` match rmsnorm_bf16
    // exactly (both compile to fadd.rn/fmul.rn).
    float ss = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        unsigned long long skip_index = (unsigned long long)base + j;
        if (!dense_skip) {
            unsigned long long linear = skip_index;
            skip_index = 0;
            for (int d = rank - 1; d >= 0; --d) {
                const unsigned long long coord = linear % shape[d];
                linear /= shape[d];
                skip_index += coord * skip_strides[d];
            }
        }
        float sv = __bfloat162float(input[base + j]) + __bfloat162float(skip[skip_index]);
        if (has_bias) sv += load_skip_bf16_param(bias, bias_is_bf16, j);
        const __nv_bfloat16 svb = __float2bfloat16_rn(sv);
        y[base + j] = svb;
        if (sum_out) sum_out[base + j] = svb;
        const float rounded = __bfloat162float(svb);
        ss += rounded * rounded;
    }
    red[tid] = ss;
    __syncthreads();
    float reduced;
    if (WarpTail) {
        reduced = skip_rmsnorm_warp_tail(red, tid, nt);
    } else {
        for (int off = nt >> 1; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        reduced = red[0];
    }
    const float inv_std = 1.0f / sqrtf(reduced / (float)norm_size + epsilon);
    if (tid == 0) {
        if (mean_out) {
            if (stat_bf16_mask & 1) ((__nv_bfloat16*)mean_out)[g] = __float2bfloat16_rn(0.0f);
            else ((float*)mean_out)[g] = 0.0f;
        }
        if (invstd_out) {
            if (stat_bf16_mask & 2) ((__nv_bfloat16*)invstd_out)[g] = __float2bfloat16_rn(inv_std);
            else ((float*)invstd_out)[g] = inv_std;
        }
    }
    __syncthreads();

    // Pass 2: scale by inv_std · gamma, round to bf16 — identical to rmsnorm_bf16.
    for (int j = tid; j < norm_size; j += nt) {
        const float o = __bfloat162float(y[base + j]) * inv_std
            * load_skip_bf16_param(gamma, gamma_is_bf16, j);
        y[base + j] = __float2bfloat16_rn(o);
    }
}

extern "C" __global__ void skip_rmsnorm_bf16(
    const __nv_bfloat16* input,
    const __nv_bfloat16* skip,
    const void*          gamma,
    const void*          bias,       // null when absent
    __nv_bfloat16*       y,
    __nv_bfloat16*       sum_out,    // null when not requested
    void*                mean_out,   // null when not requested (always zero)
    void*                invstd_out, // null when not requested
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_bf16,
    const int     bias_is_bf16,
    const int     stat_bf16_mask,
    const float   epsilon)
{
    skip_rmsnorm_bf16_tpl<false>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, dense_skip,
        gamma_is_bf16, bias_is_bf16, stat_bf16_mask, epsilon);
}

extern "C" __global__ void skip_rmsnorm_bf16_warp(
    const __nv_bfloat16* input,
    const __nv_bfloat16* skip,
    const void*          gamma,
    const void*          bias,       // null when absent
    __nv_bfloat16*       y,
    __nv_bfloat16*       sum_out,    // null when not requested
    void*                mean_out,   // null when not requested (always zero)
    void*                invstd_out, // null when not requested
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_bf16,
    const int     bias_is_bf16,
    const int     stat_bf16_mask,
    const float   epsilon)
{
    skip_rmsnorm_bf16_tpl<true>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, dense_skip,
        gamma_is_bf16, bias_is_bf16, stat_bf16_mask, epsilon);
}

union SkipHalf4 {
    unsigned long long raw;
    __half2 pair[2];
};

// One warp covers aligned half4 chunks. The launch predicate guarantees that
// norm_size is divisible by 32 lanes * 4 halves, so every lane owns the same
// number of complete chunks and no tail handling is needed.
extern "C" __global__ void skip_rmsnorm_f16_warp_half4(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,
    __half*       y,
    __half*       sum_out,
    void*         mean_out,
    void*         invstd_out,
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const int lane = threadIdx.x;
    const int chunks_per_lane = norm_size / (32 * 4);
    const unsigned long long* input4 =
        (const unsigned long long*)(input + base);
    const unsigned long long* skip4 =
        (const unsigned long long*)(skip + base);
    const unsigned long long* gamma4 =
        (const unsigned long long*)gamma;
    unsigned long long* y4 = (unsigned long long*)(y + base);
    unsigned long long* sum4 =
        sum_out ? (unsigned long long*)(sum_out + base) : 0;
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    float ss2 = 0.0f;
    float ss3 = 0.0f;

    for (int item = 0; item < chunks_per_lane; ++item) {
        const int chunk = lane + item * 32;
        SkipHalf4 input_v;
        SkipHalf4 skip_v;
        SkipHalf4 residual;
        input_v.raw = input4[chunk];
        skip_v.raw = skip4[chunk];
        residual.pair[0] = __hadd2(input_v.pair[0], skip_v.pair[0]);
        residual.pair[1] = __hadd2(input_v.pair[1], skip_v.pair[1]);
        y4[chunk] = residual.raw;
        if (sum4) sum4[chunk] = residual.raw;
        const float2 rounded0 = __half22float2(residual.pair[0]);
        const float2 rounded1 = __half22float2(residual.pair[1]);
        ss0 += rounded0.x * rounded0.x;
        ss1 += rounded0.y * rounded0.y;
        ss2 += rounded1.x * rounded1.x;
        ss3 += rounded1.y * rounded1.y;
    }

    float ss = (ss0 + ss1) + (ss2 + ss3);
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    float inv_std = 0.0f;
    if (lane == 0) {
        inv_std = 1.0f / sqrtf(ss / (float)norm_size + epsilon);
        if (mean_out) {
            if (stat_is_half) ((__half*)mean_out)[g] = __float2half_rn(0.0f);
            else ((float*)mean_out)[g] = 0.0f;
        }
        if (invstd_out) {
            if (stat_is_half) ((__half*)invstd_out)[g] = __float2half_rn(inv_std);
            else ((float*)invstd_out)[g] = inv_std;
        }
    }
    inv_std = __shfl_sync(0xffffffffu, inv_std, 0);

    const float* gamma_f = (const float*)gamma;
    for (int item = 0; item < chunks_per_lane; ++item) {
        const int chunk = lane + item * 32;
        SkipHalf4 residual;
        SkipHalf4 output;
        residual.raw = y4[chunk];
        const float2 value0 = __half22float2(residual.pair[0]);
        const float2 value1 = __half22float2(residual.pair[1]);
        // gamma is only ever a final multiplicand (never part of the fp32
        // variance accumulation), so an fp32 gamma is loaded at full precision
        // while an fp16 gamma keeps the wide half4 load. This lets decoders that
        // export gamma in fp32 (e.g. Phi) still take the vectorized warp path.
        float scale0x, scale0y, scale1x, scale1y;
        if (gamma_is_half) {
            SkipHalf4 scale;
            scale.raw = gamma4[chunk];
            const float2 scale0 = __half22float2(scale.pair[0]);
            const float2 scale1 = __half22float2(scale.pair[1]);
            scale0x = scale0.x;
            scale0y = scale0.y;
            scale1x = scale1.x;
            scale1y = scale1.y;
        } else {
            const int j = chunk << 2;
            scale0x = gamma_f[j];
            scale0y = gamma_f[j + 1];
            scale1x = gamma_f[j + 2];
            scale1y = gamma_f[j + 3];
        }
        output.pair[0] = __floats2half2_rn(
            value0.x * inv_std * scale0x,
            value0.y * inv_std * scale0y);
        output.pair[1] = __floats2half2_rn(
            value1.x * inv_std * scale1x,
            value1.y * inv_std * scale1y);
        y4[chunk] = output.raw;
    }
}

// Decode-shaped variant of `skip_rmsnorm_f16_warp_half4`. The warp path runs one
// 32-lane warp per row, which saturates the machine only when there are many
// rows (prefill). At decode there is a single row (num_groups == 1), so a lone
// warp leaves the GPU almost entirely idle (measured 1.56% achieved occupancy,
// Grid 1 x Block 32) and stalls ~92% of cycles on Long-Scoreboard global-load
// latency with too few resident warps to hide it. This variant spreads the same
// half4 chunks of one row across a full multi-warp block and reduces the
// sum-of-squares through the file's launch-invariant `red[tid]` block tree, so
// many warps are resident to hide the load latency. Same launch predicate as the
// warp path (norm_size % 128 == 0, dense skip, no bias). The residual (`y` /
// `sum_out`) is written per-chunk by exactly one thread with the identical
// __hadd2 rounding, so it is byte-identical to the warp path; only the fp32
// sum-of-squares reduction order differs, perturbing the shared 1/rms by ULPs.
template <bool WarpTail>
__device__ __forceinline__ void skip_rmsnorm_f16_block_half4_tpl(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,
    __half*       y,
    __half*       sum_out,
    void*         mean_out,
    void*         invstd_out,
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int chunks = norm_size >> 2;
    const unsigned long long* input4 =
        (const unsigned long long*)(input + base);
    const unsigned long long* skip4 =
        (const unsigned long long*)(skip + base);
    const unsigned long long* gamma4 =
        (const unsigned long long*)gamma;
    unsigned long long* y4 = (unsigned long long*)(y + base);
    unsigned long long* sum4 =
        sum_out ? (unsigned long long*)(sum_out + base) : 0;

    extern __shared__ float red[];
    float ss = 0.0f;
    for (int chunk = tid; chunk < chunks; chunk += nt) {
        SkipHalf4 input_v;
        SkipHalf4 skip_v;
        SkipHalf4 residual;
        input_v.raw = input4[chunk];
        skip_v.raw = skip4[chunk];
        residual.pair[0] = __hadd2(input_v.pair[0], skip_v.pair[0]);
        residual.pair[1] = __hadd2(input_v.pair[1], skip_v.pair[1]);
        y4[chunk] = residual.raw;
        if (sum4) sum4[chunk] = residual.raw;
        const float2 rounded0 = __half22float2(residual.pair[0]);
        const float2 rounded1 = __half22float2(residual.pair[1]);
        ss += rounded0.x * rounded0.x;
        ss += rounded0.y * rounded0.y;
        ss += rounded1.x * rounded1.x;
        ss += rounded1.y * rounded1.y;
    }

    red[tid] = ss;
    __syncthreads();
    float reduced;
    if (WarpTail) {
        reduced = skip_rmsnorm_warp_tail(red, tid, nt);
    } else {
        for (int offset = nt >> 1; offset > 0; offset >>= 1) {
            if (tid < offset) red[tid] += red[tid + offset];
            __syncthreads();
        }
        reduced = red[0];
    }
    const float inv_std = 1.0f / sqrtf(reduced / (float)norm_size + epsilon);
    if (tid == 0) {
        if (mean_out) {
            if (stat_is_half) ((__half*)mean_out)[g] = __float2half_rn(0.0f);
            else ((float*)mean_out)[g] = 0.0f;
        }
        if (invstd_out) {
            if (stat_is_half) ((__half*)invstd_out)[g] = __float2half_rn(inv_std);
            else ((float*)invstd_out)[g] = inv_std;
        }
    }

    const float* gamma_f = (const float*)gamma;
    for (int chunk = tid; chunk < chunks; chunk += nt) {
        SkipHalf4 residual;
        SkipHalf4 output;
        residual.raw = y4[chunk];
        const float2 value0 = __half22float2(residual.pair[0]);
        const float2 value1 = __half22float2(residual.pair[1]);
        float scale0x, scale0y, scale1x, scale1y;
        if (gamma_is_half) {
            SkipHalf4 scale;
            scale.raw = gamma4[chunk];
            const float2 scale0 = __half22float2(scale.pair[0]);
            const float2 scale1 = __half22float2(scale.pair[1]);
            scale0x = scale0.x;
            scale0y = scale0.y;
            scale1x = scale1.x;
            scale1y = scale1.y;
        } else {
            const int j = chunk << 2;
            scale0x = gamma_f[j];
            scale0y = gamma_f[j + 1];
            scale1x = gamma_f[j + 2];
            scale1y = gamma_f[j + 3];
        }
        output.pair[0] = __floats2half2_rn(
            value0.x * inv_std * scale0x,
            value0.y * inv_std * scale0y);
        output.pair[1] = __floats2half2_rn(
            value1.x * inv_std * scale1x,
            value1.y * inv_std * scale1y);
        y4[chunk] = output.raw;
    }
}

extern "C" __global__ void skip_rmsnorm_f16_block_half4(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,
    __half*       y,
    __half*       sum_out,
    void*         mean_out,
    void*         invstd_out,
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    skip_rmsnorm_f16_block_half4_tpl<false>(input, skip, gamma, bias, y, sum_out,
        mean_out, invstd_out, metadata, rank, num_groups, norm_size, has_bias,
        dense_skip, gamma_is_half, bias_is_half, stat_is_half, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f16_block_half4_warp(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,
    __half*       y,
    __half*       sum_out,
    void*         mean_out,
    void*         invstd_out,
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    skip_rmsnorm_f16_block_half4_tpl<true>(input, skip, gamma, bias, y, sum_out,
        mean_out, invstd_out, metadata, rank, num_groups, norm_size, has_bias,
        dense_skip, gamma_is_half, bias_is_half, stat_is_half, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f16(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,         // null when absent
    __half*       y,
    __half*       sum_out,      // null when not requested
    void*         mean_out,     // null when not requested (always zero)
    void*         invstd_out,   // null when not requested
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const unsigned long long* shape = metadata;
    const unsigned long long* skip_strides = metadata + rank;

    const int lane = threadIdx.x;

    // fp32 accumulate over the fp16-rounded residual so the RMS matches the
    // residual value stored into `sum_out` and reused by the next layer.
    float ss = 0.0f;
    const bool vectorized = dense_skip && ((base & 1) == 0);
    if (vectorized) {
        const int pairs = norm_size >> 1;
        const __half2* input2 = (const __half2*)(input + base);
        const __half2* skip2 = (const __half2*)(skip + base);
        __half2* y2 = (__half2*)(y + base);
        __half2* sum2 = sum_out ? (__half2*)(sum_out + base) : 0;
        for (int pair = lane; pair < pairs; pair += 32) {
            const float2 input_v = __half22float2(input2[pair]);
            const float2 skip_v = __half22float2(skip2[pair]);
            const int j = pair << 1;
            float sv0 = input_v.x + skip_v.x;
            float sv1 = input_v.y + skip_v.y;
            if (has_bias) {
                sv0 += load_skip_val(bias, bias_is_half, j);
                sv1 += load_skip_val(bias, bias_is_half, j + 1);
            }
            const __half svh0 = __float2half_rn(sv0);
            const __half svh1 = __float2half_rn(sv1);
            const __half2 svh = __halves2half2(svh0, svh1);
            y2[pair] = svh;
            if (sum2) sum2[pair] = svh;
            const float2 rounded = __half22float2(svh);
            ss += rounded.x * rounded.x;
            ss += rounded.y * rounded.y;
        }
        if ((norm_size & 1) && lane == 0) {
            const int j = norm_size - 1;
            float sv = __half2float(input[base + j]) + __half2float(skip[base + j]);
            if (has_bias) sv += load_skip_val(bias, bias_is_half, j);
            const __half svh = __float2half_rn(sv);
            y[base + j] = svh;
            if (sum_out) sum_out[base + j] = svh;
            const float rounded = __half2float(svh);
            ss += rounded * rounded;
        }
    } else {
        for (int j = lane; j < norm_size; j += 32) {
            unsigned long long linear = (unsigned long long)base + j;
            unsigned long long skip_index = 0;
            for (int d = rank - 1; d >= 0; --d) {
                const unsigned long long coord = linear % shape[d];
                linear /= shape[d];
                skip_index += coord * skip_strides[d];
            }
            float sv = __half2float(input[base + j]) + __half2float(skip[skip_index]);
            if (has_bias) sv += load_skip_val(bias, bias_is_half, j);
            const __half svh = __float2half_rn(sv);
            y[base + j] = svh;
            if (sum_out) sum_out[base + j] = svh;
            const float rounded = __half2float(svh);
            ss += rounded * rounded;
        }
    }
    __syncwarp();
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    float inv_std = 0.0f;
    if (lane == 0) {
        inv_std = 1.0f / sqrtf(ss / (float)norm_size + epsilon);
        if (mean_out) {
            if (stat_is_half) ((__half*)mean_out)[g] = __float2half_rn(0.0f);
            else ((float*)mean_out)[g] = 0.0f;
        }
        if (invstd_out) {
            if (stat_is_half) ((__half*)invstd_out)[g] = __float2half_rn(inv_std);
            else ((float*)invstd_out)[g] = inv_std;
        }
    }
    inv_std = __shfl_sync(0xffffffffu, inv_std, 0);
    if (vectorized) {
        const int pairs = norm_size >> 1;
        __half2* y2 = (__half2*)(y + base);
        for (int pair = lane; pair < pairs; pair += 32) {
            const float2 residual = __half22float2(y2[pair]);
            const int j = pair << 1;
            const float out0 = residual.x * inv_std
                * load_skip_val(gamma, gamma_is_half, j);
            const float out1 = residual.y * inv_std
                * load_skip_val(gamma, gamma_is_half, j + 1);
            y2[pair] = __floats2half2_rn(out0, out1);
        }
        if ((norm_size & 1) && lane == 0) {
            const int j = norm_size - 1;
            const float v = __half2float(y[base + j]) * inv_std
                * load_skip_val(gamma, gamma_is_half, j);
            y[base + j] = __float2half_rn(v);
        }
    } else {
        for (int j = lane; j < norm_size; j += 32) {
            const float v = __half2float(y[base + j]) * inv_std
                * load_skip_val(gamma, gamma_is_half, j);
            y[base + j] = __float2half_rn(v);
        }
    }
}
