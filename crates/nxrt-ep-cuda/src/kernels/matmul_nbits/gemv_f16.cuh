
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// Narrowing store shared by the GEMV epilogues that can write their result
// straight into a bf16 consumer buffer instead of an fp16 staging buffer.
//
// `out_bf16` is a launch-uniform flag, so the branch costs one predicated
// select on the single lane that stores. The bf16 arm deliberately rounds
// fp32 -> fp16 -> bf16 rather than fp32 -> bf16 directly: the staging path it
// replaces rounds to fp16 in the GEMV and then casts that fp16 to bf16, and
// reproducing the double rounding is what keeps greedy decoding bit-identical.
__device__ __forceinline__ void matmul_nbits_store_narrowed(
    void* __restrict__ output, const int index, const __half value,
    const int out_bf16)
{
    if (out_bf16) {
        ((__nv_bfloat16*)output)[index] = __float2bfloat16(__half2float(value));
    } else {
        ((__half*)output)[index] = value;
    }
}

__device__ __forceinline__ float warp_sum(float value)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

// Fp16 GEMV bias epilogue. The fp32 accumulator is always rounded to fp16 for
// the base output. When a bias is present:
//   * `bias_post_round == 0` (native MatMulNBits bias): add in fp32 and round
//     once — `fp16(acc + bias)` — matching an ORT-style fused epilogue.
//   * `bias_post_round != 0` (a folded standalone `Add`): round the accumulator
//     to fp16 first, then add the fp16 bias with a second fp16 round —
//     `fp16(fp16(acc) + bias)` — reproducing the original two-op path so greedy
//     tokens stay byte-identical.
__device__ __forceinline__ __half fold_bias_f16(
    const float value,
    const __half* __restrict__ bias,
    const int column,
    const int bias_post_round)
{
    const __half rounded = __float2half(value);
    if (!bias) {
        return rounded;
    }
    const float b = __half2float(bias[column]);
    if (bias_post_round) {
        return __float2half(__half2float(rounded) + b);
    }
    return __float2half(value + b);
}

// One warp per output column. Block-32 INT8 stores one unsigned quantized
// weight byte per K element and one optional uint8 zero point per block.
extern "C" __global__ void matmul_nbits_gemv_int8_f16(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int scales_fp16,
    const int bias_post_round)
{
    // Mirrors the int4 `matmul_nbits_gemv_f16` work split: four adjacent lanes
    // cooperate on one block-32 column, eight blocks are consumed per warp step.
    // Each lane issues one aligned 8-byte packed-int8 load (uint2) and one 16-byte
    // activation load (uint4), then a four-lane shuffle reduction reconstructs the
    // block dot product before its scale is applied. This replaces the previous
    // one-byte-per-lane scalar walk that only advanced 32 K per warp step.
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int columns_per_block = (int)blockDim.x >> 5;
    const int column = (int)blockIdx.x * columns_per_block + warp;

    float value = 0.0f;
    if (column < n) {
        const int quarter = lane & 3;
        for (int block_base = 0; block_base < k_blocks; block_base += 8) {
            const int block = block_base + (lane >> 2);
            float block_partial = 0.0f;
            if (block < k_blocks) {
                const int zero_point =
                    zero_points ? (int)zero_points[(long)column * k_blocks + block] : 128;
                const int depth = block * 32 + quarter * 8;
                const long packed_start =
                    ((long)column * k_blocks + block) * 32 + quarter * 8;
                if (depth + 8 <= k) {
                    const uint2 packed_word =
                        *reinterpret_cast<const uint2*>(packed + packed_start);
                    const unsigned char* bytes =
                        reinterpret_cast<const unsigned char*>(&packed_word);
                    const uint4 act = *reinterpret_cast<const uint4*>(activation + depth);
                    const __half* acth = reinterpret_cast<const __half*>(&act);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        block_partial += ((float)(int)bytes[i] - (float)zero_point)
                            * __half2float(acth[i]);
                    }
                } else if (depth < k) {
                    const int valid = min(8, k - depth);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < valid) {
                            const int quantized = (int)packed[packed_start + i];
                            block_partial += ((float)quantized - (float)zero_point)
                                * __half2float(activation[depth + i]);
                        }
                    }
                }
            }
            block_partial += __shfl_down_sync(0xffffffffu, block_partial, 2, 4);
            block_partial += __shfl_down_sync(0xffffffffu, block_partial, 1, 4);
            if (quarter == 0 && block < k_blocks) {
                const float scale = scales_fp16
                    ? __half2float(reinterpret_cast<const __half*>(scales_raw)
                        [(long)column * k_blocks + block])
                    : reinterpret_cast<const float*>(scales_raw)
                        [(long)column * k_blocks + block];
                value += block_partial * scale;
            }
        }
    }
    value = warp_sum(value);
    if (lane == 0 && column < n) {
        output[column] = fold_bias_f16(value, bias, column, bias_post_round);
    }
}

// Split-K standalone int8 GEMV: K_SPLIT warps cooperate on one output column,
// each reducing a strided subset of the 8-block (256-wide) K steps, then summing
// their fp32 partials through shared memory. The launch grid is K_SPLIT x larger
// than the single-warp kernel, which fills the SMs on the grid-starved
// (~0.48 waves/SM) Phi int8 down-projection decode GEMV. This kernel has no
// serial prologue, so the added grid parallelism directly hides the
// Long-Scoreboard latency (unlike the fused RMSNorm-prologue int8 kernel, whose
// serial full-vector prologue caps any split-K benefit). The fp32 partial sum is
// a new block-sum association, so results are near-equal (not byte-identical) to
// the single-warp kernel; asymmetric-zp parity is validated against a dequant
// reference to tolerance. Requires K % 256 == 0 (whole steps, no divergent tail)
// — the launch only routes here in that case.
extern "C" __global__ void matmul_nbits_gemv_int8_f16_splitk(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int scales_fp16,
    const int bias_post_round)
{
    constexpr int K_SPLIT = 2;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const int cols_per_block = warps_per_block / K_SPLIT;
    const int col_local = warp / K_SPLIT;
    const int ks = warp % K_SPLIT;
    const int column = (int)blockIdx.x * cols_per_block + col_local;

    __shared__ float partials[8][K_SPLIT];

    float value = 0.0f;
    if (column < n) {
        const int quarter = lane & 3;
        for (int block_base = ks * 8; block_base < k_blocks;
             block_base += K_SPLIT * 8) {
            const int block = block_base + (lane >> 2);
            float block_partial = 0.0f;
            if (block < k_blocks) {
                const int zero_point =
                    zero_points ? (int)zero_points[(long)column * k_blocks + block] : 128;
                const int depth = block * 32 + quarter * 8;
                const long packed_start =
                    ((long)column * k_blocks + block) * 32 + quarter * 8;
                if (depth + 8 <= k) {
                    const uint2 packed_word =
                        *reinterpret_cast<const uint2*>(packed + packed_start);
                    const unsigned char* bytes =
                        reinterpret_cast<const unsigned char*>(&packed_word);
                    const uint4 act = *reinterpret_cast<const uint4*>(activation + depth);
                    const __half* acth = reinterpret_cast<const __half*>(&act);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        block_partial += ((float)(int)bytes[i] - (float)zero_point)
                            * __half2float(acth[i]);
                    }
                } else if (depth < k) {
                    const int valid = min(8, k - depth);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < valid) {
                            const int quantized = (int)packed[packed_start + i];
                            block_partial += ((float)quantized - (float)zero_point)
                                * __half2float(activation[depth + i]);
                        }
                    }
                }
            }
            block_partial += __shfl_down_sync(0xffffffffu, block_partial, 2, 4);
            block_partial += __shfl_down_sync(0xffffffffu, block_partial, 1, 4);
            if (quarter == 0 && block < k_blocks) {
                const float scale = scales_fp16
                    ? __half2float(reinterpret_cast<const __half*>(scales_raw)
                        [(long)column * k_blocks + block])
                    : reinterpret_cast<const float*>(scales_raw)
                        [(long)column * k_blocks + block];
                value += block_partial * scale;
            }
        }
    }
    value = warp_sum(value);
    if (lane == 0) {
        partials[col_local][ks] = (column < n) ? value : 0.0f;
    }
    __syncthreads();
    if (ks == 0 && lane == 0 && column < n) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < K_SPLIT; ++s) {
            acc += partials[col_local][s];
        }
        output[column] = fold_bias_f16(acc, bias, column, bias_post_round);
    }
}
// block-32 activation/weight tile, so each packed weight is reused by up to 16
// prompt rows and each activation by up to 16 output columns. It deliberately
// uses only ordinary shared memory, fp32 arithmetic, and __half conversion:
// no tensor-core, async-copy, or architecture-specific PTX requirement.
extern "C" __global__ void matmul_nbits_gemm_f16(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int m,
    const int k,
    const int n,
    const int k_blocks,
    const int bits,
    const int scales_fp16,
    const int bias_post_round,
    const int bias_row_stride)
{
    __shared__ float activation_tile[16][32];
    __shared__ float weight_tile[32][16];
    const int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;
    const int row = (int)blockIdx.y * 16 + (int)threadIdx.y;
    const int column = (int)blockIdx.x * 16 + (int)threadIdx.x;
    float value = 0.0f;

    for (int block = 0; block < k_blocks; ++block) {
#pragma unroll
        for (int load = tid; load < 16 * 32; load += 16 * 16) {
            const int tile_row = load >> 5;
            const int within = load & 31;
            const int depth = block * 32 + within;
            const int global_row = (int)blockIdx.y * 16 + tile_row;
            activation_tile[tile_row][within] =
                global_row < m && depth < k
                    ? __half2float(activation[(long)global_row * k + depth])
                    : 0.0f;
        }
#pragma unroll
        for (int load = tid; load < 32 * 16; load += 16 * 16) {
            const int tile_column = load >> 5;
            const int within = load & 31;
            const int global_column = (int)blockIdx.x * 16 + tile_column;
            const int depth = block * 32 + within;
            float weight = 0.0f;
            if (global_column < n && depth < k) {
                const long scale_index = (long)global_column * k_blocks + block;
                const float scale = scales_fp16
                    ? __half2float(
                        reinterpret_cast<const __half*>(scales_raw)[scale_index])
                    : reinterpret_cast<const float*>(scales_raw)[scale_index];
                int quantized;
                int zero_point;
                if (bits == 8) {
                    quantized = (int)packed[scale_index * 32 + within];
                    zero_point = zero_points ? (int)zero_points[scale_index] : 128;
                } else {
                    const unsigned char byte =
                        packed[scale_index * 16 + (within >> 1)];
                    quantized = (within & 1) ? (byte >> 4) : (byte & 15);
                    zero_point = 8;
                    if (zero_points) {
                        const int zp_row_bytes = (k_blocks + 1) >> 1;
                        const unsigned char zp =
                            zero_points[(long)global_column * zp_row_bytes + (block >> 1)];
                        zero_point = (block & 1) ? (zp >> 4) : (zp & 15);
                    }
                }
                weight = ((float)quantized - (float)zero_point) * scale;
            }
            weight_tile[within][tile_column] = weight;
        }
        __syncthreads();

        if (row < m && column < n) {
#pragma unroll
            for (int within = 0; within < 32; ++within) {
                value += activation_tile[threadIdx.y][within]
                    * weight_tile[within][threadIdx.x];
            }
        }
        __syncthreads();
    }

    if (row < m && column < n) {
        // A folded residual epilogue binds a per-token residual (row stride N)
        // into the bias slot; a genuine broadcast bias keeps stride 0.
        const __half* row_bias = bias ? bias + (long)row * bias_row_stride : bias;
        output[(long)row * n + column] =
            fold_bias_f16(value, row_bias, column, bias_post_round);
    }
}

__device__ __forceinline__ void int4x8_to_half2x4_sub(
    const unsigned int packed,
    __half2* values,
    const unsigned int sub2)
{
    unsigned int* h = reinterpret_cast<unsigned int*>(values);
    constexpr unsigned int bottom_mask = 0x000f000f;
    constexpr unsigned int top_mask = 0x00f000f0;
    constexpr unsigned int fp16_magic = 0x64006400;
    constexpr unsigned int lop3_lut = (0xf0 & 0xcc) | 0xaa;
    const unsigned int top = packed >> 8;
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[0])
                 : "r"(packed), "n"(bottom_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[1])
                 : "r"(packed), "n"(top_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[2])
                 : "r"(top), "n"(bottom_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[3])
                 : "r"(top), "n"(top_mask), "n"(fp16_magic), "n"(lop3_lut));

    constexpr unsigned int fp16_1024 = 0x64006400;
    constexpr unsigned int fp16_one_sixteenth = 0x2c002c00;
    constexpr unsigned int fp16_neg64 = 0xd400d400;
    asm volatile("sub.f16x2 %0, %1, %2;\n"
                 : "=r"(h[0]) : "r"(h[0]), "r"(fp16_1024));
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n"
                 : "=r"(h[1])
                 : "r"(h[1]), "r"(fp16_one_sixteenth), "r"(fp16_neg64));
    asm volatile("sub.f16x2 %0, %1, %2;\n"
                 : "=r"(h[2]) : "r"(h[2]), "r"(fp16_1024));
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n"
                 : "=r"(h[3])
                 : "r"(h[3]), "r"(fp16_one_sixteenth), "r"(fp16_neg64));
    // Center each nibble by subtracting the block zero point. A symmetric int4
    // weight uses the implicit `sub2 == 8` (fp16 0x48004800), which reproduces
    // the previous fixed `- 8` byte-for-byte; an asymmetric weight passes its
    // per-block zero point instead so the dequant is `(code - zp)`.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        asm volatile("sub.f16x2 %0, %1, %2;\n"
                     : "=r"(h[i]) : "r"(h[i]), "r"(sub2));
    }
}

// Symmetric int4 dequant: `(code - 8)` in fp16, byte-identical to the historical
// hard-coded `- 8` path (the `sub2` register just carries fp16 8.0).
__device__ __forceinline__ void int4x8_to_half2x4(
    const unsigned int packed,
    __half2* values)
{
    constexpr unsigned int fp16_eight = 0x48004800;
    int4x8_to_half2x4_sub(packed, values, fp16_eight);
}

// Fused symmetric int4 dequant: `(code - 8)` in fp16, emitting FOUR fewer
// `f16x2` ALU ops per packed word than [`int4x8_to_half2x4`] by folding the
// symmetric zero point (`- 8`) into the magic-bias-removal constants instead of
// issuing it as a separate trailing `sub.f16x2` per element pair.
//
// BYTE-IDENTICAL to `int4x8_to_half2x4` (the `- 8` path): every intermediate is
// an exactly-representable fp16 integer, so folding the two constant
// subtractions into one changes no rounding:
//   * bottom nibbles decode to `1024 + code` (exact in [1024, 1039]); the
//     original does `(x - 1024) - 8`, this does `x - 1032` — `1032 = 0x6408` is
//     exact and `(1024 + code) - 1032 = code - 8` with no intermediate rounding.
//   * top nibbles decode to `1024 + 16*code`; the original fma `x*(1/16) - 64`
//     yields the exact integer `code`, then `- 8`; this fuses to
//     `x*(1/16) - 72` (`72 = 0xD480` exact). `x*(1/16)` is an exact power-of-two
//     scale, so the single fma rounding lands on `code - 8` identically.
// This is a pure instruction-count reduction for the issue-bound symmetric
// paired gate/up decode GEMV — no reassociation, no math change.
__device__ __forceinline__ void int4x8_to_half2x4_sym8(
    const unsigned int packed,
    __half2* values)
{
    unsigned int* h = reinterpret_cast<unsigned int*>(values);
    constexpr unsigned int bottom_mask = 0x000f000f;
    constexpr unsigned int top_mask = 0x00f000f0;
    constexpr unsigned int fp16_magic = 0x64006400;
    constexpr unsigned int lop3_lut = (0xf0 & 0xcc) | 0xaa;
    const unsigned int top = packed >> 8;
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[0])
                 : "r"(packed), "n"(bottom_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[1])
                 : "r"(packed), "n"(top_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[2])
                 : "r"(top), "n"(bottom_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[3])
                 : "r"(top), "n"(top_mask), "n"(fp16_magic), "n"(lop3_lut));

    // 1032 = 1024 (magic bias) + 8 (symmetric zero point); -72 = -64 - 8.
    constexpr unsigned int fp16_1032 = 0x64086408;
    constexpr unsigned int fp16_one_sixteenth = 0x2c002c00;
    constexpr unsigned int fp16_neg72 = 0xd480d480;
    asm volatile("sub.f16x2 %0, %1, %2;\n"
                 : "=r"(h[0]) : "r"(h[0]), "r"(fp16_1032));
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n"
                 : "=r"(h[1])
                 : "r"(h[1]), "r"(fp16_one_sixteenth), "r"(fp16_neg72));
    asm volatile("sub.f16x2 %0, %1, %2;\n"
                 : "=r"(h[2]) : "r"(h[2]), "r"(fp16_1032));
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n"
                 : "=r"(h[3])
                 : "r"(h[3]), "r"(fp16_one_sixteenth), "r"(fp16_neg72));
}

// Pack a scalar block zero point (nibble in [0, 15]) into an fp16x2 subtrahend
// for [`int4x8_to_half2x4_sub`].
__device__ __forceinline__ unsigned int int4_zero_point_sub2(const int zero_point)
{
    const __half zp = __float2half((float)zero_point);
    const __half2 zp2 = __halves2half2(zp, zp);
    return *reinterpret_cast<const unsigned int*>(&zp2);
}

// Load the block zero point for `column`/`block` from the packed nibble layout,
// or the symmetric default (8) when the weight carries no zero points.
__device__ __forceinline__ int int4_block_zero_point(
    const unsigned char* __restrict__ zero_points,
    const long column,
    const int block,
    const int zp_row_bytes)
{
    if (!zero_points) {
        return 8;
    }
    const unsigned char zp = zero_points[column * zp_row_bytes + (block >> 1)];
    return (block & 1) ? (zp >> 4) : (zp & 15);
}

// Compile-time-specialized per-block subtrahend for the vectorized int4 GEMVs.
// `HasZp == false` (symmetric weights) folds to the constant fp16 `8.0`
// subtrahend with no memory traffic, so the compiler emits the exact
// pre-zero-point instruction stream; `HasZp == true` reads the per-block
// asymmetric zero point. Keying off the template parameter — never the runtime
// pointer — keeps the symmetric decode path byte-identical and register-light.
template <bool HasZp>
__device__ __forceinline__ unsigned int block_sub2(
    const unsigned char* __restrict__ zero_points,
    const long column,
    const int block,
    const int zp_row_bytes)
{
    if (!HasZp) {
        return 0x48004800u;
    }
    return int4_zero_point_sub2(
        int4_block_zero_point(zero_points, column, block, zp_row_bytes));
}

// Scalar counterpart of [`block_sub2`] for the partial-block tail. `HasZp ==
// false` returns the symmetric default (8) with no load.
template <bool HasZp>
__device__ __forceinline__ int block_zp(
    const unsigned char* __restrict__ zero_points,
    const long column,
    const int block,
    const int zp_row_bytes)
{
    if (!HasZp) {
        return 8;
    }
    return int4_block_zero_point(zero_points, column, block, zp_row_bytes);
}

__device__ __forceinline__ float dot_int4x8_f16(
    const unsigned int packed,
    const __half* __restrict__ activation)
{
    const uint4 a = *reinterpret_cast<const uint4*>(activation);
    constexpr unsigned int low_halves = 0x5410;
    constexpr unsigned int high_halves = 0x7632;
    uint4 permuted;
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.x) : "r"(a.x), "r"(a.z), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.y) : "r"(a.x), "r"(a.z), "r"(high_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.z) : "r"(a.y), "r"(a.w), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.w) : "r"(a.y), "r"(a.w), "r"(high_halves));

    __half2 q[4];
    int4x8_to_half2x4(packed, q);
    const float2 q04 = __half22float2(q[0]);
    const float2 q15 = __half22float2(q[1]);
    const float2 q26 = __half22float2(q[2]);
    const float2 q37 = __half22float2(q[3]);
    const float2 a04 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.x));
    const float2 a15 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.y));
    const float2 a26 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.z));
    const float2 a37 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.w));
    float dot = q04.x * a04.x;
    dot += q15.x * a15.x;
    dot += q26.x * a26.x;
    dot += q37.x * a37.x;
    dot += q04.y * a04.y;
    dot += q15.y * a15.y;
    dot += q26.y * a26.y;
    dot += q37.y * a37.y;
    return dot;
}

// Zero-point-aware [`dot_int4x8_f16`]. `sub2` is the fp16x2 subtrahend for this
// block (the packed zero point, or fp16 8.0 for symmetric weights). Because the
// centered code `(code - zp)` is an exact fp16 integer in [-15, 15], converting
// each `q` to float and accumulating the eight products in fp32 in ascending
// element order reproduces the scalar `(float)(code - zp) * __half2float(act)`
// path byte-for-byte — the LOP3 unpack only changes *how* the nibbles are
// decoded, not the arithmetic that follows. With `sub2 == 0x48004800` this is
// identical to [`dot_int4x8_f16`].
__device__ __forceinline__ float dot_int4x8_f16_sub(
    const unsigned int packed,
    const __half* __restrict__ activation,
    const unsigned int sub2)
{
    const uint4 a = *reinterpret_cast<const uint4*>(activation);
    constexpr unsigned int low_halves = 0x5410;
    constexpr unsigned int high_halves = 0x7632;
    uint4 permuted;
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.x) : "r"(a.x), "r"(a.z), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.y) : "r"(a.x), "r"(a.z), "r"(high_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.z) : "r"(a.y), "r"(a.w), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.w) : "r"(a.y), "r"(a.w), "r"(high_halves));

    __half2 q[4];
    int4x8_to_half2x4_sub(packed, q, sub2);
    const float2 q04 = __half22float2(q[0]);
    const float2 q15 = __half22float2(q[1]);
    const float2 q26 = __half22float2(q[2]);
    const float2 q37 = __half22float2(q[3]);
    const float2 a04 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.x));
    const float2 a15 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.y));
    const float2 a26 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.z));
    const float2 a37 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.w));
    float dot = q04.x * a04.x;
    dot += q15.x * a15.x;
    dot += q26.x * a26.x;
    dot += q37.x * a37.x;
    dot += q04.y * a04.y;
    dot += q15.y * a15.y;
    dot += q26.y * a26.y;
    dot += q37.y * a37.y;
    return dot;
}

// Split of `dot_int4x8_f16_sub` into an activation-decode half and a
// weight-dot half so the decoded activation can be REUSED across several output
// columns (column register-blocking). `decode_activation8` converts the eight
// contiguous fp16 activations at `activation` into fp32, laid out in the exact
// summation order `dot_int4x8_f16_sub` consumes them (a04.x, a15.x, a26.x,
// a37.x, a04.y, a15.y, a26.y, a37.y). `dot_int4x8_f16_sub_act` then reproduces
// the identical 8-term fp32 dot for one weight sub-word. Because the fp16->fp32
// conversions and the add order are unchanged, the result is BIT-IDENTICAL to
// `dot_int4x8_f16_sub`; the only difference is the activation is decoded once
// and shared by all columns instead of re-loaded per column.
__device__ __forceinline__ void decode_activation8(
    const __half* __restrict__ activation,
    float* __restrict__ a /* [8] */)
{
    const uint4 av = *reinterpret_cast<const uint4*>(activation);
    constexpr unsigned int low_halves = 0x5410;
    constexpr unsigned int high_halves = 0x7632;
    uint4 permuted;
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.x) : "r"(av.x), "r"(av.z), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.y) : "r"(av.x), "r"(av.z), "r"(high_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.z) : "r"(av.y), "r"(av.w), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.w) : "r"(av.y), "r"(av.w), "r"(high_halves));
    const float2 a04 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.x));
    const float2 a15 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.y));
    const float2 a26 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.z));
    const float2 a37 = __half22float2(*reinterpret_cast<const __half2*>(&permuted.w));
    a[0] = a04.x;
    a[1] = a15.x;
    a[2] = a26.x;
    a[3] = a37.x;
    a[4] = a04.y;
    a[5] = a15.y;
    a[6] = a26.y;
    a[7] = a37.y;
}

__device__ __forceinline__ float dot_int4x8_f16_sub_act(
    const unsigned int packed,
    const float* __restrict__ a /* [8] */,
    const unsigned int sub2)
{
    __half2 q[4];
    int4x8_to_half2x4_sub(packed, q, sub2);
    const float2 q04 = __half22float2(q[0]);
    const float2 q15 = __half22float2(q[1]);
    const float2 q26 = __half22float2(q[2]);
    const float2 q37 = __half22float2(q[3]);
    float dot = q04.x * a[0];
    dot += q15.x * a[1];
    dot += q26.x * a[2];
    dot += q37.x * a[3];
    dot += q04.y * a[4];
    dot += q15.y * a[5];
    dot += q26.y * a[6];
    dot += q37.y * a[7];
    return dot;
}

// ---------------------------------------------------------------------------
// TRT-LLM-style interleaved + biased int4 -> fp16 decode (OPT-IN, symmetric).
//
// This is the runtime half of the `NXRT_INTERLEAVE_DEQUANT` lever. It
// consumes weights that were **offline-interleaved** (nibbles of each 32-bit
// word rearranged from natural [e7 e6 e5 e4 | e3 e2 e1 e0] to the TRT-LLM
// [e7 e5 e3 e1 | e6 e4 e2 e0] order — even elements in the low four nibble
// slots, odd in the high four) by the host-side interleave pass. Given that
// layout, the SAME 4x LOP3 unpack that `int4x8_to_half2x4_sub` uses now emits
// the eight fp16 codes in NATURAL element order `{e0,e1},{e2,e3},{e4,e5},
// {e6,e7}`, so no `prmt.b32` activation reorder is needed downstream (the
// activation is consumed straight as contiguous __half2 pairs).
//
// It also folds the symmetric `-8` bias directly into the LOP3 magic-removal
// constants: the even lanes subtract 1032 (0x64086408 = 1024 + 8) and the odd
// lanes fma by 1/16 then subtract 72 (0xd480 = -(64 + 8)), so the converter
// yields `(code - 8)` in fp16 with NO trailing `sub.f16x2` loop. Total is
// 1 shift + 4 LOP3 + 2 sub.f16x2 + 2 fma.f16x2 = 9 instructions / 8 values.
//
// Correctness: for symmetric weights the previous path produces `(code - 8)` in
// fp16 via magic-removal followed by a `- 8` subtract; `(code - 8)` is an exact
// fp16 integer in [-8, 7], so this single-step form yields the byte-identical
// fp16 value. Because the eight products are then accumulated in fp32 in the
// same ascending element order (e0*a0, e1*a1, ..., e7*a7), the dot is
// BIT-IDENTICAL to `dot_int4x8_f16_sub` with `sub2 == fp16 8.0`.
__device__ __forceinline__ void int4x8_to_half2x4_interleaved_biased(
    const unsigned int packed,
    __half2* values)
{
    unsigned int* h = reinterpret_cast<unsigned int*>(values);
    constexpr unsigned int bottom_mask = 0x000f000f;
    constexpr unsigned int top_mask = 0x00f000f0;
    constexpr unsigned int fp16_magic = 0x64006400;
    constexpr unsigned int lop3_lut = (0xf0 & 0xcc) | 0xaa;
    const unsigned int top = packed >> 8;
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[0])
                 : "r"(packed), "n"(bottom_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[1])
                 : "r"(packed), "n"(top_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[2])
                 : "r"(top), "n"(bottom_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[3])
                 : "r"(top), "n"(top_mask), "n"(fp16_magic), "n"(lop3_lut));

    // Fold the symmetric -8 bias into the magic-removal: even lanes hold
    // (1024 + code) and subtract 1032; odd lanes hold (1024 + 16*code) and
    // fma (*1/16 - 72), both yielding (code - 8) directly.
    constexpr unsigned int fp16_1032 = 0x64086408;
    constexpr unsigned int fp16_one_sixteenth = 0x2c002c00;
    constexpr unsigned int fp16_neg72 = 0xd480d480;
    asm volatile("sub.f16x2 %0, %1, %2;\n"
                 : "=r"(h[0]) : "r"(h[0]), "r"(fp16_1032));
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n"
                 : "=r"(h[1])
                 : "r"(h[1]), "r"(fp16_one_sixteenth), "r"(fp16_neg72));
    asm volatile("sub.f16x2 %0, %1, %2;\n"
                 : "=r"(h[2]) : "r"(h[2]), "r"(fp16_1032));
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n"
                 : "=r"(h[3])
                 : "r"(h[3]), "r"(fp16_one_sixteenth), "r"(fp16_neg72));
}

// Natural-order activation decode for the interleaved dequant path: the eight
// contiguous fp16 activations are converted to fp32 in ascending order with no
// `prmt.b32` reorder (the interleaved converter already emits the weights in
// natural element order). `a[i] == float(activation[i])`, matching the layout
// `decode_activation8` produces for the non-interleaved path.
__device__ __forceinline__ void decode_activation8_natural(
    const __half* __restrict__ activation,
    float* __restrict__ a /* [8] */)
{
    const uint4 av = *reinterpret_cast<const uint4*>(activation);
    const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&av.x));
    const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&av.y));
    const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&av.z));
    const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&av.w));
    a[0] = a01.x;
    a[1] = a01.y;
    a[2] = a23.x;
    a[3] = a23.y;
    a[4] = a45.x;
    a[5] = a45.y;
    a[6] = a67.x;
    a[7] = a67.y;
}

// Interleaved-weight sibling of `dot_int4x8_f16_sub_act`: the pre-decoded
// natural-order activation `a[8]` is dotted with the eight `(code - 8)` fp16
// weights from the biased interleaved converter, accumulated in fp32 in
// ascending element order. Bit-identical to `dot_int4x8_f16_sub_act` with
// `sub2 == fp16 8.0` on the non-interleaved layout of the same logical weights.
__device__ __forceinline__ float dot_int4x8_f16_interleaved_act(
    const unsigned int packed,
    const float* __restrict__ a /* [8] */)
{
    __half2 q[4];
    int4x8_to_half2x4_interleaved_biased(packed, q);
    const float2 q01 = __half22float2(q[0]);
    const float2 q23 = __half22float2(q[1]);
    const float2 q45 = __half22float2(q[2]);
    const float2 q67 = __half22float2(q[3]);
    float dot = q01.x * a[0];
    dot += q01.y * a[1];
    dot += q23.x * a[2];
    dot += q23.y * a[3];
    dot += q45.x * a[4];
    dot += q45.y * a[5];
    dot += q67.x * a[6];
    dot += q67.y * a[7];
    return dot;
}

// Interleaved-weight sibling of `dot_int4x8_f16_sub` (scalar-tail helper): loads
// the eight contiguous fp16 activations itself, then dots as above.
__device__ __forceinline__ float dot_int4x8_f16_interleaved(
    const unsigned int packed,
    const __half* __restrict__ activation)
{
    float a[8];
    decode_activation8_natural(activation, a);
    return dot_int4x8_f16_interleaved_act(packed, a);
}

// ---------------------------------------------------------------------------
// High-memory-level-parallelism (wide-load) int4 decode GEMV.
//
// The single-warp `..._general_bs` loop loads ONE 32-bit weight word (8 nibbles)
// per lane per step and immediately dequant+FMAs it — a dependent
// load->dequant->FMA chain that keeps ~1 weight load in flight per lane, so at
// M=1 (where the weight stream is the entire DRAM traffic) DRAM tops out ~19%
// while the SM pipe saturates on narrow-load issue. A head-to-head ncu of ORT's
// `MatMulFloatInt4Kernel` on the identical gate_up matrix showed it streams the
// same weights at 2.42 TB/s (50% DRAM) vs our 0.92 TB/s at the SAME grid/block/
// registers/occupancy — a pure memory-level-parallelism gap, not a math or
// tiling difference.
//
// This helper closes that gap: each lane owns 32 CONTIGUOUS nibbles per step and
// loads them with ONE 128-bit `uint4` weight load (4x fewer load instructions,
// 4x bytes/instruction), and the next step's `uint4` is issued BEFORE the
// current step's dequant/FMA so >=2 wide loads are always in flight to hide the
// ~10-cycle Long-Scoreboard global-load latency. It reuses the byte-tested LOP3
// dequant (`dot_int4x8_f16_sub`) on the four 8-nibble sub-words, so the
// per-element arithmetic is unchanged. NOT cp.async (pure issue overhead at M=1,
// proven regressing) and NOT a scalar `#pragma unroll` of the LOP3 body
// (register bloat -> occupancy cliff, proven regressing) — just wider
// synchronous vector loads at ~constant register footprint, the mechanism ORT
// uses.
//
// Numerics: the 32-wide lane interleave (vs the 8-wide single-warp interleave)
// regroups the fp32 partial sums, so the result is near-equal, NOT byte-
// identical, to `..._general_bs` — exactly the K-slice reassociation the split-K
// entries already ship by default. Each 32-nibble chunk lies inside ONE block
// (guarded to `block_size % 32 == 0`, i.e. glm block-128 and qwen block-32; the
// rare block-16 export falls back to the narrow kernel), so a single scale and
// zero point cover the chunk and the `uint4` load is 16-byte aligned.
//
// Returns this lane's fp32 partial (pre warp-reduction) for the weight column
// `column`, walking chunk starts `depth0, depth0+warp_stride, ...`.
// Read logical element `i` (0..7) from an INTERLEAVED 32-bit weight word. The
// offline interleave stores physical nibble slots as [e0,e2,e4,e6,e1,e3,e5,e7],
// so logical i maps to physical slot (i even ? i/2 : 4 + i/2). Used only by the
// interleaved GEMV's scalar tail; the main loop reads whole words via the LOP3
// converter.
__device__ __forceinline__ int interleaved_nibble(const unsigned int word, const int i)
{
    const int slot = (i & 1) ? (4 + (i >> 1)) : (i >> 1);
    return (int)((word >> (slot * 4)) & 15u);
}

__device__ __forceinline__ float gemv_int4_wide_lane_dot(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const int k,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const long column,
    const int depth0,
    const int warp_stride)
{
    const long col_kb = column * (long)k_blocks;

    float value = 0.0f;
    int depth = depth0;
    bool have = (depth + 32 <= k);
    uint4 w;
    if (have) {
        const int block = depth / block_size;
        const long blob_base = (col_kb + block) * (long)blob_size;
        const int within = depth - block * block_size;
        w = *reinterpret_cast<const uint4*>(packed + blob_base + (within >> 1));
    }
    while (have) {
        const int ndepth = depth + warp_stride;
        const bool have_next = (ndepth + 32 <= k);
        uint4 wn;
        if (have_next) {
            // Issue the next wide weight load before consuming the current one,
            // so two 128-bit loads are in flight across the dequant/FMA below.
            const int nblock = ndepth / block_size;
            const long nblob = (col_kb + nblock) * (long)blob_size;
            const int nwithin = ndepth - nblock * block_size;
            wn = *reinterpret_cast<const uint4*>(packed + nblob + (nwithin >> 1));
        }
        // `depth` is 32-aligned and `block_size % 32 == 0`, so `[depth, depth+32)`
        // is inside a single block: one scale + one zero point cover the chunk.
        const int block = depth / block_size;
        float scale;
        if (scales_fp16) {
            scale = __half2float(reinterpret_cast<const __half*>(scales)[col_kb + block]);
        } else {
            scale = reinterpret_cast<const float*>(scales)[col_kb + block];
        }
        const unsigned int sub2 =
            int4_zero_point_sub2(int4_block_zero_point(zero_points, column, block, zp_row_bytes));
        value += scale * dot_int4x8_f16_sub(w.x, activation + depth, sub2);
        value += scale * dot_int4x8_f16_sub(w.y, activation + depth + 8, sub2);
        value += scale * dot_int4x8_f16_sub(w.z, activation + depth + 16, sub2);
        value += scale * dot_int4x8_f16_sub(w.w, activation + depth + 24, sub2);
        depth = ndepth;
        w = wn;
        have = have_next;
    }

    // Partial trailing chunk for this lane (`depth < k < depth + 32`): decode the
    // valid 8-nibble sub-words, matching the narrow kernel's tail arithmetic.
    if (depth < k) {
        const int block = depth / block_size;
        float scale;
        if (scales_fp16) {
            scale = __half2float(reinterpret_cast<const __half*>(scales)[col_kb + block]);
        } else {
            scale = reinterpret_cast<const float*>(scales)[col_kb + block];
        }
        const int zero_point = int4_block_zero_point(zero_points, column, block, zp_row_bytes);
        const unsigned int sub2 = int4_zero_point_sub2(zero_point);
        const long blob_base = (col_kb + block) * (long)blob_size;
        for (int off = 0; off < 32 && depth + off < k; off += 8) {
            const int d = depth + off;
            const int within = d - block * block_size;
            const int valid = min(8, k - d);
            const unsigned int packed_word =
                *reinterpret_cast<const unsigned int*>(packed + blob_base + (within >> 1));
            if (valid == 8) {
                value += scale * dot_int4x8_f16_sub(packed_word, activation + d, sub2);
            } else {
                float partial = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < valid) {
                        const int q = (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                        partial += (float)q * __half2float(activation[d + i]);
                    }
                }
                value += partial * scale;
            }
        }
    }
    return value;
}

// Interleaved + biased (symmetric-only) sibling of `gemv_int4_wide_lane_dot`.
// Single-column wide-load lane dot that consumes offline-interleaved weights and
// folds the fixed symmetric `-8` bias inside the LOP3 converter (no per-block
// zero point, no `prmt.b32` activation reorder). The depth-2 software pipeline,
// the ascending sub-word order (w.x, w.y, w.z, w.w), and the fp32 accumulation
// order are byte-for-byte identical to `gemv_int4_wide_lane_dot` on symmetric
// weights, so each lane's fp32 partial is BIT-IDENTICAL. Used by the split-K
// wide interleaved kernel (the split-K partials therefore reduce to the same
// value as the non-interleaved split-K wide kernel).
__device__ __forceinline__ float gemv_int4_wide_lane_dot_interleaved(
   const __half* __restrict__ activation,
   const unsigned char* __restrict__ packed,
   const void* __restrict__ scales,
   const int k,
   const int block_size,
   const int k_blocks,
   const int blob_size,
   const int scales_fp16,
   const long column,
   const int depth0,
   const int warp_stride)
{
   const long col_kb = column * (long)k_blocks;

   float value = 0.0f;
   int depth = depth0;
   bool have = (depth + 32 <= k);
   uint4 w;
   if (have) {
       const int block = depth / block_size;
       const long blob_base = (col_kb + block) * (long)blob_size;
       const int within = depth - block * block_size;
       w = *reinterpret_cast<const uint4*>(packed + blob_base + (within >> 1));
   }
   while (have) {
       const int ndepth = depth + warp_stride;
       const bool have_next = (ndepth + 32 <= k);
       uint4 wn;
       if (have_next) {
           const int nblock = ndepth / block_size;
           const long nblob = (col_kb + nblock) * (long)blob_size;
           const int nwithin = ndepth - nblock * block_size;
           wn = *reinterpret_cast<const uint4*>(packed + nblob + (nwithin >> 1));
       }
       const int block = depth / block_size;
       float scale;
       if (scales_fp16) {
           scale = __half2float(reinterpret_cast<const __half*>(scales)[col_kb + block]);
       } else {
           scale = reinterpret_cast<const float*>(scales)[col_kb + block];
       }
       value += scale * dot_int4x8_f16_interleaved(w.x, activation + depth);
       value += scale * dot_int4x8_f16_interleaved(w.y, activation + depth + 8);
       value += scale * dot_int4x8_f16_interleaved(w.z, activation + depth + 16);
       value += scale * dot_int4x8_f16_interleaved(w.w, activation + depth + 24);
       depth = ndepth;
       w = wn;
       have = have_next;
   }

   if (depth < k) {
       const int block = depth / block_size;
       float scale;
       if (scales_fp16) {
           scale = __half2float(reinterpret_cast<const __half*>(scales)[col_kb + block]);
       } else {
           scale = reinterpret_cast<const float*>(scales)[col_kb + block];
       }
       const long blob_base = (col_kb + block) * (long)blob_size;
       for (int off = 0; off < 32 && depth + off < k; off += 8) {
           const int d = depth + off;
           const int within = d - block * block_size;
           const int valid = min(8, k - d);
           const unsigned int packed_word =
               *reinterpret_cast<const unsigned int*>(packed + blob_base + (within >> 1));
           if (valid == 8) {
               value += scale * dot_int4x8_f16_interleaved(packed_word, activation + d);
           } else {
               float partial = 0.0f;
#pragma unroll
               for (int i = 0; i < 8; ++i) {
                   if (i < valid) {
                       const int q = interleaved_nibble(packed_word, i) - 8;
                       partial += (float)q * __half2float(activation[d + i]);
                   }
               }
               value += partial * scale;
           }
       }
   }
   return value;
}

// Column register-blocked wide lane-dot: one warp accumulates WIDE_NC output
// columns at once. Each 8-element activation sub-word is decoded to fp32 ONCE
// (`decode_activation8`) and reused across all WIDE_NC columns, cutting the
// redundant activation L1 traffic (the head-to-head ncu limiter on the wide
// gate_up kernel was L1/TEX throughput, not DRAM) by ~WIDE_NC x, while the
// WIDE_NC independent 128-bit weight loads per chunk supply the memory-level
// parallelism that hides the Long-Scoreboard latency (replacing the depth-2
// software pipeline of the single-column `gemv_int4_wide_lane_dot`). The
// per-column `values[c] += scale * dot(sub-word)` sequence is byte-for-byte the
// same order as `gemv_int4_wide_lane_dot`, so each column's fp32 result is
// BIT-IDENTICAL to the single-column wide kernel (hence to the narrow kernel it
// already matches). `col_base` is this warp's first column; columns
// `col_base + c` beyond `n` are skipped.
#define WIDE_NC 4
__device__ __forceinline__ void gemv_int4_wide_lane_dot_multicol(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const int k,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const long col_base,
    const int n,
    const int depth0,
    const int warp_stride,
    float* __restrict__ values /* [WIDE_NC] */)
{
    bool valid[WIDE_NC];
    long col_kb[WIDE_NC];
#pragma unroll
    for (int c = 0; c < WIDE_NC; ++c) {
        values[c] = 0.0f;
        const long column = col_base + c;
        valid[c] = (column < n);
        col_kb[c] = column * (long)k_blocks;
    }

    int depth = depth0;
    while (depth + 32 <= k) {
        const int block = depth / block_size;
        const int within = depth - block * block_size;

        // Issue all WIDE_NC independent 128-bit weight loads up front so they are
        // in flight together (the load-level parallelism that hides load latency).
        uint4 w[WIDE_NC];
        float scale[WIDE_NC];
        unsigned int sub2[WIDE_NC];
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            if (!valid[c]) {
                continue;
            }
            const long base = (col_kb[c] + block) * (long)blob_size;
            w[c] = *reinterpret_cast<const uint4*>(packed + base + (within >> 1));
            if (scales_fp16) {
                scale[c] = __half2float(reinterpret_cast<const __half*>(scales)[col_kb[c] + block]);
            } else {
                scale[c] = reinterpret_cast<const float*>(scales)[col_kb[c] + block];
            }
            sub2[c] = int4_zero_point_sub2(
                int4_block_zero_point(zero_points, col_base + c, block, zp_row_bytes));
        }

        // Decode each 8-element activation sub-word once, reuse across columns.
        // Sub-word order 0..3 preserves the ascending-K accumulation of the
        // single-column kernel (w.x, w.y, w.z, w.w).
        float a8[8];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            decode_activation8(activation + depth + s * 8, a8);
#pragma unroll
            for (int c = 0; c < WIDE_NC; ++c) {
                if (!valid[c]) {
                    continue;
                }
                const unsigned int word =
                    (s == 0) ? w[c].x : (s == 1) ? w[c].y : (s == 2) ? w[c].z : w[c].w;
                values[c] += scale[c] * dot_int4x8_f16_sub_act(word, a8, sub2[c]);
            }
        }
        depth += warp_stride;
    }

    // Partial trailing chunk (`depth < k < depth + 32`): replicate the
    // single-column tail arithmetic per column.
    if (depth < k) {
        const int block = depth / block_size;
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            if (!valid[c]) {
                continue;
            }
            float scale;
            if (scales_fp16) {
                scale = __half2float(reinterpret_cast<const __half*>(scales)[col_kb[c] + block]);
            } else {
                scale = reinterpret_cast<const float*>(scales)[col_kb[c] + block];
            }
            const int zero_point =
                int4_block_zero_point(zero_points, col_base + c, block, zp_row_bytes);
            const unsigned int sub2 = int4_zero_point_sub2(zero_point);
            const long blob_base = (col_kb[c] + block) * (long)blob_size;
            for (int off = 0; off < 32 && depth + off < k; off += 8) {
                const int d = depth + off;
                const int within = d - block * block_size;
                const int valid_n = min(8, k - d);
                const unsigned int packed_word =
                    *reinterpret_cast<const unsigned int*>(packed + blob_base + (within >> 1));
                if (valid_n == 8) {
                    values[c] += scale * dot_int4x8_f16_sub(packed_word, activation + d, sub2);
                } else {
                    float partial = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < valid_n) {
                            const int q = (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                            partial += (float)q * __half2float(activation[d + i]);
                        }
                    }
                    values[c] += partial * scale;
                }
            }
        }
    }
}

// Interleaved + biased (symmetric-only) sibling of
// `gemv_int4_wide_lane_dot_multicol`. Consumes offline-interleaved weights and
// applies the fixed symmetric `-8` bias inside the LOP3 converter, so there is
// no per-block zero point and no `prmt.b32` activation reorder. Every column's
// fp32 accumulation order is unchanged (ascending element order, sub-word order
// w.x, w.y, w.z, w.w), so each column result is BIT-IDENTICAL to
// `gemv_int4_wide_lane_dot_multicol` on symmetric weights.
__device__ __forceinline__ void gemv_int4_wide_lane_dot_multicol_interleaved(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const int k,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int scales_fp16,
    const long col_base,
    const int n,
    const int depth0,
    const int warp_stride,
    float* __restrict__ values /* [WIDE_NC] */)
{
    bool valid[WIDE_NC];
    long col_kb[WIDE_NC];
#pragma unroll
    for (int c = 0; c < WIDE_NC; ++c) {
        values[c] = 0.0f;
        const long column = col_base + c;
        valid[c] = (column < n);
        col_kb[c] = column * (long)k_blocks;
    }

    int depth = depth0;
    while (depth + 32 <= k) {
        const int block = depth / block_size;
        const int within = depth - block * block_size;

        uint4 w[WIDE_NC];
        float scale[WIDE_NC];
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            if (!valid[c]) {
                continue;
            }
            const long base = (col_kb[c] + block) * (long)blob_size;
            w[c] = *reinterpret_cast<const uint4*>(packed + base + (within >> 1));
            if (scales_fp16) {
                scale[c] = __half2float(reinterpret_cast<const __half*>(scales)[col_kb[c] + block]);
            } else {
                scale[c] = reinterpret_cast<const float*>(scales)[col_kb[c] + block];
            }
        }

        float a8[8];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            decode_activation8_natural(activation + depth + s * 8, a8);
#pragma unroll
            for (int c = 0; c < WIDE_NC; ++c) {
                if (!valid[c]) {
                    continue;
                }
                const unsigned int word =
                    (s == 0) ? w[c].x : (s == 1) ? w[c].y : (s == 2) ? w[c].z : w[c].w;
                values[c] += scale[c] * dot_int4x8_f16_interleaved_act(word, a8);
            }
        }
        depth += warp_stride;
    }

    if (depth < k) {
        const int block = depth / block_size;
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            if (!valid[c]) {
                continue;
            }
            float scale;
            if (scales_fp16) {
                scale = __half2float(reinterpret_cast<const __half*>(scales)[col_kb[c] + block]);
            } else {
                scale = reinterpret_cast<const float*>(scales)[col_kb[c] + block];
            }
            const long blob_base = (col_kb[c] + block) * (long)blob_size;
            for (int off = 0; off < 32 && depth + off < k; off += 8) {
                const int d = depth + off;
                const int within = d - block * block_size;
                const int valid_n = min(8, k - d);
                const unsigned int packed_word =
                    *reinterpret_cast<const unsigned int*>(packed + blob_base + (within >> 1));
                if (valid_n == 8) {
                    values[c] += scale * dot_int4x8_f16_interleaved(packed_word, activation + d);
                } else {
                    float partial = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < valid_n) {
                            const int q = interleaved_nibble(packed_word, i) - 8;
                            partial += (float)q * __half2float(activation[d + i]);
                        }
                    }
                    values[c] += partial * scale;
                }
            }
        }
    }
}

// Decode eight contiguous fp16 activations into four `__half2` lanes laid out in
// the SAME element pairing that `int4x8_to_half2x4_sub` produces for the weights
// (`ah[i] = (a_i, a_{i+4})`), so `__hfma2(q[i], ah[i], acc)` multiplies matching
// (weight, activation) pairs. This is the fp16 sibling of `decode_activation8`:
// it stops at the permute step and keeps the halves packed (NO fp16->fp32
// conversion), because the fp16-mixed kernel consumes them directly in half2
// fused multiply-adds.
__device__ __forceinline__ void decode_activation8_h2(
    const __half* __restrict__ activation,
    __half2* __restrict__ ah /* [4] */)
{
    const uint4 av = *reinterpret_cast<const uint4*>(activation);
    constexpr unsigned int low_halves = 0x5410;
    constexpr unsigned int high_halves = 0x7632;
    uint4 permuted;
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.x) : "r"(av.x), "r"(av.z), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.y) : "r"(av.x), "r"(av.z), "r"(high_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.z) : "r"(av.y), "r"(av.w), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.w) : "r"(av.y), "r"(av.w), "r"(high_halves));
    ah[0] = *reinterpret_cast<const __half2*>(&permuted.x);
    ah[1] = *reinterpret_cast<const __half2*>(&permuted.y);
    ah[2] = *reinterpret_cast<const __half2*>(&permuted.z);
    ah[3] = *reinterpret_cast<const __half2*>(&permuted.w);
}

// ---------------------------------------------------------------------------
// fp16 mixed-precision column register-blocked wide GEMV.
//
// Identical column-register-blocking + wide-load structure as
// `gemv_int4_wide_lane_dot_multicol`, but the inner multiply-accumulate runs in
// fp16 `__hfma2` (two fused MACs per instruction) instead of fp32 FFMA. This is
// the ONLY way to actually cut the dequant/MAC ALU that limits the multicol
// kernel (fp32 FFMA is already one fused op, so a "fp16-multiply then
// fp32-add-every-product" scheme is strictly MORE ops and cannot win). ORT's
// `MatMulFloatInt4Kernel` is fp16 for exactly this reason, so this is the
// fp16-vs-fp16 equal-conditions path.
//
// PRECISION CONTRACT (matches ORT's `MatMulFloat4BitsKernelM1` exactly): the
// per-lane K reduction runs entirely in fp16 __half2 accumulators — each 32-term
// chunk is summed in fp16, its per-block scale is folded in with __hfma2, and the
// result accumulates into a per-column fp16 running `total`. fp32 is used ONLY in
// the final cross-lane `warp_sum` (the 5-step shuffle). This is safe because the
// fp16 accumulation is a WIDE, SHALLOW tree: with 32 lanes striding K by 32, each
// lane folds only ~K/1024 chunks (≈4 for K=4096, ≈13 for K=13696), and inside a
// chunk the __half2 holds two 16-deep lanes — a total fp16 depth of tens, not
// thousands, so mantissa loss is negligible. (A NAIVE deep single-accumulator
// fp16 sum of all K *does* lose mantissa and flip tokens — that is the trap this
// wide-tree layout avoids, and why ORT accumulates in fp16 throughout.) Because
// the arithmetic mirrors ORT's, the f64-oracle error lands in ORT's own error
// class; it is NOT byte-identical to the fp32 path, so it ships gated on accuracy
// (error <= ORT vs the f64 oracle), not on bit-identity.
__device__ __forceinline__ void gemv_int4_fp16_lane_dot_multicol(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const int k,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const long col_base,
    const int n,
    const int depth0,
    const int warp_stride,
    float* __restrict__ values /* [WIDE_NC] */)
{
    bool valid[WIDE_NC];
    long col_kb[WIDE_NC];
    // Per-column fp16 running total across the lane's chunks (ORT-style): the
    // per-block scale is folded into this __half2 accumulator with __hfma2, so
    // the entire per-lane K reduction stays in fp16 and only the final
    // cross-lane `warp_sum` runs in fp32. Matching ORT's arithmetic exactly puts
    // this kernel in the same error class as ORT's own int4 M=1 kernel. A single
    // fp16 accumulator is a *wide, shallow* reduction tree — each lane folds only
    // a handful of chunks (K / (32 lanes * 32) ≈ 4 for K=4096, ≈13 for K=13696),
    // so almost no mantissa is lost (this is why full-fp16 accumulate is
    // production-safe here, unlike a naive deep single-accumulator fp16 sum).
    __half2 total[WIDE_NC];
#pragma unroll
    for (int c = 0; c < WIDE_NC; ++c) {
        values[c] = 0.0f;
        total[c] = __float2half2_rn(0.0f);
        const long column = col_base + c;
        valid[c] = (column < n);
        col_kb[c] = column * (long)k_blocks;
    }

    int depth = depth0;
    while (depth + 32 <= k) {
        const int block = depth / block_size;
        const int within = depth - block * block_size;

        uint4 w[WIDE_NC];
        __half2 scale2[WIDE_NC];
        unsigned int sub2[WIDE_NC];
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            if (!valid[c]) {
                continue;
            }
            const long base = (col_kb[c] + block) * (long)blob_size;
            w[c] = *reinterpret_cast<const uint4*>(packed + base + (within >> 1));
            // Splat the per-block scale into both half lanes so it can be folded
            // into the fp16 accumulator with a single __hfma2.
            if (scales_fp16) {
                scale2[c] = __half2half2(reinterpret_cast<const __half*>(scales)[col_kb[c] + block]);
            } else {
                scale2[c] = __float2half2_rn(reinterpret_cast<const float*>(scales)[col_kb[c] + block]);
            }
            sub2[c] = int4_zero_point_sub2(
                int4_block_zero_point(zero_points, col_base + c, block, zp_row_bytes));
        }

        // fp16 accumulators for this chunk's 32 (unscaled) products, one per col.
        __half2 acc[WIDE_NC];
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            acc[c] = __float2half2_rn(0.0f);
        }

        // Decode each 8-element activation sub-word to half2 once, reuse across
        // columns (the multicol L1-traffic win), and fold it into every column's
        // fp16 accumulator with __hfma2 (2 fused MACs/instruction).
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            __half2 ah[4];
            decode_activation8_h2(activation + depth + s * 8, ah);
#pragma unroll
            for (int c = 0; c < WIDE_NC; ++c) {
                if (!valid[c]) {
                    continue;
                }
                const unsigned int word =
                    (s == 0) ? w[c].x : (s == 1) ? w[c].y : (s == 2) ? w[c].z : w[c].w;
                __half2 q[4];
                int4x8_to_half2x4_sub(word, q, sub2[c]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[c] = __hfma2(q[i], ah[i], acc[c]);
                }
            }
        }

        // Scale this chunk's fp16 partial by the block scale and fold it into the
        // fp16 running total (one __hfma2 per column) — fp32 is deferred to the
        // final cross-lane reduction.
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            if (!valid[c]) {
                continue;
            }
            total[c] = __hfma2(acc[c], scale2[c], total[c]);
        }
        depth += warp_stride;
    }

    // Collapse each column's fp16 running total to fp32 (the two half lanes are
    // the two halves of the dot product). The tail below adds into this in fp32.
#pragma unroll
    for (int c = 0; c < WIDE_NC; ++c) {
        values[c] = __low2float(total[c]) + __high2float(total[c]);
    }

    // Partial trailing chunk: compute in fp32 exactly like the fp32 multicol tail
    // so the K-tail stays precise (negligible perf, avoids fp16 edge cases).
    if (depth < k) {
        const int block = depth / block_size;
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            if (!valid[c]) {
                continue;
            }
            float scale;
            if (scales_fp16) {
                scale = __half2float(reinterpret_cast<const __half*>(scales)[col_kb[c] + block]);
            } else {
                scale = reinterpret_cast<const float*>(scales)[col_kb[c] + block];
            }
            const int zero_point =
                int4_block_zero_point(zero_points, col_base + c, block, zp_row_bytes);
            const unsigned int sub2 = int4_zero_point_sub2(zero_point);
            const long blob_base = (col_kb[c] + block) * (long)blob_size;
            for (int off = 0; off < 32 && depth + off < k; off += 8) {
                const int d = depth + off;
                const int within = d - block * block_size;
                const int valid_n = min(8, k - d);
                const unsigned int packed_word =
                    *reinterpret_cast<const unsigned int*>(packed + blob_base + (within >> 1));
                if (valid_n == 8) {
                    values[c] += scale * dot_int4x8_f16_sub(packed_word, activation + d, sub2);
                } else {
                    float partial = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < valid_n) {
                            const int q = (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                            partial += (float)q * __half2float(activation[d + i]);
                        }
                    }
                    values[c] += partial * scale;
                }
            }
        }
    }
}

__device__ __forceinline__ uint4 permute_activation_f16x8(
    const __half* __restrict__ activation)
{
    const uint4 a = *reinterpret_cast<const uint4*>(activation);
    constexpr unsigned int low_halves = 0x5410;
    constexpr unsigned int high_halves = 0x7632;
    uint4 permuted;
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.x) : "r"(a.x), "r"(a.z), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.y) : "r"(a.x), "r"(a.z), "r"(high_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.z) : "r"(a.y), "r"(a.w), "r"(low_halves));
    asm volatile("prmt.b32 %0, %1, %2, %3;\n"
                 : "=r"(permuted.w) : "r"(a.y), "r"(a.w), "r"(high_halves));
    return permuted;
}

__device__ __forceinline__ void accumulate_int4x8_f16_permuted(
    const unsigned int packed,
    const uint4& activation,
    const __half scale,
    __half2& sum0,
    __half2& sum1,
    __half2& sum2,
    __half2& sum3)
{
    __half2 q[4];
    int4x8_to_half2x4(packed, q);
    const __half2 scale2 = __halves2half2(scale, scale);
    sum0 = __hfma2(
        __hmul2(q[0], scale2),
        *reinterpret_cast<const __half2*>(&activation.x),
        sum0);
    sum1 = __hfma2(
        __hmul2(q[1], scale2),
        *reinterpret_cast<const __half2*>(&activation.y),
        sum1);
    sum2 = __hfma2(
        __hmul2(q[2], scale2),
        *reinterpret_cast<const __half2*>(&activation.z),
        sum2);
    sum3 = __hfma2(
        __hmul2(q[3], scale2),
        *reinterpret_cast<const __half2*>(&activation.w),
        sum3);
}

// Zero-point-aware [`accumulate_int4x8_f16_permuted`]: `sub2` centers each
// nibble by the block zero point (fp16 8.0 for symmetric weights, giving a
// byte-identical result). Used by the paired gate/up kernels, which permute the
// shared activation once and dequant each projection with its own zero point.
__device__ __forceinline__ void accumulate_int4x8_f16_permuted_zp(
    const unsigned int packed,
    const uint4& activation,
    const __half scale,
    const unsigned int sub2,
    __half2& sum0,
    __half2& sum1,
    __half2& sum2,
    __half2& sum3)
{
    __half2 q[4];
    int4x8_to_half2x4_sub(packed, q, sub2);
    const __half2 scale2 = __halves2half2(scale, scale);
    sum0 = __hfma2(__hmul2(q[0], scale2),
                   *reinterpret_cast<const __half2*>(&activation.x), sum0);
    sum1 = __hfma2(__hmul2(q[1], scale2),
                   *reinterpret_cast<const __half2*>(&activation.y), sum1);
    sum2 = __hfma2(__hmul2(q[2], scale2),
                   *reinterpret_cast<const __half2*>(&activation.z), sum2);
    sum3 = __hfma2(__hmul2(q[3], scale2),
                   *reinterpret_cast<const __half2*>(&activation.w), sum3);
}

// Fused-symmetric [`accumulate_int4x8_f16_permuted_zp`]: identical multiply-add
// (same permuted activation, same `q * scale` fp16 FMA order into `sum0..3`) but
// dequants with [`int4x8_to_half2x4_sym8`], which folds the `- 8` symmetric zero
// point into the bias constants. The `q[i]` values are byte-identical to the
// `sub2 == 8` path, so the accumulation is bit-for-bit the same while issuing
// four fewer `f16x2` ops per word — the instruction-count win for the
// issue-bound paired gate/up decode GEMV.
__device__ __forceinline__ void accumulate_int4x8_f16_permuted_sym8(
    const unsigned int packed,
    const uint4& activation,
    const __half scale,
    __half2& sum0,
    __half2& sum1,
    __half2& sum2,
    __half2& sum3)
{
    __half2 q[4];
    int4x8_to_half2x4_sym8(packed, q);
    const __half2 scale2 = __halves2half2(scale, scale);
    sum0 = __hfma2(__hmul2(q[0], scale2),
                   *reinterpret_cast<const __half2*>(&activation.x), sum0);
    sum1 = __hfma2(__hmul2(q[1], scale2),
                   *reinterpret_cast<const __half2*>(&activation.y), sum1);
    sum2 = __hfma2(__hmul2(q[2], scale2),
                   *reinterpret_cast<const __half2*>(&activation.z), sum2);
    sum3 = __hfma2(__hmul2(q[3], scale2),
                   *reinterpret_cast<const __half2*>(&activation.w), sum3);
}

__device__ __forceinline__ void accumulate_int4x8_dot_f16(
    const unsigned int packed,
    const uint4& activation,
    const __half2 scale2,
    __half2& sum)
{
    __half2 q[4];
    int4x8_to_half2x4(packed, q);
    sum = __hfma2(
        __hmul2(q[0], scale2),
        *reinterpret_cast<const __half2*>(&activation.x),
        sum);
    sum = __hfma2(
        __hmul2(q[1], scale2),
        *reinterpret_cast<const __half2*>(&activation.y),
        sum);
    sum = __hfma2(
        __hmul2(q[2], scale2),
        *reinterpret_cast<const __half2*>(&activation.z),
        sum);
    sum = __hfma2(
        __hmul2(q[3], scale2),
        *reinterpret_cast<const __half2*>(&activation.w),
        sum);
}

__device__ __forceinline__ float dot_int4x32_f16_permuted_scaled(
    const uint4& packed,
    const uint4& activation0,
    const uint4& activation1,
    const uint4& activation2,
    const uint4& activation3,
    const __half scale)
{
    const __half2 scale2 = __halves2half2(scale, scale);
    __half2 sum0 = __float2half2_rn(0.0f);
    __half2 sum1 = __float2half2_rn(0.0f);
    __half2 sum2 = __float2half2_rn(0.0f);
    __half2 sum3 = __float2half2_rn(0.0f);
    accumulate_int4x8_dot_f16(packed.x, activation0, scale2, sum0);
    accumulate_int4x8_dot_f16(packed.y, activation1, scale2, sum1);
    accumulate_int4x8_dot_f16(packed.z, activation2, scale2, sum2);
    accumulate_int4x8_dot_f16(packed.w, activation3, scale2, sum3);
    const float2 value0 = __half22float2(sum0);
    const float2 value1 = __half22float2(sum1);
    const float2 value2 = __half22float2(sum2);
    const float2 value3 = __half22float2(sum3);
    float value = value0.x;
    value += value1.x;
    value += value2.x;
    value += value3.x;
    value += value0.y;
    value += value1.y;
    value += value2.y;
    value += value3.y;
    return value;
}

__device__ __forceinline__ void accumulate_int4x8_f16(
    const unsigned int packed,
    const __half* __restrict__ activation,
    const __half scale,
    __half2& sum0,
    __half2& sum1,
    __half2& sum2,
    __half2& sum3)
{
    const uint4 permuted = permute_activation_f16x8(activation);
    accumulate_int4x8_f16_permuted(
        packed, permuted, scale, sum0, sum1, sum2, sum3);
}

// Zero-point-aware variant of [`accumulate_int4x8_f16`]: `sub2` is the fp16x2
// subtrahend for this block (the packed zero point, or fp16 8.0 for symmetric
// weights). With the symmetric default this is byte-identical to the plain
// accumulate, so callers can route both symmetric and asymmetric weights here.
__device__ __forceinline__ void accumulate_int4x8_f16_zp(
    const unsigned int packed,
    const __half* __restrict__ activation,
    const __half scale,
    const unsigned int sub2,
    __half2& sum0,
    __half2& sum1,
    __half2& sum2,
    __half2& sum3)
{
    const uint4 permuted = permute_activation_f16x8(activation);
    __half2 q[4];
    int4x8_to_half2x4_sub(packed, q, sub2);
    const __half2 scale2 = __halves2half2(scale, scale);
    sum0 = __hfma2(__hmul2(q[0], scale2),
                   *reinterpret_cast<const __half2*>(&permuted.x), sum0);
    sum1 = __hfma2(__hmul2(q[1], scale2),
                   *reinterpret_cast<const __half2*>(&permuted.y), sum1);
    sum2 = __hfma2(__hmul2(q[2], scale2),
                   *reinterpret_cast<const __half2*>(&permuted.z), sum2);
    sum3 = __hfma2(__hmul2(q[3], scale2),
                   *reinterpret_cast<const __half2*>(&permuted.w), sum3);
}

// Debias-then-scale int4 dequant (fold-scale). Recovers the exact integer code
// in fp16 (the same 1024/64 lop3-bias removal as `int4x8_to_half2x4_sub`, which
// is fp16-exact for codes 0..15 so there is no catastrophic cancellation), then
// folds the per-block scale AND zero point into ONE `fma` per pair:
// `(code - zp) * scale = fma(code, scale2, neg_zp_scale2)`. This lets the MAC
// drop its separate `__hmul2(q, scale)`, removing 4 fp16x2 multiplies per 8
// weights on the ALU-co-bound (measured 65% pipe) M=1 decode GEMV.
__device__ __forceinline__ void int4x8_to_half2x4_scaledsub(
    const unsigned int packed,
    __half2* values,
    const unsigned int scale2,
    const unsigned int neg_zp_scale2)
{
    unsigned int* h = reinterpret_cast<unsigned int*>(values);
    constexpr unsigned int bottom_mask = 0x000f000f;
    constexpr unsigned int top_mask = 0x00f000f0;
    constexpr unsigned int fp16_magic = 0x64006400;
    constexpr unsigned int lop3_lut = (0xf0 & 0xcc) | 0xaa;
    const unsigned int top = packed >> 8;
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[0])
                 : "r"(packed), "n"(bottom_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[1])
                 : "r"(packed), "n"(top_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[2])
                 : "r"(top), "n"(bottom_mask), "n"(fp16_magic), "n"(lop3_lut));
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(h[3])
                 : "r"(top), "n"(top_mask), "n"(fp16_magic), "n"(lop3_lut));
    constexpr unsigned int fp16_1024 = 0x64006400;
    constexpr unsigned int fp16_one_sixteenth = 0x2c002c00;
    constexpr unsigned int fp16_neg64 = 0xd400d400;
    // Debias to the exact integer code first (fp16-exact for 0..15).
    asm volatile("sub.f16x2 %0, %1, %2;\n"
                 : "=r"(h[0]) : "r"(h[0]), "r"(fp16_1024));
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n"
                 : "=r"(h[1])
                 : "r"(h[1]), "r"(fp16_one_sixteenth), "r"(fp16_neg64));
    asm volatile("sub.f16x2 %0, %1, %2;\n"
                 : "=r"(h[2]) : "r"(h[2]), "r"(fp16_1024));
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n"
                 : "=r"(h[3])
                 : "r"(h[3]), "r"(fp16_one_sixteenth), "r"(fp16_neg64));
    // Fold `(code - zp) * scale` into one fma per pair (replaces the standalone
    // zp-subtract here and the `__hmul2(q, scale)` in the MAC).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n"
                     : "=r"(h[i]) : "r"(h[i]), "r"(scale2), "r"(neg_zp_scale2));
    }
}

// per CTA. Four adjacent lanes split each block-32 weight blob into aligned
// uint32 loads, so every warp issues contiguous 128-byte packed-weight
// transactions. Each lane also reads eight activations with one uint4 load.
// Register-only nibble conversion and four-lane shuffle reduction reconstruct
// each block dot product before applying its scale.
extern "C" __global__ void matmul_nbits_gemv_f16(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int columns_per_block = (int)blockDim.x >> 5;
    const int column = (int)blockIdx.x * columns_per_block + warp;

    float value = 0.0f;
    if (column < n) {
        const int quarter = lane & 3;
        for (int block_base = 0; block_base < k_blocks; block_base += 8) {
            const int block = block_base + (lane >> 2);
            float block_partial = 0.0f;
            if (block < k_blocks) {
                const int depth = block * block_size + quarter * 8;
                const long packed_start =
                    ((long)column * k_blocks + block) * blob_size + quarter * 4;
                const unsigned int packed_word =
                    *reinterpret_cast<const unsigned int*>(packed + packed_start);
                int zero_point = 8;
                if (zero_points) {
                    const unsigned char zp =
                        zero_points[(long)column * zp_row_bytes + block / 2];
                    zero_point = (block & 1) ? (zp >> 4) : (zp & 15);
                }
                if (depth + 8 <= k) {
                    if (zero_points) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int q =
                                (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                            block_partial +=
                                (float)q * __half2float(activation[depth + i]);
                        }
                    } else {
                        block_partial = dot_int4x8_f16(packed_word, activation + depth);
                    }
                } else if (depth < k) {
                    const int valid = min(8, k - depth);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < valid) {
                            const int q =
                                (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                            block_partial +=
                                (float)q * __half2float(activation[depth + i]);
                        }
                    }
                }
            }
            block_partial += __shfl_down_sync(0xffffffffu, block_partial, 2, 4);
            block_partial += __shfl_down_sync(0xffffffffu, block_partial, 1, 4);
            if (quarter == 0 && block < k_blocks) {
                float scale;
                if (scales_fp16) {
                    scale = __half2float(
                        reinterpret_cast<const __half*>(scales)[(long)column * k_blocks + block]);
                } else {
                    scale =
                        reinterpret_cast<const float*>(scales)[(long)column * k_blocks + block];
                }
                value += block_partial * scale;
            }
        }
    }

    value = warp_sum(value);
    if (lane == 0 && column < n) {
        output[column] = fold_bias_f16(value, bias, column, bias_post_round);
    }
}

template <bool HasZp>
__device__ __forceinline__ void matmul_nbits_gemv_f16_scales_f16_tpl(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    (void)block_size;
    (void)scales_fp16;
    const __half* __restrict__ scales =
        reinterpret_cast<const __half*>(scales_raw);
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int columns_per_block = (int)blockDim.x >> 5;
    const int column_base = (int)blockIdx.x * columns_per_block;
    const int column = column_base + warp;

    __half2 sum0 = __float2half2_rn(0.0f);
    __half2 sum1 = __float2half2_rn(0.0f);
    __half2 sum2 = __float2half2_rn(0.0f);
    __half2 sum3 = __float2half2_rn(0.0f);
    float tail = 0.0f;
    if (column < n) {
        const int lane_depth = lane * 8;
        const __half* activation_ptr = activation + lane_depth;
        const unsigned char* packed_ptr =
            packed + (long)column * k_blocks * blob_size + lane * 4;
        const __half* scale_ptr =
            scales + (long)column * k_blocks + (lane >> 2);
        int depth_base = 0;
        for (; depth_base + lane_depth + 8 <= k; depth_base += 256) {
            const unsigned int packed_word =
                *reinterpret_cast<const unsigned int*>(packed_ptr);
            // block == depth/32; each lane's 8 nibbles all sit in one block.
            const int block = (depth_base >> 5) + (lane >> 2);
            const unsigned int sub2 =
                block_sub2<HasZp>(zero_points, column, block, zp_row_bytes);
            accumulate_int4x8_f16_zp(
                packed_word,
                activation_ptr,
                *scale_ptr,
                sub2,
                sum0,
                sum1,
                sum2,
                sum3);
            activation_ptr += 256;
            packed_ptr += 128;
            scale_ptr += 8;
        }
        const int tail_depth = depth_base + lane_depth;
        if (tail_depth < k) {
            const unsigned int packed_word =
                *reinterpret_cast<const unsigned int*>(packed_ptr);
            const float scale = __half2float(*scale_ptr);
            const int tail_block = (depth_base >> 5) + (lane >> 2);
            const int zero_point =
                block_zp<HasZp>(zero_points, column, tail_block, zp_row_bytes);
            const int valid = min(8, k - tail_depth);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < valid) {
                    const int q = (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                    tail += (float)q * __half2float(activation_ptr[i]) * scale;
                }
            }
        }
    }
    const float2 value04 = __half22float2(sum0);
    const float2 value15 = __half22float2(sum1);
    const float2 value26 = __half22float2(sum2);
    const float2 value37 = __half22float2(sum3);
    float value = tail + value04.x;
    value += value15.x;
    value += value26.x;
    value += value37.x;
    value += value04.y;
    value += value15.y;
    value += value26.y;
    value += value37.y;
    value = warp_sum(value);
    if (lane == 0 && column < n) {
        output[column] = fold_bias_f16(value, bias, column, bias_post_round);
    }
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    matmul_nbits_gemv_f16_scales_f16_tpl<false>(activation, packed, scales_raw, zero_points, bias, output, k, n, block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16, bias_post_round);
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_zp(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    matmul_nbits_gemv_f16_scales_f16_tpl<true>(activation, packed, scales_raw, zero_points, bias, output, k, n, block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16, bias_post_round);
}


// Prefetch-pipelined sibling of `matmul_nbits_gemv_f16_scales_f16_tpl`.
// The single-warp scales-fp16 GEMV is Long-Scoreboard bound: ncu on qwen2.5-14b
// q/o (N=5120) shows ~8.9 active warps/scheduler but only ~0.97 eligible, with
// ~75% of warp cycles stalled waiting for the one in-flight 32-bit weight load.
// The math is not the bottleneck (SM ~41%, DRAM ~24% of an H200's 4.8 TB/s).
//
// This variant keeps the EXACT same lane->nibble mapping (lane owns 8 contiguous
// nibbles at stride 256), the same fp16 `accumulate_int4x8_f16_zp` calls, and the
// same accumulation order — so its output is BYTE-IDENTICAL to the single-warp
// kernel. The only change is memory-level parallelism: a depth-PF register shift
// register holds PF prefetched weight words so PF independent global loads are in
// flight per lane, hiding the ~13-cycle load latency instead of stalling on it.
// Register-resident (manual rotation, no dynamic-indexed array -> no local spill).
template <bool HasZp>
__device__ __forceinline__ void matmul_nbits_gemv_f16_scales_f16_pipe_tpl(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    (void)block_size;
    (void)scales_fp16;
    const __half* __restrict__ scales =
        reinterpret_cast<const __half*>(scales_raw);
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int columns_per_block = (int)blockDim.x >> 5;
    const int column_base = (int)blockIdx.x * columns_per_block;
    const int column = column_base + warp;

    __half2 sum0 = __float2half2_rn(0.0f);
    __half2 sum1 = __float2half2_rn(0.0f);
    __half2 sum2 = __float2half2_rn(0.0f);
    __half2 sum3 = __float2half2_rn(0.0f);
    float tail = 0.0f;
    if (column < n) {
        const int lane_depth = lane * 8;
        const __half* activation_ptr = activation + lane_depth;
        const unsigned char* packed_ptr =
            packed + (long)column * k_blocks * blob_size + lane * 4;
        const __half* scale_ptr =
            scales + (long)column * k_blocks + (lane >> 2);
        // Number of full 8-nibble steps this lane walks (step s is valid iff
        // s * 256 + lane_depth + 8 <= k), identical to the scalar loop bound.
        const int nfull = (lane_depth + 8 <= k) ? ((k - lane_depth - 8) / 256 + 1) : 0;

        // Load the k-th step's weight word (step stride is 128 packed bytes).
        auto load_step = [&](int s) -> unsigned int {
            return *reinterpret_cast<const unsigned int*>(packed_ptr + (long)s * 128);
        };
        // Prime the shift register with the first PF steps' words (independent
        // loads -> they pipeline). Out-of-range slots are zero (never consumed).
        // The array is `#pragma unroll`-rotated with a compile-time `PF`, so it
        // stays fully in registers (no dynamic indexing -> no local spill).
        constexpr int PF = 2;  // prefetch depth (weight words in flight per lane)
        unsigned int wbuf[PF];
#pragma unroll
        for (int s = 0; s < PF; ++s) {
            wbuf[s] = (s < nfull) ? load_step(s) : 0u;
        }

        int depth_base = 0;
        for (int i = 0; i < nfull; ++i, depth_base += 256) {
            const unsigned int packed_word = wbuf[0];
            // Rotate the shift register and issue the load PF steps ahead BEFORE
            // consuming the current word, so PF loads stay in flight.
            const int pf = i + PF;
#pragma unroll
            for (int s = 0; s < PF - 1; ++s) {
                wbuf[s] = wbuf[s + 1];
            }
            wbuf[PF - 1] = (pf < nfull) ? load_step(pf) : 0u;

            const int block = (depth_base >> 5) + (lane >> 2);
            const unsigned int sub2 =
                block_sub2<HasZp>(zero_points, column, block, zp_row_bytes);
            accumulate_int4x8_f16_zp(
                packed_word, activation_ptr, *scale_ptr, sub2, sum0, sum1, sum2, sum3);
            activation_ptr += 256;
            scale_ptr += 8;
        }
        const int tail_depth = depth_base + lane_depth;
        if (tail_depth < k) {
            const unsigned int packed_word =
                *reinterpret_cast<const unsigned int*>(packed_ptr + (long)nfull * 128);
            const float scale = __half2float(*scale_ptr);
            const int tail_block = (depth_base >> 5) + (lane >> 2);
            const int zero_point =
                block_zp<HasZp>(zero_points, column, tail_block, zp_row_bytes);
            const int valid = min(8, k - tail_depth);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < valid) {
                    const int q = (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                    tail += (float)q * __half2float(activation_ptr[i]) * scale;
                }
            }
        }
    }
    const float2 value04 = __half22float2(sum0);
    const float2 value15 = __half22float2(sum1);
    const float2 value26 = __half22float2(sum2);
    const float2 value37 = __half22float2(sum3);
    float value = tail + value04.x;
    value += value15.x;
    value += value26.x;
    value += value37.x;
    value += value04.y;
    value += value15.y;
    value += value26.y;
    value += value37.y;
    value = warp_sum(value);
    if (lane == 0 && column < n) {
        output[column] = fold_bias_f16(value, bias, column, bias_post_round);
    }
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_pipe(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    matmul_nbits_gemv_f16_scales_f16_pipe_tpl<false>(activation, packed, scales_raw, zero_points, bias, output, k, n, block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16, bias_post_round);
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_zp_pipe(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    matmul_nbits_gemv_f16_scales_f16_pipe_tpl<true>(activation, packed, scales_raw, zero_points, bias, output, k, n, block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16, bias_post_round);
}
// each reducing a strided subset of the 256-wide K steps, then summing their
// fp32 partials through shared memory. The launch grid is K_SPLIT x larger than
// the single-warp `_zp` kernel, which fills the SMs on this grid-starved,
// latency-bound decode GEMV. The fp32 partial sum is a new block-sum
// association, so results are near-equal (not byte-identical) to the
// single-warp kernel.
template <bool HasZp, int K_SPLIT>
__device__ __forceinline__ void matmul_nbits_gemv_f16_scales_f16_splitk_tpl(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    void* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int out_bf16)
{
    (void)block_size;
    (void)scales_fp16;
    const __half* __restrict__ scales =
        reinterpret_cast<const __half*>(scales_raw);
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const int cols_per_block = warps_per_block / K_SPLIT;
    const int col_local = warp / K_SPLIT;
    const int ks = warp % K_SPLIT;
    const int column = (int)blockIdx.x * cols_per_block + col_local;

    __shared__ float partials[8][K_SPLIT];

    __half2 sum0 = __float2half2_rn(0.0f);
    __half2 sum1 = __float2half2_rn(0.0f);
    __half2 sum2 = __float2half2_rn(0.0f);
    __half2 sum3 = __float2half2_rn(0.0f);
    float tail = 0.0f;
    if (column < n) {
        const int lane_depth = lane * 8;
        int depth_base = ks * 256;
        const __half* activation_ptr = activation + depth_base + lane_depth;
        const unsigned char* packed_ptr =
            packed + (long)column * k_blocks * blob_size +
            (long)(depth_base >> 5) * blob_size + lane * 4;
        const __half* scale_ptr =
            scales + (long)column * k_blocks + (depth_base >> 5) + (lane >> 2);
        for (; depth_base < k; depth_base += K_SPLIT * 256) {
            const int depth = depth_base + lane_depth;
            if (depth >= k) {
                activation_ptr += K_SPLIT * 256;
                packed_ptr += K_SPLIT * 128;
                scale_ptr += K_SPLIT * 8;
                continue;
            }
            const unsigned int packed_word =
                *reinterpret_cast<const unsigned int*>(packed_ptr);
            const int block = (depth_base >> 5) + (lane >> 2);
            const unsigned int sub2 =
                block_sub2<HasZp>(zero_points, column, block, zp_row_bytes);
            if (depth + 8 <= k) {
                accumulate_int4x8_f16_zp(
                    packed_word, activation_ptr, *scale_ptr, sub2, sum0, sum1, sum2, sum3);
            } else {
                const float scale = __half2float(*scale_ptr);
                const int zero_point =
                    block_zp<HasZp>(zero_points, column, block, zp_row_bytes);
                const int valid = k - depth;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < valid) {
                        const int q =
                            (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                        tail += (float)q * __half2float(activation_ptr[i]) * scale;
                    }
                }
            }
            activation_ptr += K_SPLIT * 256;
            packed_ptr += K_SPLIT * 128;
            scale_ptr += K_SPLIT * 8;
        }
    }
    const float2 value04 = __half22float2(sum0);
    const float2 value15 = __half22float2(sum1);
    const float2 value26 = __half22float2(sum2);
    const float2 value37 = __half22float2(sum3);
    float value = tail + value04.x;
    value += value15.x;
    value += value26.x;
    value += value37.x;
    value += value04.y;
    value += value15.y;
    value += value26.y;
    value += value37.y;
    value = warp_sum(value);
    if (lane == 0) {
        partials[col_local][ks] = (column < n) ? value : 0.0f;
    }
    __syncthreads();
    if (ks == 0 && lane == 0 && column < n) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < K_SPLIT; ++s) {
            acc += partials[col_local][s];
        }
        matmul_nbits_store_narrowed(
            output, column, fold_bias_f16(acc, bias, column, bias_post_round),
            out_bf16);
    }
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_splitk(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    void* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int out_bf16)
{
    matmul_nbits_gemv_f16_scales_f16_splitk_tpl<false, 2>(
        activation, packed, scales_raw, zero_points, bias, output, k, n,
        block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16,
        bias_post_round, out_bf16);
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_zp_splitk(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    void* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int out_bf16)
{
    matmul_nbits_gemv_f16_scales_f16_splitk_tpl<true, 2>(
        activation, packed, scales_raw, zero_points, bias, output, k, n,
        block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16,
        bias_post_round, out_bf16);
}

// Deep-split sibling of `matmul_nbits_gemv_f16_scales_f16_zp_splitk` for output
// widths so narrow that K_SPLIT=2 still leaves the device under one wave. The
// GQA k/v projection is the case: N=256 at 8 warps/CTA and K_SPLIT=2 covers 4
// columns per block, so the whole launch is 64 blocks on a 108-SM A100 and the
// kernel runs at latency rather than at bandwidth. Measured 28 GB/s there — the
// same K at N=4096 moved 16x the bytes in 21% LESS time, which no bandwidth
// explanation survives. K_SPLIT=8 makes each CTA cover one column, taking that
// launch to 256 blocks. Same accumulation as the K_SPLIT=2 entry, one more level
// of fp32 partial summing.
extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_zp_splitk8(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    void* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int out_bf16)
{
    matmul_nbits_gemv_f16_scales_f16_splitk_tpl<true, 8>(
        activation, packed, scales_raw, zero_points, bias, output, k, n,
        block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16,
        bias_post_round, out_bf16);
}

// Prefetch-pipelined sibling of `matmul_nbits_gemv_f16_scales_f16_splitk_tpl`.
// The split-K kernel fills idle SMs and adds per-COLUMN memory-level parallelism
// (K_SPLIT warps per column), but each lane still walks its weight-word chain
// with a single 32-bit global load in flight -> a load->accumulate->load
// dependency that stalls on the ~Long-Scoreboard weight-load latency the pipe
// kernel diagnosed (DRAM ~24% of an H200's 4.8 TB/s, math not the bottleneck).
// This variant adds per-LANE MLP on top of split-K by holding PF prefetched
// weight words in a register-resident shift register (manual rotation, no
// dynamic-indexed array -> no local spill), so PF independent global loads stay
// in flight per lane while the fp16 dequant/FMA of the current word proceeds.
//
// The lane->nibble mapping, the `accumulate_int4x8_f16_zp` calls, the per-split
// accumulation order and the shared-mem cross-split reduction are UNCHANGED, so
// the output is bit-identical to `matmul_nbits_gemv_f16_scales_f16_splitk_tpl`
// (which is already near-equal, not byte-identical, to the single-warp pipe
// entry). Only the timing of the weight loads changes.
template <bool HasZp, int K_SPLIT>
__device__ __forceinline__ void matmul_nbits_gemv_f16_scales_f16_splitk_pf_tpl(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    void* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int out_bf16)
{
    (void)block_size;
    (void)scales_fp16;
    constexpr int PF = 3;  // weight words in flight per lane
    const __half* __restrict__ scales =
        reinterpret_cast<const __half*>(scales_raw);
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const int cols_per_block = warps_per_block / K_SPLIT;
    const int col_local = warp / K_SPLIT;
    const int ks = warp % K_SPLIT;
    const int column = (int)blockIdx.x * cols_per_block + col_local;

    __shared__ float partials[8][K_SPLIT];

    __half2 sum0 = __float2half2_rn(0.0f);
    __half2 sum1 = __float2half2_rn(0.0f);
    __half2 sum2 = __float2half2_rn(0.0f);
    __half2 sum3 = __float2half2_rn(0.0f);
    float tail = 0.0f;
    if (column < n) {
        const int lane_depth = lane * 8;
        // Depth this (lane, split) touches at step i is
        // `depth_start + i * K_SPLIT * 256`; the weight word stride is
        // `K_SPLIT * 128` packed bytes (256 depth = 128 bytes for block-32 int4).
        const int depth_start = ks * 256 + lane_depth;
        const unsigned char* packed_base =
            packed + (long)column * k_blocks * blob_size +
            (long)((ks * 256) >> 5) * blob_size + lane * 4;
        // Full 8-nibble steps this (lane, split) walks (step i valid iff
        // `depth_start + i*K_SPLIT*256 + 8 <= k`), identical to the scalar bound.
        const int nfull =
            (depth_start + 8 <= k) ? ((k - depth_start - 8) / (K_SPLIT * 256) + 1) : 0;
        auto load_step = [&](int s) -> unsigned int {
            return *reinterpret_cast<const unsigned int*>(
                packed_base + (long)s * (K_SPLIT * 128));
        };
        // Prime the shift register; out-of-range slots are zero (never consumed).
        unsigned int wbuf[PF];
#pragma unroll
        for (int s = 0; s < PF; ++s) {
            wbuf[s] = (s < nfull) ? load_step(s) : 0u;
        }

        const __half* activation_ptr = activation + depth_start;
        const __half* scale_ptr =
            scales + (long)column * k_blocks + ((ks * 256) >> 5) + (lane >> 2);
        int block = (int)(((ks * 256) >> 5) + (lane >> 2));
        for (int i = 0; i < nfull; ++i) {
            const unsigned int packed_word = wbuf[0];
            // Rotate and issue the load PF steps ahead BEFORE consuming, so PF
            // independent loads stay in flight.
            const int pf = i + PF;
#pragma unroll
            for (int s = 0; s < PF - 1; ++s) {
                wbuf[s] = wbuf[s + 1];
            }
            wbuf[PF - 1] = (pf < nfull) ? load_step(pf) : 0u;

            const unsigned int sub2 =
                block_sub2<HasZp>(zero_points, column, block, zp_row_bytes);
            accumulate_int4x8_f16_zp(
                packed_word, activation_ptr, *scale_ptr, sub2, sum0, sum1, sum2, sum3);
            activation_ptr += K_SPLIT * 256;
            scale_ptr += K_SPLIT * 8;
            block += K_SPLIT * 8;
        }
        const int tail_depth = depth_start + nfull * (K_SPLIT * 256);
        if (tail_depth < k) {
            const unsigned int packed_word = load_step(nfull);
            const float scale = __half2float(*scale_ptr);
            const int zero_point =
                block_zp<HasZp>(zero_points, column, block, zp_row_bytes);
            const int valid = k - tail_depth;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < valid) {
                    const int q =
                        (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                    tail += (float)q * __half2float(activation_ptr[i]) * scale;
                }
            }
        }
    }
    const float2 value04 = __half22float2(sum0);
    const float2 value15 = __half22float2(sum1);
    const float2 value26 = __half22float2(sum2);
    const float2 value37 = __half22float2(sum3);
    float value = tail + value04.x;
    value += value15.x;
    value += value26.x;
    value += value37.x;
    value += value04.y;
    value += value15.y;
    value += value26.y;
    value += value37.y;
    value = warp_sum(value);
    if (lane == 0) {
        partials[col_local][ks] = (column < n) ? value : 0.0f;
    }
    __syncthreads();
    if (ks == 0 && lane == 0 && column < n) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < K_SPLIT; ++s) {
            acc += partials[col_local][s];
        }
        matmul_nbits_store_narrowed(
            output, column, fold_bias_f16(acc, bias, column, bias_post_round),
            out_bf16);
    }
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_splitk_pf(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    void* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int out_bf16)
{
    matmul_nbits_gemv_f16_scales_f16_splitk_pf_tpl<false, 2>(
        activation, packed, scales_raw, zero_points, bias, output, k, n,
        block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16,
        bias_post_round, out_bf16);
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_zp_splitk_pf(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    void* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int out_bf16)
{
    matmul_nbits_gemv_f16_scales_f16_splitk_pf_tpl<true, 2>(
        activation, packed, scales_raw, zero_points, bias, output, k, n,
        block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16,
        bias_post_round, out_bf16);
}

// Prefetch-pipelined sibling of the K_SPLIT=8 deep-split GQA k/v entry
// (`matmul_nbits_gemv_f16_scales_f16_zp_splitk8`). Same PF register shift-
// register transform as the K_SPLIT=2 `_pf` entries, just a deeper split, so it
// stays bit-identical to the plain `_splitk8` entry while hiding the per-lane
// weight-load latency that persists even after the grid is deepened.
extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_zp_splitk8_pf(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    void* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int out_bf16)
{
    matmul_nbits_gemv_f16_scales_f16_splitk_pf_tpl<true, 8>(
        activation, packed, scales_raw, zero_points, bias, output, k, n,
        block_size, k_blocks, blob_size, zp_row_bytes, scales_fp16,
        bias_post_round, out_bf16);
}

// Half4 view matching `skip_rmsnorm_f16_warp_half4` so the fused prologue below
// reduces the activation with the exact same chunking and rounding.
union MatMulNBitsSkipHalf4 {
    unsigned long long raw;
    __half2 pair[2];
};

// Scalar RMS-norm gamma load matching `skip_rmsnorm_f16_warp_half4`: gamma is
// only ever a final multiplicand (never part of the fp32 variance
// accumulation), so an fp32 gamma is read at full precision while an fp16 gamma
// keeps the half round-trip. This lets decoders that export gamma in fp32 (e.g.
// Phi-4-mini) take the fused RMS-norm-prologue GEMV path bit-identically to the
// standalone norm + GEMV pair.
__device__ __forceinline__ float load_rmsnorm_gamma(
    const void* __restrict__ gamma,
    const int gamma_is_half,
    const int index)
{
    return gamma_is_half
        ? __half2float(reinterpret_cast<const __half*>(gamma)[index])
        : reinterpret_cast<const float*>(gamma)[index];
}

// General fp16/fp16-scales GEMV with a fused RMS-normalization prologue. The
// preceding GEMV's residual epilogue already produced the byte-identical
// residual sum that `SkipSimplifiedLayerNormalization` would emit as its
// residual output, so this kernel only has to (1) reduce that sum exactly as
// `skip_rmsnorm_f16_warp_half4` does, (2) write the normalized activation into
// shared memory with the same rounding, and (3) run the standard `scales_f16`
// int4 dot over that staged, normalized activation. Every arithmetic step
// mirrors the standalone norm + GEMV pair, so tokens stay bit-for-bit identical
// while the separate normalization kernel is removed from the decode graph.
template <bool HasZp, bool SplitK = false>
__device__ __forceinline__ void matmul_nbits_gemv_f16_scales_f16_rmsnorm_tpl(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const void* __restrict__ gamma,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int bias_post_round,
    const int gamma_is_half,
    const float epsilon)
{
    // Normalized activation, staged 16-byte aligned so the dot below can reuse
    // the `scales_f16` `uint4` activation loads unchanged.
    extern __shared__ __align__(16) __half staged_activation[];
    __shared__ float shared_inv_std;
    __shared__ float partials[8][2];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // --- RMS reduction, byte-identical to `skip_rmsnorm_f16_warp_half4`. ---
    if (warp == 0) {
        const int chunks_per_lane = k / (32 * 4);
        const unsigned long long* activation4 =
            reinterpret_cast<const unsigned long long*>(activation);
        float ss0 = 0.0f;
        float ss1 = 0.0f;
        float ss2 = 0.0f;
        float ss3 = 0.0f;
        for (int item = 0; item < chunks_per_lane; ++item) {
            const int chunk = lane + item * 32;
            MatMulNBitsSkipHalf4 residual;
            residual.raw = activation4[chunk];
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
        if (lane == 0) {
            shared_inv_std = 1.0f / sqrtf(ss / (float)k + epsilon);
        }
    }
    __syncthreads();
    const float inv_std = shared_inv_std;

    // --- Normalized activation, matching the norm kernel's rounded output. ---
    for (int j = tid; j < k; j += (int)blockDim.x) {
        const float residual = __half2float(activation[j]);
        const float scale = load_rmsnorm_gamma(gamma, gamma_is_half, j);
        staged_activation[j] = __float2half((residual * inv_std) * scale);
    }
    __syncthreads();

    // --- Standard `scales_f16` int4 dot over the staged, normalized input. ---
    const int warps_per_block = (int)blockDim.x >> 5;
    const int columns_per_block = SplitK ? warps_per_block / 2 : warps_per_block;
    const int column_local = SplitK ? warp / 2 : warp;
    const int k_split = SplitK ? warp & 1 : 0;
    const int column = (int)blockIdx.x * columns_per_block + column_local;
    const __half* __restrict__ scales =
        reinterpret_cast<const __half*>(scales_raw);

    __half2 sum0 = __float2half2_rn(0.0f);
    __half2 sum1 = __float2half2_rn(0.0f);
    __half2 sum2 = __float2half2_rn(0.0f);
    __half2 sum3 = __float2half2_rn(0.0f);
    float tail = 0.0f;
    if (column < n) {
        const int lane_depth = lane * 8;
        int depth_base = k_split * 256;
        const __half* activation_ptr = staged_activation + depth_base + lane_depth;
        const unsigned char* packed_ptr =
            packed + (long)column * k_blocks * blob_size
                + (long)(depth_base >> 5) * blob_size + lane * 4;
        const __half* scale_ptr =
            scales + (long)column * k_blocks + (depth_base >> 5) + (lane >> 2);
        const int depth_step = SplitK ? 512 : 256;
        for (; depth_base + lane_depth + 8 <= k; depth_base += depth_step) {
            const unsigned int packed_word =
                *reinterpret_cast<const unsigned int*>(packed_ptr);
            const int block = (depth_base >> 5) + (lane >> 2);
            const unsigned int sub2 =
                block_sub2<HasZp>(zero_points, column, block, zp_row_bytes);
            accumulate_int4x8_f16_zp(
                packed_word,
                activation_ptr,
                *scale_ptr,
                sub2,
                sum0,
                sum1,
                sum2,
                sum3);
            activation_ptr += depth_step;
            packed_ptr += depth_step / 2;
            scale_ptr += depth_step / 32;
        }
        const int tail_depth = depth_base + lane_depth;
        if (tail_depth < k) {
            const unsigned int packed_word =
                *reinterpret_cast<const unsigned int*>(packed_ptr);
            const float scale = __half2float(*scale_ptr);
            const int tail_block = (depth_base >> 5) + (lane >> 2);
            const int zero_point =
                block_zp<HasZp>(zero_points, column, tail_block, zp_row_bytes);
            const int valid = min(8, k - tail_depth);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < valid) {
                    const int q = (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                    tail += (float)q * __half2float(activation_ptr[i]) * scale;
                }
            }
        }
    }
    const float2 value04 = __half22float2(sum0);
    const float2 value15 = __half22float2(sum1);
    const float2 value26 = __half22float2(sum2);
    const float2 value37 = __half22float2(sum3);
    float value = tail + value04.x;
    value += value15.x;
    value += value26.x;
    value += value37.x;
    value += value04.y;
    value += value15.y;
    value += value26.y;
    value += value37.y;
    value = warp_sum(value);
    if constexpr (SplitK) {
        if (lane == 0) {
            partials[column_local][k_split] = column < n ? value : 0.0f;
        }
        __syncthreads();
        if (k_split == 0 && lane == 0 && column < n) {
            output[column] = fold_bias_f16(
                partials[column_local][0] + partials[column_local][1],
                bias,
                column,
                bias_post_round);
        }
    } else if (lane == 0 && column < n) {
        output[column] = fold_bias_f16(value, bias, column, bias_post_round);
    }
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_rmsnorm(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const void* __restrict__ gamma,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int bias_post_round,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_scales_f16_rmsnorm_tpl<false>(activation, packed, scales_raw, zero_points, gamma, bias, output, k, n, k_blocks, blob_size, zp_row_bytes, bias_post_round, gamma_is_half, epsilon);
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_rmsnorm_splitk(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const void* __restrict__ gamma,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int bias_post_round,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_scales_f16_rmsnorm_tpl<false, true>(activation, packed, scales_raw, zero_points, gamma, bias, output, k, n, k_blocks, blob_size, zp_row_bytes, bias_post_round, gamma_is_half, epsilon);
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_rmsnorm_zp(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const void* __restrict__ gamma,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int bias_post_round,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_scales_f16_rmsnorm_tpl<true>(activation, packed, scales_raw, zero_points, gamma, bias, output, k, n, k_blocks, blob_size, zp_row_bytes, bias_post_round, gamma_is_half, epsilon);
}

// Compile-time-specialized per-block int8 zero point. `HasZp == false`
// (symmetric int8) folds to the constant 128 with no load — mirroring the int4
// `block_zp` helper — so a future symmetric-int8 model keeps the constant
// subtrahend and never pays the per-block occupancy cost the int4 path shed.
template <bool HasZp>
__device__ __forceinline__ int block_zp_int8(
    const unsigned char* __restrict__ zero_points,
    const long column,
    const int block,
    const int k_blocks)
{
    if (!HasZp) {
        return 128;
    }
    return (int)zero_points[column * k_blocks + block];
}

// INT8 sibling of `matmul_nbits_gemv_f16_scales_f16_rmsnorm`. The RMS reduction
// and normalized-activation staging are byte-identical to the int4 fused kernel
// (and to the standalone `skip_rmsnorm_f16_warp_half4`); only the quantized dot
// differs, reusing the exact block-32 int8 dequant work split from
// `matmul_nbits_gemv_int8_f16` (one byte per weight, per-block uint8 zero point
// defaulting to 128, fp32 accumulation). Specialized on `HasZp` like the int4
// sibling so the symmetric case emits no per-block zero-point load.
template <bool HasZp>
__device__ __forceinline__ void matmul_nbits_gemv_int8_f16_scales_f16_rmsnorm_tpl(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const void* __restrict__ gamma,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int bias_post_round,
    const int gamma_is_half,
    const float epsilon)
{
    extern __shared__ __align__(16) __half staged_activation[];
    __shared__ float shared_inv_std;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // --- RMS reduction, byte-identical to `skip_rmsnorm_f16_warp_half4`. ---
    if (warp == 0) {
        const int chunks_per_lane = k / (32 * 4);
        const unsigned long long* activation4 =
            reinterpret_cast<const unsigned long long*>(activation);
        float ss0 = 0.0f;
        float ss1 = 0.0f;
        float ss2 = 0.0f;
        float ss3 = 0.0f;
        for (int item = 0; item < chunks_per_lane; ++item) {
            const int chunk = lane + item * 32;
            MatMulNBitsSkipHalf4 residual;
            residual.raw = activation4[chunk];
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
        if (lane == 0) {
            shared_inv_std = 1.0f / sqrtf(ss / (float)k + epsilon);
        }
    }
    __syncthreads();
    const float inv_std = shared_inv_std;

    // --- Normalized activation, matching the norm kernel's rounded output. ---
    for (int j = tid; j < k; j += (int)blockDim.x) {
        const float residual = __half2float(activation[j]);
        const float scale = load_rmsnorm_gamma(gamma, gamma_is_half, j);
        staged_activation[j] = __float2half((residual * inv_std) * scale);
    }
    __syncthreads();

    // --- INT8 dot over the staged, normalized input (mirrors the non-fused
    //     `matmul_nbits_gemv_int8_f16` work split, fp32 accumulation). ---
    const int columns_per_block = (int)blockDim.x >> 5;
    const int column = (int)blockIdx.x * columns_per_block + warp;
    const __half* __restrict__ scales =
        reinterpret_cast<const __half*>(scales_raw);

    float value = 0.0f;
    if (column < n) {
        const int quarter = lane & 3;
        for (int block_base = 0; block_base < k_blocks; block_base += 8) {
            const int block = block_base + (lane >> 2);
            float block_partial = 0.0f;
            if (block < k_blocks) {
                const int zero_point =
                    block_zp_int8<HasZp>(zero_points, column, block, k_blocks);
                const int depth = block * 32 + quarter * 8;
                const long packed_start =
                    ((long)column * k_blocks + block) * 32 + quarter * 8;
                if (depth + 8 <= k) {
                    const uint2 packed_word =
                        *reinterpret_cast<const uint2*>(packed + packed_start);
                    const unsigned char* bytes =
                        reinterpret_cast<const unsigned char*>(&packed_word);
                    const uint4 act =
                        *reinterpret_cast<const uint4*>(staged_activation + depth);
                    const __half* acth = reinterpret_cast<const __half*>(&act);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        block_partial += ((float)(int)bytes[i] - (float)zero_point)
                            * __half2float(acth[i]);
                    }
                } else if (depth < k) {
                    const int valid = min(8, k - depth);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < valid) {
                            const int quantized = (int)packed[packed_start + i];
                            block_partial += ((float)quantized - (float)zero_point)
                                * __half2float(staged_activation[depth + i]);
                        }
                    }
                }
            }
            block_partial += __shfl_down_sync(0xffffffffu, block_partial, 2, 4);
            block_partial += __shfl_down_sync(0xffffffffu, block_partial, 1, 4);
            if (quarter == 0 && block < k_blocks) {
                const float scale =
                    __half2float(scales[(long)column * k_blocks + block]);
                value += block_partial * scale;
            }
        }
    }
    value = warp_sum(value);
    if (lane == 0 && column < n) {
        output[column] = fold_bias_f16(value, bias, column, bias_post_round);
    }
}

extern "C" __global__ void matmul_nbits_gemv_int8_f16_scales_f16_rmsnorm(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const void* __restrict__ gamma,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int bias_post_round,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_int8_f16_scales_f16_rmsnorm_tpl<false>(activation, packed, scales_raw, zero_points, gamma, bias, output, k, n, k_blocks, bias_post_round, gamma_is_half, epsilon);
}

extern "C" __global__ void matmul_nbits_gemv_int8_f16_scales_f16_rmsnorm_zp(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const void* __restrict__ gamma,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int bias_post_round,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_int8_f16_scales_f16_rmsnorm_tpl<true>(activation, packed, scales_raw, zero_points, gamma, bias, output, k, n, k_blocks, bias_post_round, gamma_is_half, epsilon);
}

// Standalone RMS-normalization prologue for the M>1 prefill path of the fused
// GEMV. It reproduces `skip_rmsnorm_f16_warp_half4` (minus the residual add,
// which the preceding GEMV's epilogue already applied) bit-for-bit: identical
// half4 chunking, identical `(ss0+ss1)+(ss2+ss3)` reduction, identical warp
// shuffle, and identical `__floats2half2_rn` output rounding. One warp
// normalizes one token row into `normalized`, which the portable tiled GEMM
// then consumes exactly as it would the standalone norm's fp16 output.
extern "C" __global__ void matmul_nbits_rmsnorm_f16_warp_half4(
    const __half* __restrict__ activation,
    const void* __restrict__ gamma,
    __half* __restrict__ normalized,
    const int norm_size,
    const int num_groups,
    const int gamma_is_half,
    const float epsilon)
{
    const int g = (int)blockIdx.x;
    if (g >= num_groups) return;
    const long base = (long)g * norm_size;
    const int lane = (int)threadIdx.x;
    const int chunks_per_lane = norm_size / (32 * 4);
    const unsigned long long* activation4 =
        reinterpret_cast<const unsigned long long*>(activation + base);
    const unsigned long long* gamma4 =
        reinterpret_cast<const unsigned long long*>(gamma);
    unsigned long long* normalized4 =
        reinterpret_cast<unsigned long long*>(normalized + base);
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    float ss2 = 0.0f;
    float ss3 = 0.0f;
    for (int item = 0; item < chunks_per_lane; ++item) {
        const int chunk = lane + item * 32;
        MatMulNBitsSkipHalf4 residual;
        residual.raw = activation4[chunk];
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
    }
    inv_std = __shfl_sync(0xffffffffu, inv_std, 0);
    for (int item = 0; item < chunks_per_lane; ++item) {
        const int chunk = lane + item * 32;
        MatMulNBitsSkipHalf4 residual;
        MatMulNBitsSkipHalf4 output;
        residual.raw = activation4[chunk];
        const float2 value0 = __half22float2(residual.pair[0]);
        const float2 value1 = __half22float2(residual.pair[1]);
        // gamma is only a final multiplicand: an fp16 gamma keeps the wide
        // half4 load, an fp32 gamma is read at full precision (matching the
        // standalone `skip_rmsnorm_f16_warp_half4`), so fp32-gamma decoders fuse.
        float scale0x, scale0y, scale1x, scale1y;
        if (gamma_is_half) {
            MatMulNBitsSkipHalf4 scale;
            scale.raw = gamma4[chunk];
            const float2 scale0 = __half22float2(scale.pair[0]);
            const float2 scale1 = __half22float2(scale.pair[1]);
            scale0x = scale0.x;
            scale0y = scale0.y;
            scale1x = scale1.x;
            scale1y = scale1.y;
        } else {
            const int j = chunk << 2;
            const float* gamma_f = reinterpret_cast<const float*>(gamma);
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
        normalized4[chunk] = output.raw;
    }
}

// SwiGLU activation, byte-identical to the standalone `op_silu` in the
// elementwise kernels: silu(x) = x * sigmoid(x), evaluated in the same
// rounding-stable form so the paired epilogue reproduces the two-op tokens.
__device__ __forceinline__ float gate_up_silu_f32(float x)
{
    if (x >= 0.0f) {
        const float denominator = __fadd_rn(1.0f, nxrt_exp_cr(-x));
        return __fdiv_rn(x, denominator);
    }

    const float e = nxrt_exp_cr(x);
    const float numerator = __fmul_rn(x, e);
    return __fdiv_rn(numerator, __fadd_rn(1.0f, e));
}

__device__ __forceinline__ float gate_up_decomposed_silu_f32(float x)
{
    float sigmoid;
    if (x >= 0.0f) {
        sigmoid = 1.0f / (1.0f + nxrt_exp_cr(-x));
    } else {
        const float e = nxrt_exp_cr(x);
        sigmoid = e / (1.0f + e);
    }
    const float sigmoid_h = __half2float(__float2half_rn(sigmoid));
    return __half2float(__float2half_rn(__fmul_rn(x, sigmoid_h)));
}

// Paired gate/up projection + SwiGLU. One warp computes column `column` of BOTH
// the gate and up projections (which share the same activation and the block-32
// fp16 layout of `matmul_nbits_gemv_f16_scales_f16`), then writes
// silu(gate)*up directly. The activation is permuted once per K-tile and reused
// by both accumulators, so the two GEMVs read the activation from registers
// exactly once. The epilogue reproduces the standalone two-op numerics
// (`fp16(gate_acc)`, `fp16(up_acc)`, then `fp16(silu(gate_h)*up_h)`) so greedy
// decoding stays byte-identical. Register-only + warp shuffles: no shared
// memory, so it is portable to sm_53+ and safe on small SMs (no >48KB opt-in).
template <bool HasZp, bool Decomposed, bool FusedSym = false>
__device__ __forceinline__ void matmul_nbits_gemv_f16_gate_up_swiglu_tpl(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int columns_per_block = (int)blockDim.x >> 5;
    const int column = (int)blockIdx.x * columns_per_block + warp;

    __half2 g0 = __float2half2_rn(0.0f);
    __half2 g1 = __float2half2_rn(0.0f);
    __half2 g2 = __float2half2_rn(0.0f);
    __half2 g3 = __float2half2_rn(0.0f);
    __half2 u0 = __float2half2_rn(0.0f);
    __half2 u1 = __float2half2_rn(0.0f);
    __half2 u2 = __float2half2_rn(0.0f);
    __half2 u3 = __float2half2_rn(0.0f);
    float gate_tail = 0.0f;
    float up_tail = 0.0f;
    if (column < n) {
        const int lane_depth = lane * 8;
        const __half* activation_ptr = activation + lane_depth;
        const unsigned char* packed_gate_ptr =
            packed_gate + (long)column * k_blocks * blob_size + lane * 4;
        const unsigned char* packed_up_ptr =
            packed_up + (long)column * k_blocks * blob_size + lane * 4;
        const __half* scale_gate_ptr =
            scales_gate + (long)column * k_blocks + (lane >> 2);
        const __half* scale_up_ptr =
            scales_up + (long)column * k_blocks + (lane >> 2);
        int depth_base = 0;
        for (; depth_base + lane_depth + 8 <= k; depth_base += 256) {
            // Permute the shared activation once; both projections reuse it.
            const uint4 permuted = permute_activation_f16x8(activation_ptr);
            const int block = (depth_base >> 5) + (lane >> 2);
            const unsigned int gate_sub2 =
                block_sub2<HasZp>(zero_points_gate, column, block, zp_row_bytes);
            const unsigned int up_sub2 =
                block_sub2<HasZp>(zero_points_up, column, block, zp_row_bytes);
            const unsigned int gate_word =
                *reinterpret_cast<const unsigned int*>(packed_gate_ptr);
            const unsigned int up_word =
                *reinterpret_cast<const unsigned int*>(packed_up_ptr);
            if constexpr (FusedSym && !HasZp) {
                // Symmetric fast dequant: fold `- 8` into the bias constants
                // (byte-identical, four fewer f16x2 ops/word). `gate_sub2`/
                // `up_sub2` are the constant 8 here and go unused.
                accumulate_int4x8_f16_permuted_sym8(
                    gate_word, permuted, *scale_gate_ptr, g0, g1, g2, g3);
                accumulate_int4x8_f16_permuted_sym8(
                    up_word, permuted, *scale_up_ptr, u0, u1, u2, u3);
            } else {
                accumulate_int4x8_f16_permuted_zp(
                    gate_word, permuted, *scale_gate_ptr, gate_sub2, g0, g1, g2, g3);
                accumulate_int4x8_f16_permuted_zp(
                    up_word, permuted, *scale_up_ptr, up_sub2, u0, u1, u2, u3);
            }
            activation_ptr += 256;
            packed_gate_ptr += 128;
            packed_up_ptr += 128;
            scale_gate_ptr += 8;
            scale_up_ptr += 8;
        }
        const int tail_depth = depth_base + lane_depth;
        if (tail_depth < k) {
            const unsigned int gate_word =
                *reinterpret_cast<const unsigned int*>(packed_gate_ptr);
            const unsigned int up_word =
                *reinterpret_cast<const unsigned int*>(packed_up_ptr);
            const float gate_scale = __half2float(*scale_gate_ptr);
            const float up_scale = __half2float(*scale_up_ptr);
            const int tail_block = (depth_base >> 5) + (lane >> 2);
            const int gate_zp =
                block_zp<HasZp>(zero_points_gate, column, tail_block, zp_row_bytes);
            const int up_zp =
                block_zp<HasZp>(zero_points_up, column, tail_block, zp_row_bytes);
            const int valid = min(8, k - tail_depth);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < valid) {
                    const float a = __half2float(activation_ptr[i]);
                    const int qg = (int)((gate_word >> (i * 4)) & 15u) - gate_zp;
                    const int qu = (int)((up_word >> (i * 4)) & 15u) - up_zp;
                    gate_tail += (float)qg * a * gate_scale;
                    up_tail += (float)qu * a * up_scale;
                }
            }
        }
    }
    // Reduce each accumulator in the exact term order of the standalone
    // `matmul_nbits_gemv_f16_scales_f16` epilogue so the pre-round sums match.
    const float2 g04 = __half22float2(g0);
    const float2 g15 = __half22float2(g1);
    const float2 g26 = __half22float2(g2);
    const float2 g37 = __half22float2(g3);
    float gate_value = gate_tail + g04.x;
    gate_value += g15.x;
    gate_value += g26.x;
    gate_value += g37.x;
    gate_value += g04.y;
    gate_value += g15.y;
    gate_value += g26.y;
    gate_value += g37.y;
    gate_value = warp_sum(gate_value);

    const float2 u04 = __half22float2(u0);
    const float2 u15 = __half22float2(u1);
    const float2 u26 = __half22float2(u2);
    const float2 u37 = __half22float2(u3);
    float up_value = up_tail + u04.x;
    up_value += u15.x;
    up_value += u26.x;
    up_value += u37.x;
    up_value += u04.y;
    up_value += u15.y;
    up_value += u26.y;
    up_value += u37.y;
    up_value = warp_sum(up_value);

    if (lane == 0 && column < n) {
        // Round each projection to fp16 first (matching the separate GEMV
        // stores), then compute silu(gate)*up and round once — identical to the
        // standalone silu_mul_f16 kernel fed by the two GEMV outputs.
        const float gate_h = __half2float(__float2half(gate_value));
        const float up_h = __half2float(__float2half(up_value));
        const float silu_h = Decomposed
            ? gate_up_decomposed_silu_f32(gate_h)
            : gate_up_silu_f32(gate_h);
        output[column] = __float2half_rn(__fmul_rn(silu_h, up_h));
    }
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_swiglu(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_tpl<false, false>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, output, k, n, k_blocks, blob_size, zp_row_bytes);
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_decomposed_swiglu(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_tpl<false, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, output, k, n, k_blocks, blob_size, zp_row_bytes);
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_swiglu_zp(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_tpl<true, false>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, output, k, n, k_blocks, blob_size, zp_row_bytes);
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_zp(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_tpl<true, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, output, k, n, k_blocks, blob_size, zp_row_bytes);
}

// Fused-symmetric (`NXRT_GATEUP_VEC`) siblings of the two SYMMETRIC
// gate/up SwiGLU entries above. Byte-identical — only the dequant folds the
// `- 8` symmetric zero point into the bias constants (see
// `int4x8_to_half2x4_sym8`), issuing four fewer f16x2 ops per weight word to
// relieve the issue-bound decode GEMV. No asymmetric `_vec` variant: the `_zp`
// entries carry a per-block zero point that cannot be folded to a constant.
extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_swiglu_vec(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_tpl<false, false, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, output, k, n, k_blocks, blob_size, zp_row_bytes);
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_vec(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_tpl<false, true, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, output, k, n, k_blocks, blob_size, zp_row_bytes);
}
// This is `matmul_nbits_gemv_f16_gate_up_swiglu` preceded by the exact prologue
// of `matmul_nbits_gemv_f16_scales_f16_rmsnorm`: the block reduces the shared
// activation (the residual sum the preceding GEMV epilogue already produced)
// once, stages the normalized activation into shared memory with the same
// rounding, and then both the gate and up GEMVs read that single staged,
// normalized activation. Doing the reduction once — rather than once per
// following GEMV — is the whole point of routing the fan-out-2 post-attention
// `SkipSimplifiedLayerNormalization` through the paired kernel. Every arithmetic
// step mirrors the standalone norm followed by the two-op gate/up SwiGLU, so
// greedy tokens stay bit-for-bit identical.
template <bool HasZp, bool Decomposed, bool FusedSym = false>
__device__ __forceinline__ void matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_tpl(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    const void* __restrict__ gamma,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int gamma_is_half,
    const float epsilon)
{
    extern __shared__ __align__(16) __half staged_activation[];
    __shared__ float shared_inv_std;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // --- RMS reduction, byte-identical to `skip_rmsnorm_f16_warp_half4`. ---
    if (warp == 0) {
        const int chunks_per_lane = k / (32 * 4);
        const unsigned long long* activation4 =
            reinterpret_cast<const unsigned long long*>(activation);
        float ss0 = 0.0f;
        float ss1 = 0.0f;
        float ss2 = 0.0f;
        float ss3 = 0.0f;
        for (int item = 0; item < chunks_per_lane; ++item) {
            const int chunk = lane + item * 32;
            MatMulNBitsSkipHalf4 residual;
            residual.raw = activation4[chunk];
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
        if (lane == 0) {
            shared_inv_std = 1.0f / sqrtf(ss / (float)k + epsilon);
        }
    }
    __syncthreads();
    const float inv_std = shared_inv_std;

    // --- Normalized activation, matching the norm kernel's rounded output. ---
    for (int j = tid; j < k; j += (int)blockDim.x) {
        const float residual = __half2float(activation[j]);
        const float scale = load_rmsnorm_gamma(gamma, gamma_is_half, j);
        staged_activation[j] = __float2half((residual * inv_std) * scale);
    }
    __syncthreads();

    // --- Paired gate/up int4 dot over the staged, normalized activation. ---
    const int columns_per_block = (int)blockDim.x >> 5;
    const int column = (int)blockIdx.x * columns_per_block + warp;

    __half2 g0 = __float2half2_rn(0.0f);
    __half2 g1 = __float2half2_rn(0.0f);
    __half2 g2 = __float2half2_rn(0.0f);
    __half2 g3 = __float2half2_rn(0.0f);
    __half2 u0 = __float2half2_rn(0.0f);
    __half2 u1 = __float2half2_rn(0.0f);
    __half2 u2 = __float2half2_rn(0.0f);
    __half2 u3 = __float2half2_rn(0.0f);
    float gate_tail = 0.0f;
    float up_tail = 0.0f;
    if (column < n) {
        const int lane_depth = lane * 8;
        const __half* activation_ptr = staged_activation + lane_depth;
        const unsigned char* packed_gate_ptr =
            packed_gate + (long)column * k_blocks * blob_size + lane * 4;
        const unsigned char* packed_up_ptr =
            packed_up + (long)column * k_blocks * blob_size + lane * 4;
        const __half* scale_gate_ptr =
            scales_gate + (long)column * k_blocks + (lane >> 2);
        const __half* scale_up_ptr =
            scales_up + (long)column * k_blocks + (lane >> 2);
        int depth_base = 0;
        if constexpr (HasZp) {
            // Asymmetric (zero-point) path — the dominant Phi decode kernel, which
            // ncu shows is Long-Scoreboard/global-load-latency bound. Software-
            // pipeline the int4 gate/up weight loads: issue the next iteration's
            // two 128-byte weight words before consuming the current ones so the
            // load latency overlaps this iteration's compute. Pure scheduling
            // change (identical accumulation order/ops) → bit-identical to the
            // non-prefetched loop. Only the weight words are prefetched; also
            // prefetching the small (L1/L2-resident) scales and per-block zero
            // points pushed registers 48->56 and the occupancy loss erased the
            // latency win. The symmetric (`HasZp == false`) path below keeps its
            // exact original instruction stream so Qwen stays byte-identical with
            // no register/occupancy change.
            unsigned int gate_word_next =
                *reinterpret_cast<const unsigned int*>(packed_gate_ptr);
            unsigned int up_word_next =
                *reinterpret_cast<const unsigned int*>(packed_up_ptr);
            for (; depth_base + lane_depth + 8 <= k; depth_base += 256) {
                const uint4 permuted = permute_activation_f16x8(activation_ptr);
                const int block = (depth_base >> 5) + (lane >> 2);
                const unsigned int gate_sub2 =
                    block_sub2<HasZp>(zero_points_gate, column, block, zp_row_bytes);
                const unsigned int up_sub2 =
                    block_sub2<HasZp>(zero_points_up, column, block, zp_row_bytes);
                const unsigned int gate_word = gate_word_next;
                const unsigned int up_word = up_word_next;
                if (depth_base + 256 + lane_depth + 8 <= k) {
                    gate_word_next = *reinterpret_cast<const unsigned int*>(
                        packed_gate_ptr + 128);
                    up_word_next = *reinterpret_cast<const unsigned int*>(
                        packed_up_ptr + 128);
                }
                accumulate_int4x8_f16_permuted_zp(
                    gate_word, permuted, *scale_gate_ptr, gate_sub2, g0, g1, g2, g3);
                accumulate_int4x8_f16_permuted_zp(
                    up_word, permuted, *scale_up_ptr, up_sub2, u0, u1, u2, u3);
                activation_ptr += 256;
                packed_gate_ptr += 128;
                packed_up_ptr += 128;
                scale_gate_ptr += 8;
                scale_up_ptr += 8;
            }
        } else {
            for (; depth_base + lane_depth + 8 <= k; depth_base += 256) {
                const uint4 permuted = permute_activation_f16x8(activation_ptr);
                const int block = (depth_base >> 5) + (lane >> 2);
                const unsigned int gate_word =
                    *reinterpret_cast<const unsigned int*>(packed_gate_ptr);
                const unsigned int up_word =
                    *reinterpret_cast<const unsigned int*>(packed_up_ptr);
                if constexpr (FusedSym) {
                    // Symmetric fast dequant: fold `- 8` into the bias constants
                    // (byte-identical, four fewer f16x2 ops/word).
                    accumulate_int4x8_f16_permuted_sym8(
                        gate_word, permuted, *scale_gate_ptr, g0, g1, g2, g3);
                    accumulate_int4x8_f16_permuted_sym8(
                        up_word, permuted, *scale_up_ptr, u0, u1, u2, u3);
                } else {
                    const unsigned int gate_sub2 = block_sub2<HasZp>(
                        zero_points_gate, column, block, zp_row_bytes);
                    const unsigned int up_sub2 = block_sub2<HasZp>(
                        zero_points_up, column, block, zp_row_bytes);
                    accumulate_int4x8_f16_permuted_zp(
                        gate_word, permuted, *scale_gate_ptr, gate_sub2, g0, g1, g2, g3);
                    accumulate_int4x8_f16_permuted_zp(
                        up_word, permuted, *scale_up_ptr, up_sub2, u0, u1, u2, u3);
                }
                activation_ptr += 256;
                packed_gate_ptr += 128;
                packed_up_ptr += 128;
                scale_gate_ptr += 8;
                scale_up_ptr += 8;
            }
        }
        const int tail_depth = depth_base + lane_depth;
        if (tail_depth < k) {
            const unsigned int gate_word =
                *reinterpret_cast<const unsigned int*>(packed_gate_ptr);
            const unsigned int up_word =
                *reinterpret_cast<const unsigned int*>(packed_up_ptr);
            const float gate_scale = __half2float(*scale_gate_ptr);
            const float up_scale = __half2float(*scale_up_ptr);
            const int tail_block = (depth_base >> 5) + (lane >> 2);
            const int gate_zp =
                block_zp<HasZp>(zero_points_gate, column, tail_block, zp_row_bytes);
            const int up_zp =
                block_zp<HasZp>(zero_points_up, column, tail_block, zp_row_bytes);
            const int valid = min(8, k - tail_depth);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < valid) {
                    const float a = __half2float(activation_ptr[i]);
                    const int qg = (int)((gate_word >> (i * 4)) & 15u) - gate_zp;
                    const int qu = (int)((up_word >> (i * 4)) & 15u) - up_zp;
                    gate_tail += (float)qg * a * gate_scale;
                    up_tail += (float)qu * a * up_scale;
                }
            }
        }
    }
    const float2 g04 = __half22float2(g0);
    const float2 g15 = __half22float2(g1);
    const float2 g26 = __half22float2(g2);
    const float2 g37 = __half22float2(g3);
    float gate_value = gate_tail + g04.x;
    gate_value += g15.x;
    gate_value += g26.x;
    gate_value += g37.x;
    gate_value += g04.y;
    gate_value += g15.y;
    gate_value += g26.y;
    gate_value += g37.y;
    gate_value = warp_sum(gate_value);

    const float2 u04 = __half22float2(u0);
    const float2 u15 = __half22float2(u1);
    const float2 u26 = __half22float2(u2);
    const float2 u37 = __half22float2(u3);
    float up_value = up_tail + u04.x;
    up_value += u15.x;
    up_value += u26.x;
    up_value += u37.x;
    up_value += u04.y;
    up_value += u15.y;
    up_value += u26.y;
    up_value += u37.y;
    up_value = warp_sum(up_value);

    if (lane == 0 && column < n) {
        const float gate_h = __half2float(__float2half(gate_value));
        const float up_h = __half2float(__float2half(up_value));
        const float silu_h = Decomposed
            ? gate_up_decomposed_silu_f32(gate_h)
            : gate_up_silu_f32(gate_h);
        output[column] = __float2half_rn(__fmul_rn(silu_h, up_h));
    }
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    const void* __restrict__ gamma,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_tpl<false, false>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, gamma, output, k, n, k_blocks, blob_size, zp_row_bytes, gamma_is_half, epsilon);
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_rmsnorm(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    const void* __restrict__ gamma,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_tpl<false, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, gamma, output, k, n, k_blocks, blob_size, zp_row_bytes, gamma_is_half, epsilon);
}

// Fused-symmetric (`NXRT_GATEUP_VEC`) siblings of the two SYMMETRIC
// RMS-norm-fused gate/up SwiGLU entries — the dominant qwen2.5-14b decode
// kernel is `..decomposed_swiglu_rmsnorm`. Byte-identical (folds the `- 8`
// symmetric zero point into the dequant bias constants; see
// `int4x8_to_half2x4_sym8`), only the issued instruction count drops.
extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_vec(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    const void* __restrict__ gamma,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_tpl<false, false, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, gamma, output, k, n, k_blocks, blob_size, zp_row_bytes, gamma_is_half, epsilon);
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_rmsnorm_vec(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    const void* __restrict__ gamma,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_tpl<false, true, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, gamma, output, k, n, k_blocks, blob_size, zp_row_bytes, gamma_is_half, epsilon);
}

// Occupancy-raised (`NXRT_GATEUP_OCC`) siblings of the two SYMMETRIC
// RMS-norm-fused `_vec` entries. IDENTICAL kernel body and math — the only
// change is `__launch_bounds__(256, 8)`, which caps the register allocation at
// 32 regs/thread so the SM can co-resident 8 blocks (100% theoretical vs 75%
// register-limited). The dominant qwen2.5-14b decode kernel
// (`..decomposed_swiglu_rmsnorm`) is Short-Scoreboard/shared-load-latency bound
// (~51% of stall cycles waiting on the staged-activation LDS); the extra
// resident warps hide that latency. `__launch_bounds__` only constrains
// register allocation — same instruction stream, same fp16 accumulate order,
// same RMS reduction — so it is BYTE-IDENTICAL to the `_vec` entries above.
extern "C" __global__ void __launch_bounds__(256, 8)
matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_vec_occ(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    const void* __restrict__ gamma,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_tpl<false, false, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, gamma, output, k, n, k_blocks, blob_size, zp_row_bytes, gamma_is_half, epsilon);
}

extern "C" __global__ void __launch_bounds__(256, 8)
matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_rmsnorm_vec_occ(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    const void* __restrict__ gamma,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_tpl<false, true, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, gamma, output, k, n, k_blocks, blob_size, zp_row_bytes, gamma_is_half, epsilon);
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_zp(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    const void* __restrict__ gamma,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_tpl<true, false>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, gamma, output, k, n, k_blocks, blob_size, zp_row_bytes, gamma_is_half, epsilon);
}

extern "C" __global__ void matmul_nbits_gemv_f16_gate_up_decomposed_swiglu_rmsnorm_zp(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed_gate,
    const __half* __restrict__ scales_gate,
    const unsigned char* __restrict__ packed_up,
    const __half* __restrict__ scales_up,
    const unsigned char* __restrict__ zero_points_gate,
    const unsigned char* __restrict__ zero_points_up,
    const void* __restrict__ gamma,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int gamma_is_half,
    const float epsilon)
{
    matmul_nbits_gemv_f16_gate_up_swiglu_rmsnorm_tpl<true, true>(activation, packed_gate, scales_gate, packed_up, scales_up, zero_points_gate, zero_points_up, gamma, output, k, n, k_blocks, blob_size, zp_row_bytes, gamma_is_half, epsilon);
}

// Down projection specialization: a 256-thread CTA (8 warps) computes `COLS`
// columns and parallelizes over block-32 K tiles. Each thread loads its assigned
// activation block directly into registers and reuses it across all `COLS`
// columns, then the 8 warps combine their per-column partials through shared
// memory.
//
// `COLS` is a pure grid-fill knob: every output column is still reduced
// *entirely within one CTA* by all 256 threads striding the same K tiles in the
// same order, so the fp32 accumulation is bit-identical regardless of `COLS` —
// only the CTA count (grid = ceil(N / COLS)) changes. Tall-skinny down/output
// projections have a small N, so on many-SM devices the default 8-column launch
// underfills the machine (e.g. Qwen2.5-7B down: N=3584 -> 448 CTAs, ~0.57
// waves/SM on an H200). Halving `COLS` doubles the grid to fill the idle SMs on
// this latency-bound M=1 GEMV without changing the numerics; the host picks
// `COLS` from the device multiprocessor count (see `select_down_columns`).
template <int COLS>
__device__ __forceinline__ void matmul_nbits_gemv_f16_scales_f16_down_tpl(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int n,
    const int k_blocks,
    const int blob_size,
    const int bias_post_round)
{
    __shared__ float warp_sums[8][COLS];
    const __half* __restrict__ scales =
        reinterpret_cast<const __half*>(scales_raw);
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int column_base = (int)blockIdx.x * COLS;

    float values[COLS];
#pragma unroll
    for (int i = 0; i < COLS; ++i) {
        values[i] = 0.0f;
    }
    for (int block = tid; block < k_blocks; block += (int)blockDim.x) {
        const __half* activation_block = activation + block * 32;
        const uint4 activation0 = permute_activation_f16x8(activation_block);
        const uint4 activation1 = permute_activation_f16x8(activation_block + 8);
        const uint4 activation2 = permute_activation_f16x8(activation_block + 16);
        const uint4 activation3 = permute_activation_f16x8(activation_block + 24);
#pragma unroll
        for (int tile_column = 0; tile_column < COLS; ++tile_column) {
            const int column = column_base + tile_column;
            if (column < n) {
                const long packed_start =
                    ((long)column * k_blocks + block) * blob_size;
                const uint4 packed_weights =
                    *reinterpret_cast<const uint4*>(packed + packed_start);
                const __half scale = scales[(long)column * k_blocks + block];
                values[tile_column] += dot_int4x32_f16_permuted_scaled(
                    packed_weights,
                    activation0,
                    activation1,
                    activation2,
                    activation3,
                    scale);
            }
        }
    }

#pragma unroll
    for (int tile_column = 0; tile_column < COLS; ++tile_column) {
        const float value = warp_sum(values[tile_column]);
        if (lane == 0) {
            warp_sums[warp][tile_column] = value;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < COLS) {
        const int column = column_base + lane;
        float value = warp_sums[0][lane];
        value += warp_sums[1][lane];
        value += warp_sums[2][lane];
        value += warp_sums[3][lane];
        value += warp_sums[4][lane];
        value += warp_sums[5][lane];
        value += warp_sums[6][lane];
        value += warp_sums[7][lane];
        if (column < n) {
            output[column] = fold_bias_f16(value, bias, column, bias_post_round);
        }
    }
}

// Default 8-column down projection (grid = ceil(N/8)).
extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_down(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    (void)k;
    (void)block_size;
    (void)zero_points;
    (void)zp_row_bytes;
    (void)scales_fp16;
    matmul_nbits_gemv_f16_scales_f16_down_tpl<8>(
        activation, packed, scales_raw, bias, output, n, k_blocks, blob_size,
        bias_post_round);
}

// Grid-fill down projection variants: fewer columns per CTA -> proportionally
// larger grid, bit-identical output. Selected on grid-starved (small-N) down
// shapes to fill the multiprocessors on latency-bound decode.
extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_down_c4(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    (void)k;
    (void)block_size;
    (void)zero_points;
    (void)zp_row_bytes;
    (void)scales_fp16;
    matmul_nbits_gemv_f16_scales_f16_down_tpl<4>(
        activation, packed, scales_raw, bias, output, n, k_blocks, blob_size,
        bias_post_round);
}

extern "C" __global__ void matmul_nbits_gemv_f16_scales_f16_down_c2(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round)
{
    (void)k;
    (void)block_size;
    (void)zero_points;
    (void)zp_row_bytes;
    (void)scales_fp16;
    matmul_nbits_gemv_f16_scales_f16_down_tpl<2>(
        activation, packed, scales_raw, bias, output, n, k_blocks, blob_size,
        bias_post_round);
}

// Model-agnostic fp16 int4/int8 decode GEMV supporting any power-of-two
// block_size. One warp per output column. Each lane owns contiguous 8-element K
// chunks and strides by 256 (= 32 lanes * 8) across the reduction. Unlike the
// tuned block-32 kernels, the scale / zero-point block index is derived from the
// real block_size (block = depth / block_size), so a lane's 8-element chunk
// always resolves to the block it belongs to for any block width that is a
// multiple of 8 (all supported power-of-two block sizes >= 16). The `bits`
// scalar selects the packed layout: int4 unpacks two nibbles per byte with an
// optional int4 zero point (default 8, packed two block-nibbles per byte); int8
// reads one unsigned byte per weight with an optional uint8 zero point (default
// 128, one per block) — byte-for-byte the tuned block-32 int8 layout generalized
// to any block width. fp32 accumulation is preserved; the kernel is
// register-only (capture-safe).
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int columns_per_block = (int)blockDim.x >> 5;
    const int column = (int)blockIdx.x * columns_per_block + warp;

    float value = 0.0f;
    if (column < n) {
        for (int depth = lane * 8; depth < k; depth += 256) {
            const int block = depth / block_size;
            const int within = depth - block * block_size;
            const long blob_base = ((long)column * k_blocks + block) * blob_size;
            float scale;
            if (scales_fp16) {
                scale = __half2float(
                    reinterpret_cast<const __half*>(scales)[(long)column * k_blocks + block]);
            } else {
                scale =
                    reinterpret_cast<const float*>(scales)[(long)column * k_blocks + block];
            }
            const int valid = min(8, k - depth);
            float partial = 0.0f;
            if (bits == 8) {
                const int zero_point =
                    zero_points ? (int)zero_points[(long)column * k_blocks + block] : 128;
                const unsigned char* block_bytes = packed + blob_base + within;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < valid) {
                        const int q = (int)block_bytes[i] - zero_point;
                        partial += (float)q * __half2float(activation[depth + i]);
                    }
                }
            } else {
                int zero_point = 8;
                if (zero_points) {
                    const unsigned char zp =
                        zero_points[(long)column * zp_row_bytes + (block >> 1)];
                    zero_point = (block & 1) ? (zp >> 4) : (zp & 15);
                }
                const unsigned int packed_word =
                    *reinterpret_cast<const unsigned int*>(packed + blob_base + (within >> 1));
                if (valid == 8) {
                    // Fast path: LOP3 int4->fp16 dequant + 128-bit activation
                    // load. Byte-identical to the scalar loop below (same
                    // ascending-order fp32 products) but replaces the per-nibble
                    // shift/and/convert with 4 lop3 + f16x2 debias, cutting the
                    // dequant-ALU pressure that dominates the block!=32 GEMV.
                    const unsigned int sub2 = int4_zero_point_sub2(zero_point);
                    partial = dot_int4x8_f16_sub(packed_word, activation + depth, sub2);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < valid) {
                            const int q = (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                            partial += (float)q * __half2float(activation[depth + i]);
                        }
                    }
                }
            }
            value += partial * scale;
        }
    }

    value = warp_sum(value);
    if (lane == 0 && column < n) {
        output[column] = fold_bias_f16(value, bias, column, bias_post_round);
    }
}

// Split-K counterpart of `matmul_nbits_gemv_f16_general_bs`: K_SPLIT warps
// cooperate on one output column, each walking a strided subset of the 256-wide
// K steps, then summing their fp32 partials through shared memory. The launch
// grid is K_SPLIT x larger than the single-warp kernel, which fills the SMs on
// the grid-starved, latency-bound block!=32 decode GEMV (the medium
// projections run at ~0.5 waves/SM single-warp). Each warp keeps the same fp32
// LOP3 dequant loop as the single-warp kernel, so the only numeric difference
// is the new K-slice partial-sum association (near-equal, not byte-identical) —
// the same trade the block-32 split-K entries already ship by default.
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs_splitk(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    constexpr int K_SPLIT = 4;  // must match Rust GENERAL_BS_SPLITK
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const int cols_per_block = warps_per_block / K_SPLIT;
    const int col_local = warp / K_SPLIT;
    const int ks = warp % K_SPLIT;
    const int column = (int)blockIdx.x * cols_per_block + col_local;

    __shared__ float partials[8][K_SPLIT];

    float value = 0.0f;
    if (column < n) {
        for (int depth = ks * 256 + lane * 8; depth < k; depth += K_SPLIT * 256) {
            const int block = depth / block_size;
            const int within = depth - block * block_size;
            const long blob_base = ((long)column * k_blocks + block) * blob_size;
            float scale;
            if (scales_fp16) {
                scale = __half2float(
                    reinterpret_cast<const __half*>(scales)[(long)column * k_blocks + block]);
            } else {
                scale =
                    reinterpret_cast<const float*>(scales)[(long)column * k_blocks + block];
            }
            const int valid = min(8, k - depth);
            float partial = 0.0f;
            if (bits == 8) {
                const int zero_point =
                    zero_points ? (int)zero_points[(long)column * k_blocks + block] : 128;
                const unsigned char* block_bytes = packed + blob_base + within;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < valid) {
                        const int q = (int)block_bytes[i] - zero_point;
                        partial += (float)q * __half2float(activation[depth + i]);
                    }
                }
            } else {
                int zero_point = 8;
                if (zero_points) {
                    const unsigned char zp =
                        zero_points[(long)column * zp_row_bytes + (block >> 1)];
                    zero_point = (block & 1) ? (zp >> 4) : (zp & 15);
                }
                const unsigned int packed_word =
                    *reinterpret_cast<const unsigned int*>(packed + blob_base + (within >> 1));
                if (valid == 8) {
                    const unsigned int sub2 = int4_zero_point_sub2(zero_point);
                    partial = dot_int4x8_f16_sub(packed_word, activation + depth, sub2);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < valid) {
                            const int q = (int)((packed_word >> (i * 4)) & 15u) - zero_point;
                            partial += (float)q * __half2float(activation[depth + i]);
                        }
                    }
                }
            }
            value += partial * scale;
        }
    }

    value = warp_sum(value);
    if (lane == 0) {
        partials[col_local][ks] = (column < n) ? value : 0.0f;
    }
    __syncthreads();
    if (ks == 0 && lane == 0 && column < n) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < K_SPLIT; ++s) {
            acc += partials[col_local][s];
        }
        output[column] = fold_bias_f16(acc, bias, column, bias_post_round);
    }
}

// Wide-load counterpart of `matmul_nbits_gemv_f16_general_bs` (see
// `gemv_int4_wide_lane_dot`). Same launch geometry (one warp per output column,
// 8 columns per 256-thread CTA) and same fp32/warp-sum reduction, but each lane
// streams 32 nibbles/step via a pipelined 128-bit weight load to lift DRAM
// throughput toward ORT's on the wide (already occupancy-filled) gate_up shape.
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs_wide(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int columns_per_block = (int)blockDim.x >> 5;
    const int column = (int)blockIdx.x * columns_per_block + warp;

    float value = 0.0f;
    if (column < n) {
        value = gemv_int4_wide_lane_dot(
            activation, packed, scales, zero_points, k, block_size, k_blocks,
            blob_size, zp_row_bytes, scales_fp16, column, lane * 32, 32 * 32);
    }
    value = warp_sum(value);
    if (lane == 0 && column < n) {
        output[column] = fold_bias_f16(value, bias, column, bias_post_round);
    }
}

// Wide-load counterpart of `matmul_nbits_gemv_f16_general_bs_splitk`: K_SPLIT
// warps cooperate on one output column, each walking a `32 * K_SPLIT`-strided
// set of 32-nibble chunks with the pipelined 128-bit loads, then summing their
// fp32 partials through shared memory (same grid-fill as the narrow split-K).
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs_splitk_wide(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    constexpr int K_SPLIT = 4;  // must match Rust GENERAL_BS_SPLITK
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const int cols_per_block = warps_per_block / K_SPLIT;
    const int col_local = warp / K_SPLIT;
    const int ks = warp % K_SPLIT;
    const int column = (int)blockIdx.x * cols_per_block + col_local;

    __shared__ float partials[8][K_SPLIT];

    float value = 0.0f;
    if (column < n) {
        value = gemv_int4_wide_lane_dot(
            activation, packed, scales, zero_points, k, block_size, k_blocks,
            blob_size, zp_row_bytes, scales_fp16, column, ks * 32 * 32 + lane * 32,
            K_SPLIT * 32 * 32);
    }
    value = warp_sum(value);
    if (lane == 0) {
        partials[col_local][ks] = (column < n) ? value : 0.0f;
    }
    __syncthreads();
    if (ks == 0 && lane == 0 && column < n) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < K_SPLIT; ++s) {
            acc += partials[col_local][s];
        }
        output[column] = fold_bias_f16(acc, bias, column, bias_post_round);
    }
}

// Interleaved + biased (symmetric-only, OPT-IN) sibling of
// `matmul_nbits_gemv_f16_general_bs_splitk_wide`. Identical split-K geometry
// (K_SPLIT warps per column, shared-memory fp32 partial reduction), but consumes
// offline-interleaved weights and folds the symmetric -8 bias inside the LOP3
// converter. Because each lane's fp32 partial is bit-identical to the
// non-interleaved split-K wide kernel (see `gemv_int4_wide_lane_dot_interleaved`)
// and the K_SPLIT reduction order is unchanged, the output is byte-identical to
// `matmul_nbits_gemv_f16_general_bs_splitk_wide` on symmetric weights.
// `zero_points`/`zp_row_bytes`/`bits` are accepted for launch-signature parity
// but unused (the dispatch only routes symmetric int4 nodes here).
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs_splitk_wide_interleaved(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    (void)zero_points;
    (void)zp_row_bytes;
    (void)bits;
    constexpr int K_SPLIT = 4;  // must match Rust GENERAL_BS_SPLITK
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const int cols_per_block = warps_per_block / K_SPLIT;
    const int col_local = warp / K_SPLIT;
    const int ks = warp % K_SPLIT;
    const int column = (int)blockIdx.x * cols_per_block + col_local;

    __shared__ float partials[8][K_SPLIT];

    float value = 0.0f;
    if (column < n) {
        value = gemv_int4_wide_lane_dot_interleaved(
            activation, packed, scales, k, block_size, k_blocks,
            blob_size, scales_fp16, column, ks * 32 * 32 + lane * 32,
            K_SPLIT * 32 * 32);
    }
    value = warp_sum(value);
    if (lane == 0) {
        partials[col_local][ks] = (column < n) ? value : 0.0f;
    }
    __syncthreads();
    if (ks == 0 && lane == 0 && column < n) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < K_SPLIT; ++s) {
            acc += partials[col_local][s];
        }
        output[column] = fold_bias_f16(acc, bias, column, bias_post_round);
    }
}

// Multicol x split-K hybrid of `matmul_nbits_gemv_f16_general_bs_splitk_wide`.
// Combines the split-K grid-fill (K_SPLIT warps cooperate on one column group,
// summing their fp32 partials through shared memory) with the register-blocked
// wide-load multicol dot (each warp accumulates WIDE_NC output columns, issuing
// WIDE_NC independent 128-bit weight loads per chunk). The split-K path was
// picked for the grid-starved medium-N projections (down_proj N~4096, qkv/attn-
// out) *because* single-warp multicol under-fills the SMs there (~<1 wave); this
// hybrid restores the multicol memory-level parallelism (the lever that lifts the
// gate_up `wide_multicol` kernel to ~37% DRAM peak) WHILE keeping K_SPLIT so the
// grid still fills the device. Each lane's fp32 partial for (column, ks) uses the
// SAME depth0 (`ks*32*32 + lane*32`) and stride (`K_SPLIT*32*32`) as the
// single-column split-K wide kernel, the per-column accumulation order inside
// `gemv_int4_wide_lane_dot_multicol` is unchanged, and the K_SPLIT shared-memory
// reduction order is unchanged, so the output is BYTE-IDENTICAL to
// `matmul_nbits_gemv_f16_general_bs_splitk_wide`.
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs_splitk_wide_multicol(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    constexpr int K_SPLIT = 4;  // must match Rust GENERAL_BS_SPLITK_MULTICOL
    // 256-thread CTA (8 warps) => MAX_COL_GROUPS column groups per block.
    constexpr int MAX_COL_GROUPS = 8 / K_SPLIT;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const int col_groups_per_block = warps_per_block / K_SPLIT;
    const int group_local = warp / K_SPLIT;
    const int ks = warp % K_SPLIT;
    const long col_base =
        ((long)blockIdx.x * col_groups_per_block + group_local) * (long)WIDE_NC;

    __shared__ float partials[MAX_COL_GROUPS][WIDE_NC][K_SPLIT];

    float values[WIDE_NC];
    gemv_int4_wide_lane_dot_multicol(
        activation, packed, scales, zero_points, k, block_size, k_blocks,
        blob_size, zp_row_bytes, scales_fp16, col_base, n,
        ks * 32 * 32 + lane * 32, K_SPLIT * 32 * 32, values);
#pragma unroll
    for (int c = 0; c < WIDE_NC; ++c) {
        const float reduced = warp_sum(values[c]);
        if (lane == 0) {
            partials[group_local][c][ks] = reduced;
        }
    }
    __syncthreads();
    if (ks == 0 && lane == 0) {
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            const long column = col_base + c;
            if (column < n) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < K_SPLIT; ++s) {
                    acc += partials[group_local][c][s];
                }
                output[column] = fold_bias_f16(acc, bias, column, bias_post_round);
            }
        }
    }
}

// Interleaved + biased (symmetric-only, OPT-IN) sibling of
// `matmul_nbits_gemv_f16_general_bs_splitk_wide_multicol`. Same multicol x
// split-K geometry, but consumes offline nibble-interleaved weights and folds
// the symmetric -8 bias inside the LOP3 converter (dropping the per-block
// zero-point subtract and the `prmt.b32` activation reorder). Because each lane's
// fp32 partial is bit-identical to the non-interleaved multicol dot on symmetric
// weights and the K_SPLIT reduction order is unchanged, the output is
// byte-identical to `matmul_nbits_gemv_f16_general_bs_splitk_wide_multicol`.
// `zero_points`/`zp_row_bytes`/`bits` are accepted for launch-signature parity
// but unused (the dispatch only routes symmetric int4 nodes here).
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs_splitk_wide_multicol_interleaved(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    (void)zero_points;
    (void)zp_row_bytes;
    (void)bits;
    constexpr int K_SPLIT = 4;  // must match Rust GENERAL_BS_SPLITK_MULTICOL
    constexpr int MAX_COL_GROUPS = 8 / K_SPLIT;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const int col_groups_per_block = warps_per_block / K_SPLIT;
    const int group_local = warp / K_SPLIT;
    const int ks = warp % K_SPLIT;
    const long col_base =
        ((long)blockIdx.x * col_groups_per_block + group_local) * (long)WIDE_NC;

    __shared__ float partials[MAX_COL_GROUPS][WIDE_NC][K_SPLIT];

    float values[WIDE_NC];
    gemv_int4_wide_lane_dot_multicol_interleaved(
        activation, packed, scales, k, block_size, k_blocks,
        blob_size, scales_fp16, col_base, n,
        ks * 32 * 32 + lane * 32, K_SPLIT * 32 * 32, values);
#pragma unroll
    for (int c = 0; c < WIDE_NC; ++c) {
        const float reduced = warp_sum(values[c]);
        if (lane == 0) {
            partials[group_local][c][ks] = reduced;
        }
    }
    __syncthreads();
    if (ks == 0 && lane == 0) {
#pragma unroll
        for (int c = 0; c < WIDE_NC; ++c) {
            const long column = col_base + c;
            if (column < n) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < K_SPLIT; ++s) {
                    acc += partials[group_local][c][s];
                }
                output[column] = fold_bias_f16(acc, bias, column, bias_post_round);
            }
        }
    }
}

// Column register-blocked wide-load GEMV (see `gemv_int4_wide_lane_dot_multicol`).
// Same launch geometry as `matmul_nbits_gemv_f16_general_bs_wide` (256-thread
// CTA, one warp per group), but every warp emits WIDE_NC output columns, so the
// grid covers `columns_per_block = 8 * WIDE_NC` columns per block. Decoding each
// activation sub-word once and reusing it across WIDE_NC columns relieves the
// L1/TEX-throughput limiter of the single-column wide kernel while staying
// byte-identical (per-column fp32 accumulation order unchanged).
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs_wide_multicol(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const long col_base =
        ((long)blockIdx.x * warps_per_block + warp) * (long)WIDE_NC;

    float values[WIDE_NC];
    gemv_int4_wide_lane_dot_multicol(
        activation, packed, scales, zero_points, k, block_size, k_blocks,
        blob_size, zp_row_bytes, scales_fp16, col_base, n, lane * 32, 32 * 32,
        values);
#pragma unroll
    for (int c = 0; c < WIDE_NC; ++c) {
        const float reduced = warp_sum(values[c]);
        const long column = col_base + c;
        if (lane == 0 && column < n) {
            output[column] = fold_bias_f16(reduced, bias, column, bias_post_round);
        }
    }
}

// Interleaved + biased (symmetric-only, OPT-IN) sibling of
// `matmul_nbits_gemv_f16_general_bs_wide_multicol`. Identical launch geometry
// and grid; consumes offline-interleaved weights and folds the symmetric -8
// bias inside the LOP3 converter, dropping the per-block zero-point subtract and
// the `prmt.b32` activation reorder. Byte-identical output to the fp32 multicol
// kernel on symmetric weights (see `gemv_int4_wide_lane_dot_multicol_interleaved`).
// `zero_points`/`zp_row_bytes` are accepted for launch-signature parity but
// unused (the dispatch only routes symmetric nodes here).
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs_wide_multicol_interleaved(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    (void)zero_points;
    (void)zp_row_bytes;
    (void)bits;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const long col_base =
        ((long)blockIdx.x * warps_per_block + warp) * (long)WIDE_NC;

    float values[WIDE_NC];
    gemv_int4_wide_lane_dot_multicol_interleaved(
        activation, packed, scales, k, block_size, k_blocks,
        blob_size, scales_fp16, col_base, n, lane * 32, 32 * 32,
        values);
#pragma unroll
    for (int c = 0; c < WIDE_NC; ++c) {
        const float reduced = warp_sum(values[c]);
        const long column = col_base + c;
        if (lane == 0 && column < n) {
            output[column] = fold_bias_f16(reduced, bias, column, bias_post_round);
        }
    }
}

// Offline (once-per-weight) int4 nibble-interleave pass for the
// `NXRT_INTERLEAVE_DEQUANT` lever. Reads the packed weight buffer as
// 32-bit words and rewrites each word from natural nibble order
// [e7 e6 e5 e4 | e3 e2 e1 e0] to TRT-LLM order [e7 e5 e3 e1 | e6 e4 e2 e0]
// (even elements to the low four nibble slots, odd to the high four). This is a
// pure per-word permutation, independent of block layout, so it applies to any
// int4 MatMulNBits weight whose byte count is a multiple of 4. Run once into a
// cached device buffer; the decode GEMV then reads the interleaved buffer.
extern "C" __global__ void matmul_nbits_interleave_int4(
    const unsigned int* __restrict__ src,
    unsigned int* __restrict__ dst,
    const unsigned long words)
{
    const unsigned long idx =
        (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= words) {
        return;
    }
    const unsigned int w = src[idx];
    const unsigned int e0 = (w >> 0) & 0xfu;
    const unsigned int e1 = (w >> 4) & 0xfu;
    const unsigned int e2 = (w >> 8) & 0xfu;
    const unsigned int e3 = (w >> 12) & 0xfu;
    const unsigned int e4 = (w >> 16) & 0xfu;
    const unsigned int e5 = (w >> 20) & 0xfu;
    const unsigned int e6 = (w >> 24) & 0xfu;
    const unsigned int e7 = (w >> 28) & 0xfu;
    // Physical slots [n0..n7] = [e0,e2,e4,e6,e1,e3,e5,e7].
    dst[idx] = (e0 << 0) | (e2 << 4) | (e4 << 8) | (e6 << 12)
             | (e1 << 16) | (e3 << 20) | (e5 << 24) | (e7 << 28);
}

// fp16 mixed-precision sibling of `matmul_nbits_gemv_f16_general_bs_wide_multicol`
// (see `gemv_int4_fp16_lane_dot_multicol`). Same launch geometry and grid; the
// only difference is the per-chunk fp16 __hfma2 MAC. Opt-in (gated by
// `use_gemv_fp16`) and accuracy-gated (NOT byte-identical to the fp32 path).
extern "C" __global__ void matmul_nbits_gemv_f16_general_bs_wide_multicol_fp16(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int k,
    const int n,
    const int block_size,
    const int k_blocks,
    const int blob_size,
    const int zp_row_bytes,
    const int scales_fp16,
    const int bias_post_round,
    const int bits)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps_per_block = (int)blockDim.x >> 5;
    const long col_base =
        ((long)blockIdx.x * warps_per_block + warp) * (long)WIDE_NC;

    float values[WIDE_NC];
    gemv_int4_fp16_lane_dot_multicol(
        activation, packed, scales, zero_points, k, block_size, k_blocks,
        blob_size, zp_row_bytes, scales_fp16, col_base, n, lane * 32, 32 * 32,
        values);
#pragma unroll
    for (int c = 0; c < WIDE_NC; ++c) {
        const float reduced = warp_sum(values[c]);
        const long column = col_base + c;
        if (lane == 0 && column < n) {
            output[column] = fold_bias_f16(reduced, bias, column, bias_post_round);
        }
    }
}

// Model-agnostic fp16 int4/int8 prefill GEMM supporting any power-of-two
// block_size. Identical 16x16 tiling and fp32 accumulation as the tuned
// block-32 GEMM, but the reduction walks K in fixed 32-wide tiles and derives
// the block index from the real block_size (block = depth / block_size), so the
// K-tile width is decoupled from the block width. For block_size == 32 this is
// numerically identical to matmul_nbits_gemm_f16 (block == tile).
extern "C" __global__ void matmul_nbits_gemm_f16_general_bs(
    const __half* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const void* __restrict__ scales_raw,
    const unsigned char* __restrict__ zero_points,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    const int m,
    const int k,
    const int n,
    const int k_blocks,
    const int bits,
    const int scales_fp16,
    const int bias_post_round,
    const int bias_row_stride,
    const int block_size,
    const int blob_size)
{
    __shared__ float activation_tile[16][32];
    __shared__ float weight_tile[32][16];
    const int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;
    const int row = (int)blockIdx.y * 16 + (int)threadIdx.y;
    const int column = (int)blockIdx.x * 16 + (int)threadIdx.x;
    float value = 0.0f;

    const int k_tiles = (k + 31) / 32;
    for (int tile = 0; tile < k_tiles; ++tile) {
#pragma unroll
        for (int load = tid; load < 16 * 32; load += 16 * 16) {
            const int tile_row = load >> 5;
            const int within = load & 31;
            const int depth = tile * 32 + within;
            const int global_row = (int)blockIdx.y * 16 + tile_row;
            activation_tile[tile_row][within] =
                global_row < m && depth < k
                    ? __half2float(activation[(long)global_row * k + depth])
                    : 0.0f;
        }
#pragma unroll
        for (int load = tid; load < 32 * 16; load += 16 * 16) {
            const int tile_column = load >> 5;
            const int within = load & 31;
            const int depth = tile * 32 + within;
            const int global_column = (int)blockIdx.x * 16 + tile_column;
            float weight = 0.0f;
            if (global_column < n && depth < k) {
                const int block = depth / block_size;
                const int within_block = depth - block * block_size;
                const long scale_index = (long)global_column * k_blocks + block;
                const float scale = scales_fp16
                    ? __half2float(
                        reinterpret_cast<const __half*>(scales_raw)[scale_index])
                    : reinterpret_cast<const float*>(scales_raw)[scale_index];
                const long blob_base =
                    ((long)global_column * k_blocks + block) * blob_size;
                int quantized;
                int zero_point;
                if (bits == 8) {
                    quantized = (int)packed[blob_base + within_block];
                    zero_point = zero_points ? (int)zero_points[scale_index] : 128;
                } else {
                    const unsigned char byte =
                        packed[blob_base + (within_block >> 1)];
                    quantized = (within_block & 1) ? (byte >> 4) : (byte & 15);
                    zero_point = 8;
                    if (zero_points) {
                        const int zp_row_bytes = (k_blocks + 1) >> 1;
                        const unsigned char zp =
                            zero_points[(long)global_column * zp_row_bytes + (block >> 1)];
                        zero_point = (block & 1) ? (zp >> 4) : (zp & 15);
                    }
                }
                weight = ((float)quantized - (float)zero_point) * scale;
            }
            weight_tile[within][tile_column] = weight;
        }
        __syncthreads();

        if (row < m && column < n) {
#pragma unroll
            for (int within = 0; within < 32; ++within) {
                value += activation_tile[threadIdx.y][within]
                    * weight_tile[within][threadIdx.x];
            }
        }
        __syncthreads();
    }

    if (row < m && column < n) {
        const __half* row_bias = bias ? bias + (long)row * bias_row_stride : bias;
        output[(long)row * n + column] =
            fold_bias_f16(value, row_bias, column, bias_post_round);
    }
}
