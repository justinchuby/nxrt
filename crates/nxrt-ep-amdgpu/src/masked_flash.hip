#ifndef NXRT_FLASH_DEVICE
#define NXRT_FLASH_DEVICE __device__ __forceinline__
#endif

// Keeps the QK FP32 product and the first +0 of the existing 128-lane tree.
NXRT_FLASH_DEVICE float nxrt_flash_product(float q, float k) {
    return __builtin_fmaf(q, k, 0.0f) + 0.0f;
}

struct NxrtFlashRow {
    float max_score;
    float denominator;
    float numerator;
    float special_pv;
    unsigned int flags;

    NXRT_FLASH_DEVICE void merge(float tile_max, float tile_den, float tile_pv) {
        const float next = __builtin_fmaxf(max_score, tile_max);
        const float old = __builtin_expf(max_score - next);
        const float weight = __builtin_expf(tile_max - next);
        denominator = __builtin_fmaf(tile_den, weight, denominator * old);
        numerator = __builtin_fmaf(tile_pv, weight, numerator * old);
        max_score = next;
    }

    NXRT_FLASH_DEVICE float finish() const {
        if (flags & 2u) return __builtin_nanf("");
        if (max_score == -__builtin_inff()) return 0.0f;
        if (flags & 1u) return __builtin_nanf("");
        return __builtin_isfinite(special_pv) ? numerator / denominator : special_pv;
    }
};

// Finite FP16 values cannot overflow these accumulators at admitted extents.
// Track only IEEE classes here, in token order, so a change in tile maximum
// cannot change the legacy 0*Inf or Inf + -Inf outcomes.
NXRT_FLASH_DEVICE void nxrt_flash_exception(float score, float value,
                                             float& max_score, float& special_pv) {
    if (!__builtin_isfinite(score)) return;
    const float next = __builtin_fmaxf(max_score, score);
    const float old = __builtin_expf(max_score - next);
    const float weight = __builtin_expf(score - next);
    const float special_value = __builtin_isfinite(value) ? 0.0f : value;
    special_pv = __builtin_fmaf(weight, special_value, special_pv * old);
    max_score = next;
}

#if !defined(__gfx942__) || !defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE != 64
#error "This strict Flash Attention prototype requires gfx942 wave64"
#endif

using NxrtFlashU64 = unsigned long long;
using NxrtFlashHalf = _Float16;

extern "C" __global__ void nxrt_flash_mask_cast_i64_bool(
    const long long* raw, unsigned char* mask, NxrtFlashU64 elements) {
    const NxrtFlashU64 i = static_cast<NxrtFlashU64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) mask[i] = raw[i] != 0;
}

__device__ static float nxrt_flash_wave_read(float value, unsigned int source) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(
        4u * source, __builtin_bit_cast(int, value)));
}

__device__ static unsigned int nxrt_flash_wave_read_u(unsigned int value, unsigned int source) {
    return static_cast<unsigned int>(__builtin_amdgcn_ds_bpermute(4u * source, static_cast<int>(value)));
}

__device__ static float nxrt_flash_subwave_sum(float value, unsigned int lane) {
    const unsigned int local = lane % 16;
    for (unsigned int step = 8; step != 0; step /= 2) {
        const float peer = nxrt_flash_wave_read(value, lane + (local < step ? step : 0));
        if (local < step) value += peer;
    }
    return value;
}

struct NxrtFlashTile {
    float max_score;
    float denominator;
    float lane_weight;
    unsigned int flags;
};

__device__ static NxrtFlashTile nxrt_flash_tile(float score, unsigned int lane) {
    const float neg_inf = -__builtin_inff();
    const unsigned int local = lane % 16;
    const bool finite = __builtin_isfinite(score);
    float local_max = finite ? score : neg_inf;
    unsigned int flags = (__builtin_isnan(score) ? 1u : 0u)
        | (score == __builtin_inff() ? 2u : 0u);
    for (unsigned int step = 8; step != 0; step /= 2) {
        const unsigned int source = lane + (local < step ? step : 0);
        const float peer_max = nxrt_flash_wave_read(local_max, source);
        const unsigned int peer_flags = nxrt_flash_wave_read_u(flags, source);
        if (local < step) {
            local_max = __builtin_fmaxf(local_max, peer_max);
            flags |= peer_flags;
        }
    }
    const float maximum = nxrt_flash_wave_read(local_max, 0);
    const float weight = finite ? __builtin_expf(score - maximum) : 0.0f;
    return {maximum, nxrt_flash_wave_read(nxrt_flash_subwave_sum(weight, lane), 0),
            weight, nxrt_flash_wave_read_u(flags, 0)};
}

__device__ static float nxrt_flash_single_kv(const NxrtFlashHalf* prior, const float* current,
                                          NxrtFlashU64 past, NxrtFlashU64 token, unsigned int d) {
    return token < past ? static_cast<float>(prior[token * 64 + d])
                        : static_cast<float>(static_cast<NxrtFlashHalf>(current[d]));
}

__device__ static void nxrt_flash_single_query(
    const float* query, const float* key, const float* value,
    const NxrtFlashHalf* past_key, const NxrtFlashHalf* past_value, float* output,
    NxrtFlashU64 past, NxrtFlashU64 q_heads, NxrtFlashU64 kv_heads, NxrtFlashU64 row,
    unsigned int lane, float root_scale, const unsigned char* bool_mask) {
    using U = NxrtFlashU64;
    const U batch = row / q_heads;
    const U group = batch * kv_heads + (row % q_heads) / (q_heads / kv_heads);
    const U total = past + 1;
    const unsigned int subgroup = lane / 16;
    const unsigned int d = lane % 16;
    query += row * 64;
    key += group * 64;
    value += group * 64;
    // At P=0 no past pointer is dereferenced (or offset).
    if (past) {
        past_key += group * past * 64;
        past_value += group * past * 64;
    }
    bool_mask += batch * total;
    float q[4];
#pragma unroll
    for (unsigned int j = 0; j < 4; ++j) q[j] = query[d + j * 16] * root_scale;
    const float neg_inf = -__builtin_inff();
    NxrtFlashRow state{neg_inf, 0.0f, 0.0f, 0.0f, 0u};
    for (U start = 0; start < total; start += 16) {
        const unsigned int count = total - start < 16 ? static_cast<unsigned int>(total - start) : 16;
        float score = neg_inf;
#pragma unroll
        for (unsigned int first = 0; first < 16; first += 4) {
            const unsigned int token_in_tile = first + subgroup;
            float dot = 0.0f;
            if (token_in_tile < count) {
                float p[4];
#pragma unroll
                for (unsigned int j = 0; j < 4; ++j) {
                    const float k = nxrt_flash_single_kv(past_key, key, past, start + token_in_tile, d + j * 16);
                    p[j] = nxrt_flash_product(q[j], k * root_scale);
                }
                dot = (p[0] + p[2]) + (p[1] + p[3]);
            }
            dot = nxrt_flash_subwave_sum(dot, lane);
            // Each subgroup's leader owns its dot. Gather into lanes 0..15
            // while all 64 lanes are still active for the permutation.
            const float selected = nxrt_flash_wave_read(dot, (lane % 4) * 16);
            if (lane / 4 == first / 4 && lane < count)
                score = selected + (bool_mask[start + lane] ? 0.0f : neg_inf);
        }
        const auto tile = nxrt_flash_tile(score, lane);
        state.flags |= tile.flags;
        if (tile.max_score == neg_inf) continue;

        float tile_pv = 0.0f;
        bool exceptional = !__builtin_isfinite(state.special_pv);
        for (unsigned int t = 0; t < count; ++t) {
            const float w = nxrt_flash_wave_read(tile.lane_weight, t);
            const float v = nxrt_flash_single_kv(past_value, value, past, start + t, lane);
            const bool finite = __builtin_isfinite(v);
            tile_pv = __builtin_fmaf(w, finite ? v : 0.0f, tile_pv);
            exceptional |= !finite;
        }
        // The entire wave enters this slow path together: any lane may be
        // the source of a score even if its own V and accumulator are finite.
        if (__builtin_amdgcn_ballot_w64(exceptional)) {
            float legacy_max = state.max_score;
            for (unsigned int t = 0; t < count; ++t) {
                const float source = nxrt_flash_wave_read(score, t);
                const float v = nxrt_flash_single_kv(past_value, value, past, start + t, lane);
                nxrt_flash_exception(source, v, legacy_max, state.special_pv);
            }
        }
        state.merge(tile.max_score, tile.denominator, tile_pv);
    }
    output[row * 64 + lane] = state.finish();
}

// Scratch-only replacement for the S1 branch. The stock prefill is unchanged.
struct NxrtOrderedTile {
    float pv[64];
    float scores[16];
    float maximum;
    float denominator;
    unsigned int flags;
    unsigned int exceptional;
};
static_assert(sizeof(NxrtOrderedTile) == 336);

__device__ static float nxrt_ordered_scores(
    const float (&q)[4], const NxrtFlashHalf* prior, const float* current,
    NxrtFlashU64 past, NxrtFlashU64 start, unsigned int count, unsigned int lane,
    float root_scale, const unsigned char* mask) {
    const unsigned int subgroup = lane / 16;
    const unsigned int d = lane % 16;
    const float neg_inf = -__builtin_inff();
    float score = neg_inf;
#pragma unroll
    for (unsigned int first = 0; first < 16; first += 4) {
        const unsigned int token_in_tile = first + subgroup;
        float dot = 0.0f;
        if (token_in_tile < count) {
            float p[4];
#pragma unroll
            for (unsigned int j = 0; j < 4; ++j) {
                const float k = nxrt_flash_single_kv(prior, current, past, start + token_in_tile, d + j * 16);
                p[j] = nxrt_flash_product(q[j], k * root_scale);
            }
            dot = (p[0] + p[2]) + (p[1] + p[3]);
        }
        dot = nxrt_flash_subwave_sum(dot, lane);
        const float selected = nxrt_flash_wave_read(dot, (lane % 4) * 16);
        if (lane / 4 == first / 4 && lane < count)
            score = selected + (mask[start + lane] ? 0.0f : neg_inf);
    }
    return score;
}

__device__ static void nxrt_flash_ordered_cta(
    const float* query, const float* key, const float* value,
    const NxrtFlashHalf* past_key, const NxrtFlashHalf* past_value, float* output,
    NxrtFlashU64 past, NxrtFlashU64 q_heads, NxrtFlashU64 kv_heads, NxrtFlashU64 row,
    unsigned int thread, float root_scale, const unsigned char* bool_mask) {
    using U = NxrtFlashU64;
    __shared__ NxrtOrderedTile packets[4];
    const U batch = row / q_heads;
    const U group = batch * kv_heads + (row % q_heads) / (q_heads / kv_heads);
    const U total = past + 1;
    const unsigned int wave = thread / 64;
    const unsigned int lane = thread % 64;
    const unsigned int d = lane % 16;
    query += row * 64;
    key += group * 64;
    value += group * 64;
    if (past) {
        past_key += group * past * 64;
        past_value += group * past * 64;
    }
    bool_mask += batch * total;
    float q[4];
#pragma unroll
    for (unsigned int j = 0; j < 4; ++j) q[j] = query[d + j * 16] * root_scale;
    const float neg_inf = -__builtin_inff();
    NxrtFlashRow state{neg_inf, 0.0f, 0.0f, 0.0f, 0u};
    for (U base = 0; base < total; base += 64) {
        const U start = base + wave * 16;
        if (start < total) {
            const unsigned int count = total - start < 16 ? static_cast<unsigned int>(total - start) : 16;
            const float score = nxrt_ordered_scores(q, past_key, key, past, start, count, lane, root_scale, bool_mask);
            const auto tile = nxrt_flash_tile(score, lane);
            float pv = 0.0f;
            bool exceptional = false;
            if (tile.max_score != neg_inf) {
                for (unsigned int t = 0; t < count; ++t) {
                    const float w = nxrt_flash_wave_read(tile.lane_weight, t);
                    const float v = nxrt_flash_single_kv(past_value, value, past, start + t, lane);
                    const bool finite = __builtin_isfinite(v);
                    pv = __builtin_fmaf(w, finite ? v : 0.0f, pv);
                    exceptional |= !finite;
                }
            }
            const bool any_exception = __builtin_amdgcn_ballot_w64(exceptional) != 0;
            auto& out = packets[wave];
            out.pv[lane] = pv;
            if (lane < 16) out.scores[lane] = score;
            if (lane == 0) {
                out.maximum = tile.max_score;
                out.denominator = tile.denominator;
                out.flags = tile.flags;
                out.exceptional = any_exception;
            }
        }
        __syncthreads();
        if (wave == 0) {
            for (unsigned int pos = 0; pos < 4 && base + pos * 16 < total; ++pos) {
                const auto& in = packets[pos];
                state.flags |= in.flags;
                const float maximum = in.maximum;
                if (maximum == neg_inf) continue;
                const bool inherited = __builtin_amdgcn_ballot_w64(!__builtin_isfinite(state.special_pv)) != 0;
                if (in.exceptional || inherited) {
                    const U first = base + pos * 16;
                    const unsigned int count = total - first < 16 ? static_cast<unsigned int>(total - first) : 16;
                    float legacy_max = state.max_score;
                    for (unsigned int t = 0; t < count; ++t) {
                        const float v = nxrt_flash_single_kv(past_value, value, past, first + t, lane);
                        nxrt_flash_exception(in.scores[t], v, legacy_max, state.special_pv);
                    }
                }
                state.merge(maximum, in.denominator, in.pv[lane]);
            }
        }
        __syncthreads();
    }
    if (wave == 0) output[row * 64 + lane] = state.finish();
}

// The replay owner validates the FP16-cache ABI, 64-element K/V heads, all
// logical extents and disjoint resident buffers before adding this graph node.
extern "C" __global__ void nxrt_flash_f16_cache_tile16_gqa64_bool(
    const float* query, const float* key, const float* value,
    const NxrtFlashHalf* past_key, const NxrtFlashHalf* past_value,
    float* output, NxrtFlashHalf* present_key, NxrtFlashHalf* present_value,
    NxrtFlashU64 seq, NxrtFlashU64 past,
    NxrtFlashU64 q_heads, NxrtFlashU64 kv_heads,
    NxrtFlashU64, NxrtFlashU64,
    NxrtFlashU64 key_elements, NxrtFlashU64 value_elements,
    unsigned int copy_blocks, float root_scale, const unsigned char* bool_mask) {
    using U = NxrtFlashU64;
    using Half = NxrtFlashHalf;
    constexpr unsigned int keys_per_tile = 16;
    constexpr unsigned int width = 64;
    const U total = past + seq;
    const unsigned int thread = threadIdx.x;
    if (blockIdx.x < copy_blocks) {
        U i = static_cast<U>(blockIdx.x) * blockDim.x + thread;
        if (i >= key_elements + value_elements) return;
        const bool copy_key = i < key_elements;
        if (!copy_key) i -= key_elements;
        const U token = (i / width) % total;
        const U group = (i / width) / total;
        const U d = i % width;
        const bool cached = token < past;
        const U offset = cached ? (group * past + token) * width + d
            : ((group / kv_heads * seq + token - past) * kv_heads + group % kv_heads) * width + d;
        const Half* prior = copy_key ? past_key : past_value;
        const float* current = copy_key ? key : value;
        Half* present = copy_key ? present_key : present_value;
        Half h = cached ? prior[offset] : static_cast<Half>(current[offset]);
        if ((__builtin_bit_cast(unsigned short, h) & 0x7fffu) > 0x7c00u) {
            volatile float widened = static_cast<float>(h);
            h = static_cast<Half>(widened);
        }
        present[i] = h;
        return;
    }
    if (seq == 1 && blockDim.x == 256) {
        nxrt_flash_ordered_cta(query, key, value, past_key, past_value, output,
                              past, q_heads, kv_heads, blockIdx.x - copy_blocks,
                              thread, root_scale, bool_mask);
        return;
    }
    if (seq == 1) {
        // With one wave per CTA and one query token, the existing grouped
        // dispatch enumerates one CTA per (batch, query head) in row order.
        nxrt_flash_single_query(query, key, value, past_key, past_value, output,
                                past, q_heads, kv_heads, blockIdx.x - copy_blocks,
                                thread, root_scale, bool_mask);
        return;
    }

    const unsigned int lane = thread % 64;
    const unsigned int wave = thread / 64;
    const unsigned int waves = blockDim.x / 64;
    const unsigned int subgroup = lane / 16;
    const unsigned int base_d = lane % 16;
    const U heads_per_group = q_heads / kv_heads;
    const U queries_per_group = seq * heads_per_group;
    const U blocks_per_group = (queries_per_group + waves - 1) / waves;
    const U block = blockIdx.x - copy_blocks;
    const U group = block / blocks_per_group;
    const U batch = group / kv_heads;
    const U kv_head = group % kv_heads;
    const U slot = block % blocks_per_group * waves + wave;
    const bool active = slot < queries_per_group;
    const U q_token = slot / heads_per_group;
    const U head = kv_head * heads_per_group + slot % heads_per_group;
    const U row = (batch * seq + q_token) * q_heads + head;
    float q[4] = {};
    if (active) {
#pragma unroll
        for (unsigned int j = 0; j < 4; ++j)
            q[j] = query[row * width + base_d + 16 * j] * root_scale;
    }

    __shared__ Half tile_key[keys_per_tile][width];
    __shared__ Half tile_value[keys_per_tile][width];
    __shared__ float scores[4][keys_per_tile];
    __shared__ float weights[4][keys_per_tile];
    __shared__ unsigned char keep[keys_per_tile];
    const float neg_inf = -__builtin_inff();
    NxrtFlashRow state{neg_inf, 0.0f, 0.0f, 0.0f, 0u};
    for (U start = 0; start < total; start += keys_per_tile) {
        const U count = total - start < keys_per_tile ? total - start : keys_per_tile;
        if (thread < count) keep[thread] = bool_mask[batch * total + start + thread];
        for (U i = thread; i < count * width; i += blockDim.x) {
            const U t = i / width;
            const U d = i % width;
            const U token = start + t;
            if (token < past) {
                const U row = (group * past + token) * width;
                tile_key[t][d] = past_key[row + d];
                tile_value[t][d] = past_value[row + d];
            } else {
                const U row = ((batch * seq + token - past) * kv_heads + kv_head) * width;
                tile_key[t][d] = static_cast<Half>(key[row + d]);
                tile_value[t][d] = static_cast<Half>(value[row + d]);
            }
        }
        __syncthreads();

        if (active) {
            // Four independent keys per wave. The first two levels of the
            // 64-wide dot tree combine dimensions 0/32 then 16/48.
            for (unsigned int first = 0; first < keys_per_tile; first += 4) {
                const unsigned int t = first + subgroup;
                float dot = 0.0f;
                if (t < count) {
                    float p[4];
#pragma unroll
                    for (unsigned int j = 0; j < 4; ++j) {
                        const float k = static_cast<float>(tile_key[t][base_d + 16 * j]) * root_scale;
                        p[j] = nxrt_flash_product(q[j], k);
                    }
                    dot = (p[0] + p[2]) + (p[1] + p[3]);
                }
                dot = nxrt_flash_subwave_sum(dot, lane);
                if (base_d == 0) {
                    // Add the intersected bias; do not prune any masked dot.
                    scores[wave][t] = t < count
                        ? dot + (keep[t] && start + t <= past + q_token ? 0.0f : neg_inf)
                        : neg_inf;
                }
            }
        }
        __syncthreads();

        float tile_max = neg_inf;
        float tile_den = 0.0f;
        if (active) {
            const float score = lane < keys_per_tile ? scores[wave][lane] : neg_inf;
            const auto tile = nxrt_flash_tile(score, lane);
            tile_max = tile.max_score;
            state.flags |= tile.flags;
            if (lane < keys_per_tile) weights[wave][lane] = tile.lane_weight;
            tile_den = tile.denominator;
        }
        __syncthreads();

        if (active && tile_max != neg_inf) {
            float tile_pv = 0.0f;
            bool exceptional = !__builtin_isfinite(state.special_pv);
            for (unsigned int t = 0; t < count; ++t) {
                const float v = static_cast<float>(tile_value[t][lane]);
                const bool finite = __builtin_isfinite(v);
                tile_pv = __builtin_fmaf(weights[wave][t], finite ? v : 0.0f, tile_pv);
                exceptional |= !finite && __builtin_isfinite(scores[wave][t]);
            }
            if (exceptional) {
                float legacy_max = state.max_score;
                for (unsigned int t = 0; t < count; ++t) {
                    const float v = static_cast<float>(tile_value[t][lane]);
                    nxrt_flash_exception(scores[wave][t], v, legacy_max, state.special_pv);
                }
            }
            state.merge(tile_max, tile_den, tile_pv);
        }
        __syncthreads();
    }
    if (active) output[row * width + lane] = state.finish();
}
