#ifdef NXRT_F16_CACHE
using Cache = _Float16;
#ifdef NXRT_F16_CACHE_WAVE64
#define NXRT_ATTENTION_ENTRY causal_attention_f16_cache_wave64
// GFX9 DS_BPERMUTE accepts sources across the whole wave64. Do not select
// this module on ISAs whose permutation may be confined to half of a wave.
static constexpr char attention_target[] = __amdgcn_processor__;
static_assert(attention_target[0] == 'g' && attention_target[1] == 'f' &&
              attention_target[2] == 'x' && attention_target[3] == '9' &&
              __AMDGCN_WAVEFRONT_SIZE == 64,
              "FP16 cache wave64 decode requires GFX9 full-wave DS_BPERMUTE");
#else
#define NXRT_ATTENTION_ENTRY causal_attention_f16_cache
#endif

__device__ static Cache cache_roundtrip(Cache value) {
    // Stock attention widens before writing present. Preserve the conversion
    // of NaNs, including quieting signaling NaNs across a real FP32 boundary.
    if ((__builtin_bit_cast(unsigned short, value) & 0x7fffu) > 0x7c00u) {
        volatile float widened = static_cast<float>(value);
        return static_cast<Cache>(widened);
    }
    return value;
}
#else
using Cache = float;
#define NXRT_ATTENTION_ENTRY causal_attention
#endif

__device__ static float read_kv(const Cache* prior, const float* current,
                                bool cached, unsigned long long i) {
    return cached ? static_cast<float>(prior[i])
                  : static_cast<float>(static_cast<Cache>(current[i]));
}

extern "C" __global__ void NXRT_ATTENTION_ENTRY(
    const float* query, const float* key, const float* value,
    const Cache* past_key, const Cache* past_value,
    float* output, Cache* present_key, Cache* present_value,
    unsigned long long seq, unsigned long long past,
    unsigned long long q_heads, unsigned long long kv_heads,
    unsigned long long key_width, unsigned long long value_width,
    unsigned long long key_elements, unsigned long long value_elements,
    unsigned int copy_blocks, float root_scale) {
    using U = unsigned long long;
    const U lane = threadIdx.x;
    const U total = past + seq;
    if (blockIdx.x < copy_blocks) {
        U i = static_cast<U>(blockIdx.x) * blockDim.x + lane;
        if (i >= key_elements + value_elements) return;
        const bool copy_key = i < key_elements;
        if (!copy_key) i -= key_elements;
        const U width = copy_key ? key_width : value_width;
        const U row = i / width;
        const U token = row % total;
        const U group = row / total;
        const U d = i % width;
        const Cache* prior = copy_key ? past_key : past_value;
        const float* current = copy_key ? key : value;
        Cache* cache = copy_key ? present_key : present_value;
        const bool cached = token < past;
        const U offset = cached ? (group * past + token) * width + d
            : ((group / kv_heads * seq + token - past) * kv_heads + group % kv_heads) * width + d;
#ifdef NXRT_F16_CACHE
        cache[i] = cache_roundtrip(cached ? prior[offset] : static_cast<Cache>(current[offset]));
#else
        cache[i] = read_kv(prior, current, cached, offset);
#endif
        return;
    }

#ifdef NXRT_F16_CACHE_WAVE64
    // The host admits only a full 64-element key and value head. The
    // complete first wave participates; the copy CTAs above stay unchanged.
    if (lane >= 64) return;
#endif
    const U tiles = (value_width + blockDim.x - 1) / blockDim.x;
    const U block = blockIdx.x - copy_blocks;
    const U d = block % tiles * blockDim.x + lane;
    const U row = block / tiles;
    const U head = row % q_heads;
    const U position = row / q_heads;
    const U batch = position / seq;
    const U q_token = position % seq;
    const U kv_head = head / (q_heads / kv_heads);
    const U group = batch * kv_heads + kv_head;
    const float* q = query + row * key_width;
#ifndef NXRT_F16_CACHE_WAVE64
    extern __shared__ float sum[];
#endif
    const float neg_inf = -__builtin_inff();
    float max_score = neg_inf;
    double denominator = 0.0;
    // The unnormalized sum may exceed FP32 even when the final mean is finite.
    double result = 0.0;
    for (U token = 0; token < total; ++token) {
        const bool cached = token < past;
        const U kv_row = cached ? group * past + token
                                : (batch * seq + token - past) * kv_heads + kv_head;
        float local = 0.0f;
        for (U i = lane; i < key_width; i += blockDim.x)
            local = __builtin_fmaf(q[i] * root_scale,
                read_kv(past_key, key, cached, kv_row * key_width + i) * root_scale, local);
#ifdef NXRT_F16_CACHE_WAVE64
        // The stock tree first combines lanes 0..63 with the +0 from
        // lanes 64..127, then reduces 32, 16, ..., 1 in that exact order.
        float partial = local + 0.0f;
        for (unsigned int step = 32; step != 0; step /= 2) {
            const unsigned int source = static_cast<unsigned int>(lane) + (lane < step ? step : 0);
            const float peer = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(
                4u * source, __builtin_bit_cast(int, partial)));
            if (lane < step) partial += peer;
        }
        const float dot = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(
            0u, __builtin_bit_cast(int, partial)));
        const float score = dot + (token > past + q_token ? neg_inf : 0.0f);
#else
        sum[lane] = local;
        __syncthreads();
        for (U step = blockDim.x / 2; step != 0; step /= 2) {
            if (lane < step) sum[lane] += sum[lane + step];
            __syncthreads();
        }
        // Causality adds a bias to the dot product. Replacing future scores
        // with -inf would drop NaNs from the dot or from +inf + -inf.
        const float score = sum[0] + (token > past + q_token ? neg_inf : 0.0f);
        // All lanes must read this score before the next iteration reuses sum.
        __syncthreads();
#endif
        // A zero-weight score changes neither accumulator; -inf - -inf is NaN.
        if (score == neg_inf) continue;
        const float next_max = __builtin_fmaxf(max_score, score);
        const float old = __builtin_expf(max_score - next_max);
        const float weight = __builtin_expf(score - next_max);
        denominator = denominator * old + weight;
        if (d < value_width) {
            result = result * old + static_cast<double>(weight)
                * read_kv(past_value, value, cached, kv_row * value_width + d);
        }
        max_score = next_max;
    }
    if (d < value_width) {
        // Guard fully masked rows by their maximum, not by denominator or NaN.
        output[row * value_width + d] = max_score == neg_inf
            ? 0.0f : static_cast<float>(result / denominator);
    }
}
