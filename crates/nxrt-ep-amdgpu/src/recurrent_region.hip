extern "C" __device__ float __ocml_exp_f32(float);
extern "C" __device__ float __ocml_sqrt_f32(float);

using Index = unsigned long long;

__device__ static float silu(float x) {
    const float e = __ocml_exp_f32(-__builtin_fabsf(x));
    const float gate = x < 0.0f ? e / (1.0f + e) : 1.0f / (1.0f + e);
    return x * gate;
}

extern "C" __global__ void recurrent_conv(
    const float* x, const float* filter, const float* prior, float* filtered,
    float* next, Index rows, Index channels, Index taps, Index dilation) {
#pragma clang fp contract(off)
    const Index history = (taps - 1) * dilation;
    const Index work = channels * (rows + history);
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
         i < work; i += Index(gridDim.x) * blockDim.x) {
        const Index c = i / (rows + history);
        const Index t = i % (rows + history);
        if (t < rows) {
            float sum = 0.0f;
            for (Index k = 0; k < taps; ++k) {
                const Index p = t + k * dilation;
                const float v = p < history ? prior[c * history + p]
                    : x[c * rows + (p - history)];
                sum += v * filter[c * taps + k];
            }
            filtered[c * rows + t] = silu(sum);
        } else {
            // The final history entries are raw inputs, never filtered values.
            next[c * history + (t - rows)] = t < history ? prior[c * history + t]
                : x[c * rows + (t - history)];
        }
    }
}

extern "C" __global__ void recurrent_gated_delta(
    const float* filtered, const float* decay, const float* beta, const float* prior,
    const float* q_epsilon, const float* k_epsilon, float* context, float* next,
    Index rows, Index key_heads, Index value_heads, Index d_k, Index d_v, float scale) {
#pragma clang fp contract(off)
    const Index value_width = value_heads * d_v;
    const Index key_width = key_heads * d_k;
    const Index repeat = value_heads / key_heads;
    for (Index lane = Index(blockIdx.x) * blockDim.x + threadIdx.x;
         lane < value_width; lane += Index(gridDim.x) * blockDim.x) {
        const Index head = lane / d_v;
        const Index col = lane % d_v;
        const Index key_head = head / repeat;
        const Index stored_v_head = (head % repeat) * key_heads + key_head;
        const Index state_base = head * d_k * d_v + col;
        const Index q_base = key_head * d_k * rows;
        const Index k_base = (key_width + key_head * d_k) * rows;
        const Index v_base = (2 * key_width + stored_v_head * d_v + col) * rows;
        for (Index t = 0; t < rows; ++t) {
            float q_squared = 0.0f, k_squared = 0.0f;
            for (Index j = 0; j < d_k; ++j) {
                const float q = filtered[q_base + j * rows + t];
                const float k = filtered[k_base + j * rows + t];
                q_squared += q * q;
                k_squared += k * k;
            }
            const float q_norm = __ocml_sqrt_f32(q_squared + *q_epsilon);
            const float k_norm = __ocml_sqrt_f32(k_squared + *k_epsilon);
            const float decay_factor = __ocml_exp_f32(decay[t * value_heads + head]);
            float prediction = 0.0f;
            for (Index j = 0; j < d_k; ++j) {
                const Index index = state_base + j * d_v;
                const float decayed = (t == 0 ? prior[index] : next[index]) * decay_factor;
                next[index] = decayed;
                const float key = filtered[k_base + j * rows + t] / k_norm;
                prediction += decayed * key;
            }
            const float innovation = beta[t * value_heads + head] * (filtered[v_base + t] - prediction);
            float sum = 0.0f;
            for (Index j = 0; j < d_k; ++j) {
                const Index index = state_base + j * d_v;
                const float key = filtered[k_base + j * rows + t] / k_norm;
                const float query = filtered[q_base + j * rows + t] / q_norm;
                const float updated = next[index] + key * innovation;
                next[index] = updated;
                sum += updated * query;
            }
            context[t * value_width + lane] = sum * scale;
        }
    }
}
