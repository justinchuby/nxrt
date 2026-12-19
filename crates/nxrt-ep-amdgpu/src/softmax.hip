using Index = unsigned long long;

__device__ static float exponential(float x) { return __builtin_expf(x); }
__device__ static double exponential(double x) { return __builtin_exp(x); }

template <typename T>
__device__ static void normalize(
    const T* input, T* output, Index slices, Index width, Index inner, T* partial) {
    const Index lane = threadIdx.x;
    const T infinity = static_cast<T>(__builtin_inf());
    for (Index row = blockIdx.x; row < slices; row += gridDim.x) {
        const Index base = (row / inner) * width * inner + row % inner;
        T maximum = -infinity;
        for (Index i = lane; i < width; i += blockDim.x) {
            const T value = input[base + i * inner];
            // A NaN makes the denominator NaN; mark it as an invalid maximum.
            maximum = __builtin_isnan(value) ? infinity : (value > maximum ? value : maximum);
        }
        partial[lane] = maximum;
        __syncthreads();
        for (Index step = blockDim.x / 2; step != 0; step /= 2) {
            if (lane < step && partial[lane + step] > partial[lane]) {
                partial[lane] = partial[lane + step];
            }
            __syncthreads();
        }
        maximum = partial[0];
        __syncthreads();
        if (__builtin_isfinite(maximum)) {
            T sum = 0;
            for (Index i = lane; i < width; i += blockDim.x) {
                const Index offset = base + i * inner;
                const T term = exponential(input[offset] - maximum);
                output[offset] = term;
                sum += term;
            }
            partial[lane] = sum;
            __syncthreads();
            for (Index step = blockDim.x / 2; step != 0; step /= 2) {
                if (lane < step) partial[lane] += partial[lane + step];
                __syncthreads();
            }
            sum = partial[0];
            for (Index i = lane; i < width; i += blockDim.x) {
                const Index offset = base + i * inner;
                output[offset] /= sum;
            }
        } else {
            const T nan = static_cast<T>(__builtin_nan(""));
            for (Index i = lane; i < width; i += blockDim.x) {
                output[base + i * inner] = nan;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void softmax(
    const void* input, void* output, Index slices, Index width, Index inner, unsigned wide) {
    extern __shared__ __attribute__((aligned(8))) unsigned char storage[];
    if (wide != 0) {
        normalize(static_cast<const double*>(input), static_cast<double*>(output), slices, width,
                  inner, reinterpret_cast<double*>(storage));
    } else {
        normalize(static_cast<const float*>(input), static_cast<float*>(output), slices, width,
                  inner, reinterpret_cast<float*>(storage));
    }
}
