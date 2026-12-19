extern "C" __global__ void ml_vectorize_features(
    const void* input, void* output, unsigned long long input_width,
    unsigned long long output_width, unsigned long long output_offset,
    unsigned long long capacity, unsigned long long elements, unsigned int dtype) {
  for (auto item = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       item < elements; item += (unsigned long long)gridDim.x * blockDim.x) {
    const auto column = item % capacity;
    const auto row = item / capacity;
    const auto dst = row * output_width + output_offset + column;
    if (column >= input_width) {
      ((float*)output)[dst] = 0.0f;
      continue;
    }
    const auto src = row * input_width + column;
    if (dtype == 1) { // FLOAT: keep signed zero and NaN bits.
      ((unsigned int*)output)[dst] = ((const unsigned int*)input)[src];
    } else {
      const auto value = dtype == 11 ? (float)((const double*)input)[src]
          : dtype == 7 ? (float)((const long long*)input)[src]
          : (float)((const int*)input)[src];
      ((float*)output)[dst] = value;
    }
  }
}
