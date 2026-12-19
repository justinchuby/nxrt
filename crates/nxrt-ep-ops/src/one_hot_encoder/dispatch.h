extern "C" __global__ void ml_one_hot(
    const void* input, float* output, const unsigned long long* table,
    unsigned long long elements, unsigned long long entries,
    unsigned long long width, unsigned int dtype, unsigned int* unknown) {
  __shared__ unsigned long long selected;
  for (auto row = (unsigned long long)blockIdx.x; row < elements; row += gridDim.x) {
    if (threadIdx.x == 0) {
      selected = nxrt_one_hot_column(input, row, dtype, table, entries);
      if (unknown && selected == ~0ull) atomicExch(unknown, 1u);
    }
    __syncthreads();
    for (auto column = (unsigned long long)threadIdx.x; column < width; column += blockDim.x) {
      output[row * width + column] = column == selected ? 1.0f : 0.0f;
    }
    __syncthreads();
  }
}
