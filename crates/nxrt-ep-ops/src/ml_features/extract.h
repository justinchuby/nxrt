extern "C" __global__ void ml_extract_features(
    const void* input, const long long* indices, void* output,
    unsigned long long features, unsigned long long selected,
    unsigned long long output_elements, unsigned int word_bytes, unsigned int* invalid) {
  // Even an empty leading data dimension must validate all supplied indices.
  const auto tasks = output_elements > selected ? output_elements : selected;
  for (auto item = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       item < tasks; item += (unsigned long long)gridDim.x * blockDim.x) {
    const auto column = indices[item % selected];
    if (column < 0 || (unsigned long long)column >= features) {
      if (item < selected) atomicExch(invalid, 1u);
      continue;
    }
    if (item >= output_elements) continue;
    const auto source = (item / selected) * features + (unsigned long long)column;
    if (word_bytes == 8) ((unsigned long long*)output)[item] = ((const unsigned long long*)input)[source];
    else ((unsigned int*)output)[item] = ((const unsigned int*)input)[source];
  }
}
