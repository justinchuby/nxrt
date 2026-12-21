extern "C" __global__ void gather_sealed_axis1(
    const unsigned int* input, const long long* indices, unsigned int* output,
    GatherCount extent, GatherCount width) {
  GatherCount row;
  if (!gather_index(indices, 8, 0, extent, &row)) return;
  const GatherCount start = static_cast<GatherCount>(blockIdx.x) * blockDim.x + threadIdx.x;
  const GatherCount step = static_cast<GatherCount>(gridDim.x) * blockDim.x;
  for (auto i = start; i < width; i += step) output[i] = input[row * width + i];
}
