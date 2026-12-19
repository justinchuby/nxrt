using GatherCount = unsigned long long;

__device__ static bool gather_index(
    const void* indices, unsigned int width, GatherCount i,
    GatherCount extent, GatherCount* row) {
  const long long raw = width == 4 ? static_cast<const int*>(indices)[i]
                                  : static_cast<const long long*>(indices)[i];
  if (raw < -static_cast<long long>(extent)) return false;
  *row = raw < 0 ? static_cast<GatherCount>(raw + static_cast<long long>(extent))
                 : static_cast<GatherCount>(raw);
  return *row < extent;
}

extern "C" __global__ void gather_dense(
    const void* data, const void* indices, void* output,
    GatherCount extent, GatherCount inner, GatherCount selected, GatherCount elements,
    unsigned int data_bytes, unsigned int index_bytes, unsigned int* invalid) {
  const GatherCount start = static_cast<GatherCount>(blockIdx.x) * blockDim.x + threadIdx.x;
  const GatherCount step = static_cast<GatherCount>(gridDim.x) * blockDim.x;
  // Validate indices even if a non-indexed axis makes the output empty.
  for (auto i = start; i < selected; i += step) {
    GatherCount row;
    if (!gather_index(indices, index_bytes, i, extent, &row)) atomicExch(invalid, 1u);
  }
  for (auto i = start; i < elements; i += step) {
    const auto slice = i / inner;
    GatherCount row;
    if (!gather_index(indices, index_bytes, slice % selected, extent, &row)) continue;
    const auto source = (slice / selected * extent + row) * inner + i % inner;
    if (data_bytes == 2) static_cast<unsigned short*>(output)[i] = static_cast<const unsigned short*>(data)[source];
    else if (data_bytes == 4) static_cast<unsigned int*>(output)[i] = static_cast<const unsigned int*>(data)[source];
    else static_cast<unsigned long long*>(output)[i] = static_cast<const unsigned long long*>(data)[source];
  }
}
