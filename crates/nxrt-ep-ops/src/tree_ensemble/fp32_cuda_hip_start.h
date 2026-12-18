using uint = unsigned int;
#define NXRT_TREE_FP64
#define NXRT_TREE_WORD(i) (program[(i)])
#define NXRT_TREE_FEATURE(i) __float_as_uint(sample[(i)])
#define NXRT_TREE_FLOAT(i) __uint_as_float(i)
#define NXRT_TREE_EXP(x) expf(x)

extern "C" __global__ void tree_ensemble(
    const float* input, float* output, const uint* program,
    unsigned long long lanes, unsigned long long features, unsigned long long targets) {
  for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < lanes; i += (unsigned long long)gridDim.x * blockDim.x) {
    const auto row = i / targets;
    const auto target = i % targets;
    const float* sample = features == 0 ? input : input + row * features;
