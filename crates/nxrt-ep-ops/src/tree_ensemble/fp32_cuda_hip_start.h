using uint = unsigned int;
#define NXRT_TREE_FP64
#define NXRT_TREE_WORD(i) (program[(i)])
#define NXRT_TREE_FEATURE(i) __float_as_uint(sample[(i)])
#define NXRT_TREE_FLOAT(i) __uint_as_float(i)
#define NXRT_TREE_EXP(x) expf(x)

__device__ __forceinline__ float nxrt_tree_score(
    const float* sample, const uint* program, unsigned long long target) {
