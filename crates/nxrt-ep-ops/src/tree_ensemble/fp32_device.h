extern "C" __global__ void tree_ensemble(
    const float* input, float* output, const unsigned int* program,
    unsigned long long lanes, unsigned long long features, unsigned long long targets) {
  const unsigned int roots = program[0], aggregate = program[1];
  const unsigned int* root_ids = program + 5;
  const unsigned int* splits = program + program[2];
  const unsigned int* leaves = program + program[3];
  const unsigned int* members = program + program[4];
  for (auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < lanes; i += (unsigned long long)gridDim.x * blockDim.x) {
    const auto row = i / targets;
    const auto target = i % targets;
    const float* sample = features == 0 ? input : input + row * features;
    float result = aggregate == 2 ? 3.402823466e+38F
                 : aggregate == 3 ? -3.402823466e+38F : 0.0F;
    for (unsigned int t = 0; t < roots; ++t) {
      unsigned int id = root_ids[t];
      unsigned int leaf;
      while (true) {
        const unsigned int* split = splits + 8ull * id;
        const unsigned int flags = split[3];
        if (flags == 3u && split[4] == split[5]) { leaf = split[4]; break; }
        const float x = sample[split[0]];
        const float threshold = __uint_as_float(split[6]);
        bool take;
        if ((__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u) {
          take = split[2] != 0;
        } else {
          switch (split[1]) {
            case 0: take = x <= threshold; break;
            case 1: take = x < threshold; break;
            case 2: take = x >= threshold; break;
            case 3: take = x > threshold; break;
            case 4: take = x == threshold; break;
            case 5: take = x != threshold; break;
            default:
              take = false;
              for (unsigned int j = 0; j < split[7]; ++j) {
                if (x == __uint_as_float(members[split[6] + j])) { take = true; break; }
              }
              break;
          }
        }
        id = split[take ? 4 : 5];
        if (flags & (take ? 1u : 2u)) { leaf = id; break; }
      }
      if (leaves[2ull * leaf] == target) {
        const float weight = __uint_as_float(leaves[2ull * leaf + 1]);
        if (aggregate == 0) result = (float)((double)result + (double)weight / (double)roots);
        else if (aggregate == 1) result += weight;
        else if (aggregate == 2 && weight < result) result = weight;
        else if (aggregate == 3 && weight > result) result = weight;
      }
    }
    output[i] = result;
  }
}
