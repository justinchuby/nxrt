  const uint roots = NXRT_TREE_WORD(0);
  const uint score_mode = NXRT_TREE_WORD(1);
  const uint aggregate = score_mode & 3u;
  const uint splits = NXRT_TREE_WORD(2);
  const uint leaves = NXRT_TREE_WORD(3);
  const uint members = NXRT_TREE_WORD(4);
  float result = aggregate == 2u ? 3.402823466e+38f
               : aggregate == 3u ? -3.402823466e+38f : 0.0f;
  for (uint t = 0u; t < roots; ++t) {
    uint id = NXRT_TREE_WORD(5u + t);
    uint leaf = 0u;
    while (true) {
      const uint split = splits + 8u * id;
      const uint flags = NXRT_TREE_WORD(split + 3u);
      const uint yes = NXRT_TREE_WORD(split + 4u);
      const uint no = NXRT_TREE_WORD(split + 5u);
      if (flags == 3u && yes == no) {
        leaf = yes;
        break;
      }
      const uint bits = NXRT_TREE_FEATURE(NXRT_TREE_WORD(split));
      const uint mode = NXRT_TREE_WORD(split + 1u);
      const uint operand = NXRT_TREE_WORD(split + 6u);
      bool take = false;
      if ((bits & 0x7fffffffu) > 0x7f800000u) {
        take = NXRT_TREE_WORD(split + 2u) != 0u;
      } else {
        const float x = NXRT_TREE_FLOAT(bits);
        const float threshold = NXRT_TREE_FLOAT(operand);
        if (mode == 0u) take = x <= threshold;
        else if (mode == 1u) take = x < threshold;
        else if (mode == 2u) take = x >= threshold;
        else if (mode == 3u) take = x > threshold;
        else if (mode == 4u) take = x == threshold;
        else if (mode == 5u) take = x != threshold;
        else {
          const uint count = NXRT_TREE_WORD(split + 7u);
          for (uint j = 0u; j < count; ++j) {
            if (x == NXRT_TREE_FLOAT(NXRT_TREE_WORD(members + operand + j))) {
              take = true;
              break;
            }
          }
        }
      }
      id = take ? yes : no;
      if ((flags & (take ? 1u : 2u)) != 0u) {
        leaf = id;
        break;
      }
    }
    const uint entry = leaves + 2u * leaf;
    if (NXRT_TREE_WORD(entry) == target) {
      const float weight = NXRT_TREE_FLOAT(NXRT_TREE_WORD(entry + 1u));
#ifdef NXRT_TREE_FP64
      if (aggregate == 0u) result = (float)((double)result + (double)weight / (double)roots);
#endif
      if (aggregate == 1u) result += weight;
      else if (aggregate == 2u && weight < result) result = weight;
      else if (aggregate == 3u && weight > result) result = weight;
    }
  }
  if ((score_mode & 4u) != 0u) {
    if (result >= 0.0f) {
      result = 1.0f / (1.0f + NXRT_TREE_EXP(-result));
    } else {
      const float e = NXRT_TREE_EXP(result);
      result = e / (1.0f + e);
    }
  }
