#ifndef NXRT_TREE_INITIAL
#define NXRT_TREE_INITIAL(mode) ((mode) == 2u ? NXRT_TREE_MAX : (mode) == 3u ? -NXRT_TREE_MAX : 0.0f)
#define NXRT_TREE_LESS(a, b) ((a) < (b))
#define NXRT_TREE_LEQ(a, b) ((a) <= (b))
#define NXRT_TREE_EQUAL(a, b) ((a) == (b))
#ifndef NXRT_TREE_ADD
#define NXRT_TREE_ADD(a, b) ((a) += (b))
#endif
#define NXRT_TREE_NATIVE_ARITHMETIC
#endif
#ifndef NXRT_TREE_LEAF_WORDS
#define NXRT_TREE_LEAF_WORDS NXRT_TREE_REAL_WORDS
#endif
  const uint roots = NXRT_TREE_WORD(0);
  const uint score_mode = NXRT_TREE_WORD(1);
  const uint aggregate = score_mode & 3u;
  const uint splits = NXRT_TREE_WORD(2);
  const uint leaves = NXRT_TREE_WORD(3);
  const uint members = NXRT_TREE_WORD(4);
  NXRT_TREE_VALUE result = NXRT_TREE_INITIAL(aggregate);
  for (uint t = 0u; t < roots; ++t) {
    uint id = NXRT_TREE_WORD(5u + t);
    uint leaf = 0u;
    while (true) {
      const uint split = splits + (7u + NXRT_TREE_REAL_WORDS) * id;
      const uint flags = NXRT_TREE_WORD(split + 3u);
      const uint yes = NXRT_TREE_WORD(split + 4u);
      const uint no = NXRT_TREE_WORD(split + 5u);
      if (flags == 3u && yes == no) {
        leaf = yes;
        break;
      }
      const NXRT_TREE_VALUE x = NXRT_TREE_FEATURE(NXRT_TREE_WORD(split));
      const uint mode = NXRT_TREE_WORD(split + 1u);
      const uint operand = NXRT_TREE_WORD(split + 6u);
      bool take = false;
      if (NXRT_TREE_NAN(x)) {
        take = NXRT_TREE_WORD(split + 2u) != 0u;
      } else {
        const NXRT_TREE_VALUE threshold = NXRT_TREE_REAL(operand, NXRT_TREE_WORD(split + 8u));
        if (mode == 0u) take = NXRT_TREE_LEQ(x, threshold);
        else if (mode == 1u) take = NXRT_TREE_LESS(x, threshold);
        else if (mode == 2u) take = NXRT_TREE_LEQ(threshold, x);
        else if (mode == 3u) take = NXRT_TREE_LESS(threshold, x);
        else if (mode == 4u) take = NXRT_TREE_EQUAL(x, threshold);
        else if (mode == 5u) take = !NXRT_TREE_EQUAL(x, threshold);
        else {
          const uint count = NXRT_TREE_WORD(split + 7u);
          for (uint j = 0u; j < count; ++j) {
            const uint member = members + operand + NXRT_TREE_REAL_WORDS * j;
            const NXRT_TREE_VALUE value = NXRT_TREE_REAL(NXRT_TREE_WORD(member), NXRT_TREE_WORD(member + 1u));
            if (NXRT_TREE_EQUAL(x, value)) {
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
    const uint entry = leaves + (1u + NXRT_TREE_LEAF_WORDS) * leaf;
    if (NXRT_TREE_WORD(entry) == target) {
#ifdef NXRT_TREE_AVERAGE
      if (aggregate == 0u) {
        NXRT_TREE_AVERAGE(result, entry);
        continue;
      }
#endif
      const NXRT_TREE_VALUE weight = NXRT_TREE_REAL(NXRT_TREE_WORD(entry + 1u), NXRT_TREE_WORD(entry + 2u));
#ifdef NXRT_TREE_FP64
      if (aggregate == 0u) {
        result = NXRT_TREE_ROUND((double)result + (double)weight / (double)roots);
      }
#endif
      if (aggregate == 1u) { NXRT_TREE_ADD(result, weight); }
      else if (aggregate == 2u && NXRT_TREE_LESS(weight, result)) result = weight;
      else if (aggregate == 3u && NXRT_TREE_LESS(result, weight)) result = weight;
    }
  }
#ifndef NXRT_TREE_RAW_SCORE
  if ((score_mode & 16u) != 0u) {
    NXRT_PROBIT(result, result);
  } else if ((score_mode & 4u) != 0u) {
    if (result >= 0.0f) {
      result = 1.0f / (1.0f + NXRT_TREE_EXP(-result));
    } else {
      const NXRT_TREE_VALUE e = NXRT_TREE_EXP(result);
      result = e / (1.0f + e);
    }
  }
#endif
#ifdef NXRT_TREE_NATIVE_ARITHMETIC
#undef NXRT_TREE_NATIVE_ARITHMETIC
#undef NXRT_TREE_INITIAL
#undef NXRT_TREE_LESS
#undef NXRT_TREE_LEQ
#undef NXRT_TREE_EQUAL
#undef NXRT_TREE_ADD
#endif
#undef NXRT_TREE_LEAF_WORDS
