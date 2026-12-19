/* Portable C++ lookup used by GPU kernels. Launch geometry is EP-owned. */
NXRT_LOOKUP_DEVICE unsigned long long nxrt_lookup_value(
    const unsigned long long* table, unsigned long long entries, unsigned long long key) {
  unsigned long long lo = 0, hi = entries;
  while (lo < hi) {
    auto mid = lo + (hi - lo) / 2;
    if (table[mid * 2] < key) lo = mid + 1;
    else hi = mid;
  }
  return lo < entries && table[lo * 2] == key
      ? table[lo * 2 + 1] : table[entries * 2 + 1];
}

NXRT_LOOKUP_DEVICE void nxrt_label_lookup(
    const void* input, void* output, const unsigned long long* table,
    unsigned long long index, unsigned long long entries,
    int key_width, int value_width, int canonical_float) {
  unsigned long long key = key_width == 8 ? ((const unsigned long long*)input)[index]
      : key_width == 4 ? ((const unsigned int*)input)[index] : ((const unsigned short*)input)[index];
  if (canonical_float && key_width == 4) {
    auto magnitude = key & 0x7fffffffull;
    if (magnitude == 0) key = 0;
    if (magnitude > 0x7f800000ull) key = 0x7fc00000ull;
  } else if (canonical_float) {
    auto magnitude = key & 0x7fffffffffffffffull;
    if (magnitude == 0) key = 0;
    if (magnitude > 0x7ff0000000000000ull) key = 0x7ff8000000000000ull;
  }
  auto value = nxrt_lookup_value(table, entries, key);
  if (value_width == 8) ((unsigned long long*)output)[index] = value;
  else if (value_width == 4) ((unsigned int*)output)[index] = (unsigned int)value;
  else ((unsigned short*)output)[index] = (unsigned short)value;
}
