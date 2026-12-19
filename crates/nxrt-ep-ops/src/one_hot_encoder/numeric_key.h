/* Decode IEEE bits without out-of-range or NaN-to-integer conversions. */
template <int fraction, int exponent, int bias>
NXRT_LOOKUP_DEVICE bool nxrt_truncated_key(unsigned long long bits, unsigned long long& key) {
  const bool negative = (bits >> (fraction + exponent)) != 0;
  const int power = (int)((bits >> fraction) & ((1ull << exponent) - 1)) - bias;
  const auto mantissa = bits & ((1ull << fraction) - 1);
  if (power < 0) {
    key = 0;
    return true;
  }
  if (power >= 63) {
    if (power != 63 || !negative || mantissa != 0) return false;
    key = 1ull << 63;
    return true;
  }
  const auto significand = (1ull << fraction) | mantissa;
  const auto magnitude = power >= fraction
      ? significand << (power - fraction) : significand >> (fraction - power);
  key = negative ? 0ull - magnitude : magnitude;
  return true;
}

NXRT_LOOKUP_DEVICE unsigned long long nxrt_one_hot_column(
    const void* input, unsigned long long index, unsigned int dtype,
    const unsigned long long* table, unsigned long long entries) {
  unsigned long long key;
  switch (dtype) {
    case 1:  // FLOAT
      if (!nxrt_truncated_key<23, 8, 127>(((const unsigned int*)input)[index], key)) return ~0ull;
      break;
    case 11: // DOUBLE
      if (!nxrt_truncated_key<52, 11, 1023>(((const unsigned long long*)input)[index], key)) return ~0ull;
      break;
    case 6:  // INT32
      key = (unsigned long long)(long long)((const int*)input)[index];
      break;
    case 7:  // INT64
      key = ((const unsigned long long*)input)[index];
      break;
    default:
      return ~0ull;  // Unreachable after host dtype admission.
  }
  return nxrt_lookup_value(table, entries, key);
}
