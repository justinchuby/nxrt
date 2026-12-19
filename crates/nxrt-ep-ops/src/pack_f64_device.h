// Round binary64 directly into a 16-bit float format, without a Float32 intermediate.
template <int BIAS, int FRACTION>
__device__ unsigned short nxrt_pack_f64(double value) {
  const auto bits = static_cast<unsigned long long>(__double_as_longlong(value));
  const unsigned short sign = static_cast<unsigned short>((bits >> 48) & 0x8000u);
  const unsigned short infinity = static_cast<unsigned short>((2 * BIAS + 1) << FRACTION);
  const auto fraction = bits & ((1ull << 52) - 1);
  const int exponent = static_cast<int>((bits >> 52) & 2047u) - 1023;
  if (exponent == 1024) {
    const unsigned short payload = fraction == 0 ? 0
        : static_cast<unsigned short>((fraction >> (52 - FRACTION)) | (1u << (FRACTION - 1)));
    return sign | infinity | payload;
  }
  if (exponent > BIAS) return sign | infinity;
  if (exponent < -BIAS - FRACTION) return sign;
  const int min_normal = 1 - BIAS;
  const int shift = 52 - FRACTION + (exponent < min_normal ? min_normal - exponent : 0);
  const auto significand = (1ull << 52) | fraction;
  const auto truncated = significand >> shift;
  const auto halfway = 1ull << (shift - 1);
  const auto remainder = significand & ((1ull << shift) - 1);
  const auto rounded = truncated + (remainder > halfway || (remainder == halfway && (truncated & 1u)));
  const auto exponent_base = exponent >= min_normal ? (exponent + BIAS - 1) << FRACTION : 0;
  return sign | static_cast<unsigned short>(exponent_base + rounded);
}
