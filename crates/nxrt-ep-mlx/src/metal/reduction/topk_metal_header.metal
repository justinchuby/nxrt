
inline uint float_to_ordered_key(float f) {
  uint u = as_type<uint>(f);
  uint mag = u & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) return 1u;
  if (mag == 0u) u = 0u;
  return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
inline uint float_to_ordered_key(half h) {
  ushort bits = as_type<ushort>(h);
  ushort mag = bits & (ushort)0x7FFFu;
  if (mag > (ushort)0x7C00u) return 1u;
  if (mag == (ushort)0u) bits = (ushort)0u;
  uint u = (uint)bits;
  return (u ^ ((u & 0x8000u) ? 0xFFFFu : 0x8000u)) + 2u;
}
