use nxrt_ep_ops::tree_ensemble::device::TRAVERSAL;

use crate::region::word_cast_shader::ADD_BINARY64;

pub(super) fn shader(
    [gx, gy, _]: [i32; 3],
    output_words: i32,
    features: u64,
    targets: u64,
) -> String {
    let add = ADD_BINARY64.lines().collect::<Vec<_>>().join(" \\\n");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  #define NXRT_TREE_WORD(i) ucl::Reinterpret<int, uint>(args.program.Read(0, 0, ucl::Convert<int>((i) / 4u))[(i) % 4u])
  #define NXRT_TREE_INPUT(i) args.data.Read(0, 0, ucl::Convert<int>((i) / 4u))[(i) % 4u]
  #define NXRT_TREE_VALUE int4
  #define NXRT_TREE_REAL_WORDS 2u
  #define NXRT_TREE_RAW_SCORE
  #define NXRT_TREE_REAL(lo, hi) ucl::Init<int4>(ucl::Reinterpret<uint, int>(lo), ucl::Reinterpret<uint, int>(hi), 0, 0)
  #define NXRT_TREE_FEATURE(i) ucl::Init<int4>(NXRT_TREE_INPUT(2u * (row * {features}u + (i))), NXRT_TREE_INPUT(2u * (row * {features}u + (i)) + 1u), 0, 0)
  #define NXRT_TREE_MAG_HI(a) ((a).y & 0x7fffffff)
  #define NXRT_TREE_LOW(a) ucl::Reinterpret<int, uint>((a).x)
  #define NXRT_TREE_NAN(a) (NXRT_TREE_MAG_HI(a) > 0x7ff00000 || (NXRT_TREE_MAG_HI(a) == 0x7ff00000 && (a).x != 0))
  #define NXRT_TREE_BOTH_ZERO(a, b) (((a).x | (b).x | NXRT_TREE_MAG_HI(a) | NXRT_TREE_MAG_HI(b)) == 0)
  #define NXRT_TREE_BITS_LESS(a, b) ((a).y < (b).y || ((a).y == (b).y && NXRT_TREE_LOW(a) < NXRT_TREE_LOW(b)))
  #define NXRT_TREE_EQUAL(a, b) (!NXRT_TREE_NAN(a) && !NXRT_TREE_NAN(b) && (((a).x == (b).x && (a).y == (b).y) || NXRT_TREE_BOTH_ZERO(a, b)))
  #define NXRT_TREE_LESS(a, b) (!NXRT_TREE_NAN(a) && !NXRT_TREE_NAN(b) && !NXRT_TREE_BOTH_ZERO(a, b) && (((a).y < 0) != ((b).y < 0) ? (a).y < 0 : (a).y < 0 ? NXRT_TREE_BITS_LESS(b, a) : NXRT_TREE_BITS_LESS(a, b)))
  #define NXRT_TREE_LEQ(a, b) (NXRT_TREE_LESS(a, b) || NXRT_TREE_EQUAL(a, b))
  #define NXRT_TREE_INITIAL(mode) ((mode) == 2u ? NXRT_TREE_REAL(0xffffffffu, 0x7fefffffu) : (mode) == 3u ? NXRT_TREE_REAL(0xffffffffu, 0xffefffffu) : ucl::Init<int4>(0))
  #define NXRT_TREE_ADD(acc, value) {{ int4 a_words = (acc); int4 b_words = (value); \
      {add} \
      (acc) = words; }}
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int4 packed = ucl::Init<int4>(0);
  for (int j = 0; j < 4; j += 2) {{
    int i = slice * 4 + j;
    if (i >= {output_words}) break;
    uint lane = ucl::Convert<uint>(i) / 2u;
    uint row = lane / {targets}u;
    uint target = lane % {targets}u;
    {TRAVERSAL}
    packed[j] = result.x;
    packed[j + 1] = result.y;
  }}
  args.output.Write(packed, 0, 0, slice);
  #undef NXRT_TREE_WORD
  #undef NXRT_TREE_INPUT
  #undef NXRT_TREE_VALUE
  #undef NXRT_TREE_REAL_WORDS
  #undef NXRT_TREE_RAW_SCORE
  #undef NXRT_TREE_REAL
  #undef NXRT_TREE_FEATURE
  #undef NXRT_TREE_MAG_HI
  #undef NXRT_TREE_LOW
  #undef NXRT_TREE_NAN
  #undef NXRT_TREE_BOTH_ZERO
  #undef NXRT_TREE_BITS_LESS
  #undef NXRT_TREE_EQUAL
  #undef NXRT_TREE_LESS
  #undef NXRT_TREE_LEQ
  #undef NXRT_TREE_INITIAL
  #undef NXRT_TREE_ADD
}}
"#,
    )
}
