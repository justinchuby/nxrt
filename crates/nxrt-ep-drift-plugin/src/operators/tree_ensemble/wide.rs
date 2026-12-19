use nxrt_ep_ops::tree_ensemble::PostTransform;
use nxrt_ep_ops::tree_ensemble::device::TRAVERSAL;

use crate::region::word_cast_shader::{ADD_BINARY64, F32_BITS_TO_F64_WORDS, F64_WORDS_TO_F32_BITS};
use crate::score_shader::wide::{PREDICATE_CLEANUP, PREDICATES};

pub(super) fn average_macro() -> String {
    let body = format!(
        r#"{{
      uint float_bits = ucl::Reinterpret<float, uint>(acc);
      {F32_BITS_TO_F64_WORDS}
      int4 a_words = b_words;
      b_words.x = ucl::Reinterpret<uint, int>(NXRT_TREE_WORD((entry) + 1u));
      b_words.y = ucl::Reinterpret<uint, int>(NXRT_TREE_WORD((entry) + 2u));
      {ADD_BINARY64}
      {{
        {F64_WORDS_TO_F32_BITS}
        (acc) = ucl::Reinterpret<uint, float>(narrowed);
      }}
    }}"#
    );
    format!(
        "#define NXRT_TREE_LEAF_WORDS 2u\n#define NXRT_TREE_AVERAGE(acc, entry) {}",
        body.lines().collect::<Vec<_>>().join(" \\\n")
    )
}

pub(super) fn shader(
    [gx, gy, _]: [i32; 3],
    output_words: i32,
    features: u64,
    targets: u64,
    transform: PostTransform,
) -> String {
    let add = ADD_BINARY64.lines().collect::<Vec<_>>().join(" \\\n");
    let transform = match transform {
        PostTransform::Logistic => crate::score_shader::wide::logistic_in_place("result"),
        PostTransform::Probit => crate::score_shader::wide::probit_in_place("result"),
        _ => String::new(),
    };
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
  {PREDICATES}
  #define NXRT_TREE_NAN(a) NXRT_F64_NAN(a)
  #define NXRT_TREE_EQUAL(a, b) NXRT_F64_EQUAL(a, b)
  #define NXRT_TREE_LESS(a, b) NXRT_F64_LESS(a, b)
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
    {transform}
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
  #undef NXRT_TREE_NAN
  #undef NXRT_TREE_EQUAL
  #undef NXRT_TREE_LESS
  #undef NXRT_TREE_LEQ
  #undef NXRT_TREE_INITIAL
  #undef NXRT_TREE_ADD
  {PREDICATE_CLEANUP}
}}
"#,
    )
}
