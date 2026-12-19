//! Sorted numeric dictionaries shared by LabelEncoder and OneHotEncoder.

use nxrt_ep_api::{EpError, Result};

use super::region::builder::{Builder, Value};

pub(super) enum KeyMode {
    Raw,
    CanonicalFloat,
    CanonicalDouble,
    SignExtend,
    TruncateFloat,
    TruncateDouble,
}

pub(super) fn emit(
    builder: &mut Builder<'_>,
    input: Value,
    value_words: i32,
    mode: KeyMode,
    rows: &[[i32; 4]],
) -> Result<Value> {
    let table_rows = i32::try_from(rows.len())
        .ok()
        .filter(|&len| (1..=i32::MAX / 4).contains(&len))
        .ok_or_else(|| {
            EpError::KernelFailed(
                "ML Drift dictionary must have a GPU-indexable size and a default row".into(),
            )
        })?;
    let dictionary = builder.word_constant([1, 1, table_rows, 4], rows.as_flattened())?;
    let [_, _, elements, key_words] = input.shape();
    let key_policy: &[&str] = match mode {
        KeyMode::Raw => &[],
        KeyMode::CanonicalFloat => &[CANONICAL_FLOAT],
        KeyMode::CanonicalDouble => &[CANONICAL_DOUBLE],
        KeyMode::SignExtend => &[SIGN_EXTEND],
        KeyMode::TruncateFloat => &[FLOAT_FIELDS, TRUNCATE_CHECK, FLOAT_SHIFT, TRUNCATE_SIGN],
        KeyMode::TruncateDouble => &[DOUBLE_FIELDS, TRUNCATE_CHECK, DOUBLE_SHIFT, TRUNCATE_SIGN],
    };
    let source = [START]
        .into_iter()
        .chain(key_policy.iter().copied())
        .chain([SEARCH])
        .collect::<String>()
        .replace("KEY_WORDS", &key_words.to_string())
        .replace("ENTRY_COUNT", &(table_rows - 1).to_string());
    builder.named_word_shader(
        [(c"source", input), (c"dictionary", dictionary)],
        [1, 1, elements, value_words],
        None,
        &source,
    )
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.output.Width()) return;
  int4 input_words = args.source.Read(x, 0, 0, 0);
  uint key_low = ucl::Reinterpret<int, uint>(input_words.x);
  uint key_high = KEY_WORDS == 2 ? ucl::Reinterpret<int, uint>(input_words.y) : 0u;
"#;

const CANONICAL_FLOAT: &str = r#"
  uint mag = key_low & 0x7fffffffu;
  if (mag == 0u) key_low = 0u;
  if (mag > 0x7f800000u) key_low = 0x7fc00000u;
"#;

const CANONICAL_DOUBLE: &str = r#"
  uint mag = key_high & 0x7fffffffu;
  if (mag == 0u && key_low == 0u) key_high = 0u;
  if (mag > 0x7ff00000u || (mag == 0x7ff00000u && key_low != 0u)) {
    key_high = 0x7ff80000u;
    key_low = 0u;
  }
"#;

const SIGN_EXTEND: &str = r#"
  key_high = input_words.x < 0 ? 0xffffffffu : 0u;
"#;

const FLOAT_FIELDS: &str = r#"
  uint bits = key_low;
  uint fraction_low = bits & 0x007fffffu;
  uint fraction_high = 0u;
  int exponent = ucl::Reinterpret<uint, int>((bits >> 23u) & 255u) - 127;
  bool negative = (bits >> 31u) != 0u;
"#;

const DOUBLE_FIELDS: &str = r#"
  uint fraction_low = key_low;
  uint fraction_high = key_high & 0x000fffffu;
  int exponent = ucl::Reinterpret<uint, int>((key_high >> 20u) & 2047u) - 1023;
  bool negative = (key_high >> 31u) != 0u;
"#;

const TRUNCATE_CHECK: &str = r#"
  if (exponent > 63 || (exponent == 63 && (!negative || (fraction_low | fraction_high) != 0u))) {
    int4 fallback = args.dictionary.Read(ENTRY_COUNT, 0, 0, 0);
    int4 missing = ucl::Init<int4>(0);
    missing.x = fallback.z;
    missing.y = fallback.w;
    args.output.Write(missing, x, 0, 0);
    return;
  }
  key_low = 0u;
  key_high = 0u;
"#;

const FLOAT_SHIFT: &str = r#"
  if (exponent >= 0) {
    uint significand = fraction_low | 0x00800000u;
    if (exponent <= 23) {
      key_low = significand >> ucl::Reinterpret<int, uint>(23 - exponent);
    } else if (exponent < 55) {
      uint shift = ucl::Reinterpret<int, uint>(exponent - 23);
      key_low = significand << shift;
      key_high = significand >> (32u - shift);
    } else {
      key_high = significand << ucl::Reinterpret<int, uint>(exponent - 55);
    }
  }
"#;

const DOUBLE_SHIFT: &str = r#"
  if (exponent >= 0) {
    uint high = fraction_high | 0x00100000u;
    if (exponent < 21) {
      key_low = high >> ucl::Reinterpret<int, uint>(20 - exponent);
    } else if (exponent < 52) {
      uint shift = ucl::Reinterpret<int, uint>(52 - exponent);
      key_low = (fraction_low >> shift) | (high << (32u - shift));
      key_high = high >> shift;
    } else if (exponent == 52) {
      key_low = fraction_low;
      key_high = high;
    } else {
      uint shift = ucl::Reinterpret<int, uint>(exponent - 52);
      key_low = fraction_low << shift;
      key_high = (high << shift) | (fraction_low >> (32u - shift));
    }
  }
"#;

const TRUNCATE_SIGN: &str = r#"
  if (negative) {
    key_low = 0u - key_low;
    key_high = ~key_high;
    if (key_low == 0u) key_high += 1u;
  }
"#;

const SEARCH: &str = r#"
  int left = 0;
  int right = ENTRY_COUNT;
  while (left < right) {
    int middle = left + (right - left) / 2;
    int4 row = args.dictionary.Read(middle, 0, 0, 0);
    uint low_word = ucl::Reinterpret<int, uint>(row.x);
    uint high_word = ucl::Reinterpret<int, uint>(row.y);
    if (high_word < key_high || (high_word == key_high && low_word < key_low)) {
      left = middle + 1;
    } else {
      right = middle;
    }
  }
  int4 pair = args.dictionary.Read(left, 0, 0, 0);
  if (left < ENTRY_COUNT &&
      (ucl::Reinterpret<int, uint>(pair.x) != key_low ||
       ucl::Reinterpret<int, uint>(pair.y) != key_high)) {
    pair = args.dictionary.Read(ENTRY_COUNT, 0, 0, 0);
  }
  int4 result = ucl::Init<int4>(0);
  result.x = pair.z;
  result.y = pair.w;
  args.output.Write(result, x, 0, 0);
}
"#;
