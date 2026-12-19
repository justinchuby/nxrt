//! Shared numeric OneHotEncoder attributes and device launch contracts.

use std::collections::BTreeMap;

use nxrt_ep_api::{Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Node};

use super::{Categories, OneHotSpec, invalid};

pub const DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float64,
    DataType::Int32,
    DataType::Int64,
];

pub const SOURCE: &str = concat!(
    "#define NXRT_LOOKUP_DEVICE __device__\n",
    include_str!("../numeric_label_lookup.h"),
    include_str!("numeric_key.h"),
    include_str!("dispatch.h"),
);

pub fn matches(node: &Node) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == "OneHotEncoder"
}

pub struct NumericSpec<'a> {
    categories: &'a [i64],
    reject_unknown: bool,
}

impl<'a> NumericSpec<'a> {
    pub fn parse(node: &'a Node, opset: u64) -> Result<Self> {
        if !matches(node) || !node.overload.is_empty() || !(1..=5).contains(&opset) {
            return Err(invalid(format_args!(
                "use the standard ML OneHotEncoder schema under ML import 1 through 5, got {opset}"
            )));
        }
        let spec = OneHotSpec::parse(node)?;
        let Categories::Numeric(categories) = spec.categories else {
            return Err(invalid(
                "device execution requires numeric cats_int64s categories",
            ));
        };
        Ok(Self {
            categories,
            reject_unknown: !spec.allow_unknown,
        })
    }

    pub fn validate_dtype(dtypes: &[DataType]) -> Result<()> {
        if !matches!(dtypes, [dtype] if DTYPES.contains(dtype)) {
            return Err(invalid(format_args!(
                "device lookup needs one Float32, Float64, Int32, or Int64 input, got {dtypes:?}"
            )));
        }
        Ok(())
    }

    pub fn width(&self) -> u64 {
        self.categories.len() as u64
    }

    pub fn requires_status(&self) -> bool {
        self.reject_unknown
    }

    /// One column per key, keeping the last duplicate and sorting by unsigned key bits.
    pub fn winning_columns(&self) -> impl ExactSizeIterator<Item = (i64, usize)> + use<> {
        let rows: BTreeMap<_, _> = self
            .categories
            .iter()
            .enumerate()
            .map(|(index, &key)| (key as u64, index))
            .collect();
        rows.into_iter().map(|(key, index)| (key as i64, index))
    }

    pub fn dictionary(&self) -> (u64, Vec<u8>) {
        let rows = self.winning_columns();
        let entries = rows.len() as u64;
        let bytes = rows
            .map(|(key, column)| (key as u64, column as u64))
            .chain(std::iter::once((0, u64::MAX)))
            .flat_map(|(key, column)| key.to_le_bytes().into_iter().chain(column.to_le_bytes()))
            .collect();
        (entries, bytes)
    }
}

/// Inclusive Float64 bounds for values that truncate toward zero to `key`.
/// Keys between representable values can be unreachable.
pub fn float64_truncation_bounds(key: i64) -> Option<(f64, f64)> {
    let key = i128::from(key);
    let lower = if key > 0 { key } else { key - 1 };
    let upper = if key < 0 { key } else { key + 1 };
    let mut lo = lower as f64;
    let mut hi = upper as f64;
    // Compare the rounded endpoints back in the integer domain. Casting both
    // sides to float would lose unreachable keys and the exclusive +2^63 bound.
    let rounded_lo = lo as i128;
    let rounded_hi = hi as i128;
    if rounded_lo < lower || (rounded_lo == lower && key <= 0) {
        lo = lo.next_up();
    }
    if rounded_hi > upper || (rounded_hi == upper && key >= 0) {
        hi = hi.next_down();
    }
    (lo <= hi).then_some((lo, hi))
}

/// Inclusive Float32 bounds for values that truncate toward zero to `key`.
pub fn float32_truncation_bounds(key: i64) -> Option<(f32, f32)> {
    let (lo64, hi64) = float64_truncation_bounds(key)?;
    let mut lo = lo64 as f32;
    let mut hi = hi64 as f32;
    // Float32 is a subset of Float64, so round the exact interval inward.
    if f64::from(lo) < lo64 {
        lo = lo.next_up();
    }
    if f64::from(hi) > hi64 {
        hi = hi.next_down();
    }
    (lo <= hi).then_some((lo, hi))
}

pub fn validate_device_io(
    input: &TensorView<'_>,
    output: &mut TensorMut<'_>,
    device: DeviceId,
    width: u64,
) -> Result<u64> {
    NumericSpec::validate_dtype(&[input.dtype])?;
    if !matches!(output.shape.split_last(), Some((&columns, shape)) if columns as u64 == width && shape == input.shape)
    {
        return Err(invalid(format_args!(
            "bind output shaped as the input {:?} plus {width} category columns, got {:?}",
            input.shape, output.shape
        )));
    }
    crate::dense_device::validate_bindings(
        "OneHotEncoder",
        input,
        output,
        device,
        input.dtype,
        DataType::Float32,
    )
    .map(|elements| elements as u64)
}

pub fn launch_geometry(elements: u64, width: u64) -> (u32, u32) {
    (
        elements.min(65_535) as u32,
        width.clamp(32, 256).next_power_of_two() as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId, ValueId};

    #[test]
    fn float32_truncation_intervals_match_host_keys_at_representable_boundaries() {
        let boundary = -(i64::MIN as f32);
        for key in [
            i64::MIN,
            i64::MIN + 1,
            -(1 << 24) - 1,
            -(1 << 24),
            -2,
            -1,
            0,
            1,
            2,
            (1 << 24) - 1,
            1 << 24,
            (1 << 24) + 1,
            boundary.next_down() as i64,
            i64::MAX,
        ] {
            let bounds = float32_truncation_bounds(key);
            let mut candidates = vec![
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                0.0,
                -0.0,
                boundary,
                -boundary,
            ];
            for center in [
                key as f32,
                (i128::from(key) - 1) as f32,
                (i128::from(key) + 1) as f32,
            ] {
                candidates.extend([center.next_down(), center, center.next_up()]);
            }
            if let Some((lo, hi)) = bounds {
                candidates.extend([lo.next_down(), lo, hi, hi.next_up()]);
            }
            for value in candidates {
                assert_eq!(
                    bounds.is_some_and(|(lo, hi)| (lo..=hi).contains(&value)),
                    super::super::truncated_key(f64::from(value)) == Some(key),
                    "{value:?}, key {key}, bounds {bounds:?}"
                );
            }
        }
    }

    #[test]
    fn float64_truncation_intervals_match_host_keys_at_representable_boundaries() {
        let edge = -(i64::MIN as f64);
        for key in [
            i64::MIN,
            i64::MIN + 1,
            -(1 << 53) - 1,
            -(1 << 53),
            -1,
            0,
            1,
            (1 << 53) - 1,
            1 << 53,
            (1 << 53) + 1,
            edge.next_down() as i64,
            i64::MAX,
        ] {
            let bounds = float64_truncation_bounds(key);
            let centers = [
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                0.0,
                -0.0,
                edge,
                -edge,
                (i128::from(key) - 1) as f64,
                key as f64,
                (i128::from(key) + 1) as f64,
            ];
            for value in centers
                .into_iter()
                .flat_map(|x| [x.next_down(), x, x.next_up()])
            {
                assert_eq!(
                    bounds.is_some_and(|(lo, hi)| (lo..=hi).contains(&value)),
                    super::super::truncated_key(value) == Some(key),
                    "{value:?}, key {key}, bounds {bounds:?}"
                );
            }
        }
    }

    #[test]
    fn numeric_device_spec_keeps_original_columns_and_requests_strict_status() {
        let mut node = Node::new(
            NodeId(0),
            "OneHotEncoder",
            vec![Some(ValueId(0))],
            vec![ValueId(1)],
        );
        node.set_domain("ai.onnx.ml");
        node.attributes.insert(
            "cats_int64s".into(),
            Attribute::Ints(vec![i64::MIN, 7, -1, 7]),
        );
        let spec = NumericSpec::parse(&node, 5).unwrap();
        let (entries, bytes) = spec.dictionary();
        assert!(!spec.requires_status());
        assert_eq!(spec.width(), 4);
        assert_eq!(entries, 3);
        let words = bytes
            .chunks_exact(8)
            .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(words, [7, 3, i64::MIN as u64, 0, u64::MAX, 2, 0, u64::MAX]);
        node.attributes.insert("zeros".into(), Attribute::Int(0));
        assert!(NumericSpec::parse(&node, 5).unwrap().requires_status());
    }
}
