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
