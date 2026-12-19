//! Portable contracts and Host execution for ai.onnx.ml OneHotEncoder.

use std::collections::HashMap;

use nxrt_ep_api::tensor::host::{to_dense_bytes, write_dense_bytes};
use nxrt_ep_api::{
    EpError, HostKernelData, HostKernelInput, HostKernelOutput, Kernel, KernelFactory, Result,
    TensorMut, TensorView,
};
use nxrt_ir::{Attribute, DataType, Node, Shape, checked_expected_bytes, checked_numel};

pub mod device;

pub const DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float64,
    DataType::Int32,
    DataType::Int64,
    DataType::String,
];

pub enum Categories<'a> {
    Numeric(&'a [i64]),
    Strings(&'a [Vec<u8>]),
}

pub struct OneHotSpec<'a> {
    pub categories: Categories<'a>,
    pub allow_unknown: bool,
}

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("OneHotEncoder: {reason}"))
}

pub fn check_device_unknown_category(found: bool) -> Result<()> {
    if found {
        return Err(invalid(
            "unknown category with zeros=0; add it to cats_int64s or set zeros=1",
        ));
    }
    Ok(())
}

impl<'a> OneHotSpec<'a> {
    pub fn parse(node: &'a Node) -> Result<Self> {
        if !matches!(node.inputs(), [Some(_)]) || !matches!(node.outputs(), [Some(_)]) {
            return Err(invalid("bind one input and one output"));
        }
        if let Some(name) = node
            .attributes
            .keys()
            .find(|name| !matches!(name.as_str(), "cats_int64s" | "cats_strings" | "zeros"))
        {
            return Err(invalid(format_args!("remove unknown attribute {name:?}")));
        }
        let categories = match (node.attr("cats_int64s"), node.attr("cats_strings")) {
            (Some(Attribute::Ints(values)), None) if !values.is_empty() => {
                Categories::Numeric(values)
            }
            (None, Some(Attribute::Strings(values))) if !values.is_empty() => {
                if values
                    .iter()
                    .any(|value| std::str::from_utf8(value).is_err())
                {
                    return Err(invalid("encode cats_strings as UTF-8"));
                }
                Categories::Strings(values)
            }
            _ => {
                return Err(invalid(
                    "supply exactly one nonempty cats_int64s or cats_strings list",
                ));
            }
        };
        let allow_unknown = match node.attr("zeros") {
            None | Some(Attribute::Int(1)) => true,
            Some(Attribute::Int(0)) => false,
            _ => return Err(invalid("set the integer attribute zeros to 0 or 1")),
        };
        Ok(Self {
            categories,
            allow_unknown,
        })
    }

    fn validate_input(&self, dtypes: &[DataType]) -> Result<()> {
        match (&self.categories, dtypes) {
            (Categories::Strings(_), [DataType::String])
            | (
                Categories::Numeric(_),
                [DataType::Float32 | DataType::Float64 | DataType::Int32 | DataType::Int64],
            ) => Ok(()),
            (Categories::Strings(_), _) => Err(invalid(format_args!(
                "cats_strings requires one String input, got {dtypes:?}"
            ))),
            (Categories::Numeric(_), _) => Err(invalid(format_args!(
                "cats_int64s requires one Float32, Float64, Int32, or Int64 input, got {dtypes:?}"
            ))),
        }
    }
}

pub struct OneHotEncoderFactory;

impl KernelFactory for OneHotEncoderFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        _: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        OneHotSpec::parse(node)
            .and_then(|spec| spec.validate_input(dtypes))
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let spec = OneHotSpec::parse(node)?;
        let (width, lookup) = match spec.categories {
            Categories::Numeric(values) => (
                values.len(),
                Lookup::Numeric(values.iter().enumerate().map(|(i, &v)| (v, i)).collect()),
            ),
            Categories::Strings(values) => (
                values.len(),
                Lookup::Strings(
                    values
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (v.clone(), i))
                        .collect(),
                ),
            ),
        };
        Ok(Box::new(OneHotEncoder {
            width,
            lookup,
            allow_unknown: spec.allow_unknown,
        }))
    }
}

enum Lookup {
    Numeric(HashMap<i64, usize>),
    Strings(HashMap<Vec<u8>, usize>),
}

struct OneHotEncoder {
    width: usize,
    lookup: Lookup,
    allow_unknown: bool,
}

fn truncated_key(value: f64) -> Option<i64> {
    const LOWER: f64 = i64::MIN as f64;
    // The Float64 representation of INT64_MAX rounds up to the exclusive bound.
    if (LOWER..-LOWER).contains(&value) {
        Some(value as i64)
    } else {
        None
    }
}

impl OneHotEncoder {
    fn encode(
        &self,
        count: usize,
        columns: impl Iterator<Item = Option<usize>>,
    ) -> Result<Vec<u8>> {
        let width_bytes = DataType::Float32.byte_size();
        let bytes = checked_expected_bytes(DataType::Float32, &[count, self.width])
            .ok_or_else(|| invalid("output size overflow; reduce input elements or categories"))?;
        let mut output = Vec::new();
        output.try_reserve_exact(bytes).map_err(|error| {
            invalid(format_args!(
                "cannot reserve {bytes} output bytes; reduce input elements or categories: {error}"
            ))
        })?;
        output.resize(bytes, 0);
        for (index, column) in columns.enumerate() {
            if let Some(column) = column {
                let start = (index * self.width + column) * width_bytes;
                output[start..start + width_bytes].copy_from_slice(&1.0f32.to_le_bytes());
            } else if !self.allow_unknown {
                return Err(invalid(format_args!(
                    "unknown category at flattened input index {index}; add it to the category list or set zeros=1"
                )));
            }
        }
        Ok(output)
    }
}

impl Kernel for OneHotEncoder {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output], Lookup::Numeric(lookup)) = (inputs, outputs, &self.lookup) else {
            return Err(invalid(
                "bind one numeric input and one Float32 output, or use managed Host strings",
            ));
        };
        if input.is_absent()
            || output.is_absent()
            || output.dtype != DataType::Float32
            || output.shape.split_last() != Some((&self.width, input.shape))
        {
            return Err(invalid(
                "bind a Float32 output shaped as the input plus the category count",
            ));
        }
        let key: fn(&[u8]) -> Option<i64> = match input.dtype {
            DataType::Int64 => |v| Some(i64::from_le_bytes(v.try_into().expect("8 byte chunk"))),
            DataType::Int32 => {
                |v| Some(i32::from_le_bytes(v.try_into().expect("4 byte chunk")).into())
            }
            DataType::Float64 => {
                |v| truncated_key(f64::from_le_bytes(v.try_into().expect("8 byte chunk")))
            }
            DataType::Float32 => {
                |v| truncated_key(f32::from_le_bytes(v.try_into().expect("4 byte chunk")).into())
            }
            dtype => {
                return Err(invalid(format_args!(
                    "replace {dtype:?} with a supported numeric input dtype"
                )));
            }
        };
        let data = to_dense_bytes(input)?;
        let keys = data.chunks_exact(input.dtype.byte_size());
        let encoded = self.encode(
            keys.len(),
            keys.map(|v| key(v).and_then(|k| lookup.get(&k).copied())),
        )?;
        write_dense_bytes(output, &encoded)
    }

    fn execute_managed_host(
        &self,
        inputs: &[HostKernelInput<'_>],
    ) -> Result<Vec<HostKernelOutput>> {
        let ([HostKernelInput::Strings(input)], Lookup::Strings(lookup)) = (inputs, &self.lookup)
        else {
            return Err(invalid("bind one managed String input with cats_strings"));
        };
        if checked_numel(input.shape) != Some(input.values.len()) {
            return Err(invalid("String input length must match its shape"));
        }
        let mut shape = input.shape.to_vec();
        shape.push(self.width);
        let bytes = self.encode(
            input.values.len(),
            input
                .values
                .iter()
                .map(|v| lookup.get(v.as_bytes()).copied()),
        )?;
        Ok(vec![HostKernelOutput {
            shape,
            data: HostKernelData::Raw {
                dtype: DataType::Float32,
                bytes,
            },
        }])
    }
}
