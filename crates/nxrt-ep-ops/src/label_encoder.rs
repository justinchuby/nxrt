//! Portable Host lookups for ONNX ML LabelEncoder and CategoryMapper.

use std::collections::HashMap;

use nxrt_ep_api::tensor::host::{to_dense_bytes, write_dense_bytes};
use nxrt_ep_api::{
    EpError, HostKernelData, HostKernelInput, HostKernelOutput, Kernel, KernelFactory, Result,
    TensorMut, TensorView,
};
use nxrt_ir::{Attribute, DataType, DeviceId, Node, TensorData};

const OP: &str = "LabelEncoder";
/// Scalar lookup source for device compilers. Define `NXRT_LOOKUP_DEVICE` to
/// the device's function qualifier before compiling; no launch is included.
pub const NUMERIC_LOOKUP_SOURCE: &str = include_str!("numeric_label_lookup.h");
pub const DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float64,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::String,
];

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{OP}: {detail}"))
}

enum Values {
    Strings(Vec<String>),
    Numeric(Vec<u8>),
}

struct Table {
    key_dtype: DataType,
    output_dtype: DataType,
    keys: HashMap<Vec<u8>, usize>,
    values: Values,
    default_index: usize,
    bitwise: bool,
}

/// Exact-bit numeric lookup rows for device backends. Keys are sorted as
/// unsigned integers; the fallback value is not part of the sorted rows.
pub struct NumericTable {
    pub key_dtype: DataType,
    pub output_dtype: DataType,
    pub canonical_float: bool,
    pub rows: Vec<(u64, u64)>,
    pub fallback: u64,
}

impl NumericTable {
    /// Encode sorted 64-bit key/value pairs followed by the default row.
    pub fn word_table_bytes(&self) -> Vec<u8> {
        self.rows
            .iter()
            .copied()
            .chain(std::iter::once((0, self.fallback)))
            .flat_map(|(key, value)| key.to_le_bytes().into_iter().chain(value.to_le_bytes()))
            .collect()
    }

    /// Parse the same attributes as the portable Host kernel.
    pub fn parse(node: &Node, opset: u64) -> Result<Self> {
        let parsed = Table::parse(node, opset)?;
        let Values::Numeric(values) = parsed.values else {
            return Err(invalid("device lookup requires numeric values"));
        };
        if parsed.key_dtype == DataType::String {
            return Err(invalid("device lookup requires numeric keys"));
        }
        let bits = |bytes: &[u8]| {
            let mut word = [0; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            u64::from_le_bytes(word)
        };
        let value = |index| {
            let width = parsed.output_dtype.byte_size();
            bits(&values[index * width..(index + 1) * width])
        };
        let mut rows = parsed
            .keys
            .iter()
            .map(|(key, &index)| (bits(key), value(index)))
            .collect::<Vec<_>>();
        rows.sort_unstable_by_key(|row| row.0);
        Ok(Self {
            key_dtype: parsed.key_dtype,
            output_dtype: parsed.output_dtype,
            canonical_float: !parsed.bitwise && parsed.key_dtype.is_float(),
            rows,
            fallback: value(parsed.default_index),
        })
    }
}

/// Validate the input/output contract of the shared numeric device routine.
pub fn validate_device_io(
    input: &TensorView<'_>,
    output: &mut TensorMut<'_>,
    device: DeviceId,
    key_dtype: DataType,
    value_dtype: DataType,
) -> Result<usize> {
    crate::dense_device::validate_unary(
        "LabelEncoder",
        input,
        output,
        device,
        key_dtype,
        value_dtype,
    )
}

fn read_table(node: &Node, attrs: [&str; 4], opset: u64) -> Result<TensorData> {
    let mut present = attrs
        .into_iter()
        .filter_map(|name| node.attr(name).map(|a| (name, a)));
    let Some((name, attr)) = present.next() else {
        return Err(invalid(format_args!("supply exactly one of {attrs:?}")));
    };
    if present.next().is_some() {
        return Err(invalid(format_args!("supply exactly one of {attrs:?}")));
    }
    let tensor = match (name, attr) {
        (name, Attribute::Floats(v)) if name == attrs[0] => TensorData::from_raw(
            DataType::Float32,
            vec![v.len()],
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ),
        (name, Attribute::Ints(v)) if name == attrs[1] => TensorData::from_raw(
            DataType::Int64,
            vec![v.len()],
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ),
        (name, Attribute::Strings(v)) if name == attrs[2] => TensorData {
            strings: v.clone().into(),
            ..TensorData::from_raw(DataType::String, vec![v.len()], vec![])
        },
        (name, Attribute::Tensor(t)) if name == attrs[3] && opset >= 4 => t.clone(),
        _ => {
            return Err(invalid(format_args!(
                "attribute {name} has the wrong type or requires opset 4"
            )));
        }
    };
    validate_tensor(name, &tensor)?;
    Ok(tensor)
}

fn validate_tensor(name: &str, tensor: &TensorData) -> Result<()> {
    let [len] = tensor.dims.as_slice() else {
        return Err(invalid(format_args!("{name} must be a rank-one tensor")));
    };
    if !DTYPES.contains(&tensor.dtype) {
        return Err(invalid(format_args!(
            "{name} has unsupported dtype {:?}; use a LabelEncoder schema type",
            tensor.dtype
        )));
    }
    let valid = if tensor.dtype == DataType::String {
        tensor.data.is_empty() && tensor.strings.len() == *len
    } else {
        tensor.strings.is_empty()
            && len.checked_mul(tensor.dtype.byte_size()) == Some(tensor.data.len())
    };
    if !valid {
        return Err(invalid(format_args!(
            "{name} payload length does not match its shape and dtype"
        )));
    }
    Ok(())
}

fn default_value(node: &Node, dtype: DataType, opset: u64) -> Result<TensorData> {
    let attribute = match dtype {
        DataType::String => "default_string",
        DataType::Int64 => "default_int64",
        DataType::Float32 => "default_float",
        _ => "default_tensor",
    };
    if let Some(tensor) = node.attr("default_tensor") {
        let Attribute::Tensor(tensor) = tensor else {
            return Err(invalid("default_tensor must be a tensor"));
        };
        if opset < 4
            || tensor.dims != [1]
            || tensor.dtype != dtype
            || (attribute != "default_tensor" && node.attr(attribute).is_some())
        {
            return Err(invalid(
                "default_tensor requires opset 4 and must be the sole default, with shape [1] and the values dtype",
            ));
        }
        validate_tensor("default_tensor", tensor)?;
        return Ok(tensor.clone());
    }
    let attr = node.attr(attribute);
    let bytes = match (dtype, attr) {
        (DataType::Float32, Some(Attribute::Float(value))) => value.to_le_bytes().to_vec(),
        (DataType::Float32, None) => (-0.0f32).to_le_bytes().to_vec(),
        (DataType::Float64, None) => (-0.0f64).to_le_bytes().to_vec(),
        (DataType::Int64, Some(Attribute::Int(value))) => value.to_le_bytes().to_vec(),
        (DataType::Int64, None) => (-1i64).to_le_bytes().to_vec(),
        (DataType::Int32, None) => (-1i32).to_le_bytes().to_vec(),
        (DataType::Int16, None) => (-1i16).to_le_bytes().to_vec(),
        (DataType::String, default) => {
            let value = match default {
                Some(Attribute::String(value)) => value.clone(),
                None => b"_Unused".to_vec(),
                _ => return Err(invalid("default_string must be STRING")),
            };
            return Ok(TensorData {
                strings: vec![value].into(),
                ..TensorData::from_raw(dtype, vec![1], vec![])
            });
        }
        _ => {
            return Err(invalid(format_args!(
                "{attribute} does not match {dtype:?} values"
            )));
        }
    };
    Ok(TensorData::from_raw(dtype, vec![1], bytes))
}

fn key_bytes(dtype: DataType, bitwise: bool, bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    if !bitwise {
        if dtype == DataType::Float32 {
            let f = f32::from_le_bytes(bytes.try_into().expect("validated Float32 width"));
            if f == 0.0 || f.is_nan() {
                return (if f.is_nan() { f32::NAN } else { 0.0 })
                    .to_le_bytes()
                    .to_vec()
                    .into();
            }
        }
        if dtype == DataType::Float64 {
            let f = f64::from_le_bytes(bytes.try_into().expect("validated Float64 width"));
            if f == 0.0 || f.is_nan() {
                return (if f.is_nan() { f64::NAN } else { 0.0 })
                    .to_le_bytes()
                    .to_vec()
                    .into();
            }
        }
    }
    bytes.into()
}

impl Table {
    fn parse(node: &Node, opset: u64) -> Result<Self> {
        if opset == 1 {
            let table = nxrt_ir::label_encoder::LegacyTable::parse(node).map_err(invalid)?;
            let mut explicit = node.clone();
            table.install(&mut explicit.attributes);
            return Self::parse(&explicit, 2);
        }
        if !matches!(node.inputs(), [Some(_)]) || !matches!(node.outputs(), [Some(_)]) {
            return Err(invalid("expected one tensor input and one tensor output"));
        }
        let keys = read_table(
            node,
            ["keys_floats", "keys_int64s", "keys_strings", "keys_tensor"],
            opset,
        )?;
        let values = read_table(
            node,
            [
                "values_floats",
                "values_int64s",
                "values_strings",
                "values_tensor",
            ],
            opset,
        )?;
        let default = default_value(node, values.dtype, opset)?;
        Self::from_tensors(&keys, &values, &default, opset < 4)
    }

    fn from_tensors(
        keys: &TensorData,
        values: &TensorData,
        default: &TensorData,
        bitwise: bool,
    ) -> Result<Self> {
        let count = keys.dims[0];
        if count != values.dims[0] {
            return Err(invalid(
                "keys and values must have the same number of entries",
            ));
        }
        let keys_iter: Box<dyn Iterator<Item = &[u8]>> = if keys.dtype == DataType::String {
            Box::new(keys.strings.iter().map(Vec::as_slice))
        } else {
            Box::new(keys.data.as_slice().chunks_exact(keys.dtype.byte_size()))
        };
        let map = keys_iter
            .enumerate()
            .map(|(i, key)| (key_bytes(keys.dtype, bitwise, key).into_owned(), i))
            .collect();
        let table = if values.dtype == DataType::String {
            Values::Strings(
                values
                    .strings
                    .iter()
                    .chain(default.strings.iter())
                    .map(|v| {
                        String::from_utf8(v.clone())
                            .map_err(|_| invalid("STRING values and default must be UTF-8"))
                    })
                    .collect::<Result<_>>()?,
            )
        } else {
            let mut bytes = values.data.as_slice().to_vec();
            bytes.extend_from_slice(default.data.as_slice());
            Values::Numeric(bytes)
        };
        Ok(Self {
            key_dtype: keys.dtype,
            output_dtype: values.dtype,
            keys: map,
            values: table,
            default_index: count,
            bitwise,
        })
    }

    fn lookup(&self, key: &[u8]) -> usize {
        let key = key_bytes(self.key_dtype, self.bitwise, key);
        self.keys
            .get(key.as_ref())
            .copied()
            .unwrap_or(self.default_index)
    }

    fn numeric_output(&self, keys: impl Iterator<Item = usize>, bytes: &[u8]) -> Vec<u8> {
        let width = self.output_dtype.byte_size();
        keys.flat_map(|index| bytes[index * width..(index + 1) * width].iter().copied())
            .collect()
    }
}

pub struct LabelEncoderFactory;

impl KernelFactory for LabelEncoderFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        _: &[nxrt_ir::Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        match Table::parse(node, opset) {
            Ok(table)
                if dtypes.first().is_some_and(|dtype| {
                    *dtype != DataType::Undefined && *dtype != table.key_dtype
                }) =>
            {
                Some(format!(
                    "{OP}: input dtype must match the key table ({:?})",
                    table.key_dtype
                ))
            }
            Ok(_) => None,
            Err(error) => Some(error.to_string()),
        }
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Table::parse(
            node,
            node.local_opset().unwrap_or(4),
        )?))
    }
}

impl Kernel for Table {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output], Values::Numeric(table)) = (inputs, outputs, &self.values) else {
            return Err(invalid(
                "raw execution requires one numeric input and one numeric output",
            ));
        };
        if self.key_dtype == DataType::String
            || input.dtype != self.key_dtype
            || output.dtype != self.output_dtype
            || output.shape != input.shape
        {
            return Err(invalid(
                "tensor types must match the lookup tables, and output shape must match input",
            ));
        }
        let source = to_dense_bytes(input)?;
        let keys = source
            .chunks_exact(self.key_dtype.byte_size())
            .map(|bytes| self.lookup(bytes));
        write_dense_bytes(output, &self.numeric_output(keys, table))
    }

    fn execute_managed_host(
        &self,
        inputs: &[HostKernelInput<'_>],
    ) -> Result<Vec<HostKernelOutput>> {
        let (shape, mut keys): (&[usize], Box<dyn Iterator<Item = &[u8]>>) = match inputs {
            [HostKernelInput::Strings(input)]
                if self.key_dtype == DataType::String
                    && nxrt_ir::checked_numel(input.shape) == Some(input.values.len()) =>
            {
                (
                    input.shape,
                    Box::new(input.values.iter().map(|key| key.as_bytes())),
                )
            }
            [
                HostKernelInput::Raw {
                    dtype,
                    shape,
                    bytes,
                },
            ] if *dtype == self.key_dtype
                && dtype.byte_size() != 0
                && nxrt_ir::checked_expected_bytes(*dtype, shape) == Some(bytes.len()) =>
            {
                (shape, Box::new(bytes.chunks_exact(dtype.byte_size())))
            }
            _ => {
                return Err(invalid(
                    "supply one tensor matching the key dtype and declared shape",
                ));
            }
        };
        let indices = keys.by_ref().map(|key| self.lookup(key));
        let data = match &self.values {
            Values::Strings(table) => {
                HostKernelData::Strings(indices.map(|i| table[i].clone()).collect())
            }
            Values::Numeric(table) => HostKernelData::Raw {
                dtype: self.output_dtype,
                bytes: self.numeric_output(indices, table),
            },
        };
        Ok(vec![HostKernelOutput {
            shape: shape.to_vec(),
            data,
        }])
    }
}

pub const CATEGORY_MAPPER_DTYPES: &[DataType] = &[DataType::String, DataType::Int64];

pub struct CategoryMapperFactory;

struct Categories<'a> {
    strings: &'a [Vec<u8>],
    integers: &'a [i64],
    default_string: &'a [u8],
    default_int: i64,
}

fn category_error(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("CategoryMapper: {reason}"))
}

impl<'a> Categories<'a> {
    fn parse(node: &'a Node) -> Result<Self> {
        if !matches!(node.inputs(), [Some(_)]) || !matches!(node.outputs(), [Some(_)]) {
            return Err(category_error("bind one input and one output"));
        }
        if let Some(name) = node.attributes.keys().find(|name| {
            !matches!(
                name.as_str(),
                "cats_strings" | "cats_int64s" | "default_string" | "default_int64"
            )
        }) {
            return Err(category_error(format_args!(
                "remove unknown attribute {name:?}"
            )));
        }
        let (Some(Attribute::Strings(strings)), Some(Attribute::Ints(integers))) =
            (node.attr("cats_strings"), node.attr("cats_int64s"))
        else {
            return Err(category_error("supply cats_strings and cats_int64s"));
        };
        if strings.len() != integers.len() {
            return Err(category_error(
                "cats_strings and cats_int64s must have the same length",
            ));
        }
        let default_string = match node.attr("default_string") {
            None => b"_Unused".as_slice(),
            Some(Attribute::String(value)) => value,
            _ => return Err(category_error("supply default_string as a string")),
        };
        if strings
            .iter()
            .any(|value| std::str::from_utf8(value).is_err())
            || std::str::from_utf8(default_string).is_err()
        {
            return Err(category_error(
                "encode cats_strings and default_string as UTF-8",
            ));
        }
        let default_int = match node.attr("default_int64") {
            None => -1,
            Some(Attribute::Int(value)) => *value,
            _ => return Err(category_error("supply default_int64 as an integer")),
        };
        Ok(Self {
            strings,
            integers,
            default_string,
            default_int,
        })
    }

    fn compile(self) -> Result<CategoryMapper> {
        let strings = TensorData {
            strings: self.strings.to_vec().into(),
            ..TensorData::from_raw(DataType::String, vec![self.strings.len()], vec![])
        };
        let integers = TensorData::from_raw(
            DataType::Int64,
            vec![self.integers.len()],
            self.integers
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        );
        let default_string = TensorData {
            strings: vec![self.default_string.to_vec()].into(),
            ..TensorData::from_raw(DataType::String, vec![1], vec![])
        };
        let default_int = TensorData::from_raw(
            DataType::Int64,
            vec![1],
            self.default_int.to_le_bytes().to_vec(),
        );
        Ok(CategoryMapper {
            to_int: Table::from_tensors(&strings, &integers, &default_int, true)
                .map_err(category_error)?,
            to_string: Table::from_tensors(&integers, &strings, &default_string, true)
                .map_err(category_error)?,
        })
    }
}

impl KernelFactory for CategoryMapperFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        _: &[nxrt_ir::Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        if !matches!(dtypes, [DataType::String | DataType::Int64]) {
            return Some(format!(
                "CategoryMapper: bind one String or Int64 tensor, got {dtypes:?}"
            ));
        }
        Categories::parse(node).err().map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Categories::parse(node)?.compile()?))
    }
}

struct CategoryMapper {
    to_int: Table,
    to_string: Table,
}

impl Kernel for CategoryMapper {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, _: &[TensorView<'_>], _: &mut [TensorMut<'_>]) -> Result<()> {
        Err(category_error(
            "bind managed Host strings on either the input or output",
        ))
    }

    fn execute_managed_host(
        &self,
        inputs: &[HostKernelInput<'_>],
    ) -> Result<Vec<HostKernelOutput>> {
        let table = match inputs {
            [HostKernelInput::Strings(_)] => &self.to_int,
            [
                HostKernelInput::Raw {
                    dtype: DataType::Int64,
                    ..
                },
            ] => &self.to_string,
            _ => return Err(category_error("bind one String or Int64 input")),
        };
        table.execute_managed_host(inputs).map_err(category_error)
    }
}
