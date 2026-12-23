//! Original biased convolution parameters shared by spatial model trunks.
use crate::{
    MobiusError, Result,
    builder::{OpBuilder, Parameter, Value},
    component::TensorBinding,
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType};
use std::collections::BTreeMap;

pub struct SpatialProjection {
    pub weight: String,
    pub bias: String,
    pub stride: usize,
    pub padding: usize,
    pub groups: usize,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("spatial projection: {message}"))
}

pub(crate) fn parameter(
    tensors: &BTreeMap<String, TensorBinding>,
    name: &str,
) -> Result<Parameter> {
    tensors
        .get(name)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| invalid(format!("missing original parameter {name:?}")))
}

pub(crate) fn shaped_parameter(
    tensors: &BTreeMap<String, TensorBinding>,
    name: &str,
    dims: &[usize],
) -> Result<Parameter> {
    let p = parameter(tensors, name)?;
    if p.binding().logical_shape != dims {
        return Err(invalid(format!(
            "{name:?} has shape {:?}, expected {dims:?}; restore the matching model weights",
            p.binding().logical_shape
        )));
    }
    Ok(p)
}

impl SpatialProjection {
    pub(crate) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        tensors: &BTreeMap<String, TensorBinding>,
        x: &Value,
        channels: usize,
    ) -> Result<(Value, usize)> {
        let weight = parameter(tensors, &self.weight)?;
        let [out, inp, h, w] = *weight.binding().logical_shape.as_slice() else {
            return Err(invalid(format!(
                "{:?} requires original rank-four convolution storage",
                self.weight
            )));
        };
        let groups = self.groups;
        if groups == 0
            || !channels.is_multiple_of(groups)
            || !out.is_multiple_of(groups)
            || out == 0
            || channels / groups != inp
            || h == 0
            || w == 0
        {
            return Err(invalid(format!(
                "{:?} cannot map {channels} channels with {groups} groups; restore the original convolution geometry",
                self.weight
            )));
        }
        let stride = i64::try_from(self.stride)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("convolution stride must be positive and fit ONNX Int64"))?;
        let pad = i64::try_from(self.padding)
            .map_err(|_| invalid("convolution padding exceeds ONNX Int64"))?;
        let group =
            i64::try_from(groups).map_err(|_| invalid("convolution groups exceed ONNX Int64"))?;
        let weight = read_parameter(op, &weight, DataType::Float32)?;
        let bias = read_parameter(
            op,
            &shaped_parameter(tensors, &self.bias, &[out])?,
            DataType::Float32,
        )?;
        let y = op.onnx(
            "Conv",
            &[x.into(), (&weight).into(), (&bias).into()],
            &[
                ("strides", Attribute::Ints(vec![stride; 2])),
                ("pads", Attribute::Ints(vec![pad; 4])),
                ("group", Attribute::Int(group)),
            ],
        )?;
        Ok((y, out))
    }
}
