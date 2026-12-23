//! Shared inference convolution and BatchNorm for spatial classifiers.
use crate::{
    MobiusError, Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub enum ConvPadding {
    Symmetric,
    SameUpper,
}

#[derive(Clone, Copy)]
pub enum ConvActivation {
    None,
    Relu,
    Relu6,
}

pub struct ConvBatchNorm {
    pub weight: String,
    /// Scale, offset, running mean, running variance in ONNX argument order.
    pub norm: [String; 4],
    pub stride: usize,
    pub groups: usize,
    pub padding: ConvPadding,
    pub activation: ConvActivation,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("normalized vision convolution: {message}"))
}

fn parameter(tensors: &BTreeMap<String, TensorBinding>, name: &str) -> Result<Parameter> {
    tensors
        .get(name)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| invalid(format!("missing original parameter {name:?}")))
}

impl ConvBatchNorm {
    pub(crate) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        tensors: &BTreeMap<String, TensorBinding>,
        input: &Value,
        channels: usize,
        epsilon: f32,
    ) -> Result<(Value, usize)> {
        let weight = parameter(tensors, &self.weight)?;
        let &[out, inp, kh, kw] = weight.binding().logical_shape.as_slice() else {
            return Err(invalid(format!(
                "{:?} must have original [out,in/groups,k_h,k_w] geometry",
                self.weight
            )));
        };
        if self.groups == 0
            || !channels.is_multiple_of(self.groups)
            || out == 0
            || !out.is_multiple_of(self.groups)
            || inp != channels / self.groups
            || kh.is_multiple_of(2)
            || kh != kw
        {
            return Err(invalid(format!(
                "{:?} must map {channels} channels with {} groups and an odd square kernel; restore the original convolution",
                self.weight, self.groups
            )));
        }
        let stride = i64::try_from(self.stride)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("convolution stride must be positive and fit ONNX Int64"))?;
        let group = i64::try_from(self.groups)
            .map_err(|_| invalid("convolution groups exceed ONNX Int64"))?;
        let padding = match self.padding {
            ConvPadding::Symmetric => {
                let pad = i64::try_from(kh / 2)
                    .map_err(|_| invalid("convolution padding exceeds ONNX Int64"))?;
                ("pads", Attribute::Ints(vec![pad; 4]))
            }
            ConvPadding::SameUpper => ("auto_pad", Attribute::String(b"SAME_UPPER".to_vec())),
        };
        let weight = read_parameter(op, &weight, DataType::Float32)?;
        let conv = op.onnx(
            "Conv",
            &[input.into(), (&weight).into()],
            &[
                ("strides", Attribute::Ints(vec![stride; 2])),
                ("group", Attribute::Int(group)),
                padding,
            ],
        )?;
        let mut norm = Vec::with_capacity(4);
        for name in &self.norm {
            let p = parameter(tensors, name)?;
            if p.binding().logical_shape != [out] {
                return Err(invalid(format!(
                    "BatchNorm parameter {name:?} must have shape [{out}]; restore the original channel statistics"
                )));
            }
            norm.push(read_parameter(op, &p, DataType::Float32)?);
        }
        let mut args = vec![Input::Value(&conv)];
        args.extend(norm.iter().map(Input::Value));
        let normalized = op.onnx(
            "BatchNormalization",
            &args,
            &[("epsilon", Attribute::Float(epsilon))],
        )?;
        let output = match self.activation {
            ConvActivation::None => normalized,
            ConvActivation::Relu => op.unary("Relu", &normalized)?,
            ConvActivation::Relu6 => op.onnx(
                "Clip",
                &[(&normalized).into(), Input::F32(0.), Input::F32(6.)],
                &[],
            )?,
        };
        Ok((output, out))
    }
}

pub(crate) fn pooled_classifier(
    op: &mut OpBuilder<'_>,
    tensors: &BTreeMap<String, TensorBinding>,
    hidden: &Value,
    channels: usize,
    head: &LinearWeights,
) -> Result<(Value, usize)> {
    let pooled = op.unary("GlobalAveragePool", hidden)?;
    let flat = op.reshape_to(&pooled, &[0, -1])?;
    let classifier = Linear::new(
        parameter(tensors, &head.weight)?,
        head.bias
            .as_ref()
            .map(|name| parameter(tensors, name))
            .transpose()?,
        DataType::Float32,
    )?;
    if classifier.input_width() != channels || classifier.output_width() == 0 {
        return Err(invalid(format!(
            "classifier must consume {channels} pooled channels and produce a positive label count"
        )));
    }
    Ok((classifier.forward(op, flat)?, classifier.output_width()))
}
