//! Source-neutral residual image classification over original convolution and BatchNorm tensors.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub struct ConvBatchNorm {
    pub weight: String,
    /// Scale, offset, running mean, running variance in ONNX argument order.
    pub norm: [String; 4],
    pub stride: usize,
    pub relu: bool,
}

pub struct ResidualBlock {
    pub main: Vec<ConvBatchNorm>,
    pub shortcut: Option<ConvBatchNorm>,
}

pub struct ResNet {
    pub channels: usize,
    pub epsilon: f32,
    pub stem: ConvBatchNorm,
    pub blocks: Vec<ResidualBlock>,
    pub classifier: Option<LinearWeights>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("residual image classifier: {message}"))
}

impl ResNet {
    fn parameter(&self, name: &str) -> Result<Parameter> {
        self.tensors
            .get(name)
            .cloned()
            .map(Parameter::new)
            .ok_or_else(|| invalid(format!("missing original parameter {name:?}")))
    }

    fn conv(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Value,
        channels: usize,
        stage: &ConvBatchNorm,
    ) -> Result<(Value, usize)> {
        let w = self.parameter(&stage.weight)?;
        let [output, input_width, kh, kw] = w.binding().logical_shape.as_slice() else {
            return Err(invalid(format!(
                "{:?} must have original [out,in,k_h,k_w] geometry",
                stage.weight
            )));
        };
        if *output == 0 || *input_width != channels || kh.is_multiple_of(2) || kh != kw {
            return Err(invalid(format!(
                "{:?} must map {channels} channels using an odd square kernel; restore the original convolution",
                stage.weight
            )));
        }
        let out = *output;
        let stride = i64::try_from(stage.stride)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                invalid(format!(
                    "{:?} requires a positive Int64 stride",
                    stage.weight
                ))
            })?;
        let pad = i64::try_from(kh / 2).map_err(|_| {
            invalid(format!(
                "{:?} convolution padding exceeds ONNX Int64",
                stage.weight
            ))
        })?;
        let weight = read_parameter(op, &w, DataType::Float32)?;
        let conv = op.onnx(
            "Conv",
            &[input.into(), (&weight).into()],
            &[
                ("strides", Attribute::Ints(vec![stride; 2])),
                ("pads", Attribute::Ints(vec![pad; 4])),
            ],
        )?;
        let mut norm = Vec::with_capacity(4);
        for name in &stage.norm {
            let p = self.parameter(name)?;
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
            &[("epsilon", Attribute::Float(self.epsilon))],
        )?;
        let output = if stage.relu {
            op.unary("Relu", &normalized)?
        } else {
            normalized
        };
        Ok((output, out))
    }

    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        if self.channels == 0
            || self.blocks.is_empty()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "positive pixel channels, at least one residual block and finite positive BatchNorm epsilon are required",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let height = graph.symbol("image_height")?;
        let width = graph.symbol("image_width")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1usize.into(), self.channels.into(), height, width],
        )?;
        let (output, width) = graph.ops().with_scope("resnet", |op| {
            let (stem, mut channels) = self.conv(op, &pixels, self.channels, &self.stem)?;
            let mut hidden = op.onnx(
                "MaxPool",
                &[(&stem).into()],
                &[
                    ("kernel_shape", Attribute::Ints(vec![3; 2])),
                    ("strides", Attribute::Ints(vec![2; 2])),
                    ("pads", Attribute::Ints(vec![1; 4])),
                ],
            )?;
            for (index, block) in self.blocks.iter().enumerate() {
                (hidden, channels) = op.with_scope(format!("blocks/{index}"), |op| {
                    if block.main.is_empty() {
                        return Err(invalid(format!("residual block {index} must have a main convolution path")));
                    }
                    let mut main = hidden.clone();
                    let mut out = channels;
                    let mut strides = 1usize;
                    for conv in &block.main {
                        strides = strides.checked_mul(conv.stride)
                            .ok_or_else(|| invalid(format!("residual block {index} stride product overflows")))?;
                        (main, out) = self.conv(op, &main, out, conv)?;
                    }
                    let (shortcut, shortcut_channels, shortcut_stride) = match &block.shortcut {
                        Some(projection) => {
                            let (value, width) = self.conv(op, &hidden, channels, projection)?;
                            (value, width, projection.stride)
                        }
                        None => (hidden.clone(), channels, 1),
                    };
                    if out != shortcut_channels || strides != shortcut_stride {
                        return Err(invalid(format!("residual block {index} main and shortcut disagree: {out} vs {shortcut_channels} channels, stride {strides} vs {shortcut_stride}")));
                    }
                    let sum = op.add(&main, &shortcut)?;
                    Ok((op.unary("Relu", &sum)?, out))
                })?;
            }
            let Some(classifier) = &self.classifier else {
                return Ok((hidden, channels));
            };
            let pooled = op.unary("GlobalAveragePool", &hidden)?;
            let flat = op.reshape_to(&pooled, &[0, -1])?;
            let classifier = Linear::new(
                self.parameter(&classifier.weight)?,
                classifier.bias.as_ref().map(|name| self.parameter(name)).transpose()?,
                DataType::Float32,
            )?;
            if classifier.input_width() != channels || classifier.output_width() == 0 {
                return Err(invalid(format!("classifier must consume {channels} pooled channels and produce a positive label count")));
            }
            Ok((classifier.forward(op, flat)?, classifier.output_width()))
        })?;
        graph.output(
            if self.classifier.is_some() {
                "logits"
            } else {
                "hidden_states"
            },
            &output,
        )?;
        Ok((graph.finish()?, width))
    }
}
