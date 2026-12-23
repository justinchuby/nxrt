//! NCHW SiLU MBConv classifier with source-neutral, unfused parameter bindings.
use super::spatial_conv::{parameter, shaped_parameter};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
    functional::silu,
    nn::{Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub enum SpatialPadding {
    Symmetric,
    /// One less zero on the leading sides, independent of input parity.
    ShortLeading,
}

#[derive(Clone, Copy)]
pub struct SpatialGeometry {
    pub stride: usize,
    pub padding: SpatialPadding,
}

pub struct NormalizedConvWeights {
    pub weight: String,
    /// Scale, offset, running mean, running variance in ONNX argument order.
    pub norm: [String; 4],
}

pub struct PointwiseWeights {
    pub weight: String,
    pub bias: String,
}

pub struct SqueezeExcitedBlock {
    pub expansion: Option<NormalizedConvWeights>,
    pub depthwise: NormalizedConvWeights,
    pub spatial: SpatialGeometry,
    pub squeeze: PointwiseWeights,
    pub excite: PointwiseWeights,
    pub projection: NormalizedConvWeights,
    pub residual: bool,
}

#[derive(Clone, Copy)]
pub enum FinalPooling {
    Mean { window: usize },
    Max { window: usize },
}

pub struct SqueezeExcitedMbConv {
    pub channels: usize,
    pub epsilon: f32,
    pub stem: NormalizedConvWeights,
    pub stem_spatial: SpatialGeometry,
    pub blocks: Vec<SqueezeExcitedBlock>,
    pub tail: NormalizedConvWeights,
    pub pool: FinalPooling,
    pub classifier: LinearWeights,
    pub tensors: BTreeMap<String, TensorBinding>,
}

#[derive(Clone, Copy)]
enum Convolution {
    Pointwise,
    Spatial {
        geometry: SpatialGeometry,
        groups: usize,
    },
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("squeeze-excited MBConv classifier: {message}"))
}

impl SqueezeExcitedMbConv {
    fn conv(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        layout: Convolution,
        weight: &str,
        bias: Option<&str>,
    ) -> Result<(Value, usize)> {
        let w = parameter(&self.tensors, weight)?;
        let &[out, input, kh, kw] = w.binding().logical_shape.as_slice() else {
            return Err(invalid(format!(
                "{weight:?} must have [out,in/groups,height,width] shape"
            )));
        };
        let (stride, groups, pads) = match layout {
            Convolution::Pointwise if kh == 1 && kw == 1 => (1, 1, [0; 4]),
            Convolution::Spatial { geometry, groups } if kh == kw && !kh.is_multiple_of(2) => {
                let end = i64::try_from(kh / 2)
                    .map_err(|_| invalid("convolution padding exceeds ONNX Int64"))?;
                let (begin, stride) = match (geometry.padding, geometry.stride) {
                    (SpatialPadding::Symmetric, 1) => (end, 1),
                    (SpatialPadding::Symmetric, 2) => (end, 2),
                    (SpatialPadding::ShortLeading, 2) if end > 0 => (end - 1, 2),
                    _ => {
                        return Err(invalid(format!(
                            "{weight:?} has invalid stride or leading padding"
                        )));
                    }
                };
                (stride, groups, [begin, begin, end, end])
            }
            _ => {
                return Err(invalid(format!(
                    "{weight:?} does not match the declared pointwise or odd spatial kernel"
                )));
            }
        };
        if groups == 0
            || out == 0
            || !out.is_multiple_of(groups)
            || !channels.is_multiple_of(groups)
            || input != channels / groups
        {
            return Err(invalid(format!(
                "{weight:?} cannot map {channels} input channels to {out} outputs with {groups} groups"
            )));
        }
        let group = i64::try_from(groups)
            .map_err(|_| invalid(format!("{weight:?} group count exceeds ONNX Int64")))?;
        let w = read_parameter(op, &w, DataType::Float32)?;
        let b = bias
            .map(|name| -> Result<_> {
                let b = shaped_parameter(&self.tensors, name, &[out])?;
                read_parameter(op, &b, DataType::Float32)
            })
            .transpose()?;
        let mut inputs = vec![Input::Value(x), Input::Value(&w)];
        inputs.extend(b.as_ref().map(Input::Value));
        let y = op.onnx(
            "Conv",
            &inputs,
            &[
                ("strides", Attribute::Ints(vec![stride; 2])),
                ("group", Attribute::Int(group)),
                ("pads", Attribute::Ints(pads.to_vec())),
            ],
        )?;
        Ok((y, out))
    }

    fn normalized(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        layout: Convolution,
        weights: &NormalizedConvWeights,
    ) -> Result<(Value, usize)> {
        let (x, out) = self.conv(op, x, channels, layout, &weights.weight, None)?;
        let norm = weights
            .norm
            .iter()
            .map(|name| {
                let p = shaped_parameter(&self.tensors, name, &[out])?;
                read_parameter(op, &p, DataType::Float32)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut inputs = vec![Input::Value(&x)];
        inputs.extend(norm.iter().map(Input::Value));
        let x = op.onnx(
            "BatchNormalization",
            &inputs,
            &[("epsilon", Attribute::Float(self.epsilon))],
        )?;
        Ok((x, out))
    }

    fn block(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Value,
        input_channels: usize,
        block: &SqueezeExcitedBlock,
    ) -> Result<(Value, usize)> {
        let pointwise = Convolution::Pointwise;
        let (x, channels) = if let Some(weights) = &block.expansion {
            let (x, channels) = self.normalized(op, input, input_channels, pointwise, weights)?;
            (silu(op, &x)?, channels)
        } else {
            (input.clone(), input_channels)
        };
        let spatial = Convolution::Spatial {
            geometry: block.spatial,
            groups: channels,
        };
        let (x, depthwise_channels) =
            self.normalized(op, &x, channels, spatial, &block.depthwise)?;
        if depthwise_channels != channels {
            return Err(invalid(
                "depthwise convolution must keep its expanded channel count",
            ));
        }
        let x = silu(op, &x)?;
        let pool = op.unary("GlobalAveragePool", &x)?;
        let (reduced, squeezed) = self.conv(
            op,
            &pool,
            channels,
            pointwise,
            &block.squeeze.weight,
            Some(&block.squeeze.bias),
        )?;
        let reduced = silu(op, &reduced)?;
        let (gate, excited) = self.conv(
            op,
            &reduced,
            squeezed,
            pointwise,
            &block.excite.weight,
            Some(&block.excite.bias),
        )?;
        if excited != channels {
            return Err(invalid(
                "squeeze-excitation must restore the expanded channel count",
            ));
        }
        let gate = op.unary("Sigmoid", &gate)?;
        let x = op.mul(&x, &gate)?;
        let (x, out) = self.normalized(op, &x, channels, pointwise, &block.projection)?;
        if block.residual {
            if out != input_channels || block.spatial.stride != 1 {
                return Err(invalid(
                    "residual block must preserve input channel and spatial shape",
                ));
            }
            return Ok((op.add(&x, input)?, out));
        }
        Ok((x, out))
    }

    fn classify(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
    ) -> Result<(Value, usize)> {
        let (pool, window) = match self.pool {
            FinalPooling::Mean { window } => ("AveragePool", window),
            FinalPooling::Max { window } => ("MaxPool", window),
        };
        let window = i64::try_from(window)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("final pooling window must be positive and fit ONNX Int64"))?;
        let y = op.onnx(
            pool,
            &[x.into()],
            &[
                ("kernel_shape", Attribute::Ints(vec![window; 2])),
                ("strides", Attribute::Ints(vec![window; 2])),
                ("ceil_mode", Attribute::Int(1)),
            ],
        )?;
        // The classifier expects exactly one pooled cell per channel, not an arbitrary flat grid.
        let width =
            i64::try_from(channels).map_err(|_| invalid("final channels exceed ONNX Int64"))?;
        let y = op.reshape_to(&y, &[0, width])?;
        let head = Linear::new(
            parameter(&self.tensors, &self.classifier.weight)?,
            self.classifier
                .bias
                .as_deref()
                .map(|name| parameter(&self.tensors, name))
                .transpose()?,
            DataType::Float32,
        )?;
        if head.input_width() != channels || head.output_width() == 0 {
            return Err(invalid(format!(
                "classifier must consume {channels} channels and have positive label count"
            )));
        }
        Ok((head.forward(op, y)?, head.output_width()))
    }

    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        if self.channels == 0
            || self.blocks.is_empty()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "require positive input channels and BatchNorm epsilon and at least one block",
            ));
        }
        for (name, tensor) in &self.tensors {
            if tensor.storage_dtype != DataType::Float32
                || tensor.packed_format.is_some()
                || tensor.storage_shape != tensor.logical_shape
            {
                return Err(invalid(format!(
                    "{name:?} must retain its unpacked Float32 storage and shape"
                )));
            }
        }
        let mut graph = GraphBuilder::new(limits);
        let height = graph.symbol("image_height")?;
        let width = graph.symbol("image_width")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1usize.into(), self.channels.into(), height, width],
        )?;
        let (logits, labels) = graph.ops().with_scope("mbconv_classifier", |op| {
            let spatial = Convolution::Spatial {
                geometry: self.stem_spatial,
                groups: 1,
            };
            let (x, mut channels) =
                self.normalized(op, &pixels, self.channels, spatial, &self.stem)?;
            let mut x = silu(op, &x)?;
            for (i, block) in self.blocks.iter().enumerate() {
                (x, channels) = op.with_scope(format!("blocks/{i}"), |op| {
                    self.block(op, &x, channels, block)
                })?;
            }
            let (x, channels) =
                self.normalized(op, &x, channels, Convolution::Pointwise, &self.tail)?;
            let x = silu(op, &x)?;
            self.classify(op, &x, channels)
        })?;
        graph.output("logits", &logits)?;
        Ok((graph.finish()?, labels))
    }
}
