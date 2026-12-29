//! Valid-strided waveform stem, frame projection, and a bidirectional Transformer.
mod disentangled;
mod relative;
mod squeeze;
mod xvector;

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    functional::{ConvGeometry, SdpaLayout, SdpaOptions, conv, sdpa},
    models::encoder::{EncoderActivation, FirstLayerConvParameters, apply_first_layer_convolution},
    nn::{Activation, LayerNorm, Linear, Mlp, read_parameter},
};
use disentangled::DisentangledInputs;
pub use disentangled::{DisentangledWaveformPosition, WaveformPositionProjection};
use nxrt_ir::{Attribute, DataType, Graph};
use relative::RelativeAttention;
pub use relative::{GatedRelativePosition, RelativeGate};
pub use squeeze::TemporalSqueeze;
use std::collections::BTreeMap;
pub use xvector::{TdnnLayer, XVectorHead, XVectorSampleRequirements};

const DTYPE: DataType = DataType::Float32;

pub struct AffineNorm {
    pub scale: String,
    pub bias: String,
    pub epsilon: f32,
}

pub enum StemNorm {
    None,
    AcrossChannels(AffineNorm),
    AcrossTime(AffineNorm),
}

pub struct StemConv {
    pub weight: String,
    pub bias: Option<String>,
    pub stride: usize,
    pub norm: StemNorm,
}

/// Grouped position convolution with weight normalization retaining the kernel axis.
pub struct PositionConv {
    pub magnitude: String,
    pub direction: String,
    pub bias: String,
    pub groups: usize,
}

pub struct PositionConvLayer {
    pub weight: String,
    pub bias: String,
}

pub enum PositionEmbedding {
    WeightNormalized(PositionConv),
    LayerNormalizedStack {
        layers: Vec<PositionConvLayer>,
        groups: usize,
        epsilon: f32,
    },
}

pub struct TransformerLayer {
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub output: LinearWeights,
    pub attention_norm: AffineNorm,
    pub expand: LinearWeights,
    pub contract: LinearWeights,
    pub output_norm: AffineNorm,
}

pub struct WaveformTransformerEncoder {
    pub stem: Vec<StemConv>,
    pub stem_activation: Activation,
    pub feature_norm: Option<AffineNorm>,
    pub feature_projection: Option<LinearWeights>,
    pub position: PositionEmbedding,
    pub squeeze: Option<TemporalSqueeze>,
    pub relative_position: Option<WaveformRelativePosition>,
    pub first_layer_conv: Option<WaveformFirstLayerConvolution>,
    pub normalization: EncoderNormalization,
    pub heads: usize,
    pub layers: Vec<TransformerLayer>,
    pub ffn_activation: Activation,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub struct WaveformFirstLayerConvolution {
    pub weight: String,
    pub bias: String,
    pub groups: usize,
    pub activation: EncoderActivation,
    pub norm: AffineNorm,
}

pub enum EncoderNormalization {
    PostResidual { input: Option<AffineNorm> },
    PreResidual { output: AffineNorm },
}

pub enum WaveformRelativePosition {
    Gated(GatedRelativePosition),
    Disentangled(DisentangledWaveformPosition),
}

enum RelativeInputs<'a> {
    Gated(&'a GatedRelativePosition, Value),
    Disentangled(DisentangledInputs<'a>),
}

enum LayerRelative<'a> {
    Gated(RelativeAttention<'a>),
    Disentangled(&'a DisentangledInputs<'a>, usize),
}

pub struct Ports<'a> {
    pub waveform: &'a str,
    /// Optional Int64 mask on the waveform axis, with binary right padding.
    pub attention_mask: Option<&'a str>,
    pub output: FrameOutput<'a>,
}

pub enum FrameOutput<'a> {
    /// Input to the first post-norm block, followed by each block's output.
    Stack { name: &'a str },
    Features {
        hidden: &'a str,
        extracted: Option<&'a str>,
    },
    Logits {
        name: &'a str,
        classifier: &'a LinearWeights,
        /// A projection per frame followed by a mean over visible frames.
        pooled_projection: Option<&'a LinearWeights>,
        /// Softmax weights for the first block's input and each block's output.
        /// The last tap is before the optional final stack normalization.
        layer_weights: Option<&'a str>,
    },
    XVector {
        head: &'a XVectorHead,
        layer_weights: Option<&'a str>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaveformGeometry {
    receptive_field: usize,
    stride: usize,
    single_batch_min: usize,
    encoder_min: usize,
}

impl WaveformGeometry {
    /// Minimum number of valid (unpadded) samples per row.
    pub fn receptive_field(self) -> usize {
        self.receptive_field
    }

    pub fn stride(self) -> usize {
        self.stride
    }

    /// Minimum total waveform width; the batch itself must be nonempty.
    pub fn minimum_samples(self, batch: usize) -> usize {
        let stem_min = if batch == 1 {
            self.single_batch_min.max(self.receptive_field)
        } else {
            self.receptive_field
        };
        stem_min.max(self.encoder_min)
    }

    /// Compute the number of frames for a total or valid sample length.
    pub fn frames(self, samples: usize) -> Option<usize> {
        samples
            .checked_sub(self.receptive_field)
            .map(|extra| extra / self.stride + 1)
    }

    fn append(&mut self, kernel: usize, stride: usize, time_norm: bool) -> Result<()> {
        let add_field = |field: usize, step: usize, count: usize| {
            step.checked_mul(count)
                .and_then(|n| field.checked_add(n))
                .filter(|&n| i64::try_from(n).is_ok())
                .ok_or_else(|| invalid("stem receptive field exceeds ONNX Int64"))
        };
        self.receptive_field = add_field(self.receptive_field, self.stride, kernel - 1)?;
        self.stride = self
            .stride
            .checked_mul(stride)
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| invalid("stem stride product exceeds ONNX Int64"))?;
        if time_norm {
            self.single_batch_min =
                self.single_batch_min
                    .max(add_field(self.receptive_field, self.stride, 1)?);
        }
        Ok(())
    }
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "waveform Transformer encoder: {message}; supply matching waveform topology and weights"
    ))
}

impl WaveformTransformerEncoder {
    fn parameter(&self, name: &str, shape: Option<&[usize]>) -> Result<Parameter> {
        let binding = self
            .tensors
            .get(name)
            .ok_or_else(|| invalid(format!("missing parameter {name:?}")))?;
        if binding.storage_dtype != DTYPE
            || binding.packed_format.is_some()
            || shape.is_some_and(|shape| binding.logical_shape != shape)
        {
            return Err(invalid(format!(
                "{name:?} requires original dense {DTYPE:?} storage and shape {shape:?}; got {:?} {:?}",
                binding.storage_dtype, binding.logical_shape
            )));
        }
        Ok(Parameter::new(binding.clone()))
    }

    fn linear(&self, weights: &LinearWeights) -> Result<Linear> {
        if weights.scale.is_some() {
            return Err(invalid(format!(
                "linear parameter {:?} must be dense, without a separate scale",
                weights.weight
            )));
        }
        Linear::new(
            self.parameter(&weights.weight, None)?,
            weights
                .bias
                .as_deref()
                .map(|name| self.parameter(name, None))
                .transpose()?,
            DTYPE,
        )
    }

    fn norm(&self, norm: &AffineNorm, width: usize) -> Result<LayerNorm> {
        LayerNorm::new(
            self.parameter(&norm.scale, Some(&[width]))?,
            Some(self.parameter(&norm.bias, Some(&[width]))?),
            norm.epsilon,
            DTYPE,
        )
    }

    fn conv_shape(weight: &Parameter, channels: usize, groups: usize) -> Result<(usize, usize)> {
        if let [out, inp, kernel] = *weight.binding().logical_shape.as_slice()
            && groups > 0
            && out > 0
            && out.is_multiple_of(groups)
            && channels.is_multiple_of(groups)
            && inp == channels / groups
            && kernel > 0
            && i64::try_from(kernel).is_ok()
        {
            return Ok((out, kernel));
        }
        Err(invalid(format!(
            "{:?} has shape {:?}, expected [out, {channels}/{groups}, kernel] with positive kernel and group-compatible channels",
            weight.binding().name,
            weight.binding().logical_shape
        )))
    }

    fn stem_layer(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &StemConv,
        input: &Value,
        channels: usize,
        geometry: &mut WaveformGeometry,
    ) -> Result<(Value, usize)> {
        let weight = self.parameter(&layer.weight, None)?;
        let (out, kernel) = Self::conv_shape(&weight, channels, 1)?;
        let stride = i64::try_from(layer.stride)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                invalid(format!(
                    "{:?} requires a positive Int64 stride",
                    layer.weight
                ))
            })?;
        geometry.append(
            kernel,
            layer.stride,
            matches!(&layer.norm, StemNorm::AcrossTime(_)),
        )?;
        let weight = read_parameter(op, &weight, DTYPE)?;
        let bias = layer
            .bias
            .as_deref()
            .map(|name| read_parameter(op, &self.parameter(name, Some(&[out]))?, DTYPE))
            .transpose()?;
        let conv = conv(
            op,
            input,
            &weight,
            bias.as_ref(),
            ConvGeometry {
                strides: &[stride],
                dilations: &[1],
                pads_begin: &[0],
                pads_end: &[0],
                groups: 1,
            },
        )?;
        let normed = match &layer.norm {
            StemNorm::None => conv,
            StemNorm::AcrossChannels(norm) => {
                let frames = op.transpose(&conv, &[0, 2, 1])?;
                let frames = self.norm(norm, out)?.forward(op, frames)?;
                op.transpose(&frames, &[0, 2, 1])?
            }
            StemNorm::AcrossTime(norm) => {
                if !norm.epsilon.is_finite() || norm.epsilon <= 0. {
                    return Err(invalid(
                        "temporal normalization requires finite positive epsilon",
                    ));
                }
                let scale = read_parameter(op, &self.parameter(&norm.scale, Some(&[out]))?, DTYPE)?;
                let bias = read_parameter(op, &self.parameter(&norm.bias, Some(&[out]))?, DTYPE)?;
                op.onnx(
                    "InstanceNormalization",
                    &[(&conv).into(), (&scale).into(), (&bias).into()],
                    &[("epsilon", Attribute::Float(norm.epsilon))],
                )?
            }
        };
        Ok((self.stem_activation.forward(op, normed)?, out))
    }

    fn position(&self, op: &mut OpBuilder<'_>, input: &Value, width: usize) -> Result<Value> {
        match &self.position {
            PositionEmbedding::WeightNormalized(position) => {
                let channels_first = op.transpose(input, &[0, 2, 1])?;
                self.weight_normalized_position(op, &channels_first, width, position, 1)
            }
            PositionEmbedding::LayerNormalizedStack {
                layers,
                groups,
                epsilon,
            } => {
                if layers.is_empty() {
                    return Err(invalid(
                        "positional convolution stack must contain at least one layer",
                    ));
                }
                let norm = LayerNorm::without_affine(*epsilon, DTYPE)?;
                let mut x = op.transpose(input, &[0, 2, 1])?;
                for (i, layer) in layers.iter().enumerate() {
                    x = op.with_scope(format!("position/{i}"), |op| {
                        let weight = self.parameter(&layer.weight, None)?;
                        let (out, kernel) = Self::conv_shape(&weight, width, *groups)?;
                        if out != width {
                            return Err(invalid(format!(
                                "positional convolution {:?} must preserve hidden width {width}, got {out}",
                                layer.weight
                            )));
                        }
                        let weight = read_parameter(op, &weight, DTYPE)?;
                        let bias = read_parameter(op, &self.parameter(&layer.bias, Some(&[width]))?, DTYPE)?;
                        let x = Self::same_position_conv(op, &x, &weight, &bias, kernel, *groups, 1)?;
                        let x = op.transpose(&x, &[0, 2, 1])?;
                        let x = norm.forward(op, x)?;
                        let x = op.transpose(&x, &[0, 2, 1])?;
                        self.stem_activation.forward(op, x)
                    })?;
                }
                op.transpose(&x, &[0, 2, 1])
            }
        }
    }

    fn weight_normalized_position(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Value,
        width: usize,
        position: &PositionConv,
        stride: i64,
    ) -> Result<Value> {
        let direction = self.parameter(&position.direction, None)?;
        let (out, kernel) = Self::conv_shape(&direction, width, position.groups)?;
        if out != width {
            return Err(invalid("position convolution must preserve hidden width"));
        }
        let direction = read_parameter(op, &direction, DTYPE)?;
        let magnitude = read_parameter(
            op,
            &self.parameter(&position.magnitude, Some(&[1, 1, kernel]))?,
            DTYPE,
        )?;
        let bias = read_parameter(op, &self.parameter(&position.bias, Some(&[width]))?, DTYPE)?;
        let l2 = op.onnx(
            "ReduceL2",
            &[(&direction).into(), Input::Ints(&[0, 1])],
            &[],
        )?;
        let scale = op.div(&magnitude, &l2)?;
        let weight = op.mul(&direction, &scale)?;
        let x =
            Self::same_position_conv(op, input, &weight, &bias, kernel, position.groups, stride)?;
        let x = self.stem_activation.forward(op, x)?;
        op.transpose(&x, &[0, 2, 1])
    }

    fn same_position_conv(
        op: &mut OpBuilder<'_>,
        x: &Value,
        weight: &Value,
        bias: &Value,
        kernel: usize,
        groups: usize,
        stride: i64,
    ) -> Result<Value> {
        // At unit stride one less right pad trims the extra even-kernel row.
        // A squeezed encoder additionally slices to its complete pooling windows.
        conv(
            op,
            x,
            weight,
            Some(bias),
            ConvGeometry {
                strides: &[stride],
                dilations: &[1],
                pads_begin: &[(kernel / 2) as i64],
                pads_end: &[((kernel - 1) / 2) as i64],
                groups: groups as i64,
            },
        )
    }

    fn layer(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &TransformerLayer,
        residual: Value,
        mask: Option<&Value>,
        width: usize,
        relative: Option<LayerRelative<'_>>,
    ) -> Result<Value> {
        let project = |op: &mut OpBuilder<'_>, weights: &LinearWeights, input: Value| {
            let linear = self.linear(weights)?;
            if linear.input_width() != width || linear.output_width() != width {
                return Err(invalid(format!(
                    "attention projection {:?} must be {width} by {width}",
                    weights.weight
                )));
            }
            linear.forward(op, input)
        };
        let pre = matches!(self.normalization, EncoderNormalization::PreResidual { .. });
        let attention_input = if pre {
            self.norm(&layer.attention_norm, width)?
                .forward(op, residual.clone())?
        } else {
            residual.clone()
        };
        let query = project(op, &layer.query, attention_input.clone())?;
        let key = project(op, &layer.key, attention_input.clone())?;
        let value = project(op, &layer.value, attention_input.clone())?;
        let heads = self.heads as i64;
        let attended = match relative {
            Some(LayerRelative::Gated(relative)) => self.gated_attention(
                op,
                &attention_input,
                [&query, &key, &value],
                mask,
                relative,
                width,
            )?,
            Some(LayerRelative::Disentangled(relative, index)) => self.disentangled_attention(
                op,
                (layer, index),
                relative,
                [&query, &key, &value],
                mask,
                width,
            )?,
            None => sdpa(
                op,
                &query,
                &key,
                &value,
                SdpaOptions {
                    layout: SdpaLayout::Packed {
                        query_heads: heads,
                        kv_heads: heads,
                    },
                    mask,
                    scale: None,
                    right_aligned_causal: None,
                },
            )?,
        };
        let attended = project(op, &layer.output, attended)?;
        let x = op.add(&residual, &attended)?;
        let x = if pre {
            x
        } else {
            self.norm(&layer.attention_norm, width)?.forward(op, x)?
        };
        let expand = self.linear(&layer.expand)?;
        let contract = self.linear(&layer.contract)?;
        if expand.input_width() != width || contract.output_width() != width {
            return Err(invalid(
                "feed-forward projections must start and end at hidden width",
            ));
        }
        let input = if pre {
            self.norm(&layer.output_norm, width)?
                .forward(op, x.clone())?
        } else {
            x.clone()
        };
        let y = Mlp::new(expand, contract, self.ffn_activation)?.forward(op, input)?;
        let y = op.add(&x, &y)?;
        if pre {
            Ok(y)
        } else {
            self.norm(&layer.output_norm, width)?.forward(op, y)
        }
    }

    /// The masking boundary is after feature projection, not before waveform
    /// convolution/normalization. A present mask gates positions and attention
    /// keys, but neither returned tensor is forced to zero at padded queries.
    pub fn build(&self, limits: Limits, ports: Ports<'_>) -> Result<(Graph, WaveformGeometry)> {
        let stack = matches!(ports.output, FrameOutput::Stack { .. });
        if stack
            && (!matches!(
                self.normalization,
                EncoderNormalization::PostResidual { .. }
            ) || self.squeeze.is_some()
                || self.first_layer_conv.is_some())
        {
            return Err(invalid(
                "hidden-state stacks require an unsqueezed post-norm encoder with no external block convolution",
            ));
        }
        if self.stem.is_empty() || self.layers.is_empty() || self.heads == 0 {
            return Err(invalid(
                "a nonempty stem and encoder with positive head count are required",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("waveform_batch")?;
        let samples = graph.symbol("waveform_samples")?;
        let shape = vec![batch, samples];
        let wave = graph.input(ports.waveform, DTYPE, shape.clone())?;
        let mask = ports
            .attention_mask
            .map(|name| graph.input(name, DataType::Int64, shape))
            .transpose()?;
        let mut geometry = WaveformGeometry {
            receptive_field: 1,
            stride: 1,
            single_batch_min: 1,
            encoder_min: 1,
        };
        let (hidden, features, width, visible) = graph.ops().with_scope("waveform_encoder", |op| {
            let mut x = op.onnx("Unsqueeze", &[(&wave).into(), Input::Ints(&[1])], &[])?;
            let mut channels = 1;
            for (i, layer) in self.stem.iter().enumerate() {
                (x, channels) = op.with_scope(format!("stem/{i}"), |op| {
                    self.stem_layer(op, layer, &x, channels, &mut geometry)
                })?;
            }
            let features = op.transpose(&x, &[0, 2, 1])?;
            let features = if let Some(norm) = &self.feature_norm {
                self.norm(norm, channels)?.forward(op, features)?
            } else {
                features
            };
            let projection = self.feature_projection.as_ref().map(|w| self.linear(w)).transpose()?;
            let width = projection.as_ref().map_or(channels, Linear::output_width);
            if projection.as_ref().is_some_and(|p| p.input_width() != channels)
                || width == 0
                || !width.is_multiple_of(self.heads)
                || i64::try_from(width).is_err()
            {
                return Err(invalid(format!(
                    "feature projection must connect {channels} stem channels to a positive hidden width evenly split across {} heads",
                    self.heads
                )));
            }
            let x = if let Some(projection) = projection {
                projection.forward(op, features.clone())?
            } else {
                features.clone()
            };
            let (x, visible) = if let Some(mask) = mask.as_ref() {
                let mask = frame_mask(op, mask, &features, geometry)?;
                let keep=frame_rows(op,&mask)?;
                let x = op.onnx("Where", &[(&keep).into(), (&x).into(), Input::F32(0.)], &[])?;
                (x, Some(mask))
            } else {
                (x, None)
            };
            let original_frames=x.clone();
            let (mut x, encoder_visible) = if let Some(squeeze) = &self.squeeze {
                squeeze.set_minimum(&mut geometry)?;
                squeeze.encode_input(self, op, &x, visible.as_ref(), width)?
            } else {
                let position = self.position(op, &x, width)?;
                (op.add(&x, &position)?, visible.clone())
            };
            let keys = encoder_visible.as_ref().map(|mask| {
                op.onnx("Unsqueeze", &[mask.into(), Input::Ints(&[1, 2])], &[])
            }).transpose()?;
            if let EncoderNormalization::PostResidual { input: Some(input) } = &self.normalization {
                x = self.norm(input, width)?.forward(op, x)?;
            }
            let layer_key = match &ports.output {
                FrameOutput::Logits { layer_weights, .. }
                | FrameOutput::XVector { layer_weights, .. } => *layer_weights,
                FrameOutput::Features { .. } | FrameOutput::Stack { .. } => None,
            };
            let mut taps = Vec::new();
            let mut capture = |op: &mut OpBuilder<'_>, x: &Value| -> Result<()> {
                if stack {
                    taps.push(op.onnx("Unsqueeze", &[x.into(), Input::Ints(&[1])], &[])?);
                }
                Ok(())
            };
            capture(op, &x)?;
            let layer_weights = if let Some(key) = layer_key {
                let weights = self.parameter(key, Some(&[self.layers.len() + 1]))?;
                let logits = read_parameter(op, &weights, DTYPE)?;
                Some(op.onnx("Softmax", &[(&logits).into()], &[("axis", Attribute::Int(0))])?)
            } else {
                None
            };
            let mut mixed = layer_weights.as_ref().map(|weights| weighted(op, &x, weights, 0)).transpose()?;
            let first_input = self.first_layer_conv.as_ref().map(|_| x.clone());
            let bias = match &self.relative_position {
                Some(WaveformRelativePosition::Gated(spec)) => {
                    Some(RelativeInputs::Gated(spec, self.relative_bias(op, &x, spec)?))
                }
                Some(WaveformRelativePosition::Disentangled(spec)) => {
                    Some(RelativeInputs::Disentangled(self.disentangled_inputs(op, &x, width, spec)?))
                }
                None => None,
            };
            for (i, layer) in self.layers.iter().enumerate() {
                x = op.with_scope(format!("transformer/{i}"), |op| {
                    let relative = bias.as_ref().map(|relative| match relative {
                        RelativeInputs::Gated(spec, bias) => LayerRelative::Gated(RelativeAttention { bias, gate: &spec.gates[i] }),
                        RelativeInputs::Disentangled(input) => LayerRelative::Disentangled(input, i),
                    });
                    self.layer(op, layer, x, keys.as_ref(), width, relative)
                })?;
                capture(op, &x)?;
                if let (Some(weights), Some(sum)) = (&layer_weights, &mut mixed) {
                    let term = weighted(op, &x, weights, i + 1)?;
                    *sum = op.add(sum, &term)?;
                }
                if i == 0 && (self.layers.len() > 1 || mixed.is_none())
                    && let (Some(conv), Some(first_input)) = (&self.first_layer_conv, &first_input)
                {
                    // The captured block tap precedes the source's external convolution.
                    x = op.with_scope("first_layer_convolution", |op| {
                        let weight = self.parameter(&conv.weight, None)?;
                        let bias = self.parameter(&conv.bias, Some(&[width]))?;
                        apply_first_layer_convolution(
                            op,
                            FirstLayerConvParameters {
                                weight: &weight, bias: &bias, hidden: width,
                                groups: conv.groups, activation: conv.activation,
                            },
                            first_input,
                            &x,
                            encoder_visible.as_ref(),
                            |op, residual| self.norm(&conv.norm, width)?.forward(op, residual),
                        )
                    })?;
                }
            }
            let visible = if let Some(mixed) = mixed {
                x = mixed;
                if self.squeeze.is_some() {
                    // Raw weighted taps remain at encoder rate. The source
                    // classification mask still compares against raw stem lengths.
                    visible.map(|mask| squeeze::prefix_for(op, &mask, &x)).transpose()?
                } else {
                    visible
                }
            } else {
                if let EncoderNormalization::PreResidual { output } = &self.normalization {
                    x = self.norm(output, width)?.forward(op, x)?;
                }
                if let Some(squeeze) = &self.squeeze {
                    x = squeeze.restore(self, op, x, &original_frames, width)?;
                }
                visible
            };
            if stack {
                let inputs = taps.iter().map(Input::Value).collect::<Vec<_>>();
                x = op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])?;
            }
            Ok((x, features, width, visible))
        })?;
        match ports.output {
            FrameOutput::Stack { name } => graph.output(name, &hidden)?,
            FrameOutput::Features {
                hidden: name,
                extracted,
            } => {
                graph.output(name, &hidden)?;
                if let Some(name) = extracted {
                    graph.output(name, &features)?;
                }
            }
            FrameOutput::Logits {
                name,
                classifier,
                pooled_projection,
                ..
            } => {
                let head = self.linear(classifier)?;
                let projection = pooled_projection
                    .map(|weights| self.linear(weights))
                    .transpose()?;
                let head_width = if let Some(projection) = &projection {
                    if projection.input_width() != width {
                        return Err(invalid(format!(
                            "pooling projection must consume {width} hidden channels"
                        )));
                    }
                    projection.output_width()
                } else {
                    width
                };
                if head.input_width() != head_width || head.output_width() == 0 {
                    return Err(invalid(format!(
                        "classifier {:?} must consume {head_width} channels and produce at least one logit",
                        classifier.weight
                    )));
                }
                let logits = graph.ops().with_scope("logits", |op| {
                    let x = if let Some(projection) = &projection {
                        let x = projection.forward(op, hidden)?;
                        mean_frames(op, &x, visible.as_ref())?
                    } else {
                        hidden
                    };
                    head.forward(op, x)
                })?;
                graph.output(name, &logits)?;
            }
            FrameOutput::XVector { head, .. } => {
                let (logits, embeddings) = graph.ops().with_scope("xvector", |op| {
                    head.forward(self, op, hidden, visible.as_ref())
                })?;
                graph.output("logits", &logits)?;
                graph.output("embeddings", &embeddings)?;
            }
        }
        Ok((graph.finish()?, geometry))
    }
}

fn weighted(op: &mut OpBuilder<'_>, x: &Value, weights: &Value, index: usize) -> Result<Value> {
    let weight = op.onnx("Gather", &[weights.into(), Input::I64(index as i64)], &[])?;
    op.mul(x, &weight)
}

fn mean_frames(op: &mut OpBuilder<'_>, x: &Value, visible: Option<&Value>) -> Result<Value> {
    let axis = Input::Ints(&[1]);
    if let Some(mask) = visible {
        let keep = frame_rows(op, mask)?;
        let values = op.onnx("Where", &[(&keep).into(), x.into(), Input::F32(0.)], &[])?;
        let sum = op.onnx(
            "ReduceSum",
            &[(&values).into(), axis],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let lengths = op.cast(mask, DataType::Int64)?;
        let count = op.onnx("ReduceSum", &[(&lengths).into(), axis], &[])?;
        let count = op.cast(&count, DTYPE)?;
        op.div(&sum, &count)
    } else {
        op.onnx(
            "ReduceMean",
            &[x.into(), axis],
            &[("keepdims", Attribute::Int(0))],
        )
    }
}

fn frame_rows(op: &mut OpBuilder<'_>, mask: &Value) -> Result<Value> {
    op.memo_value(mask, b"waveform/frame_rows".to_vec(), |op| {
        op.onnx("Unsqueeze", &[mask.into(), Input::Ints(&[2])], &[])
    })
}

fn frame_mask(
    op: &mut OpBuilder<'_>,
    sample_mask: &Value,
    features: &Value,
    geometry: WaveformGeometry,
) -> Result<Value> {
    let lengths = op.onnx(
        "ReduceSum",
        &[sample_mask.into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    // Frame i is valid iff its last required sample (exclusive) is in the
    // valid prefix. This is equivalent to all strided Conv length reductions.
    let shape = op.shape(features)?;
    let frames = op.onnx("Gather", &[(&shape).into(), Input::I64(1)], &[])?;
    let indices = op.onnx(
        "Range",
        &[Input::I64(0), (&frames).into(), Input::I64(1)],
        &[],
    )?;
    let offsets = op.onnx(
        "Mul",
        &[(&indices).into(), Input::I64(geometry.stride as i64)],
        &[],
    )?;
    let ends = op.onnx(
        "Add",
        &[
            (&offsets).into(),
            Input::I64(geometry.receptive_field as i64),
        ],
        &[],
    )?;
    op.onnx("LessOrEqual", &[(&ends).into(), (&lengths).into()], &[])
}
