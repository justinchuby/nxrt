//! Mask-aware 2D convolutional subsampling of log-mel features.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{ConvGeometry, conv},
    nn::{LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub(super) fn mel_rows(op: &mut OpBuilder<'_>, mask: &Value) -> Result<Value> {
    op.memo_value(mask, b"mel/rows".to_vec(), |op| {
        op.onnx("Unsqueeze", &[mask.into(), Input::Ints(&[1, 3])], &[])
    })
}

pub struct DepthwiseMelStage {
    pub spatial: (Parameter, Parameter),
    pub pointwise: Option<(Parameter, Parameter)>,
}

/// Mask-aware spatial subsampling with one dense stem convolution and
/// depthwise/pointwise convolutions in the remaining stages.
pub struct DepthwiseMelSubsample {
    pub mel_bins: NonZeroUsize,
    pub stride: NonZeroUsize,
    pub stages: Vec<DepthwiseMelStage>,
    pub activation: crate::nn::Activation,
    pub projection: Linear,
    pub dtype: DataType,
    /// Whether the source masks input mel rows before the first convolution.
    pub mask_input: bool,
}

impl DepthwiseMelSubsample {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let (x, mask) = self.inputs(&mut graph)?;
        let (x, mask) = self.forward(&mut graph.ops(), x, mask)?;
        graph.output("hidden_states", &x)?;
        graph.output("output_attention_mask", &mask)?;
        graph.finish()
    }

    pub(super) fn inputs(&self, graph: &mut GraphBuilder) -> Result<(Value, Value)> {
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("mel_frames")?;
        let input = graph.input(
            "input_features",
            self.dtype,
            vec![batch, frames, self.mel_bins.get().into()],
        )?;
        let mask = graph.input("attention_mask", DataType::Bool, vec![batch, frames])?;
        Ok((input, mask))
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: Value,
        mut mask: Value,
    ) -> Result<(Value, Value)> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "depthwise mel subsampling needs a dense odd square stem kernel, matching depthwise and pointwise stages, and a projection matching the resulting channel/frequency width".into()
        )
        };
        let Some(first) = self.stages.first() else {
            return Err(invalid());
        };
        let [channels, 1, kernel, other] = *first.spatial.0.binding().logical_shape.as_slice()
        else {
            return Err(invalid());
        };
        let stride = self.stride.get();
        let stride_i = i64::try_from(stride).map_err(|_| invalid())?;
        let kernel_i = i64::try_from(kernel).map_err(|_| invalid())?;
        if channels == 0
            || kernel != other
            || kernel % 2 != 1
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
        {
            return Err(invalid());
        }
        let mut frequency = self.mel_bins.get();
        for (i, stage) in self.stages.iter().enumerate() {
            if stage.spatial.0.binding().logical_shape != [channels, 1, kernel, kernel]
                || stage.spatial.1.binding().logical_shape != [channels]
                || (i > 0) != stage.pointwise.is_some()
                || stage.pointwise.as_ref().is_some_and(|(w, b)| {
                    w.binding().logical_shape != [channels, channels, 1, 1]
                        || b.binding().logical_shape != [channels]
                })
            {
                return Err(invalid());
            }
            frequency = frequency.div_ceil(stride);
        }
        let width = frequency
            .checked_mul(channels)
            .filter(|&w| w == self.projection.input_width())
            .and_then(|w| i64::try_from(w).ok())
            .ok_or_else(invalid)?;
        let channels = i64::try_from(channels).map_err(|_| invalid())?;
        let mask_rows =
            |op: &mut crate::builder::OpBuilder<'_>, x, mask: &crate::builder::Value| {
                let keep = mel_rows(op, mask)?;
                let keep = op.shared_f32(&keep)?;
                op.mul(&x, &keep)
            };
        let x = op.shared_f32(&input)?;
        let x = op.onnx("Unsqueeze", &[(&x).into(), Input::Ints(&[1])], &[])?;
        let mut x = if self.mask_input {
            mask_rows(op, x, &mask)?
        } else {
            x
        };
        let round = |op: &mut crate::builder::OpBuilder<'_>, x| {
            crate::models::grid_rotary_vision::round_source(op, x, self.dtype)
        };
        let apply = |op: &mut crate::builder::OpBuilder<'_>,
                     x: &crate::builder::Value,
                     (weight, bias): &(Parameter, Parameter),
                     stride,
                     padding,
                     groups| {
            let weight = read_parameter(op, weight, DataType::Float32)?;
            let bias = read_parameter(op, bias, DataType::Float32)?;
            let result = conv(
                op,
                x,
                &weight,
                Some(&bias),
                ConvGeometry {
                    strides: &[stride; 2],
                    dilations: &[1, 1],
                    pads_begin: &[padding; 2],
                    pads_end: &[padding; 2],
                    groups,
                },
            )?;
            round(op, result)
        };
        for (i, stage) in self.stages.iter().enumerate() {
            x = apply(
                op,
                &x,
                &stage.spatial,
                stride_i,
                (kernel_i - 1) / 2,
                if i == 0 { 1 } else { channels },
            )?;
            // With symmetric odd kernels, right-padded lengths become ceil(length / stride).
            mask = op.onnx(
                "Slice",
                &[
                    (&mask).into(),
                    Input::Ints(&[0]),
                    Input::Ints(&[i64::MAX]),
                    Input::Ints(&[1]),
                    Input::Ints(&[stride_i]),
                ],
                &[],
            )?;
            x = mask_rows(op, x, &mask)?;
            if let Some(pointwise) = &stage.pointwise {
                x = apply(op, &x, pointwise, 1, 0, 1)?;
                x = mask_rows(op, x, &mask)?;
            }
            x = self.activation.forward(op, x)?;
            x = round(op, x)?;
        }
        let x = op.transpose(&x, &[0, 2, 1, 3])?;
        let x = op.reshape_to(&x, &[0, 0, width])?;
        let x = self.projection.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        Ok((x, mask))
    }
}

pub struct MelSubsampleStage {
    pub weight: Parameter,
    pub norm: LayerNorm,
}

pub struct MelSubsample {
    pub mel_bins: NonZeroUsize,
    pub dtype: DataType,
    pub stages: [MelSubsampleStage; 2],
    pub projection: Linear,
}

impl MelSubsample {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        if !matches!(
            self.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(MobiusError::InvalidArgument(
                "mel subsampling requires original floating weights".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("mel_frames")?;
        let input = graph.input(
            "input_features",
            DataType::Float32,
            vec![batch, frames, self.mel_bins.get().into()],
        )?;
        let mut mask = graph.input("input_features_mask", DataType::Bool, vec![batch, frames])?;
        let op = &mut graph.ops();
        let mut x = op.onnx("Unsqueeze", &[(&input).into(), Input::Ints(&[1])], &[])?;
        for (i, stage) in self.stages.iter().enumerate() {
            let keep = op.onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[1, 3])], &[])?;
            let dtype = if i == 0 {
                DataType::Float32
            } else {
                self.dtype
            };
            let keep = op.cast(&keep, dtype)?;
            let x_masked = op.mul(&x, &keep)?;
            let x_masked = op.cast(&x_masked, self.dtype)?;
            let weight = read_parameter(op, &stage.weight, self.dtype)?;
            let y = conv(
                op,
                &x_masked,
                &weight,
                None,
                ConvGeometry {
                    strides: &[2, 2],
                    dilations: &[1, 1],
                    pads_begin: &[1, 1],
                    pads_end: &[1, 1],
                    groups: 1,
                },
            )?;
            let y = op.transpose(&y, &[0, 2, 3, 1])?;
            let y = op.cast(&y, DataType::Float32)?;
            let y = stage.norm.forward(op, y)?;
            let y = op.cast(&y, self.dtype)?;
            let y = op.unary("Relu", &y)?;
            // The final projection consumes channels last directly.
            x = if i + 1 == self.stages.len() {
                y
            } else {
                op.transpose(&y, &[0, 3, 1, 2])?
            };
            mask = op.onnx(
                "Slice",
                &[
                    (&mask).into(),
                    Input::Ints(&[0]),
                    Input::Ints(&[i64::MAX]),
                    Input::Ints(&[1]),
                    Input::Ints(&[2]),
                ],
                &[],
            )?;
        }
        let width = i64::try_from(self.projection.input_width()).map_err(|_| {
            MobiusError::InvalidArgument("mel projection width exceeds Int64".into())
        })?;
        let x = op.reshape_to(&x, &[0, 0, width])?;
        let x = self.projection.forward(op, x)?;
        graph.output("audio_embeddings", &x)?;
        graph.output("audio_attention_mask", &mask)?;
        graph.finish()
    }
}
