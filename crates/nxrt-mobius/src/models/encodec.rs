//! Per-chunk residual codebook decode and SEANet synthesis.

mod encoder;

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    functional::{ConvGeometry, conv},
    models::absolute_seq2seq::{dimension, unsqueeze},
    nn::read_parameter,
};
pub use encoder::{CodecDownsample, EncodecEncoder};
use nxrt_ir::{Attribute, DataType, Graph};

const FLOAT: DataType = DataType::Float32;

pub struct CodecConvolution {
    pub weights: CodecWeights,
    pub bias: Parameter,
}

pub enum CodecWeights {
    WeightNormalized {
        magnitude: Parameter,
        direction: Parameter,
    },
    TimeGroupNormalized {
        weight: Parameter,
        scale: Parameter,
        shift: Parameter,
    },
}

#[derive(Clone, Copy)]
pub enum CodecPadding {
    Constant,
    Reflect,
}

#[derive(Clone, Copy)]
pub enum CodecAlignment {
    Causal,
    Centered,
}

#[derive(Clone, Copy)]
pub struct CodecConvolutionPolicy {
    pub padding: CodecPadding,
    pub alignment: CodecAlignment,
}

pub struct CodecLstm {
    pub input_weight: Parameter,
    pub hidden_weight: Parameter,
    pub input_bias: Parameter,
    pub hidden_bias: Parameter,
}

pub struct CodecResidual {
    pub dilated: CodecConvolution,
    pub pointwise: CodecConvolution,
    pub shortcut: Option<CodecConvolution>,
    pub dilation: usize,
}

pub struct CodecUpsample {
    pub convolution: CodecConvolution,
    pub stride: usize,
    pub trim_right: usize,
    pub residuals: Vec<CodecResidual>,
}

pub struct EncodecDecoder {
    pub codebooks: Vec<Parameter>,
    pub input: CodecConvolution,
    pub recurrent: Vec<CodecLstm>,
    pub upsample: Vec<CodecUpsample>,
    pub output: CodecConvolution,
    pub convolution_policy: CodecConvolutionPolicy,
    pub audio_scale: bool,
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "codec chunk decoder: {detail}; supply the original codec weights and matching geometry"
    ))
}

fn check(parameter: &Parameter, shape: &[usize]) -> Result<()> {
    let b = parameter.binding();
    if b.storage_dtype != FLOAT
        || b.storage_shape != shape
        || b.logical_shape != shape
        || b.packed_format.is_some()
        || shape.iter().any(|&n| n == 0 || i64::try_from(n).is_err())
    {
        return Err(invalid(format!(
            "parameter {:?} requires Float32 {shape:?}, got {:?} {:?}",
            b.name, b.storage_dtype, b.storage_shape
        )));
    }
    Ok(())
}

impl EncodecDecoder {
    /// Decode original Int64 `audio_codes` `[batch, quantizers, frames]` into
    /// `audio_values` `[batch, channels, samples]`. Recurrent state resets
    /// at each chunk, as in the source.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let first = self
            .codebooks
            .first()
            .ok_or_else(|| invalid("at least one codebook is required"))?;
        let [vocab, width] = *first.binding().logical_shape.as_slice() else {
            return Err(invalid("codebook storage must be [vocabulary, channels]"));
        };
        if self.recurrent.is_empty() || self.upsample.is_empty() {
            return Err(invalid(
                "at least one recurrent and upsample stage are required",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("encodec_chunk_decoder");
        let batch = graph.symbol("audio_batch")?;
        let frames = graph.symbol("codec_frames")?;
        let codes = graph.input(
            "audio_codes",
            DataType::Int64,
            vec![batch, self.codebooks.len().into(), frames],
        )?;
        let audio_scale = self
            .audio_scale
            .then(|| graph.input("audio_scale", FLOAT, vec![batch, 1.into()]))
            .transpose()?;
        let mut op = graph.ops();
        let mut embeddings = None;
        for (i, codebook) in self.codebooks.iter().enumerate() {
            check(codebook, &[vocab, width])?;
            let indices = op.onnx(
                "Gather",
                &[(&codes).into(), Input::I64(i as i64)],
                &[("axis", Attribute::Int(1))],
            )?;
            let negative = op.onnx("Less", &[(&indices).into(), Input::I64(0)], &[])?;
            let indices = op.onnx(
                "Where",
                &[
                    (&negative).into(),
                    Input::I64(vocab as i64),
                    (&indices).into(),
                ],
                &[],
            )?;
            let table = read_parameter(&mut op, codebook, FLOAT)?;
            let values = op.onnx("Gather", &[(&table).into(), (&indices).into()], &[])?;
            embeddings = Some(if let Some(prev) = embeddings {
                op.add(&prev, &values)?
            } else {
                values
            });
        }
        let embeddings = embeddings.ok_or_else(|| invalid("missing codebook output"))?;
        let x = op.transpose(&embeddings, &[0, 2, 1])?;
        let (x, mut channels) =
            self.input
                .forward(&mut op, &x, width, 1, self.convolution_policy)?;
        let mut x = recurrent_stack(&mut op, &x, channels, &self.recurrent)?;
        for (i, stage) in self.upsample.iter().enumerate() {
            (x, channels) = op.with_scope(format!("upsample/{i}"), |op| {
                stage.forward(op, &x, channels, self.convolution_policy)
            })?;
        }
        let x = op.unary("Elu", &x)?;
        let (audio, _) = self
            .output
            .forward(&mut op, &x, channels, 1, self.convolution_policy)?;
        let audio = if let Some(scale) = audio_scale {
            let scale = unsqueeze(&mut op, &scale, &[2])?;
            op.mul(&audio, &scale)?
        } else {
            audio
        };
        graph.output("audio_values", &audio)?;
        graph.finish()
    }
}

impl CodecConvolution {
    fn weights(
        &self,
        op: &mut OpBuilder<'_>,
        transposed: bool,
        input: usize,
    ) -> Result<(Value, Value, usize, usize)> {
        let parameter = match &self.weights {
            CodecWeights::WeightNormalized { direction, .. } => direction,
            CodecWeights::TimeGroupNormalized { weight, .. } => weight,
        };
        let [outer, inner, kernel] = *parameter.binding().logical_shape.as_slice() else {
            return Err(invalid("codec convolution requires rank-three weights"));
        };
        let (from, out) = if transposed {
            (outer, inner)
        } else {
            (inner, outer)
        };
        if input != from {
            return Err(invalid(format!(
                "convolution {:?} takes {from} channels instead of {input}",
                parameter.binding().name
            )));
        }
        check(parameter, &[outer, inner, kernel])?;
        check(&self.bias, &[out])?;
        let weight = read_parameter(op, parameter, FLOAT)?;
        let weight = if let CodecWeights::WeightNormalized { magnitude, .. } = &self.weights {
            check(magnitude, &[outer, 1, 1])?;
            let magnitude = read_parameter(op, magnitude, FLOAT)?;
            super::audio_convolution::normalized_kernel(op, &weight, &magnitude)?
        } else {
            weight
        };
        let bias = read_parameter(op, &self.bias, FLOAT)?;
        Ok((weight, bias, out, kernel))
    }

    fn normalize(&self, op: &mut OpBuilder<'_>, output: Value, width: usize) -> Result<Value> {
        let CodecWeights::TimeGroupNormalized { scale, shift, .. } = &self.weights else {
            return Ok(output);
        };
        check(scale, &[width])?;
        check(shift, &[width])?;
        let scale = read_parameter(op, scale, FLOAT)?;
        let shift = read_parameter(op, shift, FLOAT)?;
        op.onnx(
            "GroupNormalization",
            &[(&output).into(), (&scale).into(), (&shift).into()],
            &[
                ("num_groups", Attribute::Int(1)),
                ("epsilon", Attribute::Float(1e-5)),
            ],
        )
    }

    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        dilation: usize,
        policy: CodecConvolutionPolicy,
    ) -> Result<(Value, usize)> {
        self.strided(op, x, channels, dilation, 1, policy)
    }

    fn strided(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        dilation: usize,
        stride: usize,
        policy: CodecConvolutionPolicy,
    ) -> Result<(Value, usize)> {
        let (weight, bias, out, kernel) = self.weights(op, false, channels)?;
        let total = (kernel - 1)
            .checked_mul(dilation)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_sub(stride))
            .filter(|&n| {
                dilation > 0 && stride > 0 && i64::try_from(stride).is_ok()
                    && i64::try_from(dilation).is_ok()
                    && n.checked_add(stride).is_some_and(|v| i64::try_from(v).is_ok())
            })
            .ok_or_else(|| {
                invalid("convolution effective kernel must fit Int64 and cover positive stride and dilation")
            })? as i64;
        let right = match policy.alignment {
            CodecAlignment::Causal => 0,
            CodecAlignment::Centered => total / 2,
        };
        let left = total - right;
        let (x, pads) = if stride > 1 {
            let length = dimension(op, x, 2)?;
            let stride = stride as i64;
            let remainder = op.onnx("Mod", &[(&length).into(), Input::I64(stride)], &[])?;
            let gap = op.onnx("Sub", &[Input::I64(stride), (&remainder).into()], &[])?;
            let extra = op.onnx("Mod", &[(&gap).into(), Input::I64(stride)], &[])?;
            (
                pad_chunk(op, x, &length, left, right, Some(&extra), policy.padding)?,
                [0, 0],
            )
        } else if matches!(policy.padding, CodecPadding::Reflect) && total > 0 {
            let length = dimension(op, x, 2)?;
            (
                pad_chunk(op, x, &length, left, right, None, policy.padding)?,
                [0, 0],
            )
        } else {
            (x.clone(), [left, right])
        };
        let y = conv(
            op,
            &x,
            &weight,
            Some(&bias),
            ConvGeometry {
                strides: &[stride as i64],
                dilations: &[dilation as i64],
                pads_begin: &pads[..1],
                pads_end: &pads[1..],
                groups: 1,
            },
        )?;
        Ok((self.normalize(op, y, out)?, out))
    }
}

fn pad_chunk(
    op: &mut OpBuilder<'_>,
    x: &Value,
    length: &Value,
    left: i64,
    right: i64,
    trailing: Option<&Value>,
    padding: CodecPadding,
) -> Result<Value> {
    // The checked convolution geometry bounds left + right + stride.
    // Only a strided layer needs a runtime tail for the last partial step.
    let (pads, dynamic_right) = if let Some(extra) = trailing {
        let right = if right == 0 {
            extra.clone()
        } else {
            op.onnx("Add", &[Input::I64(right), extra.into()], &[])?
        };
        let tail = unsqueeze(op, &right, &[0])?;
        let pads = op.concatenate_dims(&[Input::Ints(&[left]), (&tail).into()])?;
        (pads, Some(right))
    } else {
        (op.literal_value(Input::Ints(&[left, right]))?, None)
    };
    if matches!(padding, CodecPadding::Constant) {
        return op.onnx(
            "Pad",
            &[x.into(), (&pads).into(), Input::Missing, Input::Ints(&[2])],
            &[],
        );
    }
    // The source extends short chunks on the right so reflect is defined,
    // then removes the temporary extension before the convolution.
    let extent = if let Some(right) = &dynamic_right {
        let largest = op.onnx("Max", &[Input::I64(left), right.into()], &[])?;
        op.onnx("Add", &[(&largest).into(), Input::I64(1)], &[])?
    } else {
        op.literal_value(Input::I64(left.max(right) + 1))?
    };
    let needed = op.sub(&extent, length)?;
    let extra = op.onnx("Max", &[(&needed).into(), Input::I64(0)], &[])?;
    let extra = unsqueeze(op, &extra, &[0])?;
    let extra_pads = op.onnx(
        "Concat",
        &[Input::Ints(&[0]), (&extra).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    let padded = op.onnx(
        "Pad",
        &[
            x.into(),
            (&extra_pads).into(),
            Input::Missing,
            Input::Ints(&[2]),
        ],
        &[],
    )?;
    let padded = op.onnx(
        "Pad",
        &[
            (&padded).into(),
            (&pads).into(),
            Input::Missing,
            Input::Ints(&[2]),
        ],
        &[("mode", Attribute::String(b"reflect".to_vec()))],
    )?;
    let end = if let Some(right) = &dynamic_right {
        let end = op.onnx("Add", &[length.into(), Input::I64(left)], &[])?;
        op.add(&end, right)?
    } else {
        op.onnx("Add", &[length.into(), Input::I64(left + right)], &[])?
    };
    let end = unsqueeze(op, &end, &[0])?;
    op.onnx(
        "Slice",
        &[
            (&padded).into(),
            Input::Ints(&[0]),
            (&end).into(),
            Input::Ints(&[2]),
        ],
        &[],
    )
}

fn recurrent_stack(
    op: &mut OpBuilder<'_>,
    frames: &Value,
    channels: usize,
    layers: &[CodecLstm],
) -> Result<Value> {
    let initial = op.transpose(frames, &[2, 0, 1])?;
    let mut x = initial.clone();
    for (i, layer) in layers.iter().enumerate() {
        x = op.with_scope(format!("lstm/{i}"), |op| layer.forward(op, &x, channels))?;
    }
    let x = op.add(&x, &initial)?;
    op.transpose(&x, &[1, 2, 0])
}

impl CodecLstm {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value, width: usize) -> Result<Value> {
        let gates = width
            .checked_mul(4)
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| invalid("LSTM gate extent exceeds ONNX Int64"))?;
        let permute = |op: &mut OpBuilder<'_>, p: &Parameter, shape: &[usize]| {
            check(p, shape)?;
            let p = read_parameter(op, p, FLOAT)?;
            let gate = |op: &mut OpBuilder<'_>, i: usize| {
                op.onnx(
                    "Slice",
                    &[
                        (&p).into(),
                        Input::Ints(&[(i * width) as i64]),
                        Input::Ints(&[((i + 1) * width) as i64]),
                        Input::Ints(&[0]),
                    ],
                    &[],
                )
            };
            // PyTorch stores IFGO, ONNX expects IOFC.
            let i = gate(op, 0)?;
            let o = gate(op, 3)?;
            let f = gate(op, 1)?;
            let c = gate(op, 2)?;
            op.onnx(
                "Concat",
                &[(&i).into(), (&o).into(), (&f).into(), (&c).into()],
                &[("axis", Attribute::Int(0))],
            )
        };
        let w = permute(op, &self.input_weight, &[gates, width])?;
        let w = unsqueeze(op, &w, &[0])?;
        let r = permute(op, &self.hidden_weight, &[gates, width])?;
        let r = unsqueeze(op, &r, &[0])?;
        let bw = permute(op, &self.input_bias, &[gates])?;
        let br = permute(op, &self.hidden_bias, &[gates])?;
        let bias = op.onnx(
            "Concat",
            &[(&bw).into(), (&br).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let bias = unsqueeze(op, &bias, &[0])?;
        let y = op.onnx(
            "LSTM",
            &[x.into(), (&w).into(), (&r).into(), (&bias).into()],
            &[("hidden_size", Attribute::Int(width as i64))],
        )?;
        op.onnx("Squeeze", &[(&y).into(), Input::Ints(&[1])], &[])
    }
}

impl CodecUpsample {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        policy: CodecConvolutionPolicy,
    ) -> Result<(Value, usize)> {
        let x = op.unary("Elu", x)?;
        let (weight, bias, out, kernel) = self.convolution.weights(op, true, channels)?;
        let trim = kernel.checked_sub(self.stride).filter(|&n| self.stride > 0 && self.trim_right <= n)
            .ok_or_else(|| invalid("transpose convolution requires positive stride and trim within kernel minus stride"))?;
        let left = (trim - self.trim_right) as i64;
        let right = self.trim_right as i64;
        let normalize_first = matches!(
            self.convolution.weights,
            CodecWeights::TimeGroupNormalized { .. }
        );
        let pads = if normalize_first {
            vec![0, 0]
        } else {
            vec![left, right]
        };
        let mut x = op.onnx(
            "ConvTranspose",
            &[(&x).into(), (&weight).into(), (&bias).into()],
            &[
                ("strides", Attribute::Ints(vec![self.stride as i64])),
                ("pads", Attribute::Ints(pads)),
            ],
        )?;
        if normalize_first {
            // Group statistics include the full transposed-convolution support,
            // including the samples that are about to be trimmed.
            x = self.convolution.normalize(op, x, out)?;
            if trim != 0 {
                let length = dimension(op, &x, 2)?;
                let end = op.onnx("Sub", &[(&length).into(), Input::I64(right)], &[])?;
                let end = unsqueeze(op, &end, &[0])?;
                x = op.onnx(
                    "Slice",
                    &[
                        (&x).into(),
                        Input::Ints(&[left]),
                        (&end).into(),
                        Input::Ints(&[2]),
                    ],
                    &[],
                )?;
            }
        }
        for block in &self.residuals {
            x = block.forward(op, x, out, policy)?;
        }
        Ok((x, out))
    }
}

impl CodecResidual {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        channels: usize,
        policy: CodecConvolutionPolicy,
    ) -> Result<Value> {
        let hidden = op.unary("Elu", &x)?;
        let (hidden, bottleneck) =
            self.dilated
                .forward(op, &hidden, channels, self.dilation, policy)?;
        let hidden = op.unary("Elu", &hidden)?;
        let (hidden, width) = self.pointwise.forward(op, &hidden, bottleneck, 1, policy)?;
        if width != channels {
            return Err(invalid(
                "residual pointwise convolution must restore the stage width",
            ));
        }
        if let Some(shortcut) = &self.shortcut {
            let (residual, width) = shortcut.forward(op, &x, channels, 1, policy)?;
            if width != channels {
                return Err(invalid("learned shortcut must preserve stage width"));
            }
            x = residual;
        }
        op.add(&x, &hidden)
    }
}
