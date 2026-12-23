//! Per-chunk residual codebook decode and causal SEANet synthesis.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    functional::{ConvGeometry, conv},
    models::absolute_seq2seq::{dimension, unsqueeze},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};

const FLOAT: DataType = DataType::Float32;

pub struct CodecConvolution {
    pub magnitude: Parameter,
    pub direction: Parameter,
    pub bias: Parameter,
}

#[derive(Clone, Copy)]
pub enum CodecPadding {
    Constant,
    Reflect,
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
    pub padding: CodecPadding,
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "causal codec decoder: {detail}; supply the original dense codec weights and matching geometry"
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
        let (x, mut channels) = self.input.causal(&mut op, &x, width, 1, self.padding)?;
        let initial = op.transpose(&x, &[2, 0, 1])?;
        let mut x = initial.clone();
        for (i, layer) in self.recurrent.iter().enumerate() {
            x = op.with_scope(format!("lstm/{i}"), |op| layer.forward(op, &x, channels))?;
        }
        let x = op.add(&x, &initial)?;
        let mut x = op.transpose(&x, &[1, 2, 0])?;
        for (i, stage) in self.upsample.iter().enumerate() {
            (x, channels) = op.with_scope(format!("upsample/{i}"), |op| {
                stage.forward(op, &x, channels, self.padding)
            })?;
        }
        let x = op.unary("Elu", &x)?;
        let (audio, _) = self.output.causal(&mut op, &x, channels, 1, self.padding)?;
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
        let [outer, inner, kernel] = *self.direction.binding().logical_shape.as_slice() else {
            return Err(invalid(
                "weight-normalized convolution requires rank-three direction weights",
            ));
        };
        let (from, out) = if transposed {
            (outer, inner)
        } else {
            (inner, outer)
        };
        if input != from {
            return Err(invalid(format!(
                "convolution {:?} takes {from} channels instead of {input}",
                self.direction.binding().name
            )));
        }
        check(&self.direction, &[outer, inner, kernel])?;
        check(&self.magnitude, &[outer, 1, 1])?;
        check(&self.bias, &[out])?;
        let direction = read_parameter(op, &self.direction, FLOAT)?;
        let magnitude = read_parameter(op, &self.magnitude, FLOAT)?;
        let l2 = op.onnx(
            "ReduceL2",
            &[(&direction).into(), Input::Ints(&[1, 2])],
            &[],
        )?;
        let scale = op.div(&magnitude, &l2)?;
        let weight = op.mul(&direction, &scale)?;
        let bias = read_parameter(op, &self.bias, FLOAT)?;
        Ok((weight, bias, out, kernel))
    }

    fn causal(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        dilation: usize,
        padding: CodecPadding,
    ) -> Result<(Value, usize)> {
        let (weight, bias, out, kernel) = self.weights(op, false, channels)?;
        let left = (kernel - 1)
            .checked_mul(dilation)
            .filter(|&n| {
                dilation > 0
                    && i64::try_from(dilation).is_ok()
                    && n.checked_add(1).is_some_and(|v| i64::try_from(v).is_ok())
            })
            .ok_or_else(|| {
                invalid("causal convolution effective kernel exceeds Int64 or has zero dilation")
            })? as i64;
        let (x, pads) = match padding {
            CodecPadding::Reflect if left > 0 => (reflect_left(op, x, left)?, [0, 0]),
            _ => (x.clone(), [left, 0]),
        };
        let y = conv(
            op,
            &x,
            &weight,
            Some(&bias),
            ConvGeometry {
                strides: &[1],
                dilations: &[dilation as i64],
                pads_begin: &pads[..1],
                pads_end: &pads[1..],
                groups: 1,
            },
        )?;
        Ok((y, out))
    }
}

fn reflect_left(op: &mut OpBuilder<'_>, x: &Value, left: i64) -> Result<Value> {
    let length = dimension(op, x, 2)?;
    // The source extends short chunks on the right so reflect is defined,
    // then removes the temporary extension before the convolution.
    let needed = op.onnx("Sub", &[Input::I64(left + 1), (&length).into()], &[])?;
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
            Input::Ints(&[left, 0]),
            Input::Missing,
            Input::Ints(&[2]),
        ],
        &[("mode", Attribute::String(b"reflect".to_vec()))],
    )?;
    let end = op.onnx("Add", &[(&length).into(), Input::I64(left)], &[])?;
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
        padding: CodecPadding,
    ) -> Result<(Value, usize)> {
        let x = op.unary("Elu", x)?;
        let (weight, bias, out, kernel) = self.convolution.weights(op, true, channels)?;
        let trim = kernel.checked_sub(self.stride).filter(|&n| self.stride > 0 && self.trim_right <= n)
            .ok_or_else(|| invalid("transpose convolution requires positive stride and trim within kernel minus stride"))?;
        let mut x = op.onnx(
            "ConvTranspose",
            &[(&x).into(), (&weight).into(), (&bias).into()],
            &[
                ("strides", Attribute::Ints(vec![self.stride as i64])),
                (
                    "pads",
                    Attribute::Ints(vec![
                        (trim - self.trim_right) as i64,
                        self.trim_right as i64,
                    ]),
                ),
            ],
        )?;
        for block in &self.residuals {
            let hidden = op.unary("Elu", &x)?;
            let (hidden, bottleneck) =
                block
                    .dilated
                    .causal(op, &hidden, out, block.dilation, padding)?;
            let hidden = op.unary("Elu", &hidden)?;
            let (hidden, width) = block
                .pointwise
                .causal(op, &hidden, bottleneck, 1, padding)?;
            if width != out {
                return Err(invalid(
                    "residual pointwise convolution must restore the stage width",
                ));
            }
            if let Some(shortcut) = &block.shortcut {
                let (residual, width) = shortcut.causal(op, &x, out, 1, padding)?;
                if width != out {
                    return Err(invalid("learned shortcut must preserve stage width"));
                }
                x = residual;
            }
            x = op.add(&x, &hidden)?;
        }
        Ok((x, out))
    }
}
