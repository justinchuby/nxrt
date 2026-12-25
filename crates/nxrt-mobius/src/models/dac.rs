//! DAC waveform analysis and synthesis with residual vector quantization.

mod encoder;
pub mod projected_rvq;
pub use encoder::{DacAnalysis, DacDownsample, DacEncoder, DacQuantizer};

use super::audio_convolution::{AudioConvolution, is_original_float};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};

const FLOAT: DataType = DataType::Float32;

pub struct DacCodebook {
    pub table: Parameter,
    pub projection: AudioConvolution,
}

pub struct DacResidual {
    pub first_alpha: Parameter,
    pub dilated: AudioConvolution,
    pub second_alpha: Parameter,
    pub pointwise: AudioConvolution,
    pub dilation: usize,
}

pub struct DacUpsample {
    pub alpha: Parameter,
    pub convolution: AudioConvolution,
    pub stride: usize,
    pub residuals: Vec<DacResidual>,
}

pub struct DacDecoder {
    pub input: AudioConvolution,
    pub upsample: Vec<DacUpsample>,
    pub output_alpha: Parameter,
    pub output: AudioConvolution,
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "DAC: {detail}; supply the original codec weights and matching geometry"
    ))
}

impl DacDecoder {
    /// Decode from Float32 `quantized_representation` `[batch, width, frames]`
    /// or, with a nonempty prefix of codebooks, from Int64 `audio_codes`
    /// `[batch, codebooks, frames]`. Returns Float32 `audio_values` `[batch, samples]`.
    pub fn build(&self, limits: Limits, codebooks: Option<&[DacCodebook]>) -> Result<Graph> {
        if self.upsample.is_empty() {
            return Err(invalid("at least one upsampling stage is required"));
        }
        let (width, _, _) = self.input.dimensions(false)?;
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("dac_decoder");
        let batch = graph.symbol("audio_batch")?;
        let frames = graph.symbol("codec_frames")?;
        let latent = if let Some(codebooks) = codebooks {
            let codes = graph.input(
                "audio_codes",
                DataType::Int64,
                vec![batch, codebooks.len().into(), frames],
            )?;
            from_codes(&mut graph.ops(), &codes, codebooks, width)?
        } else {
            graph.input(
                "quantized_representation",
                FLOAT,
                vec![batch, width.into(), frames],
            )?
        };
        let mut op = graph.ops();
        let x = self.synthesize(&mut op, &latent, false)?;
        let x = op.unary("Tanh", &x)?;
        let audio = op.onnx("Squeeze", &[(&x).into(), Input::Ints(&[1])], &[])?;
        graph.output("audio_values", &audio)?;
        graph.finish()
    }

    fn synthesize(
        &self,
        op: &mut OpBuilder<'_>,
        latent: &Value,
        exact_stride: bool,
    ) -> Result<Value> {
        let (width, mut channels, _) = self.input.dimensions(false)?;
        let mut x = self.input.same_length(op, latent, [width, channels], 1)?;
        for (i, stage) in self.upsample.iter().enumerate() {
            (x, channels) = op.with_scope(format!("upsample/{i}"), |op| {
                stage.forward(op, &x, channels, exact_stride)
            })?;
        }
        let x = snake(op, &x, &self.output_alpha, channels)?;
        self.output.same_length(op, &x, [channels, 1], 1)
    }
}

fn from_codes(
    op: &mut OpBuilder<'_>,
    codes: &Value,
    codebooks: &[DacCodebook],
    width: usize,
) -> Result<Value> {
    let mut result = None;
    for (i, codebook) in codebooks.iter().enumerate() {
        let x = op.with_scope(format!("quantizers/{i}"), |op| {
            let (table, vocab, dim) = codebook.read(op)?;
            let indices = op.onnx(
                "Gather",
                &[codes.into(), Input::I64(i as i64)],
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
            let rows = embedding(op, &table, &indices)?;
            codebook.projection.same_length(op, &rows, [dim, width], 1)
        })?;
        result = Some(match result {
            None => x,
            Some(prev) => op.add(&prev, &x)?,
        });
    }
    result.ok_or_else(|| invalid("select a nonempty codebook prefix"))
}

impl DacCodebook {
    fn read(&self, op: &mut OpBuilder<'_>) -> Result<(Value, usize, usize)> {
        let b = self.table.binding();
        let &[vocab, dim] = b.logical_shape.as_slice() else {
            return Err(invalid(format!("codebook {:?} must be rank two", b.name)));
        };
        if !is_original_float(&self.table, &[vocab, dim]) {
            return Err(invalid(format!(
                "codebook {:?} must be a dense Float32 matrix, got {:?} {:?}",
                b.name, b.storage_dtype, b.storage_shape
            )));
        }
        Ok((read_parameter(op, &self.table, FLOAT)?, vocab, dim))
    }
}

fn embedding(op: &mut OpBuilder<'_>, table: &Value, indices: &Value) -> Result<Value> {
    let rows = op.onnx("Gather", &[table.into(), indices.into()], &[])?;
    op.transpose(&rows, &[0, 2, 1])
}

impl DacUpsample {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        exact_stride: bool,
    ) -> Result<(Value, usize)> {
        let (input, output, kernel) = self.convolution.dimensions(true)?;
        if input != channels || self.stride < 2 || self.stride.checked_mul(2) != Some(kernel) {
            return Err(invalid(format!(
                "upsampler {:?} takes {input} channels, stride {} and kernel {kernel}; expected {channels} channels, stride >= 2 and a kernel twice the stride",
                self.convolution.weight.binding().name,
                self.stride
            )));
        }
        let x = snake(op, x, &self.alpha, channels)?;
        let mut x = self.convolution.transpose(
            op,
            &x,
            self.stride,
            self.stride.div_ceil(2),
            usize::from(exact_stride) * (self.stride % 2),
        )?;
        for residual in &self.residuals {
            x = residual.forward(op, &x, output)?;
        }
        Ok((x, output))
    }
}

impl DacResidual {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value, channels: usize) -> Result<Value> {
        let y = snake(op, x, &self.first_alpha, channels)?;
        let y = self
            .dilated
            .same_length(op, &y, [channels; 2], self.dilation)?;
        let y = snake(op, &y, &self.second_alpha, channels)?;
        let y = self.pointwise.same_length(op, &y, [channels; 2], 1)?;
        op.add(x, &y)
    }
}

fn snake(op: &mut OpBuilder<'_>, x: &Value, alpha: &Parameter, channels: usize) -> Result<Value> {
    if !is_original_float(alpha, &[1, channels, 1]) {
        let b = alpha.binding();
        return Err(invalid(format!(
            "Snake alpha {:?} needs Float32 [1, {channels}, 1], got {:?} {:?}",
            b.name, b.storage_dtype, b.storage_shape
        )));
    }
    let alpha = read_parameter(op, alpha, FLOAT)?;
    let angle = op.mul(&alpha, x)?;
    let sine = op.unary("Sin", &angle)?;
    let square = op.mul(&sine, &sine)?;
    let denominator = op.onnx("Add", &[(&alpha).into(), Input::F32(1e-9)], &[])?;
    let inverse = op.unary("Reciprocal", &denominator)?;
    let scaled = op.mul(&inverse, &square)?;
    op.add(x, &scaled)
}
