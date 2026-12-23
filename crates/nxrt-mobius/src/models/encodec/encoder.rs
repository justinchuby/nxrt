//! Strided SEANet analysis and residual nearest-codebook encoding.

use super::{
    CodecConvolution, CodecConvolutionPolicy, CodecLstm, CodecResidual, FLOAT, check, invalid,
    recurrent_stack,
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    models::absolute_seq2seq::unsqueeze,
    nn::read_parameter,
};
use nxrt_ir::{Attribute, Graph};

pub struct CodecDownsample {
    pub convolution: CodecConvolution,
    pub stride: usize,
    pub residuals: Vec<CodecResidual>,
}

pub struct EncodecEncoder {
    pub audio_channels: usize,
    pub input: CodecConvolution,
    pub downsample: Vec<CodecDownsample>,
    pub recurrent: Vec<CodecLstm>,
    pub output: CodecConvolution,
    pub codebooks: Vec<Parameter>,
    pub convolution_policy: CodecConvolutionPolicy,
    pub audio_scale: bool,
}

impl EncodecEncoder {
    /// Encode one pre-padded chunk `input_values` `[batch, channels, samples]`
    /// into `audio_codes` `[batch, quantizers, frames]` and, when configured,
    /// `audio_scale` `[batch, 1]`. Each call starts a new recurrent sequence.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        if self.audio_channels == 0
            || self.downsample.is_empty()
            || self.recurrent.is_empty()
            || self.codebooks.is_empty()
        {
            return Err(invalid(
                "encoder requires audio channels, downsampling, recurrence and codebooks",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("encodec_chunk_encoder");
        let batch = graph.symbol("audio_batch")?;
        let samples = graph.symbol("audio_samples")?;
        let input = graph.input(
            "input_values",
            FLOAT,
            vec![batch, self.audio_channels.into(), samples],
        )?;
        let mut op = graph.ops();
        let (x, scale) = if self.audio_scale {
            let mono = op.onnx("ReduceMean", &[(&input).into(), Input::Ints(&[1])], &[])?;
            let square = op.mul(&mono, &mono)?;
            let mean = op.onnx("ReduceMean", &[(&square).into(), Input::Ints(&[2])], &[])?;
            let scale = op.unary("Sqrt", &mean)?;
            let scale = op.onnx("Add", &[(&scale).into(), Input::F32(1e-8)], &[])?;
            let x = op.div(&input, &scale)?;
            let scale = op.onnx("Squeeze", &[(&scale).into(), Input::Ints(&[2])], &[])?;
            (x, Some(scale))
        } else {
            (input, None)
        };
        let (mut x, mut channels) =
            self.input
                .forward(&mut op, &x, self.audio_channels, 1, self.convolution_policy)?;
        for (i, stage) in self.downsample.iter().enumerate() {
            (x, channels) = op.with_scope(format!("downsample/{i}"), |op| {
                stage.forward(op, x, channels, self.convolution_policy)
            })?;
        }
        let x = recurrent_stack(&mut op, &x, channels, &self.recurrent)?;
        let x = op.unary("Elu", &x)?;
        let (x, width) = self
            .output
            .forward(&mut op, &x, channels, 1, self.convolution_policy)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let codes = quantize(&mut op, x, width, &self.codebooks)?;
        graph.output("audio_codes", &codes)?;
        if let Some(scale) = scale {
            graph.output("audio_scale", &scale)?;
        }
        graph.finish()
    }
}

impl CodecDownsample {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        channels: usize,
        policy: CodecConvolutionPolicy,
    ) -> Result<(Value, usize)> {
        for block in &self.residuals {
            x = block.forward(op, x, channels, policy)?;
        }
        let x = op.unary("Elu", &x)?;
        self.convolution
            .strided(op, &x, channels, 1, self.stride, policy)
    }
}

fn quantize(
    op: &mut OpBuilder<'_>,
    mut residual: Value,
    width: usize,
    codebooks: &[Parameter],
) -> Result<Value> {
    let vocab = *codebooks[0]
        .binding()
        .logical_shape
        .first()
        .ok_or_else(|| invalid("codebook requires vocabulary rows"))?;
    let mut encoded = Vec::with_capacity(codebooks.len());
    for (i, codebook) in codebooks.iter().enumerate() {
        let next = op.with_scope(format!("quantizers/{i}"), |op| {
            check(codebook, &[vocab, width])?;
            let table = read_parameter(op, codebook, FLOAT)?;
            let square = op.mul(&residual, &residual)?;
            let squared_states =
                op.onnx("ReduceSum", &[(&square).into(), Input::Ints(&[-1])], &[])?;
            let doubled = op.onnx("Mul", &[Input::F32(2.), (&residual).into()], &[])?;
            let transpose = op.transpose(&table, &[1, 0])?;
            let cross = op.matmul(&doubled, &transpose)?;
            let square = op.mul(&table, &table)?;
            let squared_table = op.onnx(
                "ReduceSum",
                &[(&square).into(), Input::Ints(&[1])],
                &[("keepdims", Attribute::Int(0))],
            )?;
            let distances = op.sub(&squared_states, &cross)?;
            let distances = op.add(&distances, &squared_table)?;
            let negative = op.unary("Neg", &distances)?;
            let code = op.onnx(
                "ArgMax",
                &[(&negative).into()],
                &[
                    ("axis", Attribute::Int(-1)),
                    ("keepdims", Attribute::Int(0)),
                    ("select_last_index", Attribute::Int(0)),
                ],
            )?;
            let code_bank = unsqueeze(op, &code, &[1])?;
            let next_residual = if i + 1 == codebooks.len() {
                None
            } else {
                let selected = op.onnx("Gather", &[(&table).into(), (&code).into()], &[])?;
                Some(op.sub(&residual, &selected)?)
            };
            Ok((code_bank, next_residual))
        })?;
        encoded.push(next.0);
        if let Some(next) = next.1 {
            residual = next;
        }
    }
    let inputs: Vec<_> = encoded.iter().map(Input::Value).collect();
    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])
}
