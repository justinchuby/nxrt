use super::{AudioConvolution, DacCodebook, DacResidual, FLOAT, embedding, invalid, snake};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
};
use nxrt_ir::{Attribute, Graph};

pub struct DacQuantizer {
    pub input: AudioConvolution,
    pub codebook: DacCodebook,
}

pub struct DacDownsample {
    pub residuals: Vec<DacResidual>,
    pub alpha: Parameter,
    pub convolution: AudioConvolution,
    pub stride: usize,
}

pub struct DacEncoder {
    pub input: AudioConvolution,
    pub downsample: Vec<DacDownsample>,
    pub output_alpha: Parameter,
    pub output: AudioConvolution,
    pub quantizers: Vec<DacQuantizer>,
}

impl DacEncoder {
    /// Encode Float32 mono `input_values` `[batch, 1, samples]` into
    /// `quantized_representation` `[batch, width, frames]`, Int64
    /// `audio_codes` `[batch, quantizers, frames]`, and `projected_latents`
    /// `[batch, quantizers * codebook_dim, frames]`.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let [first, remaining @ ..] = self.quantizers.as_slice() else {
            return Err(invalid("select a nonempty encoder codebook prefix"));
        };
        if self.downsample.is_empty() {
            return Err(invalid(
                "at least one encoder downsampling stage is required",
            ));
        }
        let (_, mut channels, _) = self.input.dimensions(false)?;
        let (_, width, _) = self.output.dimensions(false)?;
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("dac_encoder");
        let batch = graph.symbol("audio_batch")?;
        let samples = graph.symbol("audio_samples")?;
        let signal = graph.input("input_values", FLOAT, vec![batch, 1.into(), samples])?;
        let mut op = graph.ops();
        let mut x = self.input.same_length(&mut op, &signal, [1, channels], 1)?;
        for (i, stage) in self.downsample.iter().enumerate() {
            (x, channels) = op.with_scope(format!("downsample/{i}"), |op| {
                stage.forward(op, x, channels)
            })?;
        }
        let x = snake(&mut op, &x, &self.output_alpha, channels)?;
        let mut residual = self.output.same_length(&mut op, &x, [channels, width], 1)?;
        let (mut last, first_codes, first_latent) =
            op.with_scope("quantizers/0", |op| first.forward(op, &residual, width))?;
        let mut sum = last.clone();
        let mut codes = vec![first_codes];
        let mut latents = vec![first_latent];
        for (i, quantizer) in remaining.iter().enumerate() {
            residual = op.sub(&residual, &last)?;
            let (selected, code, projected) = op
                .with_scope(format!("quantizers/{}", i + 1), |op| {
                    quantizer.forward(op, &residual, width)
                })?;
            sum = op.add(&sum, &selected)?;
            last = selected;
            codes.push(code);
            latents.push(projected);
        }
        let codes = concatenate(&mut op, &codes)?;
        let latents = concatenate(&mut op, &latents)?;
        graph.output("quantized_representation", &sum)?;
        graph.output("audio_codes", &codes)?;
        graph.output("projected_latents", &latents)?;
        graph.finish()
    }
}

impl DacDownsample {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        channels: usize,
    ) -> Result<(Value, usize)> {
        let (input, output, kernel) = self.convolution.dimensions(false)?;
        if input != channels || self.stride < 2 || self.stride.checked_mul(2) != Some(kernel) {
            return Err(invalid(format!(
                "downsampler {:?} takes {input} channels, stride {} and kernel {kernel}; expected {channels} channels, stride >= 2 and a kernel twice the stride",
                self.convolution.weight.binding().name,
                self.stride
            )));
        }
        for residual in &self.residuals {
            x = residual.forward(op, &x, channels)?;
        }
        let x = snake(op, &x, &self.alpha, channels)?;
        let x = self.convolution.apply(
            op,
            &x,
            self.stride as i64,
            1,
            self.stride.div_ceil(2) as i64,
        )?;
        Ok((x, output))
    }
}

impl DacQuantizer {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        residual: &Value,
        width: usize,
    ) -> Result<(Value, Value, Value)> {
        let (table, _, dim) = self.codebook.read(op)?;
        let latents = self.input.same_length(op, residual, [width, dim], 1)?;
        let projected_rows = op.transpose(&latents, &[0, 2, 1])?;
        let unit_rows = normalize(op, &projected_rows)?;
        let unit_table = normalize(op, &table)?;
        let left_norm = squared_norm(op, &unit_rows, true)?;
        let right_norm = squared_norm(op, &unit_table, false)?;
        let doubled = op.onnx("Mul", &[Input::F32(2.), (&unit_rows).into()], &[])?;
        let transposed = op.transpose(&unit_table, &[1, 0])?;
        let cross = op.matmul(&doubled, &transposed)?;
        let distance = op.sub(&left_norm, &cross)?;
        let negative = op.unary("Neg", &distance)?;
        let scores = op.add(&negative, &right_norm)?;
        let codes = op.onnx(
            "ArgMax",
            &[(&scores).into()],
            &[
                ("axis", Attribute::Int(-1)),
                ("keepdims", Attribute::Int(0)),
                ("select_last_index", Attribute::Int(0)),
            ],
        )?;
        let rows = embedding(op, &table, &codes)?;
        // Keep the source's forward rounding of the straight-through expression.
        let delta = op.sub(&rows, &latents)?;
        let rows = op.add(&latents, &delta)?;
        let selected = self
            .codebook
            .projection
            .same_length(op, &rows, [dim, width], 1)?;
        let codes = op.onnx("Unsqueeze", &[(&codes).into(), Input::Ints(&[1])], &[])?;
        Ok((selected, codes, latents))
    }
}

fn normalize(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let norms = op.onnx("ReduceL2", &[x.into(), Input::Ints(&[-1])], &[])?;
    let denom = op.onnx("Max", &[(&norms).into(), Input::F32(1e-12)], &[])?;
    op.div(x, &denom)
}

fn squared_norm(op: &mut OpBuilder<'_>, x: &Value, keepdims: bool) -> Result<Value> {
    let squares = op.mul(x, x)?;
    op.onnx(
        "ReduceSum",
        &[(&squares).into(), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(i64::from(keepdims)))],
    )
}

fn concatenate(op: &mut OpBuilder<'_>, values: &[Value]) -> Result<Value> {
    if let [only] = values {
        return Ok(only.clone());
    }
    let inputs: Vec<Input<'_>> = values.iter().map(Into::into).collect();
    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])
}
