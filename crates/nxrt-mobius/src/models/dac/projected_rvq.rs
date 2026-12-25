//! Float32 affine residual codebooks and their waveform synthesis path.
use super::{DacDecoder, FLOAT, invalid};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct ProjectedCodebook {
    pub table: Parameter,
    pub output: Linear,
}

impl ProjectedCodebook {
    fn decode(&self, op: &mut OpBuilder<'_>, indices: &Value) -> Result<Value> {
        let binding = self.table.binding();
        let [vocab, dim] = *binding.logical_shape.as_slice() else {
            return Err(invalid("projected codebook table must be rank two"));
        };
        if dim != self.output.input_width() {
            return Err(invalid("codebook width must match its output projection"));
        }
        let table = read_parameter(op, &self.table, FLOAT)?;
        let negative = op.onnx("Less", &[indices.into(), Input::I64(0)], &[])?;
        let indices = op.onnx(
            "Where",
            &[(&negative).into(), Input::I64(vocab as i64), indices.into()],
            &[],
        )?;
        let rows = op.onnx("Gather", &[(&table).into(), (&indices).into()], &[])?;
        self.output.forward(op, rows)
    }
}

pub struct ResidualCodebookEncoder {
    pub input: Linear,
    pub codebook: ProjectedCodebook,
}

/// Encode aligned Float32 `[batch, channels, frames]` latents.
pub fn encode_projected_rvq(
    fusion: &Linear,
    acoustic_width: usize,
    semantic_width: usize,
    books: &[ResidualCodebookEncoder],
    limits: Limits,
) -> Result<Graph> {
    if books.is_empty() || acoustic_width.checked_add(semantic_width) != Some(fusion.input_width())
    {
        return Err(invalid(
            "projected RVQ requires aligned latent widths and at least one book",
        ));
    }
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("audio_batch")?;
    let frames = graph.symbol("codec_frames")?;
    let acoustic = graph.input(
        "acoustic_latents",
        FLOAT,
        vec![batch, acoustic_width.into(), frames],
    )?;
    let semantic = graph.input(
        "semantic_latents",
        FLOAT,
        vec![batch, semantic_width.into(), frames],
    )?;
    let op = &mut graph.ops();
    let joined = op.onnx(
        "Concat",
        &[(&acoustic).into(), (&semantic).into()],
        &[("axis", Attribute::Int(1))],
    )?;
    let joined = op.transpose(&joined, &[0, 2, 1])?;
    let mut residual = fusion.forward(op, joined)?;
    let mut codes = Vec::with_capacity(books.len());
    for (i, stage) in books.iter().enumerate() {
        let shape = &stage.codebook.table.binding().logical_shape;
        if shape.len() != 2
            || shape[1] != stage.input.output_width()
            || stage.input.input_width() != fusion.output_width()
            || stage.codebook.output.output_width() != fusion.output_width()
        {
            return Err(invalid(format!(
                "projected RVQ book {i} does not match the latent width or table geometry"
            )));
        }
        let x = stage.input.forward(op, residual.clone())?;
        let table = read_parameter(op, &stage.codebook.table, FLOAT)?;
        let squared_norm = |op: &mut OpBuilder<'_>, x: &Value, keepdims| {
            let square = op.mul(x, x)?;
            op.onnx(
                "ReduceSum",
                &[(&square).into(), Input::Ints(&[-1])],
                &[("keepdims", Attribute::Int(keepdims))],
            )
        };
        let x_norm = squared_norm(op, &x, 1)?;
        let table_norm = squared_norm(op, &table, 0)?;
        let table = op.transpose(&table, &[1, 0])?;
        let scaled = op.onnx("Mul", &[Input::F32(2.), (&x).into()], &[])?;
        let dot = op.matmul(&scaled, &table)?;
        let distance = op.sub(&x_norm, &dot)?;
        let distance = op.add(&distance, &table_norm)?;
        let score = op.unary("Neg", &distance)?;
        let code = op.onnx(
            "ArgMax",
            &[(&score).into()],
            &[
                ("axis", Attribute::Int(-1)),
                ("keepdims", Attribute::Int(0)),
            ],
        )?;
        if i + 1 < books.len() {
            let reconstructed = stage.codebook.decode(op, &code)?;
            residual = op.sub(&residual, &reconstructed)?;
        }
        codes.push(op.onnx("Unsqueeze", &[(&code).into(), Input::Ints(&[1])], &[])?);
    }
    let inputs = codes.iter().map(Input::Value).collect::<Vec<_>>();
    let codes = op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])?;
    graph.output("audio_codes", &codes)?;
    graph.finish()
}

/// Decode Int64 `[batch, books, frames]` codes to unclipped `[batch, 1, samples]`.
pub fn decode_projected_rvq(
    books: &[ProjectedCodebook],
    acoustic: &Linear,
    decoder: &DacDecoder,
    limits: Limits,
) -> Result<Graph> {
    let (width, _, _) = decoder.input.dimensions(false)?;
    if books.is_empty()
        || decoder.upsample.is_empty()
        || acoustic.output_width() != width
        || books
            .iter()
            .any(|book| book.output.output_width() != acoustic.input_width())
    {
        return Err(invalid(
            "projected waveform synthesis needs matching book and acoustic widths, a nonempty book prefix and at least one upsampler",
        ));
    }
    let mut graph = GraphBuilder::new(limits);
    let batch = graph.symbol("audio_batch")?;
    let frames = graph.symbol("codec_frames")?;
    let codes = graph.input(
        "audio_codes",
        DataType::Int64,
        vec![batch, books.len().into(), frames],
    )?;
    let op = &mut graph.ops();
    let mut result = None;
    for (i, book) in books.iter().enumerate() {
        let indices = op.onnx(
            "Gather",
            &[(&codes).into(), Input::I64(i as i64)],
            &[("axis", Attribute::Int(1))],
        )?;
        let x = book.decode(op, &indices)?;
        result = Some(match result {
            Some(previous) => op.add(&previous, &x)?,
            None => x,
        });
    }
    let x = acoustic.forward(
        op,
        result.ok_or_else(|| invalid("select a nonempty projected book prefix"))?,
    )?;
    let x = op.transpose(&x, &[0, 2, 1])?;
    let waveform = decoder.synthesize(op, &x, true)?;
    graph.output("audio_values", &waveform)?;
    graph.finish()
}
