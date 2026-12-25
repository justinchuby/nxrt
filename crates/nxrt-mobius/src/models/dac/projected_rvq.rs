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
