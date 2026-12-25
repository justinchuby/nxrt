//! Project marked sequence rows and compact the requested option ranges.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module},
    nn::{Linear, Softcap},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct MarkedRangeDecision {
    pub projection: Linear,
    pub offsets: [i64; 3],
    pub softcap: Option<Softcap>,
    pub dtype: DataType,
}

impl MarkedRangeDecision {
    /// Marks are one-based. Callers transport valid question types and counts.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = i64::try_from(self.projection.output_width()).map_err(|_| {
            MobiusError::InvalidArgument("decision projection width exceeds Int64".into())
        })?;
        if self.offsets.iter().any(|&v| !(0..width).contains(&v)) {
            return Err(MobiusError::InvalidArgument(
                "decision offsets must index the original projection rows".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let seq = graph.symbol("tokens")?;
        let questions = graph.symbol("questions")?;
        let hidden = graph.input(
            "last_hidden_state",
            DataType::Float32,
            vec![1.into(), seq, self.projection.input_width().into()],
        )?;
        let mark = graph.input("marks", DataType::Int64, vec![1.into(), questions])?;
        let count = graph.input("num_options", DataType::Int64, vec![1.into(), questions])?;
        let kind = graph.input(
            "question_type_ids",
            DataType::Int64,
            vec![1.into(), questions],
        )?;
        let op = &mut graph.ops();
        let mut squeeze = |x| op.onnx("Squeeze", &[Input::Value(x), Input::Ints(&[0])], &[]);
        let hidden = squeeze(&hidden)?;
        let mark = squeeze(&mark)?;
        let count = squeeze(&count)?;
        let kind = squeeze(&kind)?;
        let index = op.onnx("Sub", &[(&mark).into(), Input::I64(1)], &[])?;
        let x = op.onnx("Gather", &[(&hidden).into(), (&index).into()], &[])?;
        let x = op.cast(&x, self.dtype)?;
        let logits = self.projection.forward(op, x)?;
        let logits = match &self.softcap {
            Some(cap) => cap.forward(op, logits)?,
            None => logits,
        };
        let starts = op.onnx("Gather", &[Input::Ints(&self.offsets), (&kind).into()], &[])?;
        let ends = op.add(&starts, &count)?;
        let starts = op.onnx("Unsqueeze", &[(&starts).into(), Input::Ints(&[1])], &[])?;
        let ends = op.onnx("Unsqueeze", &[(&ends).into(), Input::Ints(&[1])], &[])?;
        let columns = op.onnx(
            "Range",
            &[Input::I64(0), Input::I64(width), Input::I64(1)],
            &[],
        )?;
        let lo = op.onnx(
            "GreaterOrEqual",
            &[(&columns).into(), (&starts).into()],
            &[],
        )?;
        let hi = op.onnx("Less", &[(&columns).into(), (&ends).into()], &[])?;
        let selected = op.onnx("And", &[(&lo).into(), (&hi).into()], &[])?;
        let locations = op.unary("NonZero", &selected)?;
        let locations = op.transpose(&locations, &[1, 0])?;
        let scores = op.onnx(
            "GatherND",
            &[(&logits).into(), (&locations).into()],
            &[("batch_dims", Attribute::Int(0))],
        )?;
        graph.output("logits", &scores)?;
        graph.finish()
    }
}
