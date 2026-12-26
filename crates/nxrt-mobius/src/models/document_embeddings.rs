//! Padding-aware token embeddings and a projected six-field bounding-box stream.

use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{LayerNorm, Linear, read_parameter_rows},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct DocumentEmbeddings {
    pub words: Parameter,
    pub text_positions: Parameter,
    pub segments: Parameter,
    pub box_positions: Parameter,
    /// Coordinate tables in x, y, height, width order.
    pub box_fields: [Parameter; 4],
    pub box_projection: Linear,
    pub text_norm: LayerNorm,
    pub box_norm: LayerNorm,
    pub padding_id: i64,
}

impl DocumentEmbeddings {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let seq = graph.symbol("sequence")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![batch, seq])?;
        let segments = graph.input("token_type_ids", DataType::Int64, vec![batch, seq])?;
        let boxes = graph.input("bbox", DataType::Int64, vec![batch, seq, 4.into()])?;
        let (text, layout) = self.forward(&mut graph.ops(), &ids, &segments, &boxes)?;
        graph.output("text_embeddings", &text)?;
        graph.output("layout_embeddings", &layout)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ids: &Value,
        segments: &Value,
        boxes: &Value,
    ) -> Result<(Value, Value)> {
        let padding = op.onnx("Equal", &[ids.into(), Input::I64(self.padding_id)], &[])?;
        let nonpadding = op.unary("Not", &padding)?;
        let steps = op.cast(&nonpadding, DataType::Int64)?;
        let counts = op.onnx("CumSum", &[(&steps).into(), Input::I64(1)], &[])?;
        let counts = op.mul(&counts, &steps)?;
        let positions = op.onnx("Add", &[(&counts).into(), Input::I64(self.padding_id)], &[])?;
        let lookup = |op: &mut OpBuilder<'_>, table: &Parameter, indices: &Value| {
            read_parameter_rows(op, table, indices, DataType::Float32)
        };
        let words = lookup(op, &self.words, ids)?;
        let types = lookup(op, &self.segments, segments)?;
        let text_pos = lookup(op, &self.text_positions, &positions)?;
        let text = op.add(&words, &types)?;
        let text = op.add(&text, &text_pos)?;
        let text = self.text_norm.forward(op, text)?;
        let mut coordinate = |index| {
            op.onnx(
                "Gather",
                &[boxes.into(), Input::I64(index)],
                &[("axis", Attribute::Int(-1))],
            )
        };
        let [left, top, right, bottom] = [
            coordinate(0)?,
            coordinate(1)?,
            coordinate(2)?,
            coordinate(3)?,
        ];
        let height = op.sub(&bottom, &top)?;
        let width = op.sub(&right, &left)?;
        let fields = [left, top, right, bottom, height, width];
        let axes = [0, 1, 0, 1, 2, 3];
        let columns = axes
            .into_iter()
            .zip(fields.iter())
            .map(|(axis, field)| lookup(op, &self.box_fields[axis], field))
            .collect::<Result<Vec<_>>>()?;
        let columns = columns.iter().map(Input::Value).collect::<Vec<_>>();
        let layout = op.onnx("Concat", &columns, &[("axis", Attribute::Int(-1))])?;
        let layout = self.box_projection.forward(op, layout)?;
        let box_pos = lookup(op, &self.box_positions, &positions)?;
        let layout = op.add(&layout, &box_pos)?;
        Ok((text, self.box_norm.forward(op, layout)?))
    }
}
