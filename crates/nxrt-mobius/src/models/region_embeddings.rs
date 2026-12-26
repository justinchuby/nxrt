//! Independently normalized region appearance and box projections.

use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    nn::{LayerNorm, Linear},
};
use nxrt_ir::{DataType, Dim, Graph};

pub struct RegionEmbeddings {
    pub appearance: Linear,
    pub appearance_norm: LayerNorm,
    pub boxes: Linear,
    pub box_norm: LayerNorm,
}

impl RegionEmbeddings {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let (appearance, boxes) = self.inputs(&mut graph, batch)?;
        let regions = self.forward(&mut graph.ops(), appearance, boxes)?;
        graph.output("visual_embeddings", &regions)?;
        graph.finish()
    }

    pub(super) fn inputs(&self, graph: &mut GraphBuilder, batch: Dim) -> Result<(Value, Value)> {
        let regions = graph.symbol("regions")?;
        let appearance = graph.input(
            "visual_feats",
            DataType::Float32,
            vec![batch, regions, self.appearance.input_width().into()],
        )?;
        let boxes = graph.input(
            "visual_pos",
            DataType::Float32,
            vec![batch, regions, self.boxes.input_width().into()],
        )?;
        Ok((appearance, boxes))
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        appearance: Value,
        boxes: Value,
    ) -> Result<Value> {
        if self.appearance.output_width() != self.boxes.output_width() {
            return Err(crate::MobiusError::InvalidArgument(
                "region appearance and box projections must produce the same hidden width".into(),
            ));
        }
        let appearance = self.appearance.forward(op, appearance)?;
        let appearance = self.appearance_norm.forward(op, appearance)?;
        let boxes = self.boxes.forward(op, boxes)?;
        let boxes = self.box_norm.forward(op, boxes)?;
        let sum = op.add(&appearance, &boxes)?;
        op.onnx("Mul", &[(&sum).into(), Input::F32(0.5)], &[])
    }
}
