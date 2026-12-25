//! Project frame rows and compact the valid prefix or arbitrary valid rows.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module},
    nn::Linear,
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct MaskedProjection {
    pub projection: Linear,
    pub dtype: DataType,
}

impl MaskedProjection {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = i64::try_from(self.projection.output_width()).map_err(|_| {
            MobiusError::InvalidArgument("packed projection output width exceeds Int64".into())
        })?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("frames")?;
        let x = graph.input(
            "audio_hidden_states",
            self.dtype,
            vec![batch, frames, self.projection.input_width().into()],
        )?;
        let keep = graph.input("audio_attention_mask", DataType::Bool, vec![batch, frames])?;
        let op = &mut graph.ops();
        let y = self.projection.forward(op, x)?;
        let rows = op.reshape_to(&y, &[-1, width])?;
        let keep = op.reshape_to(&keep, &[-1])?;
        let packed = op.onnx(
            "Compress",
            &[(&rows).into(), (&keep).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        graph.output("media_features", &packed)?;
        graph.finish()
    }
}
