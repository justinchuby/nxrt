use super::{ClipModel, ClsModule, ProjectorModule, bad, token_at};
use crate::{
    Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    nn::{LayerNorm, Linear},
};
use nxrt_ir::{DataType, Graph};

/// Read the leading class token without normalizing the exposed token sequence.
pub struct PooledVisionTower {
    backbone: ClipModel,
    pool_norm: LayerNorm,
    projection: Option<Linear>,
}

pub struct PooledVisionFeatures {
    pub hidden: Value,
    pub pooled: Value,
}

impl PooledVisionTower {
    pub fn new(
        backbone: ClipModel,
        pool_norm: LayerNorm,
        projection: Option<Linear>,
    ) -> Result<Self> {
        if !matches!(backbone.encoder.class_token, ClsModule::Prefix(_))
            || !matches!(backbone.projector, ProjectorModule::EncoderTokens)
            || backbone.encoder.frames != 1
            || backbone.row_break.is_some()
            || projection
                .as_ref()
                .is_some_and(|p| p.input_width() != backbone.projected)
        {
            return Err(bad(
                "pooled vision readout",
                "requires a single-image backbone with a leading class token and a projection matching its hidden width",
            ));
        }
        Ok(Self {
            backbone,
            pool_norm,
            projection,
        })
    }

    pub fn encode(&self, op: &mut OpBuilder<'_>, pixels: Value) -> Result<PooledVisionFeatures> {
        let hidden = self
            .backbone
            .encoder
            .forward(op, pixels, None)?
            .encoder_features;
        let cls = token_at(op, &hidden, 0)?;
        let pooled = self.pool_norm.forward(op, cls)?;
        let pooled = if let Some(projection) = &self.projection {
            projection.forward(op, pooled)?
        } else {
            pooled
        };
        Ok(PooledVisionFeatures { hidden, pooled })
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("pooled_vision");
        let outputs = self.encode_images(&mut graph)?;
        if self.projection.is_some() {
            graph.output("image_embeds", &outputs.pooled)?;
            graph.output("last_hidden_state", &outputs.hidden)?;
        } else {
            graph.output("last_hidden_state", &outputs.hidden)?;
            graph.output("pooler_output", &outputs.pooled)?;
        }
        graph.finish()
    }

    pub(super) fn projection_width(&self) -> Option<usize> {
        self.projection.as_ref().map(Linear::output_width)
    }

    pub(super) fn encode_images(&self, graph: &mut GraphBuilder) -> Result<PooledVisionFeatures> {
        let batch = graph.symbol("images")?;
        let pixel = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![
                batch,
                3.into(),
                (self.backbone.encoder.grid.height * self.backbone.patch_size).into(),
                (self.backbone.encoder.grid.width * self.backbone.patch_size).into(),
            ],
        )?;
        self.encode(&mut graph.ops(), pixel)
    }
}
