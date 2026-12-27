use super::*;
use nxrt_mobius::{
    models::spatial_prompt_encoder::PromptAttention,
    nn::{LayerNorm, ProjectionPair},
};

impl Bindings<'_, Config> {
    fn block(&self, n: &str, c: usize, heads: usize) -> Result<ContextBlock> {
        let norm = |j| -> Result<LayerNorm> {
            let name = format!("{n}.norm{j}");
            Ok(LayerNorm::new(
                self.parameter(format!("{name}.weight"), &[c])?,
                Some(self.parameter(format!("{name}.bias"), &[c])?),
                1e-5,
                self.dtype,
            )?)
        };
        let attention = |j, d| -> Result<PromptAttention> {
            let name = format!("{n}.attn{j}");
            Ok(PromptAttention {
                query: self.linear(&format!("{name}.to_q"), c, c, false)?,
                key: self.linear(&format!("{name}.to_k"), d, c, false)?,
                value: self.linear(&format!("{name}.to_v"), d, c, false)?,
                output: self.linear(&format!("{name}.to_out.0"), c, c, true)?,
            })
        };
        Ok(ContextBlock {
            frame_layout: self.config.frame_layout,
            heads: heads.try_into()?,
            norms: [norm(1)?, norm(2)?, norm(3)?],
            spatial: attention(1, c)?,
            context: attention(
                2,
                self.config.cross.context("missing cross attention width")?,
            )?,
            value_gate: ProjectionPair::concatenated(
                self.linear(&format!("{n}.ff.net.0.proj"), c, c * 8, true)?,
                [c * 4; 2],
            )?,
            output: self.linear(&format!("{n}.ff.net.2"), c * 4, c, true)?,
        })
    }

    fn transformer(&self, n: &str, j: usize) -> Result<SpatialTransformer> {
        let c = self.config.widths[j];
        let a = format!("{n}.proj_in");
        let b = format!("{n}.proj_out");
        let projections = if self.config.affine {
            RasterProjection::Affine([self.linear(&a, c, c, true)?, self.linear(&b, c, c, true)?])
        } else {
            RasterProjection::Pointwise([self.conv(&a, c, c, 1, 1)?, self.conv(&b, c, c, 1, 1)?])
        };
        Ok(SpatialTransformer {
            norm: self.norm(&format!("{n}.norm"), 1e-6),
            projections,
            layers: (0..self.config.depths[j])
                .map(|k| {
                    self.block(
                        &format!("{n}.transformer_blocks.{k}"),
                        c,
                        self.config.heads[j],
                    )
                })
                .collect::<Result<_>>()?,
        })
    }

    fn attention(&self, n: &str, j: usize) -> Result<UnetAttention> {
        if self.config.cross.is_some() {
            return Ok(UnetAttention::Context(Box::new(self.transformer(n, j)?)));
        }
        let (norm, attention) = self.raster_attention(n, self.config.widths[j], self.config.eps)?;
        Ok(UnetAttention::Raster {
            norm,
            attention: Box::new(attention),
            heads: i64::try_from(self.config.heads[j])?,
        })
    }
    fn stages(&self, up: bool) -> Result<Vec<ResolutionStage>> {
        let cfg = self.config;
        let kind = if up { "up" } else { "down" };
        let layout = if up { &cfg.up } else { &cfg.down };
        let mut width = if up {
            cfg.widths[layout.len() - 1]
        } else {
            cfg.widths[0]
        };
        layout
            .iter()
            .enumerate()
            .map(|(i, &attend)| {
                let j = if up { layout.len() - 1 - i } else { i };
                let out = cfg.widths[j];
                let entry = cfg.widths[j.saturating_sub(1)];
                let name = format!("{kind}_blocks.{i}");
                let mut layers = Vec::new();
                for k in 0..cfg.layers + usize::from(up) {
                    let skip = if !up {
                        0
                    } else if k == cfg.layers {
                        entry
                    } else {
                        out
                    };
                    layers.push(ConditionedLayer {
                        residual: self.residual(
                            &format!("{name}.resnets.{k}"),
                            width + skip,
                            out,
                        )?,
                        attention: attend
                            .then(|| self.attention(&format!("{name}.attentions.{k}"), j))
                            .transpose()?,
                    });
                    width = out;
                }
                let transition = (i + 1 < layout.len())
                    .then(|| {
                        self.conv(
                            &format!("{name}.{kind}samplers.0.conv"),
                            out,
                            out,
                            3,
                            if up { 1 } else { 2 },
                        )
                    })
                    .transpose()?;
                Ok(ResolutionStage { layers, transition })
            })
            .collect()
    }

    pub fn model(&self) -> Result<ConditionalUnet> {
        let c = self.config;
        let first = c.widths[0];
        let j = c.widths.len() - 1;
        let last = c.widths[j];
        Ok(ConditionalUnet {
            channels: c.channels,
            input: self.conv("conv_in", c.channels, first, 3, 1)?,
            time: TimeEmbedding {
                features: features(first),
                input: self.linear("time_embedding.linear_1", first, c.time, true)?,
                output: self.linear("time_embedding.linear_2", c.time, c.time, true)?,
                dtype: self.dtype,
            },
            down: self.stages(false)?,
            middle: vec![
                ConditionedLayer {
                    residual: self.residual("mid_block.resnets.0", last, last)?,
                    attention: c
                        .mid_attention
                        .then(|| self.attention("mid_block.attentions.0", j))
                        .transpose()?,
                },
                ConditionedLayer {
                    residual: self.residual("mid_block.resnets.1", last, last)?,
                    attention: None,
                },
            ],
            up: self.stages(true)?,
            norm: self.norm("conv_norm_out", c.eps),
            output: self.conv("conv_out", first, c.channels, 3, 1)?,
        })
    }
}
