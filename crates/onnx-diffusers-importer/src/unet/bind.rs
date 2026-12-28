use super::*;
use nxrt_mobius::nn::{LayerNorm, ProjectionPair};

impl Bindings<'_, Config> {
    fn block_norm(&self, name: &str, c: usize) -> Result<LayerNorm> {
        Ok(LayerNorm::new(
            self.parameter(format!("{name}.weight"), &[c])?,
            Some(self.parameter(format!("{name}.bias"), &[c])?),
            1e-5,
            self.dtype,
        )?)
    }
    fn block(&self, n: &str, c: usize, heads: usize, context: usize) -> Result<ContextBlock> {
        let norm = |j| self.block_norm(&format!("{n}.norm{j}"), c);
        let attention = |j, d| self.prompt_attention(&format!("{n}.attn{j}"), c, d, false);
        Ok(ContextBlock {
            frame_layout: self.config.frame_layout,
            heads: heads.try_into()?,
            norms: [norm(1)?, norm(2)?, norm(3)?],
            spatial: attention(1, c)?,
            context: attention(2, context)?,
            value_gate: ProjectionPair::concatenated(
                self.linear(&format!("{n}.ff.net.0.proj"), c, c * 8, true)?,
                [c * 4; 2],
            )?,
            output: self.linear(&format!("{n}.ff.net.2"), c * 4, c, true)?,
        })
    }

    fn transformer(&self, n: &str, j: usize, context: usize) -> Result<SpatialTransformer> {
        let c = self.config.widths[j];
        let a = format!("{n}.proj_in");
        let b = format!("{n}.proj_out");
        let projections = if self.config.affine {
            RasterProjection::Affine([self.linear(&a, c, c, true)?, self.linear(&b, c, c, true)?])
        } else {
            RasterProjection::Pointwise([self.conv(&a, c, c, 1, 1)?, self.conv(&b, c, c, 1, 1)?])
        };
        let temporal = if let Some(t) = &self.config.temporal {
            Some(Box::new(TemporalAttention {
                batch: t.geometry.batch.try_into()?,
                frames: t.geometry.frames.try_into()?,
                position: TimeEmbedding {
                    features: features(c),
                    input: self.linear(&format!("{n}.time_pos_embed.linear_1"), c, c * 4, true)?,
                    output: self.linear(&format!("{n}.time_pos_embed.linear_2"), c * 4, c, true)?,
                    dtype: self.dtype,
                },
                mixer: self.parameter(format!("{n}.time_mixer.mix_factor"), &[1])?,
                layers: (0..self.config.depths[j])
                    .map(|k| {
                        let path = format!("{n}.temporal_transformer_blocks.{k}");
                        Ok(TemporalBlock {
                            norm: self.block_norm(&format!("{path}.norm_in"), c)?,
                            pair: ProjectionPair::concatenated(
                                self.linear(&format!("{path}.ff_in.net.0.proj"), c, c * 8, true)?,
                                [c * 4; 2],
                            )?,
                            output: self.linear(&format!("{path}.ff_in.net.2"), c * 4, c, true)?,
                            block: self.block(
                                &path,
                                c,
                                self.config.heads[j],
                                self.config.cross.context("missing clip context")?,
                            )?,
                        })
                    })
                    .collect::<Result<_>>()?,
            }))
        } else {
            None
        };
        Ok(SpatialTransformer {
            temporal,
            norm: self.norm(&format!("{n}.norm"), 1e-6),
            projections,
            layers: (0..self.config.depths[j])
                .map(|k| {
                    self.block(
                        &format!("{n}.transformer_blocks.{k}"),
                        c,
                        self.config.heads[j],
                        context,
                    )
                })
                .collect::<Result<_>>()?,
        })
    }

    fn attention(&self, base: &str, j: usize, layer: usize) -> Result<UnetAttention> {
        if let Some(audio) = &self.config.audio {
            let routes = &audio.stages[j];
            let layers = routes
                .iter()
                .enumerate()
                .map(|(slot, &source)| {
                    let path = format!("{base}.{}", layer * routes.len() + slot);
                    let width = source.map_or(self.config.widths[j], |i| audio.widths[i]);
                    Ok((source, self.transformer(&path, j, width)?))
                })
                .collect::<Result<_>>()?;
            return Ok(UnetAttention::Context(layers));
        }
        let path = format!("{base}.{layer}");
        let n = &path;
        if let Some(width) = self.config.cross {
            return Ok(UnetAttention::Context(vec![(
                Some(0),
                self.transformer(n, j, width)?,
            )]));
        }
        let (norm, attention) = self.raster_attention(n, self.config.widths[j], self.config.eps)?;
        Ok(UnetAttention::Raster {
            norm,
            attention: Box::new(attention),
            heads: i64::try_from(self.config.heads[j])?,
        })
    }
    fn motion(&self, n: &str, j: usize, middle: bool) -> Result<Option<Box<MotionTransformer>>> {
        let Some(m) = &self.config.motion else {
            return Ok(None);
        };
        let depth = if middle {
            let Some(d) = m.middle else { return Ok(None) };
            d
        } else {
            m.depths[j]
        };
        let c = self.config.widths[j];
        Ok(Some(Box::new(MotionTransformer {
            batch: m.geometry.batch,
            frames: m.geometry.frames,
            norm: self.norm(&format!("{n}.norm"), 1e-6),
            input: self.linear(&format!("{n}.proj_in"), c, c, true)?,
            layers: (0..depth)
                .map(|i| {
                    let path = format!("{n}.transformer_blocks.{i}");
                    Ok((
                        self.block(&path, c, m.heads[j], c)?,
                        self.parameter(format!("{path}.pos_embed.pe"), &[1, m.capacity, c])?,
                    ))
                })
                .collect::<Result<_>>()?,
            output: self.linear(&format!("{n}.proj_out"), c, c, true)?,
        })))
    }
    fn residual_paths(
        &self,
        n: &str,
        input: usize,
        c: usize,
        small_epsilon: bool,
    ) -> Result<(ResidualBlock, Option<Box<TemporalResidual>>)> {
        let Some(t) = &self.config.temporal else {
            return Ok((self.residual(n, input, c)?, None));
        };
        let mut spatial = self.residual(&format!("{n}.spatial_res_block"), input, c)?;
        // Diffusers up-block factories use the 1e-6 constructor default,
        // as do cross-attending down blocks. Plain down and mid use 1e-5.
        let eps = if small_epsilon { 1e-6 } else { 1e-5 };
        for norm in &mut spatial.norms {
            norm.epsilon = eps;
        }
        let path = format!("{n}.temporal_res_block");
        let kernel = |j| -> Result<_> {
            Ok((
                self.parameter(format!("{path}.conv{j}.weight"), &[c, c, 3, 1, 1])?,
                self.parameter(format!("{path}.conv{j}.bias"), &[c])?,
            ))
        };
        Ok((
            spatial,
            Some(Box::new(TemporalResidual {
                batch: t.geometry.batch.try_into()?,
                frames: t.geometry.frames.try_into()?,
                norms: [1, 2].map(|j| self.norm(&format!("{path}.norm{j}"), eps)),
                kernels: [kernel(1)?, kernel(2)?],
                time: self.linear(&format!("{path}.time_emb_proj"), self.config.time, c, true)?,
                mixer: self.parameter(format!("{n}.time_mixer.mix_factor"), &[1])?,
            })),
        ))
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
                    let (residual, temporal) = self.residual_paths(
                        &format!("{name}.resnets.{k}"),
                        width + skip,
                        out,
                        up || attend,
                    )?;
                    layers.push(ConditionedLayer {
                        motion: self.motion(&format!("{name}.motion_modules.{k}"), j, false)?,
                        residual,
                        temporal,
                        attention: attend
                            .then(|| self.attention(&format!("{name}.attentions"), j, k))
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
        let (first_mid, first_time) =
            self.residual_paths("mid_block.resnets.0", last, last, false)?;
        let (last_mid, last_time) =
            self.residual_paths("mid_block.resnets.1", last, last, false)?;
        let geometry = c
            .motion
            .as_ref()
            .map(|m| m.geometry)
            .or_else(|| c.temporal.as_ref().map(|t| t.geometry));
        Ok(ConditionalUnet {
            clips: geometry.map(|g| [g.batch as i64, g.frames as i64]),
            output_channels: c.output_channels,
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
                    motion: self.motion("mid_block.motion_modules.0", j, true)?,
                    residual: first_mid,
                    temporal: first_time,
                    attention: c
                        .mid_attention
                        .then(|| self.attention("mid_block.attentions", j, 0))
                        .transpose()?,
                },
                ConditionedLayer {
                    motion: None,
                    residual: last_mid,
                    temporal: last_time,
                    attention: None,
                },
            ],
            up: self.stages(true)?,
            norm: self.norm("conv_norm_out", c.eps),
            output: self.conv("conv_out", first, c.output_channels, 3, 1)?,
        })
    }
}
