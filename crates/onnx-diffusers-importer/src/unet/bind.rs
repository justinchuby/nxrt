use super::*;
use nxrt_mobius::{
    builder::Parameter,
    models::{spatial_conv::SpatialProjection, spatial_prompt_encoder::PromptAttention},
    nn::{LayerNorm, ProjectionPair},
};

pub(super) struct Bindings<'a> {
    pub config: &'a Config,
    pub tensors: BTreeMap<String, TensorBinding>,
    pub dtype: DataType,
}

impl Bindings<'_> {
    fn parameter(&self, name: String, shape: &[usize]) -> Result<Parameter> {
        let t = self
            .tensors
            .get(&name)
            .with_context(|| format!("missing original UNet parameter {name}"))?;
        ensure!(
            t.logical_shape == shape,
            "{name} expected {shape:?}, got {:?}",
            t.logical_shape
        );
        Ok(Parameter::new(t.clone()))
    }

    pub fn linear(&self, n: &str, input: usize, out: usize, bias: bool) -> Result<Linear> {
        let w = self.parameter(format!("{n}.weight"), &[out, input])?;
        let b = bias
            .then(|| self.parameter(format!("{n}.bias"), &[out]))
            .transpose()?;
        Ok(Linear::new(w, b, self.dtype)?)
    }

    fn conv(
        &self,
        n: &str,
        input: usize,
        out: usize,
        k: usize,
        stride: usize,
    ) -> Result<SpatialProjection> {
        let weight = format!("{n}.weight");
        let bias = format!("{n}.bias");
        self.parameter(weight.clone(), &[out, input, k, k])?;
        self.parameter(bias.clone(), &[out])?;
        Ok(SpatialProjection {
            weight,
            bias,
            stride,
            padding: k / 2,
            groups: 1,
        })
    }

    fn norm(&self, n: &str, epsilon: f32) -> GroupNorm {
        GroupNorm {
            scale: format!("{n}.weight"),
            bias: format!("{n}.bias"),
            groups: self.config.groups,
            epsilon,
        }
    }

    fn residual(&self, n: &str, input: usize, out: usize) -> Result<ResidualBlock> {
        Ok(ResidualBlock {
            norms: [1, 2].map(|j| self.norm(&format!("{n}.norm{j}"), self.config.eps)),
            convolutions: [
                self.conv(&format!("{n}.conv1"), input, out, 3, 1)?,
                self.conv(&format!("{n}.conv2"), out, out, 3, 1)?,
            ],
            time: Some(self.linear(&format!("{n}.time_emb_proj"), self.config.time, out, true)?),
            shortcut: (input != out)
                .then(|| self.conv(&format!("{n}.conv_shortcut"), input, out, 1, 1))
                .transpose()?,
        })
    }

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
            heads: heads.try_into()?,
            norms: [norm(1)?, norm(2)?, norm(3)?],
            spatial: attention(1, c)?,
            context: attention(2, self.config.cross)?,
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
                            .then(|| self.transformer(&format!("{name}.attentions.{k}"), j))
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
                    attention: Some(self.transformer("mid_block.attentions.0", j)?),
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
