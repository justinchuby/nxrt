//! Four-level Kandinsky 3 with time-modulated bottlenecks.
use super::*;
use conditioned_pyramid::{AttentionBlock, Bottleneck, Modulation, Pyramid, Sampling, Stage};
use nxrt_mobius::{
    models::{
        spatial_feature_pyramid::PyramidConvolution as Conv,
        spatial_prompt_encoder::PromptAttention,
    },
    nn::{LayerNorm, ProjectionPair},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    in_channels: usize,
    groups: usize,
    time_embedding_dim: usize,
    attention_head_dim: usize,
    cross_attention_dim: usize,
    encoder_hid_dim: usize,
    layers_per_block: usize,
    block_out_channels: [usize; 4],
}
impl crate::spatial::SourceProfile for Settings {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl SpatialProfile for Settings {
    fn groups(&self) -> usize {
        self.groups
    }
    fn epsilon(&self) -> f32 {
        1e-5
    }
}

impl Settings {
    fn parse(source: &Component) -> Result<Self> {
        let mut v = source.config.clone();
        let obj = v.as_object_mut().context("expected Kandinsky config")?;
        for key in ["_class_name", "_diffusers_version", "_name_or_path"] {
            obj.remove(key);
        }
        let c: Self = serde_json::from_value(v)?;
        ensure!(
            (1..=65536).contains(&c.groups)
                && c.attention_head_dim > 0
                && (2..=16).contains(&c.layers_per_block),
            "invalid Kandinsky groups, head width or depth"
        );
        for d in [
            c.in_channels,
            c.encoder_hid_dim,
            c.cross_attention_dim,
            c.time_embedding_dim,
        ] {
            ensure!((1..=65536).contains(&d), "invalid Kandinsky width");
        }
        ensure!(
            c.time_embedding_dim.is_multiple_of(c.attention_head_dim),
            "invalid time pooling head width"
        );
        for d in c.block_out_channels {
            ensure!(
                (4..=65536).contains(&d)
                    && d.is_multiple_of(c.groups * 2)
                    && d.is_multiple_of(c.attention_head_dim),
                "invalid resolution width {d}"
            );
        }
        let initial = c.block_out_channels[0] / 2;
        ensure!(
            initial >= 4 && initial.is_multiple_of(2),
            "invalid initial bottleneck width"
        );
        Ok(c)
    }
}
enum Resize {
    Up,
    Down,
}
impl Bindings<'_, Settings> {
    fn kernel(&self, n: &str, i: usize, o: usize, k: usize) -> Result<Conv> {
        Ok(Conv {
            weight: self.parameter(format!("{n}.weight"), &[o, i, k, k])?,
            bias: self.parameter(format!("{n}.bias"), &[o])?,
        })
    }
    fn modulation(&self, n: &str, c: usize) -> Result<Modulation> {
        ensure!(
            c.is_multiple_of(self.config.groups),
            "invalid normalized width {c} at {n}"
        );
        Ok(Modulation {
            channels: c,
            projection: ProjectionPair::concatenated(
                self.linear(
                    &format!("{n}.context_mlp.1"),
                    self.config.time_embedding_dim,
                    2 * c,
                    true,
                )?,
                [c, c],
            )?,
        })
    }
    fn bottleneck(
        &self,
        n: &str,
        i: usize,
        o: usize,
        resize: Option<Resize>,
    ) -> Result<Bottleneck> {
        let h = i.max(o) / 2;
        let projections = [(i, h, 1), (h, h, 3), (h, h, 3), (h, o, 1)]
            .into_iter()
            .enumerate()
            .map(|(j, (src, dst, k))| {
                let p = format!("{n}.resnet_blocks.{j}");
                Ok((
                    self.modulation(&format!("{p}.group_norm"), src)?,
                    self.kernel(&format!("{p}.projection"), src, dst, k)?,
                ))
            })
            .collect::<Result<_>>()?;
        let sampling = match resize {
            Some(Resize::Up) => Some(Sampling::Up([
                self.kernel(&format!("{n}.resnet_blocks.1.up_sample"), h, h, 2)?,
                self.kernel(&format!("{n}.shortcut_up_sample"), i, i, 2)?,
            ])),
            Some(Resize::Down) => Some(Sampling::Down([
                self.kernel(&format!("{n}.resnet_blocks.2.down_sample"), h, h, 2)?,
                self.kernel(&format!("{n}.shortcut_down_sample"), o, o, 2)?,
            ])),
            None => None,
        };
        Ok(Bottleneck {
            projections,
            sampling,
            shortcut: (i != o)
                .then(|| self.kernel(&format!("{n}.shortcut_projection"), i, o, 1))
                .transpose()?,
        })
    }
    fn attention_projection(
        &self,
        n: &str,
        q: usize,
        kv: usize,
        d: usize,
    ) -> Result<PromptAttention> {
        let layer = |key, src| self.linear(&format!("{n}.attention.to_{key}"), src, d, false);
        Ok(PromptAttention {
            query: layer("q", q)?,
            key: layer("k", kv)?,
            value: layer("v", kv)?,
            output: layer("out.0", d)?,
        })
    }
    fn conditioned_attention(&self, n: &str, c: usize, context: usize) -> Result<AttentionBlock> {
        Ok(AttentionBlock {
            input: self.modulation(&format!("{n}.in_norm"), c)?,
            attention: self.attention_projection(n, c, context, c)?,
            output: self.modulation(&format!("{n}.out_norm"), c)?,
            feed_forward: [
                self.parameter(format!("{n}.feed_forward.0.weight"), &[4 * c, c, 1, 1])?,
                self.parameter(format!("{n}.feed_forward.2.weight"), &[c, 4 * c, 1, 1])?,
            ],
        })
    }
    fn pyramid_stages(&self, up: bool) -> Result<Vec<Stage>> {
        let c = self.config;
        let widths = c.block_out_channels;
        let count = c.layers_per_block;
        let mut stages = Vec::new();
        for index in 0..4 {
            let level = if up { 3 - index } else { index };
            let name = format!("{}_blocks.{index}", if up { "up" } else { "down" });
            let outer = if level == 0 {
                widths[0] / 2
            } else {
                widths[level - 1]
            };
            let inner = widths[level];
            let spatial = (level != 0)
                .then(|| self.conditioned_attention(&format!("{name}.attentions.0"), outer, outer))
                .transpose()?;
            let mut layers = Vec::new();
            for j in 0..count {
                let first = j == 0;
                let last = j + 1 == count;
                // The ascent consumes a skip before its first bottleneck.
                let width = if up && first && level < 3 {
                    2 * inner
                } else {
                    inner
                };
                let input = if !up && first { outer } else { width };
                let out = if up && last { outer } else { inner };
                let before = self.bottleneck(
                    &format!("{name}.resnets_in.{j}"),
                    input,
                    width,
                    (up && first && level < 3).then_some(Resize::Up),
                )?;
                let cross = (level != 0)
                    .then(|| {
                        self.conditioned_attention(
                            &format!("{name}.attentions.{}", j + 1),
                            width,
                            c.cross_attention_dim,
                        )
                    })
                    .transpose()?;
                let after = self.bottleneck(
                    &format!("{name}.resnets_out.{j}"),
                    width,
                    out,
                    (!up && last && level < 3).then_some(Resize::Down),
                )?;
                layers.push((before, cross, after));
            }
            stages.push(Stage { spatial, layers });
        }
        Ok(stages)
    }
    fn pyramid(&self) -> Result<Pyramid> {
        let c = self.config;
        let d = c.block_out_channels[0] / 2;
        let t = c.time_embedding_dim;
        let e = c.cross_attention_dim;
        Ok(Pyramid {
            groups: c.groups,
            head_width: c.attention_head_dim,
            time: TimeEmbedding {
                features: TimeFeatures {
                    cosine_first: false,
                    frequency_shift: 1.,
                    ..features(d)
                },
                input: self.linear("time_embedding.linear_1", d, t, true)?,
                output: self.linear("time_embedding.linear_2", t, t, true)?,
                dtype: self.dtype,
            },
            encoder: self.linear(
                "encoder_hid_proj.projection_linear",
                c.encoder_hid_dim,
                e,
                false,
            )?,
            norm: LayerNorm::new(
                self.parameter("encoder_hid_proj.projection_norm.weight".into(), &[e])?,
                Some(self.parameter("encoder_hid_proj.projection_norm.bias".into(), &[e])?),
                1e-5,
                self.dtype,
            )?,
            pool: self.attention_projection("add_time_condition", e, e, t)?,
            input: self.kernel("conv_in", c.in_channels, d, 3)?,
            down: self.pyramid_stages(false)?,
            up: self.pyramid_stages(true)?,
            final_norm: self.norm("conv_norm_out", 1e-5),
            output: self.kernel("conv_out", d, c.in_channels, 3)?,
        })
    }
}

/// Fixed latent and encoder geometry for a standalone noise prediction.
pub struct Kandinsky3 {
    pub batch: usize,
    pub height: usize,
    pub width: usize,
    pub tokens: usize,
}
impl Kandinsky3 {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<UnetGraph> {
        let source = Component::read(dir.into(), Role::Denoiser, "Kandinsky3UNet".into(), config)?;
        let c = Settings::parse(&source)?;
        let Self {
            batch,
            height,
            width,
            tokens,
        } = self;
        check_geometry(&[batch, c.in_channels, height, width])?;
        check_geometry(&[batch, tokens, c.encoder_hid_dim])?;
        ensure!(
            height.is_multiple_of(8) && width.is_multiple_of(8),
            "Kandinsky latents must divide evenly by eight"
        );
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let mut g = GraphBuilder::new(budget);
        let sample = g.input(
            "sample",
            b.dtype,
            vec![
                batch.into(),
                c.in_channels.into(),
                height.into(),
                width.into(),
            ],
        )?;
        let step = g.input("timestep", b.dtype, vec![batch.into()])?;
        let (text, bias) = masked_context(&mut g, "", batch, tokens, c.encoder_hid_dim)?;
        let ctx = SpatialContext {
            tensors: &b.tensors,
            dtype: b.dtype,
        };
        let out = b
            .pyramid()?
            .forward(&mut g.ops(), &ctx, [sample, step, text, bias])?;
        g.output("noise_pred", &out)?;
        b.finish(g.finish()?, inspected, admission)
    }
}
