//! Original Stable Cascade prior and decoder checkpoints.
use super::*;
use nxrt_mobius::{
    models::{
        diffusion::cascade::{Block, Cascade, Inputs, Sampling, Stage},
        spatial_feature_pyramid::PyramidConvolution as Conv,
    },
    nn::ProjectionPair,
};

#[derive(Deserialize)]
#[serde(untagged)]
enum Joint {
    All(bool),
    Levels(Vec<bool>),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    kernel_size: usize,
    timestep_ratio_embedding_dim: usize,
    timestep_conditioning_type: Vec<String>,
    conditioning_dim: usize,
    clip_seq: usize,
    clip_text_pooled_in_channels: usize,
    clip_text_in_channels: Option<usize>,
    clip_image_in_channels: Option<usize>,
    effnet_in_channels: Option<usize>,
    pixel_mapper_in_channels: Option<usize>,
    block_out_channels: Vec<usize>,
    num_attention_heads: Vec<i64>,
    block_types_per_layer: Vec<Vec<String>>,
    self_attn: Joint,
    switch_level: Option<Vec<bool>>,
    down_num_layers_per_block: Vec<usize>,
    up_num_layers_per_block: Vec<usize>,
    down_blocks_repeat_mappers: Vec<usize>,
    up_blocks_repeat_mappers: Vec<usize>,
    #[serde(rename = "dropout")]
    _dropout: Option<serde::de::IgnoredAny>,
}
impl crate::spatial::SourceProfile for Settings {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl Settings {
    fn parse(source: &Component) -> Result<Self> {
        let mut v = source.config.clone();
        let obj = v.as_object_mut().context("expected Cascade config")?;
        for key in ["_class_name", "_diffusers_version", "_name_or_path"] {
            obj.remove(key);
        }
        let c: Self = serde_json::from_value(v)?;
        let n = c.block_out_channels.len();
        ensure!(
            (1..=8).contains(&n)
                && c.num_attention_heads.len() == n
                && c.block_types_per_layer.len() == n
                && c.switch_level.as_ref().is_none_or(|s| s.len() == n - 1),
            "invalid Cascade levels"
        );
        if let Joint::Levels(l) = &c.self_attn {
            ensure!(l.len() == n, "invalid attention levels");
        }
        for depths in [
            &c.down_num_layers_per_block,
            &c.up_num_layers_per_block,
            &c.down_blocks_repeat_mappers,
            &c.up_blocks_repeat_mappers,
        ] {
            ensure!(
                depths.len() == n && depths.iter().all(|x| (1..=128).contains(x)),
                "invalid layer or repeat count"
            );
        }
        for d in [
            c.in_channels,
            c.out_channels,
            c.timestep_ratio_embedding_dim,
            c.conditioning_dim,
            c.clip_text_pooled_in_channels,
        ]
        .into_iter()
        .chain(c.block_out_channels.iter().copied())
        .chain(
            [
                c.clip_text_in_channels,
                c.clip_image_in_channels,
                c.effnet_in_channels,
                c.pixel_mapper_in_channels,
            ]
            .into_iter()
            .flatten(),
        ) {
            ensure!((1..=65536).contains(&d), "invalid Cascade width");
        }
        ensure!(
            (1..=16).contains(&c.patch_size)
                && (1..=31).contains(&c.kernel_size)
                && c.kernel_size % 2 == 1
                && (1..=128).contains(&c.clip_seq),
            "invalid Cascade patch, kernel or clip sequence"
        );
        ensure!(
            c.timestep_ratio_embedding_dim >= 4
                && c.timestep_ratio_embedding_dim.is_multiple_of(2)
                && c.timestep_conditioning_type.len() <= 2
                && c.timestep_conditioning_type
                    .iter()
                    .all(|s| matches!(s.as_str(), "sca" | "crp"))
                && c.timestep_conditioning_type
                    .windows(2)
                    .all(|p| p[0] != p[1]),
            "invalid Cascade time conditions"
        );
        for (i, kinds) in c.block_types_per_layer.iter().enumerate() {
            ensure!(
                (1..=8).contains(&kinds.len()) && kinds[0] == "SDCascadeResBlock",
                "expected Cascade residual first"
            );
            if kinds.iter().any(|k| k == "SDCascadeAttnBlock") {
                let h = c.num_attention_heads[i];
                ensure!(
                    h > 0 && c.block_out_channels[i].is_multiple_of(h as usize),
                    "invalid Cascade heads"
                );
            }
        }
        Ok(c)
    }
    fn sizes(&self, h: usize, w: usize) -> Result<Vec<[i64; 2]>> {
        let mut size = [h as i64, w as i64];
        let mut sizes = Vec::new();
        for i in 0..self.block_out_channels.len() {
            let stride = if i == 0 {
                self.patch_size as i64
            } else if self.switch_level.as_ref().is_some_and(|s| !s[i - 1]) {
                1
            } else {
                2
            };
            for v in &mut size {
                ensure!(*v % stride == 0, "uneven Cascade sampling");
                *v /= stride;
            }
            sizes.push(size);
        }
        Ok(sizes)
    }
}
impl Bindings<'_, Settings> {
    fn kernel(&self, n: &str, i: usize, o: usize, k: usize, transpose: bool) -> Result<Conv> {
        let shape = if transpose {
            [i, o, k, k]
        } else {
            [o, i, k, k]
        };
        Ok(Conv {
            weight: self.parameter(format!("{n}.weight"), &shape)?,
            bias: self.parameter(format!("{n}.bias"), &[o])?,
        })
    }
    fn point(&self, n: &str, i: usize, o: usize) -> Result<Conv> {
        self.kernel(n, i, o, 1, false)
    }
    fn stages(&self, up: bool, sizes: &[[i64; 2]]) -> Result<Vec<Stage>> {
        let c = self.config;
        let (path, layers, reps) = if up {
            (
                "up",
                &c.up_num_layers_per_block,
                &c.up_blocks_repeat_mappers,
            )
        } else {
            (
                "down",
                &c.down_num_layers_per_block,
                &c.down_blocks_repeat_mappers,
            )
        };
        let mut stages = Vec::new();
        for j in 0..sizes.len() {
            // Widths use resolution order, layer and repeat counts use traversal order.
            let i = if up { sizes.len() - 1 - j } else { j };
            let d = c.block_out_channels[i];
            let sampling = if i == 0 {
                None
            } else {
                let outer = c.block_out_channels[i - 1];
                let (src, dst) = if up { (d, outer) } else { (outer, d) };
                let n = format!("{path}_{path}scalers.{j}.1");
                Some(if let Some(s) = &c.switch_level {
                    let k = self.point(&format!("{n}.blocks.{}", usize::from(up)), src, dst)?;
                    Sampling::Project(k, s[i - 1].then_some(sizes[if up { i - 1 } else { i }]))
                } else {
                    Sampling::Strided(self.kernel(&n, src, dst, 2, up)?)
                })
            };
            let repeats = (0..reps[j] - 1)
                .map(|r| self.point(&format!("{path}_repeat_mappers.{j}.{r}"), d, d))
                .collect::<Result<_>>()?;
            let mut blocks = Vec::new();
            for _ in 0..layers[j] {
                for kind in &c.block_types_per_layer[i] {
                    let n = format!("{path}_blocks.{j}.{}", blocks.len());
                    let block = match kind.as_str() {
                        "SDCascadeResBlock" => {
                            let input = if up && j > 0 && blocks.is_empty() {
                                2 * d
                            } else {
                                d
                            };
                            Block::Residual {
                                depth: self.kernel(
                                    &format!("{n}.depthwise"),
                                    1,
                                    d,
                                    c.kernel_size,
                                    false,
                                )?,
                                pad: (c.kernel_size / 2) as i64,
                                expand: self.linear(
                                    &format!("{n}.channelwise.0"),
                                    input,
                                    4 * d,
                                    true,
                                )?,
                                gamma: self.parameter(
                                    format!("{n}.channelwise.2.gamma"),
                                    &[1, 1, 1, 4 * d],
                                )?,
                                beta: self.parameter(
                                    format!("{n}.channelwise.2.beta"),
                                    &[1, 1, 1, 4 * d],
                                )?,
                                reduce: self.linear(
                                    &format!("{n}.channelwise.4"),
                                    4 * d,
                                    d,
                                    true,
                                )?,
                            }
                        }
                        "SDCascadeTimestepBlock" => {
                            let mut maps = Vec::new();
                            for suffix in std::iter::once(String::new())
                                .chain(c.timestep_conditioning_type.iter().map(|s| format!("_{s}")))
                            {
                                let p = self.linear(
                                    &format!("{n}.mapper{suffix}"),
                                    c.timestep_ratio_embedding_dim,
                                    2 * d,
                                    true,
                                )?;
                                maps.push(ProjectionPair::concatenated(p, [d, d])?);
                            }
                            Block::Time(maps)
                        }
                        "SDCascadeAttnBlock" => Block::Attention {
                            map: self.linear(
                                &format!("{n}.kv_mapper.1"),
                                c.conditioning_dim,
                                d,
                                true,
                            )?,
                            attention: Box::new(self.prompt_attention(
                                &format!("{n}.attention"),
                                d,
                                d,
                                true,
                            )?),
                            heads: c.num_attention_heads[i],
                            joint: match &c.self_attn {
                                Joint::All(v) => *v,
                                Joint::Levels(v) => v[i],
                            },
                        },
                        _ => anyhow::bail!("unsupported Cascade block {kind}"),
                    };
                    blocks.push(block);
                }
            }
            stages.push(Stage {
                channels: d,
                blocks,
                repeats,
                sampling,
            });
        }
        Ok(stages)
    }
}
/// Fixed spatial geometry and explicit conditioning ports for one prediction.
pub struct StableCascade {
    pub batch: usize,
    pub height: usize,
    pub width: usize,
    pub text_tokens: Option<usize>,
    pub image_tokens: Option<usize>,
    pub effnet: Option<[usize; 2]>,
    pub pixels: Option<[usize; 2]>,
}
impl StableCascade {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<UnetGraph> {
        let source = Component::read(
            dir.into(),
            Role::Denoiser,
            "StableCascadeUNet".into(),
            config,
        )?;
        let c = Settings::parse(&source)?;
        let Self {
            batch,
            height,
            width,
            text_tokens,
            image_tokens,
            effnet,
            pixels,
        } = self;
        check_geometry(&[batch, c.in_channels, height, width])?;
        check_geometry(&[batch, c.out_channels, height, width])?;
        let sizes = c.sizes(height, width)?;
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let mut g = GraphBuilder::new(budget);
        let mut port = |name: &str, dims: &[usize]| -> Result<_> {
            check_geometry(dims)?;
            Ok(g.input(
                name,
                b.dtype,
                dims.iter().copied().map(Into::into).collect(),
            )?)
        };
        let sample = port("sample", &[batch, c.in_channels, height, width])?;
        let mut ratios = vec![port("timestep_ratio", &[batch])?];
        for k in &c.timestep_conditioning_type {
            ratios.push(port(k, &[batch])?);
        }
        let pooled = port(
            "clip_text_pooled",
            &[batch, 1, c.clip_text_pooled_in_channels],
        )?;
        let d = c.conditioning_dim;
        let (context, clip) = match (
            c.clip_text_in_channels,
            c.clip_image_in_channels,
            text_tokens,
            image_tokens,
        ) {
            (Some(t), Some(i), Some(nt), Some(ni)) => (
                Some([
                    b.linear("clip_txt_mapper", t, d, true)?,
                    b.linear("clip_img_mapper", i, d * c.clip_seq, true)?,
                ]),
                Some([
                    port("clip_text", &[batch, nt, t])?,
                    port("clip_img", &[batch, ni, i])?,
                ]),
            ),
            (None, None, None, None) => (None, None),
            _ => anyhow::bail!("expected paired CLIP text and image geometry matching checkpoint"),
        };
        let first = c.block_out_channels[0];
        let mut maps = Vec::new();
        let mut features = Vec::new();
        for (name, channels, size, before) in [
            ("effnet", c.effnet_in_channels, effnet, true),
            ("pixels", c.pixel_mapper_in_channels, pixels, false),
        ] {
            match (channels, size) {
                (Some(ch), Some([h, w])) => {
                    features.push(port(name, &[batch, ch, h, w])?);
                    maps.push((
                        [
                            b.point(&format!("{name}_mapper.0"), ch, 4 * first)?,
                            b.point(&format!("{name}_mapper.2"), 4 * first, first)?,
                        ],
                        before,
                    ));
                }
                (None, None) => {}
                _ => anyhow::bail!("expected {name} geometry matching checkpoint"),
            }
        }
        let area = c.patch_size * c.patch_size;
        let model = Cascade {
            time: TimeFeatures {
                width: c.timestep_ratio_embedding_dim,
                frequency_shift: 1.,
                max_period: 10000.,
                cosine_first: false,
            },
            conditioning: d,
            pooled: b.linear(
                "clip_txt_pooled_mapper",
                c.clip_text_pooled_in_channels,
                d * c.clip_seq,
                true,
            )?,
            context,
            patch: c.patch_size as i64,
            input: b.point("embedding.1", c.in_channels * area, first)?,
            maps,
            down: b.stages(false, &sizes)?,
            up: b.stages(true, &sizes)?,
            output: b.point("clf.1", first, c.out_channels * area)?,
        };
        let out = model.forward(
            &mut g.ops(),
            Inputs {
                sample,
                ratios,
                pooled,
                context: clip,
                maps: features,
            },
            sizes[0],
        )?;
        g.output("noise_pred", &out)?;
        b.finish(g.finish()?, inspected, admission)
    }
}
