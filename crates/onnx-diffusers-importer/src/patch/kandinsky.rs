//! Kandinsky 5 and 6 patch projections, text-conditioned video and optional joint audio.
use super::*;
use nxrt_mobius::{
    models::diffusion::flow::{
        AttentionStream, HeadNorm,
        fused::{
            Attention, Audio, AudioLayer, Block, Branch, Decoder, Embedding, Exchange, Fused, Head,
            Raster,
        },
    },
    nn::{LayerNorm, RmsNorm},
};

pub struct Kandinsky6 {
    pub batch: usize,
    pub extent: [usize; 3],
    pub text_tokens: usize,
    pub audio_tokens: Option<usize>,
    pub masked: bool,
    pub token_types: bool,
    pub tail_reference: bool,
}
#[derive(Deserialize)]
struct Common {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    in_visual_dim: usize,
    out_visual_dim: usize,
    time_dim: usize,
    patch_size: [usize; 3],
    model_dim: usize,
    ff_dim: usize,
    num_visual_blocks: usize,
    axes_dims: [usize; 3],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(flatten)]
    common: Common,
    scale_factor: [f64; 3],
    in_text_dim: usize,
    in_text_dim2: usize,
    num_text_blocks: usize,
    visual_cond: bool,
    in_audio_dim: usize,
    out_audio_dim: usize,
    model_dim_a: Option<usize>,
    time_dim_a: Option<usize>,
    ff_dim_a: Option<usize>,
    axes_dims_a: Option<[usize; 3]>,
    audio_freqs_scaling: f64,
    #[serde(rename = "text_token_padding")]
    _padding: bool,
    ca_rope: bool,
    cross_gates: bool,
    fix_modulation: bool,
    visual_token_type_num_embeddings: usize,
    #[serde(skip)]
    audio: bool,
    #[serde(skip)]
    types: bool,
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
    fn skip(&self, name: &str) -> bool {
        if !self.types && name == "visual_token_type_embeddings.weight" {
            return true;
        }
        if self.audio {
            return false;
        }
        let mut parts = name.split('.');
        match parts.next() {
            Some(
                "audio_embeddings"
                | "audio_out_layer"
                | "audio_time_embeddings"
                | "audio_text_embeddings"
                | "audio_pooled_text_embeddings"
                | "audio_text_transformer_blocks",
            ) => true,
            Some("visual_transformer_blocks") => {
                parts.next().is_some_and(|i| {
                    i.parse::<usize>()
                        .is_ok_and(|n| n < self.common.num_visual_blocks)
                }) && matches!(
                    parts.next(),
                    Some(
                        "audio_dec_block"
                            | "va_cross_attention"
                            | "av_cross_attention"
                            | "va_modulation"
                            | "av_modulation"
                    )
                )
            }
            _ => false,
        }
    }
}
#[derive(Clone, Copy)]
struct Width {
    d: usize,
    time: usize,
    ff: usize,
    head: usize,
}
enum BlockProfile {
    V5,
    V6,
}
impl Width {
    fn new(d: usize, time: usize, ff: usize, axes: [usize; 3]) -> Result<Self> {
        ensure!(
            [d, time, ff]
                .into_iter()
                .all(|n| (1..=1048576).contains(&n))
                && axes.iter().all(|&n| n > 0 && n <= d && n.is_multiple_of(2)),
            "invalid Kandinsky dimensions"
        );
        let head = axes.iter().sum();
        ensure!(d.is_multiple_of(head), "invalid Kandinsky head width");
        Ok(Self { d, time, ff, head })
    }
    fn attention<C: SourceProfile>(
        self,
        b: &Bindings<'_, C>,
        n: &str,
        kv: usize,
    ) -> Result<Attention> {
        let d = self.d;
        let norm = |key| -> Result<_> {
            Ok(RmsNorm::new(
                b.parameter(format!("{n}.{key}_norm.weight"), &[self.head])?,
                f32::EPSILON,
                b.dtype,
            )?)
        };
        Ok(Attention {
            rotary_dtype: DataType::Float32,
            stream: AttentionStream {
                query: b.linear(&format!("{n}.to_query"), d, d, true)?,
                key: b.linear(&format!("{n}.to_key"), kv, d, true)?,
                value: b.linear(&format!("{n}.to_value"), kv, d, true)?,
                norms: Some(HeadNorm::Rms([norm("query")?, norm("key")?])),
            },
            output: b.linear(&format!("{n}.out_layer"), d, d, true)?,
        })
    }
    fn block<C: SourceProfile>(
        self,
        b: &Bindings<'_, C>,
        n: &str,
        text: bool,
        count: usize,
        profile: BlockProfile,
    ) -> Result<Block> {
        let d = self.d;
        let prefix = if text { "text" } else { "visual" };
        let attn = if text && matches!(profile, BlockProfile::V6) {
            "attn"
        } else {
            "self_attention"
        };
        let mut attention = self.attention(b, &format!("{n}.{attn}"), d)?;
        let (up, down) = match profile {
            BlockProfile::V6 => ("net.0.proj", "net.2"),
            BlockProfile::V5 => {
                attention.rotary_dtype = DataType::BFloat16;
                ("in_layer", "out_layer")
            }
        };
        Ok(Block {
            modulation: b.linear(
                &format!("{n}.{prefix}_modulation.out_layer"),
                self.time,
                count * d,
                true,
            )?,
            attention,
            ff: Mlp::new(
                b.linear(&format!("{n}.feed_forward.{up}"), d, self.ff, false)?,
                b.linear(&format!("{n}.feed_forward.{down}"), self.ff, d, false)?,
                Activation::GeluErf,
            )?,
        })
    }
    fn output<C: SourceProfile>(self, b: &Bindings<'_, C>, n: &str, out: usize) -> Result<Head> {
        Ok(Head {
            modulation: b.linear(
                &format!("{n}.modulation.out_layer"),
                self.time,
                2 * self.d,
                true,
            )?,
            projection: b.linear(&format!("{n}.out_layer"), self.d, out, true)?,
        })
    }
    fn branch(self, b: &Bindings<'_, Config>, prefix: &str) -> Result<Branch> {
        let c = b.config;
        Ok(Branch {
            time: embedding_projection(
                b,
                &format!("{prefix}_time_embeddings.timestep_embedder"),
                self.d,
                self.time,
                Activation::Silu,
            )?,
            pooled: embedding(
                b,
                &format!("{prefix}_pooled_text_embeddings"),
                c.in_text_dim2,
                self.time,
            )?,
            text: embedding(
                b,
                &format!("{prefix}_text_embeddings"),
                c.in_text_dim,
                self.d,
            )?,
            layers: (0..c.num_text_blocks)
                .map(|i| {
                    self.block(
                        b,
                        &format!("{prefix}_text_transformer_blocks.{i}"),
                        true,
                        6,
                        BlockProfile::V6,
                    )
                })
                .collect::<Result<_>>()?,
            head: self.head,
        })
    }
    fn decoder(self, b: &Bindings<'_, Config>, i: usize, prefix: &str) -> Result<Decoder> {
        let n = format!("visual_transformer_blocks.{i}.{prefix}_dec_block");
        self.decoder_at(b, &n, BlockProfile::V6)
    }
    fn decoder_at<C: SourceProfile>(
        self,
        b: &Bindings<'_, C>,
        n: &str,
        profile: BlockProfile,
    ) -> Result<Decoder> {
        Ok(Decoder {
            block: self.block(b, n, false, 9, profile)?,
            text: self.attention(b, &format!("{n}.cross_attention"), self.d)?,
        })
    }
    fn exchange(
        self,
        b: &Bindings<'_, Config>,
        i: usize,
        prefix: &str,
        kv: usize,
    ) -> Result<Exchange> {
        let n = format!("visual_transformer_blocks.{i}.{prefix}");
        let gate = if b.config.cross_gates { kv } else { self.d };
        Ok(Exchange {
            modulation: b.linear(
                &format!("{n}_modulation.out_layer"),
                self.time,
                2 * self.d + gate,
                true,
            )?,
            attention: self.attention(b, &format!("{n}_cross_attention"), kv)?,
        })
    }
}
fn embedding<C: SourceProfile>(
    b: &Bindings<'_, C>,
    n: &str,
    input: usize,
    d: usize,
) -> Result<Embedding> {
    Ok(Embedding {
        projection: b.linear(&format!("{n}.in_layer"), input, d, true)?,
        norm: LayerNorm::new(
            b.parameter(format!("{n}.norm.weight"), &[d])?,
            Some(b.parameter(format!("{n}.norm.bias"), &[d])?),
            1e-5,
            b.dtype,
        )?,
    })
}
impl Common {
    fn width(&self) -> Result<Width> {
        ensure!(
            (1..=256).contains(&self.num_visual_blocks)
                && !self.patch_size.contains(&0)
                && self.in_visual_dim > 0
                && self.out_visual_dim > 0,
            "invalid Kandinsky visual profile"
        );
        Width::new(self.model_dim, self.time_dim, self.ff_dim, self.axes_dims)
    }
    fn raster<C: SourceProfile>(
        &self,
        b: &Bindings<'_, C>,
        batch: usize,
        extent: [usize; 3],
        cond: bool,
        scales: [f64; 3],
    ) -> Result<Raster> {
        let input = if cond {
            self.in_visual_dim
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .context("visual input width overflow")?
        } else {
            self.in_visual_dim
        };
        let width = |d| {
            self.patch_size
                .into_iter()
                .try_fold(d, usize::checked_mul)
                .context("visual patch overflow")
        };
        Ok(Raster {
            batch,
            extent,
            patch: self.patch_size,
            axes: self.axes_dims,
            scales,
            input: b.linear(
                "visual_embeddings.in_layer",
                width(input)?,
                self.model_dim,
                true,
            )?,
            output: self
                .width()?
                .output(b, "out_layer", width(self.out_visual_dim)?)?,
        })
    }
}
impl Kandinsky6 {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let source = Component::read(
            dir.into(),
            Role::Denoiser,
            "Kandinsky6Transformer3DModel".into(),
            config,
        )?;
        let mut c: Config =
            serde_json::from_value(source.config.clone()).context("Kandinsky 6 config")?;
        c.audio = self.audio_tokens.is_some();
        c.types = self.token_types;
        let base = &c.common;
        let v = base.width()?;
        ensure!(
            c.num_text_blocks <= 256
                && c.in_text_dim > 0
                && c.in_text_dim2 > 0
                && (!self.token_types || c.visual_token_type_num_embeddings > 0),
            "invalid Kandinsky text or token type configuration"
        );
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let audio = self
            .audio_tokens
            .map(|tokens| -> Result<_> {
                let a = Width::new(
                    c.model_dim_a.unwrap_or(v.d),
                    c.time_dim_a.unwrap_or(v.time),
                    c.ff_dim_a.unwrap_or(v.ff),
                    c.axes_dims_a.unwrap_or(base.axes_dims),
                )?;
                ensure!(
                    (1..=2048).contains(&tokens)
                        && c.in_audio_dim > 0
                        && c.out_audio_dim > 0
                        && (c.fix_modulation || a.time == v.time)
                        && (!c.ca_rope || a.head == v.head),
                    "unsupported audio length, modulation or rotary width"
                );
                let layers = (0..base.num_visual_blocks)
                    .map(|i| -> Result<_> {
                        Ok(AudioLayer {
                            decoder: a.decoder(&b, i, "audio")?,
                            va: v.exchange(&b, i, "va", a.d)?,
                            av: a.exchange(&b, i, "av", v.d)?,
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(Box::new(Audio {
                    tokens,
                    scaling: c.audio_freqs_scaling,
                    input: embedding(&b, "audio_embeddings", c.in_audio_dim, a.d)?,
                    branch: a.branch(&b, "audio")?,
                    output: a.output(&b, "audio_out_layer", c.out_audio_dim)?,
                    layers,
                    rotate: c.ca_rope,
                    cross_gates: c.cross_gates,
                    fixed_time: c.fix_modulation,
                }))
            })
            .transpose()?;
        let graph = Fused {
            raster: base.raster(&b, self.batch, self.extent, c.visual_cond, c.scale_factor)?,
            video: v.branch(&b, "video")?,
            layers: (0..base.num_visual_blocks)
                .map(|i| v.decoder(&b, i, "video"))
                .collect::<Result<_>>()?,
            audio,
            text_tokens: self.text_tokens,
            masked: self.masked,
            token_types: self
                .token_types
                .then(|| {
                    b.parameter(
                        "visual_token_type_embeddings.weight".into(),
                        &[c.visual_token_type_num_embeddings, v.d],
                    )
                })
                .transpose()?,
            tail: self.tail_reference,
        }
        .build(budget)?;
        b.finish(graph, inspected, admission)
    }
}

/// Fixed latent tile with channel-last noisy, anchor and mask inputs.
pub struct Kandinsky6Sr {
    pub batch: usize,
    pub extent: [usize; 3],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SrConfig {
    #[serde(flatten)]
    common: Common,
    scale_factor: [f64; 3],
    nabla_threshold: f32,
    nabla_window: [usize; 3],
    // Pipeline tiling policy, independent of the latent tensor extent.
    #[serde(rename = "tile_sizes")]
    _tiles: Vec<[usize; 2]>,
}
impl SourceProfile for SrConfig {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl Kandinsky6Sr {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        use nxrt_mobius::models::diffusion::flow::fused::tiles::TileRefiner;
        let source = Component::read(
            dir.into(),
            Role::Denoiser,
            "Kandinsky6SRTransformer3DModel".into(),
            config,
        )?;
        let c: SrConfig =
            serde_json::from_value(source.config.clone()).context("Kandinsky 6 SR config")?;
        let base = &c.common;
        let width = base.width()?;
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let graph = TileRefiner {
            raster: base.raster(&b, self.batch, self.extent, true, c.scale_factor)?,
            time: embedding_projection(
                &b,
                "time_embeddings.timestep_embedder",
                width.d,
                width.time,
                Activation::Silu,
            )?,
            bias: b.parameter("pooled_bias".into(), &[width.time])?,
            layers: (0..base.num_visual_blocks)
                .map(|i| {
                    width.block(
                        &b,
                        &format!("visual_transformer_blocks.{i}"),
                        false,
                        6,
                        BlockProfile::V6,
                    )
                })
                .collect::<Result<_>>()?,
            threshold: c.nabla_threshold,
            window: c.nabla_window,
        }
        .build(budget)?;
        b.finish(graph, inspected, admission)
    }
}

mod video;
pub use video::Kandinsky5;
