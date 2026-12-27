//! CogView and GLM joint image transformers with explicit size and crop inputs.
use super::*;
use nxrt_mobius::{
    models::diffusion::{flow::HeadNorm, patch::joint::view::*},
    nn::LayerNorm,
};

pub enum CogViewModel {
    Plus3,
    V4 { attention_mask: bool },
    GlmImage { attention_mask: bool },
}
pub struct CogView {
    pub model: CogViewModel,
    pub batch: usize,
    pub text_tokens: usize,
    pub extent: [usize; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    patch_size: usize,
    in_channels: usize,
    out_channels: usize,
    num_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    text_embed_dim: usize,
    time_embed_dim: usize,
    condition_dim: usize,
    pos_embed_max_size: Option<usize>,
    prior_vq_quantizer_codebook_size: Option<usize>,
    #[serde(rename = "sample_size")]
    _sample_size: Option<usize>,
    rope_axes_dim: Option<[usize; 2]>,
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl CogView {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let class = match self.model {
            CogViewModel::Plus3 => "CogView3PlusTransformer2DModel",
            CogViewModel::GlmImage { .. } => "GlmImageTransformer2DModel",
            CogViewModel::V4 { .. } => "CogView4Transformer2DModel",
        };
        let source = Component::read(dir.into(), Role::Denoiser, class.into(), config)?;
        let c: Config =
            serde_json::from_value(source.config.clone()).context("CogView configuration")?;
        let head = c.attention_head_dim;
        let d = head
            .checked_mul(c.num_attention_heads)
            .filter(|&n| (4..=65536).contains(&n) && n.is_multiple_of(4))
            .context("invalid CogView width")?;
        let p = c.patch_size;
        let time = c.time_embed_dim;
        ensure!(
            (1..=256).contains(&c.num_layers)
                && [
                    p,
                    c.in_channels,
                    c.out_channels,
                    c.text_embed_dim,
                    time,
                    c.condition_dim
                ]
                .into_iter()
                .all(|n| (1..=65536).contains(&n))
                && c.condition_dim.is_multiple_of(2),
            "invalid CogView dimensions"
        );
        let codebook = c.prior_vq_quantizer_codebook_size;
        let (layout, eps) = match (
            self.model,
            c.rope_axes_dim,
            codebook,
            c.pos_embed_max_size,
            c._sample_size,
        ) {
            (CogViewModel::Plus3, None, None, Some(side), Some(_)) => {
                (ViewLayout::Additive { side }, 1e-6)
            }
            (CogViewModel::V4 { attention_mask }, Some(axes), None, Some(_), Some(_)) => (
                ViewLayout::Rotary {
                    axes,
                    masked: attention_mask,
                },
                1e-5,
            ),
            (CogViewModel::GlmImage { attention_mask }, None, Some(rows), None, None)
                if rows > 0 && time.is_multiple_of(2) =>
            {
                (
                    ViewLayout::Rotary {
                        axes: self.extent.map(|n| n / p),
                        masked: attention_mask,
                    },
                    1e-5,
                )
            }
            _ => anyhow::bail!("invalid joint image position or prior configuration"),
        };
        let volume = |channels: usize| {
            channels
                .checked_mul(p)
                .and_then(|n| n.checked_mul(p))
                .context("patch width overflow")
        };
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let ff = |name: &str, input, inner, act| -> Result<_> {
            Ok(Mlp::new(
                b.linear(&format!("{name}.net.0.proj"), input, inner, true)?,
                b.linear(&format!("{name}.net.2"), inner, d, true)?,
                act,
            )?)
        };
        let (sample_key, conditioning, time_width, coords) = if let Some(rows) = codebook {
            (
                "image_projector.proj",
                ViewCondition::Glyph(Box::new(GlyphPrior {
                    glyph: ff("glyph_projector", c.text_embed_dim, d, Activation::GeluErf)?,
                    table: b.parameter("prior_token_embedding.weight".into(), &[rows, d])?,
                    projection: ff("prior_projector", d, d, Activation::Silu)?,
                })),
                time,
                4,
            )
        } else {
            (
                "patch_embed.proj",
                ViewCondition::Caption(Box::new(b.linear(
                    "patch_embed.text_proj",
                    c.text_embed_dim,
                    d,
                    true,
                )?)),
                d,
                6,
            )
        };
        let layers = (0..c.num_layers)
            .map(|i| -> Result<_> {
                let n = format!("transformer_blocks.{i}");
                let mut stream =
                    b.flow_stream(&format!("{n}.attn1"), false, d, head, None, true)?;
                stream.norms = Some(HeadNorm::Layer(LayerNorm::without_affine(eps, b.dtype)?));
                Ok(ViewLayer {
                    modulation: b.linear(&format!("{n}.norm1.linear"), time, 12 * d, true)?,
                    stream,
                    projection: b.linear(&format!("{n}.attn1.to_out.0"), d, d, true)?,
                    ff: ff(&format!("{n}.ff"), d, 4 * d, Activation::GeluTanh)?,
                })
            })
            .collect::<Result<_>>()?;
        let graph = View {
            layout,
            batch: self.batch,
            text_tokens: self.text_tokens,
            extent: self.extent,
            patch: p,
            heads: c.num_attention_heads,
            sample: b.linear(sample_key, volume(c.in_channels)?, d, true)?,
            conditioning,
            time: embedding_projection(
                &b,
                "time_condition_embed.timestep_embedder",
                time_width,
                time,
                Activation::Silu,
            )?,
            condition: embedding_projection(
                &b,
                "time_condition_embed.condition_embedder",
                coords * c.condition_dim,
                time,
                Activation::Silu,
            )?,
            condition_width: c.condition_dim,
            layers,
            modulation: b.linear("norm_out.linear", time, 2 * d, true)?,
            output: b.linear("proj_out", d, volume(c.out_channels)?, true)?,
        }
        .build(budget)?;
        b.finish(graph, inspected, admission)
    }
}
