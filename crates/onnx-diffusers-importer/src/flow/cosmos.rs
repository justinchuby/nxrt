//! Cosmos latent video prediction with low-rank adaptive normalization.
use super::*;
use adaptive_video::{AdaptiveLayer, AdaptiveVideo, ClipGrid, Modulation};
use joint_video::VideoGeometry;
use nxrt_mobius::nn::{Activation, Mlp};
use refiners::RefinerWeights;
pub struct Cosmos {
    pub video: VideoGeometry,
    /// Leave unset for image positions. Videos use the model's 24 fps reference.
    pub fps: Option<usize>,
    pub per_frame: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _name_or_path: Option<String>,
    _diffusers_version: Option<String>,
    in_channels: usize,
    out_channels: usize,
    num_attention_heads: usize,
    attention_head_dim: usize,
    num_layers: usize,
    mlp_ratio: f64,
    text_embed_dim: usize,
    adaln_lora_dim: usize,
    max_size: [usize; 3],
    patch_size: [usize; 3],
    rope_scale: [f64; 3],
    concat_padding_mask: bool,
    extra_pos_embed_type: Option<String>,
    use_crossattn_projection: bool,
    crossattn_proj_in_channels: usize,
    encoder_hidden_states_channels: usize,
    #[serde(rename = "controlnet_block_every_n")]
    _control: Option<usize>,
    img_context_dim_in: Option<usize>,
    #[serde(rename = "img_context_num_tokens")]
    _image_tokens: Option<usize>,
    #[serde(rename = "img_context_dim_out")]
    _image_width: Option<usize>,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl Cosmos {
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
            "CosmosTransformer3DModel".into(),
            config,
        )?;
        let c: Snapshot = serde_json::from_value(source.config.clone()).context("Cosmos config")?;
        let g = self.video;
        let head = c.attention_head_dim;
        let d = hidden_width([head], head, c.num_attention_heads)?;
        let ff = (d as f64 * c.mlp_ratio) as usize;
        let l = c.adaln_lora_dim;
        let t = c.text_embed_dim;
        let p = c.patch_size;
        ensure!(
            (1..=256).contains(&c.num_layers)
                && head >= 12
                && self.fps != Some(0)
                && (!self.per_frame || p[0] == 1)
                && (0..3).all(|i| (1..=64).contains(&p[i])
                    && (1..=65536).contains(&g.extent[i])
                    && g.extent[i].is_multiple_of(p[i])
                    && g.extent[i] <= c.max_size[i]
                    && c.max_size[i] <= 65536
                    && c.rope_scale[i].is_finite()
                    && c.rope_scale[i] > 0.)
                && [
                    c.in_channels,
                    c.out_channels,
                    l,
                    t,
                    ff,
                    g.batch,
                    g.text_tokens
                ]
                .iter()
                .all(|n| (1..=262144).contains(n)),
            "invalid Cosmos geometry, time or rotary scaling"
        );
        ensure!(
            matches!(c.extra_pos_embed_type.as_deref(), None | Some("learnable"))
                && c.img_context_dim_in.unwrap_or(0) == 0
                && (!c.use_crossattn_projection
                    || (c.encoder_hidden_states_channels == t
                        && (1..=262144).contains(&c.crossattn_proj_in_channels))),
            "unsupported Cosmos position or context profile"
        );
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let r = RefinerWeights {
            b: &b,
            d,
            head,
            ff,
            eps: 1e-6,
            qk_eps: Some(1e-5),
        };
        let linear = |name: &str, i, o| b.linear(name, i, o, false);
        let modulation = |n: &str, k| -> Result<_> {
            Ok(Modulation(
                linear(&format!("{n}.linear_1"), d, l)?,
                linear(&format!("{n}.linear_2"), l, k * d)?,
            ))
        };
        let layers = (0..c.num_layers)
            .map(|i| {
                let n = format!("transformer_blocks.{i}");
                let norm = |j| modulation(&format!("{n}.norm{j}"), 3);
                Ok(AdaptiveLayer {
                    modulation: [norm(1)?, norm(2)?, norm(3)?],
                    attention: r.proj(&format!("{n}.attn1"), d)?,
                    cross: r.proj(&format!("{n}.attn2"), t)?,
                    ff: Mlp::new(
                        linear(&format!("{n}.ff.net.0.proj"), d, ff)?,
                        linear(&format!("{n}.ff.net.2"), ff, d)?,
                        Activation::GeluErf,
                    )?,
                })
            })
            .collect::<Result<_>>()?;
        let volume = p.iter().product::<usize>();
        let positions = if c.extra_pos_embed_type.is_some() {
            let table = |key: &str, i: usize| {
                b.parameter(
                    format!("learnable_pos_embed.pos_emb_{key}"),
                    &[c.max_size[i] / p[i], d],
                )
            };
            Some([table("t", 0)?, table("h", 1)?, table("w", 2)?])
        } else {
            None
        };
        let graph = AdaptiveVideo {
            grid: ClipGrid {
                batch: g.batch,
                extent: g.extent,
                patch: p,
            },
            padding: c.concat_padding_mask,
            per_frame: self.per_frame,
            text_tokens: g.text_tokens,
            text: c
                .use_crossattn_projection
                .then(|| b.linear("crossattn_proj.0", c.crossattn_proj_in_channels, t, true))
                .transpose()?,
            input: linear(
                "patch_embed.proj",
                volume * (c.in_channels + usize::from(c.concat_padding_mask)),
                d,
            )?,
            time: Mlp::new(
                linear("time_embed.t_embedder.linear_1", d, d)?,
                linear("time_embed.t_embedder.linear_2", d, 3 * d)?,
                Activation::Silu,
            )?,
            norm: r.norm("time_embed.norm", d)?,
            heads: c.num_attention_heads,
            scales: c.rope_scale,
            frame_scale: self.fps.map_or(1., |v| 24. / v as f64),
            positions,
            layers,
            final_norm: modulation("norm_out", 2)?,
            output: linear("proj_out", d, volume * c.out_channels)?,
        }
        .build(budget)?;
        b.finish(graph, inspected, admission)
    }
}
