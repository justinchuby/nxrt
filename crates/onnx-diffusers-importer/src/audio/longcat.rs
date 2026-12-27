//! Bind the two normalization modes of LongCat Audio DiT.
use super::*;
use conditioned::*;
use nxrt_mobius::{
    models::diffusion::{TimeEmbedding, TimeFeatures},
    nn::RmsNorm,
};

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Global,
    Local,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    dit_dim: usize,
    dit_depth: usize,
    dit_heads: usize,
    dit_text_dim: usize,
    latent_dim: usize,
    #[serde(rename = "dropout")]
    _dropout: Option<f32>,
    bias: bool,
    cross_attn: bool,
    adaln_type: Mode,
    adaln_use_text_cond: bool,
    long_skip: bool,
    text_conv: bool,
    qk_norm: bool,
    cross_attn_norm: bool,
    eps: f32,
    use_latent_condition: bool,
    ff_mult: f64,
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
/// Import a masked LongCat audio velocity prediction with precomputed text states.
pub fn import_longcat_audio(
    dir: &Path,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "LongCatAudioDiTTransformer".into(),
        config,
    )?;
    let c: Config =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = c.dit_dim;
    let ff = (c.ff_mult * d as f64) as usize;
    let global = matches!(c.adaln_type, Mode::Global);
    ensure!(
        c.bias && c.cross_attn,
        "LongCat audio requires biased projections and cross attention"
    );
    ensure!(
        (1..=65536).contains(&d)
            && c.dit_heads > 0
            && d.is_multiple_of(c.dit_heads)
            && (d / c.dit_heads).is_multiple_of(2)
            && (1..=256).contains(&c.dit_depth),
        "invalid LongCat audio heads or depth"
    );
    ensure!(
        (1..=262144).contains(&ff)
            && (1..=65536).contains(&c.latent_dim)
            && (1..=65536).contains(&c.dit_text_dim)
            && c.eps.is_finite()
            && c.eps > 0.,
        "invalid LongCat audio projections or normalization"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |key: &str, i, o| b.linear(key, i, o, true);
    let norm = |key: &str| -> Result<_> {
        Ok(LayerNorm::new(
            b.parameter(format!("{key}.weight"), &[d])?,
            Some(b.parameter(format!("{key}.bias"), &[d])?),
            c.eps,
            b.dtype,
        )?)
    };
    let convolutions = (0..if c.text_conv { 4 } else { 0 })
        .map(|i| {
            let n = format!("text_conv_layer.{i}");
            Ok(TextConv {
                kernel: b.parameter(format!("{n}.dwconv.weight"), &[d, 1, 7])?,
                bias: b.parameter(format!("{n}.dwconv.bias"), &[d])?,
                norm: norm(&format!("{n}.norm"))?,
                expand: linear(&format!("{n}.pwconv1"), d, 2 * d)?,
                contract: linear(&format!("{n}.pwconv2"), 2 * d, d)?,
                response: [
                    b.parameter(format!("{n}.grn.gamma"), &[1, 1, 2 * d])?,
                    b.parameter(format!("{n}.grn.beta"), &[1, 1, 2 * d])?,
                ],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let blocks = (0..c.dit_depth)
        .map(|i| {
            let n = format!("blocks.{i}");
            let attention = |key: &str| -> Result<_> {
                let p = format!("{n}.{key}");
                let project = |a: &str| linear(&format!("{p}.{a}"), d, d);
                let rms = |a: &str| -> Result<_> {
                    Ok(RmsNorm::new(
                        b.parameter(format!("{p}.{a}_norm.weight"), &[d])?,
                        c.eps,
                        b.dtype,
                    )?)
                };
                Ok(StreamAttention {
                    projection: PromptAttention {
                        query: project("to_q")?,
                        key: project("to_k")?,
                        value: project("to_v")?,
                        output: project("to_out.0")?,
                    },
                    norms: if c.qk_norm {
                        Some([rms("q")?, rms("k")?])
                    } else {
                        None
                    },
                })
            };
            Ok(ConditionedBlock {
                modulation: if global {
                    Modulation::Shared(b.parameter(format!("{n}.adaln_scale_shift"), &[6 * d])?)
                } else {
                    Modulation::Local(linear(&format!("{n}.adaln_mlp.mlp.1"), d, 6 * d)?)
                },
                attention: attention("self_attn")?,
                cross: attention("cross_attn")?,
                cross_norm: if c.cross_attn_norm {
                    Some([
                        norm(&format!("{n}.cross_attn_norm"))?,
                        norm(&format!("{n}.cross_attn_norm_c"))?,
                    ])
                } else {
                    None
                },
                ff: Mlp::new(
                    linear(&format!("{n}.ffn.ff.0"), d, ff)?,
                    linear(&format!("{n}.ffn.ff.3"), ff, d)?,
                    Activation::GeluTanh,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let embed = |key: &str, i| b.audio_mlp(&format!("{key}.proj"), i, d, d, true);
    let graph = ConditionedAudio {
        channels: c.latent_dim,
        text_width: c.dit_text_dim,
        heads: c.dit_heads,
        epsilon: c.eps,
        time: TimeEmbedding {
            features: TimeFeatures {
                width: 256,
                frequency_shift: 1.,
                max_period: 10000.,
                cosine_first: false,
            },
            input: linear("time_embed.time_mlp.0", 256, d)?,
            output: linear("time_embed.time_mlp.2", d, d)?,
            dtype: b.dtype,
        },
        input: embed("input_embed", c.latent_dim)?,
        text: embed("text_embed", c.dit_text_dim)?,
        convolutions,
        latent: if c.use_latent_condition {
            Some([
                embed("latent_embed", c.latent_dim)?,
                embed("latent_cond_embedder", 2 * d)?,
            ])
        } else {
            None
        },
        global: global
            .then(|| linear("adaln_global_mlp.mlp.1", d, 6 * d))
            .transpose()?,
        use_text: c.adaln_use_text_cond,
        long_skip: c.long_skip,
        blocks,
        final_modulation: linear("norm_out.linear", d, 2 * d)?,
        output: linear("proj_out", d, c.latent_dim)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
