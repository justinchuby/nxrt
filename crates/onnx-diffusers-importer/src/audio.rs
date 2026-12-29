//! Original SafeTensors bindings for latent audio transformers.
use super::*;
use crate::spatial::{Bindings, SourceProfile};
use nxrt_ir::DataType;
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Limits as GraphLimits,
    models::{diffusion::audio::*, spatial_prompt_encoder::PromptAttention},
    nn::{Activation, LayerNorm, Mlp},
};
use std::sync::Arc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    #[serde(deserialize_with = "sample_count")]
    sample_size: usize,
    in_channels: usize,
    out_channels: usize,
    num_attention_heads: usize,
    num_key_value_attention_heads: usize,
    attention_head_dim: usize,
    num_layers: usize,
    time_proj_dim: usize,
    global_states_input_dim: usize,
    cross_attention_input_dim: usize,
    cross_attention_dim: usize,
}
fn sample_count<'de, D: serde::Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    let value = f64::deserialize(d)?;
    if value.fract() != 0. || !(1.0..=f64::from(i32::MAX)).contains(&value) {
        return Err(serde::de::Error::custom(
            "expected an integral Stable Audio sample_size",
        ));
    }
    Ok(value as usize)
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

impl<C: SourceProfile> Bindings<'_, C> {
    fn audio_io(
        &self,
        input: usize,
        output: usize,
        d: usize,
    ) -> Result<(AudioProjection, AudioProjection)> {
        Ok((
            AudioProjection {
                convolution: self.parameter("preprocess_conv.weight".into(), &[input, input, 1])?,
                linear: self.linear("proj_in", input, d, false)?,
            },
            AudioProjection {
                convolution: self
                    .parameter("postprocess_conv.weight".into(), &[output, output, 1])?,
                linear: self.linear("proj_out", d, output, false)?,
            },
        ))
    }

    fn audio_mlp(&self, name: &str, input: usize, d: usize, out: usize, bias: bool) -> Result<Mlp> {
        Ok(Mlp::new(
            self.linear(&format!("{name}.0"), input, d, bias)?,
            self.linear(&format!("{name}.2"), d, out, bias)?,
            Activation::Silu,
        )?)
    }
}

/// Bind one Stable Audio prediction. Batch, latent length and prompt length
/// are dynamic. Supply one global duration embedding per batch row.
pub fn import_stable_audio(
    dir: &Path,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    Ok(stable_audio(dir, config, limits, budget, admission)?.0)
}

pub(super) fn stable_audio(
    dir: &Path,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<(ComponentGraph, [usize; 3])> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "StableAudioDiTModel".into(),
        config,
    )?;
    let c: Config =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let heads = c.num_attention_heads;
    let kv_heads = c.num_key_value_attention_heads;
    let d = heads
        .checked_mul(c.attention_head_dim)
        .filter(|&d| (1..=65536).contains(&d))
        .context("invalid audio hidden width")?;
    ensure!(
        kv_heads > 0 && heads.is_multiple_of(kv_heads) && c.attention_head_dim.is_multiple_of(4),
        "invalid audio grouped or rotary heads"
    );
    let kv = kv_heads * c.attention_head_dim;
    let context = c.cross_attention_dim;
    ensure!(
        (1..=256).contains(&c.num_layers)
            && c.time_proj_dim.is_multiple_of(2)
            && ![
                c.time_proj_dim,
                c.in_channels,
                c.out_channels,
                context,
                c.global_states_input_dim,
                c.cross_attention_input_dim,
                c.sample_size
            ]
            .contains(&0),
        "invalid audio depth or projection geometry"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let (input, output) = b.audio_io(c.in_channels, c.out_channels, d)?;
    let blocks = (0..c.num_layers)
        .map(|i| {
            let n = format!("transformer_blocks.{i}");
            let norm = |index| -> Result<_> {
                let key = format!("{n}.norm{index}");
                Ok(LayerNorm::new(
                    b.parameter(format!("{key}.weight"), &[d])?,
                    Some(b.parameter(format!("{key}.bias"), &[d])?),
                    1e-5,
                    b.dtype,
                )?)
            };
            let attention = |index, src, k| -> Result<_> {
                let key = format!("{n}.attn{index}");
                let linear = |suffix: &str, i, o| b.linear(&format!("{key}.{suffix}"), i, o, false);
                Ok(PromptAttention {
                    query: linear("to_q", d, d)?,
                    key: linear("to_k", src, k)?,
                    value: linear("to_v", src, k)?,
                    output: linear("to_out.0", d, d)?,
                })
            };
            Ok(AudioBlock {
                norms: [norm(1)?, norm(2)?, norm(3)?],
                attention: attention(1, d, d)?,
                cross: attention(2, context, kv)?,
                ff: AudioFeedForward {
                    up: b.linear(&format!("{n}.ff.net.0.proj"), d, d * 8, true)?,
                    down: b.linear(&format!("{n}.ff.net.2"), d * 4, d, true)?,
                },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = AudioTransformer {
        heads,
        kv_heads,
        channels: c.in_channels,
        global_width: c.global_states_input_dim,
        text_width: c.cross_attention_input_dim,
        input,
        output,
        time_frequencies: b.parameter("time_proj.weight".into(), &[c.time_proj_dim / 2])?,
        time: b.audio_mlp("timestep_proj", c.time_proj_dim, d, d, true)?,
        global: b.audio_mlp("global_proj", c.global_states_input_dim, d, d, false)?,
        text: b.audio_mlp(
            "cross_attention_proj",
            c.cross_attention_input_dim,
            context,
            context,
            false,
        )?,
        blocks,
    }
    .build(budget)?;
    Ok((
        b.finish(graph, inspected, admission)?,
        [1, c.in_channels, c.sample_size],
    ))
}
pub mod ace;
pub mod adaptive;
pub mod longcat;

pub(super) mod oobleck;

use nxrt_mobius::models::diffusion::audio::conditioning::{AudioConditioning, NumberEmbedding};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Projection {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    text_encoder_dim: usize,
    conditioning_dim: usize,
    min_value: f32,
    max_value: f32,
}

impl SourceProfile for Projection {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

pub(super) struct ProjectionInput {
    pub rate: usize,
    pub dtype: DataType,
    pub width: usize,
}

impl ProjectionInput {
    pub(super) fn import(
        self,
        source: Component,
        weights: WeightLimits,
        limits: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let c: Projection = serde_json::from_value(source.config.clone())
            .context("projection_model/config.json")?;
        let d = c.conditioning_dim;
        ensure!(
            c.text_encoder_dim == self.width && (1..=65536).contains(&d),
            "incompatible Stable Audio projection dimensions"
        );
        let inspected = source.inspect_weights(Role::Denoiser, None, weights)?;
        let b = Bindings::new(&c, &inspected)?;
        let timing = |name: &str| -> Result<NumberEmbedding> {
            let prefix = format!("{name}_number_conditioner.time_positional_embedding");
            Ok(NumberEmbedding {
                frequencies: b.parameter(format!("{prefix}.0.weights"), &[128])?,
                projection: b.linear(&format!("{prefix}.1"), 257, d, true)?,
            })
        };
        let projection = AudioConditioning {
            text: (self.width != d)
                .then(|| b.linear("text_projection", self.width, d, true))
                .transpose()?,
            start: timing("start")?,
            end: timing("end")?,
            min: c.min_value,
            max: c.max_value,
        };
        let graph = projection.build(limits, self.rate, self.dtype)?;
        b.finish(graph, inspected, admission)
    }
}
