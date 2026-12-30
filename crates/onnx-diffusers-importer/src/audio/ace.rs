//! ACE-Step 1.5 latent velocity model.
use super::*;
use dual_time::*;
use nxrt_mobius::{
    models::diffusion::{TimeEmbedding, TimeFeatures},
    nn::{GatedMlp, ProjectionPair, RmsNorm},
};

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Layer {
    SlidingAttention,
    FullAttention,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    in_channels: usize,
    audio_acoustic_hidden_dim: usize,
    patch_size: usize,
    rope_theta: f64,
    attention_bias: bool,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<f32>,
    rms_norm_eps: f32,
    sliding_window: usize,
    layer_types: Option<Vec<Layer>>,
    encoder_hidden_size: Option<usize>,
    is_turbo: Option<bool>,
    model_version: Option<String>,
}
impl SourceProfile for Config {}

/// Import a standalone ACE-Step transformer for variable-length latent sequences.
/// Supply the encoder outputs, source context and the two original timesteps.
pub fn import_ace_step(
    dir: &Path,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    Ok(velocity(dir, config, limits, budget, admission)?.0)
}

pub(crate) fn velocity(
    dir: &Path,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<(ComponentGraph, bool, usize)> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "AceStepTransformer1DModel".into(),
        config,
    )?;
    let c: Config =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = c.hidden_size;
    let ff = c.intermediate_size;
    let heads = c.num_attention_heads;
    let kv_heads = c.num_key_value_heads;
    let head = c.head_dim;
    let channels = c.audio_acoustic_hidden_dim;
    let encoder = c.encoder_hidden_size.unwrap_or(d);
    let patch = c.patch_size;
    ensure!(
        (1..=65536).contains(&d)
            && heads.checked_mul(head) == Some(d)
            && head.is_multiple_of(2)
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads),
        "invalid ACE-Step head geometry"
    );
    ensure!(
        channels > 0
            && c.in_channels > channels
            && encoder > 0
            && patch > 0
            && ff > 0
            && c.rope_theta.is_finite()
            && c.rope_theta > 1.
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.,
        "invalid ACE-Step projection or normalization"
    );
    ensure!(
        (1..=256).contains(&c.num_hidden_layers)
            && c.layer_types
                .as_ref()
                .is_none_or(|v| v.len() == c.num_hidden_layers),
        "invalid ACE-Step layer schedule"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let shared = LayerBindings {
        b: &b,
        d,
        ff,
        head,
        kv_heads,
        eps: c.rms_norm_eps,
        bias: c.attention_bias,
    };
    let branch = |name: &str| -> Result<_> {
        Ok(TimeBranch {
            embedding: TimeEmbedding {
                features: TimeFeatures {
                    width: 256,
                    frequency_shift: 0.,
                    max_period: 10000.,
                    cosine_first: true,
                },
                input: b.linear(&format!("{name}.linear_1"), 256, d, true)?,
                output: b.linear(&format!("{name}.linear_2"), d, d, true)?,
                dtype: b.dtype,
            },
            modulation: b.linear(&format!("{name}.time_proj"), d, 6 * d, true)?,
        })
    };
    let blocks = (0..c.num_hidden_layers)
        .map(|i| {
            let n = format!("layers.{i}");
            Ok(DualTimeBlock {
                norms: [
                    shared.norm(&format!("{n}.self_attn_norm"), d)?,
                    shared.norm(&format!("{n}.cross_attn_norm"), d)?,
                    shared.norm(&format!("{n}.mlp_norm"), d)?,
                ],
                attention: shared.attention(&format!("{n}.self_attn"))?,
                cross: shared.attention(&format!("{n}.cross_attn"))?,
                mlp: shared.mlp(&n)?,
                modulation: b.parameter(format!("{n}.scale_shift_table"), &[1, 6, d])?,
                windowed: c.layer_types.as_ref().map_or(i % 2 == 0, |layers| {
                    matches!(layers[i], Layer::SlidingAttention)
                }),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let conv = |name: &str, input, output| -> Result<_> {
        Ok([
            b.parameter(format!("{name}.weight"), &[d, input, patch])?,
            b.parameter(format!("{name}.bias"), &[output])?,
        ])
    };
    let graph = DualTimeAudio {
        channels,
        context_channels: c.in_channels - channels,
        heads,
        kv_heads,
        head_dim: head,
        theta: c.rope_theta,
        window: c.sliding_window,
        patch,
        encode: conv("proj_in_conv", c.in_channels, d)?,
        decode: conv("proj_out_conv", channels, channels)?,
        times: [branch("time_embed")?, branch("time_embed_r")?],
        condition: b.linear("condition_embedder", encoder, d, true)?,
        blocks,
        // The output modulation and synthesis convolution produce the FP32 velocity.
        norm: RmsNorm::new(
            b.parameter("norm_out.weight".into(), &[d])?,
            c.rms_norm_eps,
            nxrt_ir::DataType::Float32,
        )?,
        modulation: b.parameter("scale_shift_table".into(), &[1, 2, d])?,
    }
    .build(budget)?;
    let turbo = c.is_turbo == Some(true) || c.model_version.as_deref() == Some("turbo");
    Ok((b.finish(graph, inspected, admission)?, turbo, patch))
}

struct LayerBindings<'a, 'b, C> {
    b: &'a Bindings<'b, C>,
    d: usize,
    ff: usize,
    head: usize,
    kv_heads: usize,
    eps: f32,
    bias: bool,
}
impl<C: SourceProfile> LayerBindings<'_, '_, C> {
    fn norm(&self, name: &str, n: usize) -> Result<RmsNorm> {
        Ok(RmsNorm::new(
            self.b.parameter(format!("{name}.weight"), &[n])?,
            self.eps,
            self.b.dtype,
        )?)
    }
    fn attention(&self, name: &str) -> Result<GroupedAttention> {
        let linear = |key: &str, out| {
            self.b
                .linear(&format!("{name}.{key}"), self.d, out, self.bias)
        };
        let kv = self.kv_heads * self.head;
        Ok(GroupedAttention {
            projection: PromptAttention {
                query: linear("to_q", self.d)?,
                key: linear("to_k", kv)?,
                value: linear("to_v", kv)?,
                output: linear("to_out.0", self.d)?,
            },
            norms: [
                self.norm(&format!("{name}.norm_q"), self.head)?,
                self.norm(&format!("{name}.norm_k"), self.head)?,
            ],
        })
    }
    fn mlp(&self, name: &str) -> Result<GatedMlp> {
        let up = |key: &str| {
            self.b
                .linear(&format!("{name}.mlp.{key}_proj"), self.d, self.ff, false)
        };
        Ok(GatedMlp::new(
            ProjectionPair::separate(up("gate")?, up("up")?)?,
            self.b
                .linear(&format!("{name}.mlp.down_proj"), self.ff, self.d, false)?,
            Activation::Silu,
        )?)
    }
}

mod condition;
pub(crate) use condition::conditions;
