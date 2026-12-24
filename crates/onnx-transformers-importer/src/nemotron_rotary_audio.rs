use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver, vision::layer_norm,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        clip::AttentionWeights,
        rotary_frame_encoder::{FrameStem, RotaryFrameBlock, RotaryFrameEncoder},
    },
    nn::Activation,
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

const ENTRY: &str = "import_nemotron_rotary_audio_checkpoint";
pub(crate) const ASR: FamilyRegistration =
    FamilyRegistration::new("nemotron3_5_transcribe_asr_audio").with_explicit_component(ENTRY);
pub(crate) const TIMESTAMP: FamilyRegistration =
    FamilyRegistration::new("nemotron3_5_transcribe_word_timestamp").with_explicit_component(ENTRY);
pub(crate) const DIARIZATION: FamilyRegistration =
    FamilyRegistration::new("nemotron3_diarization_audio").with_explicit_component(ENTRY);
pub(crate) const PARENT: FamilyRegistration =
    FamilyRegistration::new("nemo_speechlm").with_explicit_component(ENTRY);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemotronAudioComponent {
    Asr,
    Timestamp,
    Diarization,
}
use NemotronAudioComponent as Kind;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: Option<String>,
    rope_theta: Option<f32>,
    partial_rotary_factor: Option<f32>,
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    num_mel_bins: Option<usize>,
    subsampling_factor: Option<usize>,
    upsampling_factor: Option<usize>,
    residual_scale: Option<f32>,
    hidden_act: Option<String>,
    rope_parameters: Option<Rope>,
    rope_theta: Option<f32>,
    partial_rotary_factor: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
}

#[derive(Deserialize)]
struct ParentConfig {
    architectures: Option<Vec<String>>,
    audio_config: ParentAudio,
    word_timestamp_config: Option<Config>,
}

#[derive(Deserialize)]
struct ParentAudio {
    asr_config: Option<Config>,
    diarization_config: Option<ParentDiarization>,
}

#[derive(Deserialize)]
struct ParentDiarization {
    audio_config: Config,
}

struct Geometry {
    kind: Kind,
    hidden: usize,
    inner: usize,
    heads: usize,
    head: usize,
    rotary: usize,
    qkv: usize,
    layers: usize,
    bins: usize,
    factor: usize,
    stacked: usize,
    residual_scale: f32,
    theta: f32,
    activation: Activation,
}

impl Config {
    fn geometry(&self) -> Result<Geometry> {
        let c = self;
        let (kind, class, defaults, default_rotary) = match c.model_type.as_str() {
            "nemotron3_5_transcribe_asr_audio" => (
                Kind::Asr,
                "Nemotron3_5TranscribeAsrAudioModel",
                [1280, 5120, 10, 32],
                0.5,
            ),
            "nemotron3_5_transcribe_word_timestamp" => (
                Kind::Timestamp,
                "Nemotron3_5TranscribeWordTimestampModel",
                [1280, 640, 16, 2],
                0.5,
            ),
            "nemotron3_diarization_audio" => (
                Kind::Diarization,
                "Nemotron3DiarizationAudioModel",
                [512, 2048, 8, 31],
                1.0,
            ),
            key => anyhow::bail!(
                "model_type={key:?} is not a standalone Nemotron rotary audio component"
            ),
        };
        ensure!(
            c.architectures
                .as_deref()
                .is_none_or(|a| matches!(a, [name] if name == class)),
            "{} requires standalone {class}; got {:?}",
            c.model_type,
            c.architectures
        );
        ensure!(
            c.output_hidden_states != Some(true) && c.output_attentions != Some(true),
            "{class} exports final features only; disable output_hidden_states and output_attentions"
        );
        let hidden = c.hidden_size.unwrap_or(defaults[0]);
        let inner = c.intermediate_size.unwrap_or(defaults[1]);
        let heads = c.num_attention_heads.unwrap_or(defaults[2]);
        let layers = c.num_hidden_layers.unwrap_or(defaults[3]);
        ensure!(
            heads > 0
                && hidden >= heads
                && hidden.is_multiple_of(heads)
                && (1..=512).contains(&layers)
                && [hidden, inner]
                    .into_iter()
                    .all(|n| n > 0 && i64::try_from(n).is_ok()),
            "{class} requires valid hidden/MLP widths, heads dividing the hidden width, and 1–512 layers"
        );
        ensure!(
            c.num_key_value_heads.is_none_or(|kv| kv == heads),
            "{class} original V projection uses the query head count; this route requires num_key_value_heads equal to num_attention_heads"
        );
        let head = c.head_dim.unwrap_or(hidden / heads);
        let qkv = head
            .checked_mul(heads)
            .filter(|&n| n > 0 && i64::try_from(n).is_ok())
            .context("Nemotron attention projection width exceeds Int64 or is zero")?;
        let factor = if kind == Kind::Timestamp {
            c.upsampling_factor.unwrap_or(2)
        } else {
            c.subsampling_factor.unwrap_or(8)
        };
        let bins = c.num_mel_bins.unwrap_or(128);
        let stacked = factor
            .checked_mul(bins)
            .filter(|&n| n > 0 && i64::try_from(n).is_ok())
            .context("Nemotron frame factor and mel bins must have a positive Int64 product")?;
        let residual_scale = c.residual_scale.unwrap_or(0.1);
        ensure!(
            residual_scale.is_finite() && residual_scale >= 0.0,
            "{class} residual_scale must be finite and nonnegative; got {residual_scale}"
        );
        let rope = c.rope_parameters.as_ref();
        let theta_nested = rope.and_then(|r| r.rope_theta);
        let theta = theta_nested.or(c.rope_theta).unwrap_or(10000.0);
        ensure!(
            theta_nested.zip(c.rope_theta).is_none_or(|(a, b)| a == b)
                && rope
                    .and_then(|r| r.rope_type.as_deref())
                    .is_none_or(|t| t == "default")
                && theta.is_finite()
                && theta >= 1.0,
            "{class} currently requires default RoPE and a finite theta at least one"
        );
        let nested_fraction = rope.and_then(|r| r.partial_rotary_factor);
        ensure!(
            nested_fraction
                .zip(c.partial_rotary_factor)
                .is_none_or(|(a, b)| a == b),
            "{class} has conflicting partial_rotary_factor declarations; restore one original RoPE definition"
        );
        let fraction = nested_fraction
            .or(c.partial_rotary_factor)
            .unwrap_or(default_rotary);
        let rotary = (head as f64 * f64::from(fraction)) as usize;
        ensure!(
            fraction.is_finite()
                && fraction > 0.0
                && fraction <= 1.0
                && rotary > 0
                && rotary.is_multiple_of(2),
            "{class} partial_rotary_factor={fraction} must select a positive even width in head_dim={head}"
        );
        let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "relu" => Activation::Relu,
            "silu" => Activation::Silu,
            other => anyhow::bail!("{class} unsupported hidden_act={other:?}"),
        };
        Ok(Geometry {
            kind,
            hidden,
            inner,
            heads,
            head,
            rotary,
            qkv,
            layers,
            bins,
            factor,
            stacked,
            residual_scale,
            theta,
            activation,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NemotronRotaryAudioPorts {
    /// Select a tower from a parent checkpoint; when omitted the parent defaults to ASR.
    pub component: Option<NemotronAudioComponent>,
    /// Supply Int64 `[batch, input_frames]` with 1 for valid audio frames.
    pub attention_mask: bool,
    /// Supply Int64 `[batch, encoded_frames]` instead of consecutive positions.
    pub position_ids: bool,
    /// Feed precomputed embeddings instead of the original mel stack, if applicable.
    pub inputs_embeds: bool,
}

fn bind(
    c: Config,
    g: Geometry,
    source: &AdmittedSafeTensors,
    ports: NemotronRotaryAudioPorts,
    parent: bool,
) -> Result<RotaryFrameEncoder> {
    let (canonical, legacy) = if parent {
        match g.kind {
            Kind::Asr => (
                "model.audio_tower.asr_encoder.",
                "perception.encoder.asr_encoder.",
            ),
            Kind::Diarization => (
                "model.audio_tower.diarization_model.model.audio_tower.",
                "perception.encoder.diarization_model.encoder.",
            ),
            Kind::Timestamp => (
                "model.word_timestamp_encoder.",
                "ctc_timestamp.decoder.transformer.",
            ),
        }
    } else {
        ("", "")
    };
    let canonical_anchor = format!("{canonical}input_layer_norm.weight");
    let legacy_anchor = format!("{legacy}embed_norm.weight");
    let canonical_dtype = source
        .tensors()
        .find(|(name, _)| *name == canonical_anchor)
        .map(|(_, t)| t.dtype);
    let legacy_dtype = parent
        .then(|| {
            source
                .tensors()
                .find(|(name, _)| *name == legacy_anchor)
                .map(|(_, t)| t.dtype)
        })
        .flatten();
    let (prefix, anchor, actual_dtype, fused) = match (canonical_dtype, legacy_dtype) {
        (Some(t), None) => (canonical, canonical_anchor, t, false),
        (None, Some(t)) => (legacy, legacy_anchor, t, true),
        _ => anyhow::bail!(
            "{} needs exactly one original acoustic tensor namespace; check {canonical_anchor:?} and {legacy_anchor:?}",
            c.model_type
        ),
    };
    let declared = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    // The parent saves the acoustic modules independently of its language dtype.
    let mut r = Roles::new(source, &anchor, declared.or(parent.then_some(actual_dtype)))?;
    let legacy_upsampler =
        (fused && g.kind == Kind::Timestamp).then_some("ctc_timestamp.decoder.upsample.");
    r.source.retain(|name, _| {
        name.starts_with(prefix) || legacy_upsampler.is_some_and(|p| name.starts_with(p))
    });
    ensure!(
        r.source.len() <= 16_384,
        "{} acoustic component exceeds the 16384-tensor limit; supply the original component",
        c.model_type
    );
    let role = |name| format!("{prefix}{name}");
    let h = g.hidden;
    let stem = if g.kind == Kind::Timestamp {
        let upsample = legacy_upsampler.map_or_else(|| role("upsampler."), str::to_owned);
        FrameStem::Upsample {
            factor: g.factor,
            weight: r.take(&format!("{upsample}weight"), &[h, h, g.factor])?,
            bias: r.take(&format!("{upsample}bias"), &[h])?,
            residual_scale: g.residual_scale,
        }
    } else {
        let projection = r.linear(
            &role(if fused {
                "pre_encode.proj"
            } else {
                "embedder.projection"
            }),
            h,
            g.stacked,
            false,
        )?;
        if ports.inputs_embeds {
            FrameStem::Embeddings
        } else {
            FrameStem::Stack {
                bins: g.bins,
                factor: g.factor,
                projection,
            }
        }
    };
    let input_norm = layer_norm(
        &mut r,
        &role(if fused {
            "embed_norm"
        } else {
            "input_layer_norm"
        }),
        h,
    )?;
    let output_norm = layer_norm(
        &mut r,
        &role(if fused { "final_norm" } else { "layer_norm" }),
        h,
    )?;
    let mut blocks = Vec::with_capacity(g.layers);
    for i in 0..g.layers {
        let key = |name: &str| format!("{prefix}layers.{i}.{name}");
        let attn = if fused { "attn" } else { "self_attn" };
        let query_key_norm = (g.kind != Kind::Diarization)
            .then(|| -> Result<_> {
                Ok((
                    layer_norm(&mut r, &key(&format!("{attn}.q_norm")), g.head)?,
                    layer_norm(&mut r, &key(&format!("{attn}.k_norm")), g.head)?,
                ))
            })
            .transpose()?;
        let qkv = if fused {
            let rows = g
                .qkv
                .checked_mul(3)
                .filter(|&n| i64::try_from(n).is_ok())
                .context(
                    "fused Nemotron QKV width exceeds Int64; restore the original head geometry",
                )?;
            AttentionWeights::Fused {
                qkv: r.linear(&key("attn.w_qkv"), rows, h, false)?,
            }
        } else {
            AttentionWeights::Separate {
                query: r.linear(&key("self_attn.q_proj"), g.qkv, h, false)?,
                key: r.linear(&key("self_attn.k_proj"), g.qkv, h, false)?,
                value: r.linear(&key("self_attn.v_proj"), g.qkv, h, false)?,
            }
        };
        blocks.push(RotaryFrameBlock {
            attention_norm: layer_norm(
                &mut r,
                &key(if fused { "norm1" } else { "layer_norm1" }),
                h,
            )?,
            qkv,
            output: r.linear(
                &key(if fused {
                    "attn.out_proj"
                } else {
                    "self_attn.o_proj"
                }),
                h,
                g.qkv,
                true,
            )?,
            query_key_norm,
            mlp_norm: layer_norm(&mut r, &key(if fused { "norm2" } else { "layer_norm2" }), h)?,
            up: r.linear(
                &key(if fused { "ffn.net.0" } else { "mlp.fc1" }),
                g.inner,
                h,
                true,
            )?,
            down: r.linear(
                &key(if fused { "ffn.net.3" } else { "mlp.fc2" }),
                h,
                g.inner,
                true,
            )?,
        });
    }
    ensure!(
        r.source.is_empty(),
        "unexpected {} acoustic tensor {:?}; restore the complete original component",
        c.model_type,
        r.source.keys().next()
    );
    Ok(RotaryFrameEncoder {
        hidden: h,
        heads: g.heads,
        head_width: g.head,
        rotary_width: g.rotary,
        theta: g.theta,
        activation: g.activation,
        stem,
        input_norm,
        output_norm,
        blocks,
        tensors: r.bindings,
    })
}

pub struct ImportedNemotronRotaryAudio {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub hidden_size: usize,
}

/// Import an acoustic encoder from a standalone or Nemotron 3.5 Transcribe parent checkpoint.
/// Inputs and outputs are Float32, like the source parent audio tower; original weights are retained.
pub fn import_nemotron_rotary_audio_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    ports: NemotronRotaryAudioPorts,
) -> Result<ImportedNemotronRotaryAudio> {
    ensure!(
        options.context_limit.is_none(),
        "Nemotron rotary audio does not take a language context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let parent = resolver::checkpoint_identity(&bytes)?.model_type == "nemo_speechlm";
    let c: Config = if parent {
        let p: ParentConfig = serde_json::from_slice(&bytes)
            .context("read Nemotron 3.5 Transcribe acoustic subconfigs")?;
        ensure!(p.architectures.as_deref().is_none_or(|a| matches!(a, [name] if name == "Nemotron3_5TranscribeForConditionalGeneration" || name == "Nemotron3_5TranscribeModel")),
            "expected original Nemotron 3.5 Transcribe parent, got {:?}", p.architectures);
        let kind = ports.component.unwrap_or(Kind::Asr);
        match kind {
            Kind::Asr => p.audio_config.asr_config,
            Kind::Diarization => p.audio_config.diarization_config.map(|v| v.audio_config),
            Kind::Timestamp => p.word_timestamp_config,
        }.with_context(|| format!("Nemotron 3.5 parent has no {kind:?} acoustic subconfig; supply the original complete config"))?
    } else {
        serde_json::from_slice(&bytes)
            .context("read the original standalone Nemotron acoustic component config")?
    };
    let g = c.geometry()?;
    ensure!(
        ports
            .component
            .or(parent.then_some(Kind::Asr))
            .is_none_or(|kind| kind == g.kind),
        "requested acoustic component does not match model_type={:?}; select the source component",
        c.model_type
    );
    ensure!(
        g.kind != Kind::Timestamp || (!ports.position_ids && !ports.inputs_embeds),
        "the timestamp graph always takes encoder embeddings and assigns positions after upsampling; omit the inputs_embeds and position_ids options"
    );
    let hidden_size = g.hidden;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = bind(c, g, &source, ports, parent)?.build(ports.attention_mask, ports.position_ids, options.graph_limits)
        .context("build the standard ONNX Nemotron acoustic graph; verify frame, head and feed-forward geometry")?;
    let (artifact, weights) = bind_component(
        "nemotron_rotary_audio",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedNemotronRotaryAudio {
        graph: artifact.into_parts().0,
        weights,
        hidden_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_distinguish_stack_diarization_and_timestamp_upsampling() {
        for (key, factor, rotary) in [
            ("nemotron3_5_transcribe_asr_audio", 8, 64),
            ("nemotron3_5_transcribe_word_timestamp", 2, 40),
            ("nemotron3_diarization_audio", 8, 64),
        ] {
            let c: Config = serde_json::from_value(serde_json::json!({"model_type":key})).unwrap();
            let g = c.geometry().unwrap();
            assert_eq!((g.factor, g.rotary), (factor, rotary));
        }
    }

    #[test]
    fn rejects_incompatible_kv_head_count() {
        let c: Config = serde_json::from_str(
            r#"{"model_type":"nemotron3_diarization_audio","num_key_value_heads":4}"#,
        )
        .unwrap();
        assert!(
            c.geometry()
                .err()
                .unwrap()
                .to_string()
                .contains("num_key_value_heads")
        );
    }
}
