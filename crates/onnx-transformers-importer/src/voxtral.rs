mod realtime;
mod text;

pub use realtime::{
    ImportedVoxtralRealtimeProjector, VoxtralRealtimeInputProfile, VoxtralRealtimeOfflinePlan,
    VoxtralRealtimePadding, VoxtralRealtimeStreamEnd, VoxtralRealtimeStreamingPlan,
    import_voxtral_realtime_audio_checkpoint, import_voxtral_realtime_encoder_checkpoint,
    import_voxtral_realtime_input_profile, import_voxtral_realtime_padding,
    import_voxtral_realtime_projector_checkpoint, import_voxtral_realtime_stem_checkpoint,
    import_voxtral_realtime_text_checkpoint,
};
pub use text::{ImportedVoxtralText, import_voxtral_text_checkpoint};

use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::mel_transformer_encoder::{
        FeatureConvolution, MelTransformerEncoder, projector::PackedFrameProjector,
    },
    nn::{Activation, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("voxtral").with_explicit_component("import_voxtral_audio_checkpoint");
pub(crate) const ENCODER_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("voxtral_encoder")
        .with_explicit_component("import_voxtral_encoder_checkpoint");
pub(crate) const REALTIME_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("voxtral_realtime")
        .with_explicit_component("import_voxtral_realtime_audio_checkpoint");

const PROJECTION_KEYS: [&str; 2] = ["linear_1.weight", "linear_2.weight"];

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    audio_config: Audio,
    text_config: Text,
    projector_hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Audio {
    architectures: Option<Vec<String>>,
    model_type: String,
    #[serde(alias = "d_model")]
    hidden_size: NonZeroUsize,
    #[serde(alias = "encoder_ffn_dim")]
    intermediate_size: NonZeroUsize,
    max_source_positions: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(alias = "encoder_layers")]
    num_hidden_layers: Option<NonZeroUsize>,
    #[serde(alias = "encoder_attention_heads")]
    num_attention_heads: Option<NonZeroUsize>,
    num_key_value_heads: Option<NonZeroUsize>,
    num_mel_bins: Option<NonZeroUsize>,
    head_dim: Option<NonZeroUsize>,
    scale_embedding: Option<bool>,
    activation_function: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: NonZeroUsize,
}

pub struct ImportedVoxtralProjector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub audio_tokens_per_clip: usize,
}

fn projector_prefix(mut has: impl FnMut(&str) -> bool) -> Result<&'static str> {
    let mut found = ["multi_modal_projector.", "model.multi_modal_projector."]
        .into_iter()
        .filter(|p| has(&format!("{p}linear_1.weight")));
    match (found.next(), found.next()) {
        (Some(prefix), None) => Ok(prefix),
        _ => bail!(
            "Voxtral requires exactly one original multimodal projector namespace; restore its two affine weights"
        ),
    }
}

/// Import the offline Voxtral frame packer and multimodal MLP.
/// Pass checkpoint-dtype `audio_hidden_states` in `[clips, frames, hidden]`
/// order. `audio_embeds` includes all frame groups from each clip.
pub fn import_voxtral_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedVoxtralProjector> {
    import_audio(directory, admission, options, false)
}

/// Import Voxtral's offline audio encoder and multimodal projection together.
/// Pass padded `input_features` in `[clips, mel_bins, mel_frames]` order
/// and checkpoint dtype. This route does not accept streaming state.
pub fn import_voxtral_audio_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedVoxtralProjector> {
    import_audio(directory, admission, options, true)
}

/// Import a standalone offline `VoxtralEncoder` without the multimodal projector.
/// Feed padded checkpoint-dtype `input_features` in `[clips, mel_bins, mel_frames]`
/// order; `last_hidden_state` is `[clips, frames, hidden]`.
pub fn import_voxtral_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Voxtral offline encoder uses fixed clip geometry; omit text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "voxtral_encoder",
        "Voxtral standalone encoder requires model_type=voxtral_encoder; supply the original offline encoder checkpoint"
    );
    let audio: Audio =
        serde_json::from_slice(&bytes).context("read standalone Voxtral encoder geometry")?;
    ensure!(
        audio
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["VoxtralEncoder"]),
        "Voxtral standalone encoder must declare VoxtralEncoder; restore the original offline encoder config"
    );
    let dtype = declared_dtype(audio.dtype.as_deref(), audio.torch_dtype.as_deref())?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = bind_encoder(&audio, &source, "", dtype)?
        .build("input_features", "last_hidden_state", options.graph_limits)
        .context("build the standalone Voxtral offline encoder")?;
    let (artifact, weights) = bind_component("voxtral_encoder", graph, &source, admission)?;
    Ok((artifact.into_parts().0, weights))
}

fn audio_prefix(mut has: impl FnMut(&str) -> bool) -> Result<&'static str> {
    let mut found = ["audio_tower.", "model.audio_tower."]
        .into_iter()
        .filter(|p| has(&format!("{p}conv1.weight")));
    match (found.next(), found.next()) {
        (Some(prefix), None) => Ok(prefix),
        _ => bail!(
            "Voxtral requires exactly one original audio tower namespace; restore its convolution weights"
        ),
    }
}

fn import_audio(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    encode: bool,
) -> Result<ImportedVoxtralProjector> {
    ensure!(
        options.context_limit.is_none(),
        "Voxtral offline projector uses fixed clip geometry; omit text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "voxtral",
        "Voxtral offline projector requires the original voxtral parent configuration"
    );
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read Voxtral offline audio and text projector geometry")?;
    let audio = cfg.audio_config;
    ensure!(
        audio.model_type == "voxtral_encoder"
            && cfg
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["VoxtralForConditionalGeneration"] || a == ["VoxtralModel"]),
        "Voxtral offline projector requires the original Voxtral encoder and parent architecture, not Voxtral Realtime"
    );
    let (width, inner, frames, output) = (
        audio.hidden_size.get(),
        audio.intermediate_size.get(),
        audio.max_source_positions.get(),
        cfg.text_config.hidden_size.get(),
    );
    let group = inner / width;
    ensure!(
        group > 0
            && inner.is_multiple_of(width)
            && frames.is_multiple_of(group)
            && [width, inner, frames, output]
                .into_iter()
                .all(|n| i64::try_from(n).is_ok()),
        "Voxtral projector needs complete frame groups; got hidden width {width}, packed width {inner}, {frames} frames and output width {output}"
    );
    let activation = projector_activation(cfg.projector_hidden_act.as_deref())?;
    let dtype = declared_dtype(audio.dtype.as_deref(), audio.torch_dtype.as_deref())?.or(
        declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?,
    );
    let keys = PROJECTION_KEYS;
    let (source, prefix, audio_namespace) = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Voxtral SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Voxtral SafeTensors index")?;
        let prefix = projector_prefix(|key| index.weight_map.contains_key(key))?;
        let mut roles = keys.map(|key| format!("{prefix}{key}")).to_vec();
        let audio = encode
            .then(|| audio_prefix(|key| index.weight_map.contains_key(key)))
            .transpose()?;
        if let Some(audio) = audio {
            roles.extend(
                index
                    .weight_map
                    .keys()
                    .filter(|key| key.starts_with(audio))
                    .cloned(),
            );
        }
        let source = index
            .open_selected(
                directory,
                roles.iter().map(String::as_str),
                admission.clone(),
            )
            .context("open original Voxtral audio shards; restore the listed weight files")?;
        (source, prefix, audio)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let prefix = projector_prefix(|key| source.tensors().any(|(name, _)| name == key))?;
        let audio = encode
            .then(|| audio_prefix(|key| source.tensors().any(|(name, _)| name == key)))
            .transpose()?;
        (source, prefix, audio)
    };
    let (up, down, dtype) = bind_projector(&source, prefix, dtype, inner, output)?;
    let projector = PackedFrameProjector {
        frames: audio.max_source_positions,
        frame_width: audio.hidden_size,
        dtype,
        up,
        down,
        activation,
    };
    let (component, graph) = if let Some(prefix) = audio_namespace {
        (
            "voxtral_audio",
            bind_encoder(&audio, &source, prefix, Some(dtype))?
                .build_projected(
                    "input_features",
                    "audio_embeds",
                    &projector,
                    options.graph_limits,
                )
                .context(
                    "build Voxtral offline encoder and projector with standard ONNX opset 29",
                )?,
        )
    } else {
        (
            "voxtral_projector",
            ComponentArtifact::from_graph(
                projector
                    .build(options.graph_limits)
                    .context("build the Voxtral offline projector with standard ONNX opset 29")?,
            ),
        )
    };
    let (artifact, weights) = bind_component(component, graph, &source, admission)?;
    Ok(ImportedVoxtralProjector {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        audio_tokens_per_clip: frames / group,
    })
}

fn projector_activation(name: Option<&str>) -> Result<Activation> {
    Ok(match name.unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "silu" | "swish" => Activation::Silu,
        "relu" => Activation::Relu,
        act => bail!(
            "unsupported Voxtral projector_hidden_act={act:?}; restore the original GELU, SiLU or ReLU config"
        ),
    })
}

fn bind_projector(
    source: &AdmittedSafeTensors,
    prefix: &str,
    dtype: Option<DataType>,
    inner: usize,
    output: usize,
) -> Result<(Linear, Linear, DataType)> {
    let mut roles = Roles::in_namespace(source, prefix, PROJECTION_KEYS[0], dtype)?;
    let dtype = roles.dtype;
    let up = Linear::new(
        roles.take_parameter(PROJECTION_KEYS[0], &[output, inner])?,
        None,
        dtype,
    )?;
    let down = Linear::new(
        roles.take_parameter(PROJECTION_KEYS[1], &[output, output])?,
        None,
        dtype,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Voxtral projector tensor {:?}; restore the original biasless MLP",
        roles.source.keys().next()
    );
    Ok((up, down, dtype))
}

fn bind_encoder(
    audio: &Audio,
    source: &AdmittedSafeTensors,
    prefix: &str,
    declared_dtype: Option<DataType>,
) -> Result<MelTransformerEncoder> {
    use crate::whisper::{affine_norm, encoder_layer};
    let h = audio.hidden_size.get();
    let depth = audio
        .num_hidden_layers
        .context("Voxtral audio requires num_hidden_layers")?
        .get();
    let heads = audio
        .num_attention_heads
        .context("Voxtral audio requires num_attention_heads")?
        .get();
    let mel_bins = audio
        .num_mel_bins
        .context("Voxtral audio requires num_mel_bins")?
        .get();
    let positions = audio.max_source_positions.get();
    let mel_frames = positions
        .checked_mul(2)
        .filter(|&n| i64::try_from(n).is_ok())
        .context("Voxtral mel window must fit Int64")?;
    ensure!(
        depth <= 512
            && h.is_multiple_of(heads)
            && audio.num_key_value_heads.is_none_or(|n| n.get() == heads)
            && audio.head_dim.is_none_or(|n| n.get() == h / heads)
            && audio.scale_embedding != Some(true)
            && audio
                .activation_function
                .as_deref()
                .is_none_or(|a| a == "gelu")
            && positions
                .checked_pow(2)
                .and_then(|n| n.checked_mul(heads))
                .is_some_and(|n| n <= 64 * 1024 * 1024),
        "Voxtral requires the original exact-GELU, unscaled encoder with matching head counts and bounded clip attention"
    );
    let pos = "embed_positions.weight";
    let mut roles = Roles::in_namespace(source, prefix, "conv1.weight", declared_dtype)?;
    let dtype = roles.dtype;
    let positions = Roles::in_namespace(source, prefix, pos, Some(DataType::Float32))?
        .take_parameter(pos, &[positions, h])?;
    roles.source.remove(pos);
    let mut take = |key: &str, shape: &[usize]| roles.take_parameter(key, shape);
    let stem = [(1, mel_bins, 1), (2, h, 2)]
        .into_iter()
        .map(|(i, input, stride)| {
            Ok(FeatureConvolution {
                weight: take(&format!("conv{i}.weight"), &[h, input, 3])?,
                bias: take(&format!("conv{i}.bias"), &[h])?,
                stride,
                padding: 1,
                activation: Activation::GeluErf,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let layers = (0..depth)
        .map(|i| encoder_layer(&mut take, i, h, audio.intermediate_size.get()))
        .collect::<Result<Vec<_>>>()?;
    let final_norm = affine_norm(&mut take, "layer_norm", h)?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Voxtral encoder tensor {:?}; restore the original offline tower",
        roles.source.keys().next()
    );
    Ok(MelTransformerEncoder {
        mel_bins,
        mel_frames,
        num_heads: heads,
        dtype,
        stem,
        positions,
        layers,
        final_norm,
        block_clip: (dtype == DataType::Float16).then_some(64_504.),
    })
}
