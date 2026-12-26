use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::mel_transformer_encoder::projector::PackedFrameProjector,
    nn::{Activation, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("voxtral")
    .with_explicit_component("import_voxtral_projector_checkpoint");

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
    model_type: String,
    #[serde(alias = "d_model")]
    hidden_size: NonZeroUsize,
    #[serde(alias = "encoder_ffn_dim")]
    intermediate_size: NonZeroUsize,
    max_source_positions: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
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
    let activation = match cfg.projector_hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "silu" | "swish" => Activation::Silu,
        "relu" => Activation::Relu,
        act => bail!(
            "unsupported Voxtral projector_hidden_act={act:?}; restore the original GELU, SiLU or ReLU config"
        ),
    };
    let dtype = declared_dtype(audio.dtype.as_deref(), audio.torch_dtype.as_deref())?.or(
        declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?,
    );
    let keys = ["linear_1.weight", "linear_2.weight"];
    let (source, prefix) = if directory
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
        let roles = keys.map(|key| format!("{prefix}{key}"));
        let source = index
            .open_selected(
                directory,
                roles.iter().map(String::as_str),
                admission.clone(),
            )
            .context("open original Voxtral projector shards; restore the listed weight files")?;
        (source, prefix)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let prefix = projector_prefix(|key| source.tensors().any(|(name, _)| name == key))?;
        (source, prefix)
    };
    let mut roles = Roles::in_namespace(&source, prefix, keys[0], dtype)?;
    let dtype = roles.dtype;
    let up = Linear::new(
        roles.take_parameter(keys[0], &[output, inner])?,
        None,
        dtype,
    )?;
    let down = Linear::new(
        roles.take_parameter(keys[1], &[output, output])?,
        None,
        dtype,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Voxtral projector tensor {:?}; restore the original biasless MLP",
        roles.source.keys().next()
    );
    let graph = PackedFrameProjector {
        frames: audio.max_source_positions,
        frame_width: audio.hidden_size,
        dtype,
        up,
        down,
        activation,
    }
    .build(options.graph_limits)
    .context("build the Voxtral offline projector with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "voxtral_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedVoxtralProjector {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        audio_tokens_per_clip: frames / group,
    })
}
