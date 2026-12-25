use super::PARENT_TYPE;
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::mel_subsample::{MelSubsample, MelSubsampleStage},
    nn::{LayerNorm, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    audio_config: Audio,
}

#[derive(Deserialize)]
struct Audio {
    model_type: String,
    hidden_size: NonZeroUsize,
    subsampling_conv_channels: [NonZeroUsize; 2],
    rms_norm_eps: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Preprocessor {
    feature_extractor_type: String,
    feature_size: NonZeroUsize,
}

pub struct ImportedEmbeddingGemma2AudioStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub mel_bins: NonZeroUsize,
}

/// Import the original Gemma 4 audio subsampler without its transformer.
/// Feed Float32 `input_features` `[batch, frames, mel_bins]` and a Bool
/// `input_features_mask` `[batch, frames]`.
pub fn import_embedding_gemma2_audio_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEmbeddingGemma2AudioStem> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 audio subsampling does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == PARENT_TYPE,
        "EmbeddingGemma 2 audio subsampling requires the original parent config"
    );
    let parent: Parent = serde_json::from_slice(&bytes)
        .context("read the original EmbeddingGemma 2 audio subsampling config")?;
    let audio = parent.audio_config;
    let processor: Preprocessor = serde_json::from_slice(&read_checkpoint_metadata(
        directory,
        "preprocessor_config.json",
        64 * 1024,
    )?)
    .context("read original EmbeddingGemma 2 mel feature geometry")?;
    ensure!(
        parent
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["EmbeddingGemma2Model"])
            && audio.model_type == "gemma4_audio"
            && processor.feature_extractor_type == "Gemma4AudioFeatureExtractor",
        "EmbeddingGemma 2 audio subsampling needs the original Gemma 4 audio tower and feature extractor"
    );
    let [first, second] = audio.subsampling_conv_channels.map(NonZeroUsize::get);
    let reduced = processor.feature_size.get().div_ceil(4);
    ensure!(
        reduced == first / 4,
        "EmbeddingGemma 2 mel bins {} reduce to {reduced}, but the original projection expects {}; restore the original preprocessor config",
        processor.feature_size,
        first / 4
    );
    let width = reduced
        .checked_mul(second)
        .filter(|&w| i64::try_from(w).is_ok())
        .context("EmbeddingGemma 2 subsampler projection width exceeds Int64")?;
    let epsilon = audio.rms_norm_eps.unwrap_or(1e-6);
    let dtype = declared_dtype(audio.dtype.as_deref(), audio.torch_dtype.as_deref())?.or(
        declared_dtype(parent.dtype.as_deref(), parent.torch_dtype.as_deref())?,
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    const ANCHOR: &str = "layer0.conv.weight";
    let mut found = [
        "audio_tower.subsample_conv_projection.",
        "model.audio_tower.subsample_conv_projection.",
    ]
    .into_iter()
    .filter(|p| {
        source
            .tensors()
            .any(|(key, _)| key == format!("{p}{ANCHOR}"))
    });
    let (Some(prefix), None) = (found.next(), found.next()) else {
        bail!("EmbeddingGemma 2 requires one original audio subsampler namespace");
    };
    let mut roles = Roles::in_namespace(&source, prefix, ANCHOR, dtype)?;
    let dtype = roles.dtype;
    let mut stage = |i, input, out| -> Result<MelSubsampleStage> {
        Ok(MelSubsampleStage {
            weight: roles.take_parameter(&format!("layer{i}.conv.weight"), &[out, input, 3, 3])?,
            norm: LayerNorm::new(
                roles.take_parameter(&format!("layer{i}.norm.weight"), &[out])?,
                None,
                epsilon,
                DataType::Float32,
            )?,
        })
    };
    let stages = [stage(0, 1, first)?, stage(1, first, second)?];
    let projection = Linear::new(
        roles.take_parameter(
            "input_proj_linear.weight",
            &[audio.hidden_size.get(), width],
        )?,
        None,
        dtype,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected EmbeddingGemma 2 subsampling tensor under {prefix}: {:?}",
        roles.source.keys().next()
    );
    let graph = MelSubsample {
        mel_bins: processor.feature_size,
        dtype,
        stages,
        projection,
    }
    .build(options.graph_limits)
    .context("build the EmbeddingGemma 2 masked audio subsampler")?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_audio_stem",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2AudioStem {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        mel_bins: processor.feature_size,
    })
}
