use super::{Acoustic, Config, MODEL};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights,
    read_checkpoint_metadata,
    waveform::{self, ImportedWaveformFeatures},
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::semantic_readout::{SemanticBlock, SemanticConv, SemanticReadout};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Metadata {
    semantic_model_config: Hubert,
    semantic_sample_rate: NonZeroUsize,
    downsample_factor: NonZeroUsize,
    kernel_size: NonZeroUsize,
    unit_kernel_size: NonZeroUsize,
    strides: Vec<NonZeroUsize>,
    channel_ratios: Vec<NonZeroUsize>,
    block_dilations: Vec<NonZeroUsize>,
}

#[derive(Deserialize)]
struct Hubert {
    model_type: String,
    num_hidden_layers: usize,
}

pub struct ImportedHiggsAudioV2SemanticReadout {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub hidden_state_count: usize,
}

/// Import the nested HuBERT waveform graph and return its complete hidden-state stack.
/// Feed Float32 `[batch, samples]` resampled to the semantic sample rate, then
/// zero-padded by 160 samples on each side as in the source.
pub fn import_higgs_audio_v2_hubert_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedWaveformFeatures> {
    ensure!(
        options.context_limit.is_none(),
        "Higgs Audio V2 HuBERT import does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    Config::from_bytes(&bytes)?;
    #[derive(Deserialize)]
    struct Parent {
        semantic_model_config: serde_json::Map<String, serde_json::Value>,
    }
    let mut semantic = serde_json::from_slice::<Parent>(&bytes)
        .context("read the original nested Higgs semantic_model_config")?
        .semantic_model_config;
    ensure!(
        semantic
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            == Some("hubert"),
        "Higgs Audio V2 waveform semantics require the original nested HuBERT config"
    );
    if semantic
        .get("architectures")
        .is_none_or(serde_json::Value::is_null)
    {
        semantic.insert("architectures".into(), serde_json::json!(["HubertModel"]));
    }
    if semantic.get("dtype").is_none_or(serde_json::Value::is_null)
        && semantic
            .get("torch_dtype")
            .is_none_or(serde_json::Value::is_null)
    {
        semantic.insert("dtype".into(), serde_json::json!("float32"));
    }
    let cfg =
        serde_json::to_vec(&semantic).context("serialize the nested HuBERT evaluation profile")?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (graph, geometry) =
        waveform::nested_hubert_taps(&cfg, &source, "semantic_model.", options.graph_limits)
            .context("build the original Higgs HuBERT hidden-state stack")?;
    let (artifact, weights) = bind_component(
        "higgs_audio_v2_hubert",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedWaveformFeatures {
        graph: artifact.into_parts().0,
        weights,
        geometry,
    })
}

/// Import the semantic adapter on top of the original HuBERT hidden-state stack.
/// Feed Float32 `hidden_states` `[batch, layers + 1, frames, hidden]`, including
/// the input to the first transformer block. Returns `semantic_latents` in
/// `[batch, channels, frames]` order for the Higgs quantizer.
pub fn import_higgs_audio_v2_semantic_readout_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedHiggsAudioV2SemanticReadout> {
    ensure!(
        options.context_limit.is_none(),
        "Higgs Audio V2 semantic readout does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = Config::from_bytes(&bytes)?;
    let metadata: Metadata = serde_json::from_slice(&bytes)
        .context("read the original Higgs Audio V2 HuBERT and semantic adapter geometry")?;
    let hubert = &metadata.semantic_model_config;
    ensure!(
        hubert.model_type == "hubert" && (1..=512).contains(&hubert.num_hidden_layers),
        "Higgs Audio V2 needs the original HuBERT geometry with 1–512 transformer layers"
    );
    let taps = NonZeroUsize::new(hubert.num_hidden_layers + 1).unwrap();
    let width = cfg.semantic_model_config.hidden_size;
    let stride = feature_stride(&cfg.acoustic_model_config, cfg.sample_rate, &metadata)?;
    let kernel = metadata.kernel_size.get();
    let unit = metadata.unit_kernel_size.get();
    ensure!(
        kernel % 2 == 1
            && unit % 2 == 1
            && (1..=16).contains(&metadata.strides.len())
            && metadata.strides.len() == metadata.channel_ratios.len()
            && (1..=32).contains(&metadata.block_dilations.len()),
        "Higgs semantic adapter needs odd same-padding kernels, matching stride/channel lists, and bounded convolution depth"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::in_namespace(
        &source,
        "encoder_semantic.",
        "conv.weight",
        Some(DataType::Float32),
    )?;
    let stem = convolution(
        &mut roles,
        "conv",
        [width.get(), width.get(), kernel],
        1,
        1,
        false,
    )?;
    let mut channels = width.get();
    let mut blocks = Vec::with_capacity(metadata.strides.len());
    for (i, (&step, &ratio)) in metadata
        .strides
        .iter()
        .zip(&metadata.channel_ratios)
        .enumerate()
    {
        let prefix = format!("conv_blocks.{i}");
        let out = width
            .get()
            .checked_mul(ratio.get())
            .context("Higgs semantic block width overflows")?;
        let step = step.get();
        let block_kernel = if step == 1 {
            3
        } else {
            step.checked_mul(2)
                .context("Higgs semantic block kernel overflows")?
        };
        let residuals = metadata
            .block_dilations
            .iter()
            .enumerate()
            .map(|(j, dilation)| {
                let name = format!("{prefix}.res_units.{j}");
                Ok([
                    convolution(
                        &mut roles,
                        &format!("{name}.conv1"),
                        [channels, channels, unit],
                        1,
                        dilation.get(),
                        false,
                    )?,
                    convolution(
                        &mut roles,
                        &format!("{name}.conv2"),
                        [channels, channels, 1],
                        1,
                        1,
                        false,
                    )?,
                ])
            })
            .collect::<Result<_>>()?;
        let projection = convolution(
            &mut roles,
            &format!("{prefix}.conv"),
            [out, channels, block_kernel],
            step,
            1,
            true,
        )?;
        blocks.push(SemanticBlock {
            residuals,
            projection,
        });
        channels = out;
    }
    ensure!(
        channels == width.get(),
        "Higgs semantic adapter output width {channels} must match the quantizer's semantic width {width}"
    );
    ensure!(
        roles.source.is_empty(),
        "unexpected Higgs semantic adapter tensor {:?}; restore the original adapter geometry",
        roles.source.keys().next()
    );
    let graph = SemanticReadout {
        taps,
        width,
        sample_stride: stride,
        stem,
        blocks,
    }
    .build(options.graph_limits)
    .context("build the Higgs semantic readout with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "higgs_audio_v2_semantic_readout",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedHiggsAudioV2SemanticReadout {
        graph: artifact.into_parts().0,
        weights,
        hidden_state_count: taps.get(),
    })
}

fn feature_stride(
    acoustic: &Acoustic,
    sample_rate: NonZeroUsize,
    config: &Metadata,
) -> Result<NonZeroUsize> {
    let numerator = (acoustic.hop_length()? as u128) * (config.semantic_sample_rate.get() as u128);
    let denominator = (sample_rate.get() as u128) * (config.downsample_factor.get() as u128);
    usize::try_from(numerator / denominator)
        .ok()
        .and_then(NonZeroUsize::new)
        .with_context(|| {
            format!("{MODEL} audio rates must yield a positive semantic feature stride")
        })
}

fn convolution(
    roles: &mut Roles<'_>,
    stem: &str,
    shape: [usize; 3],
    stride: usize,
    dilation: usize,
    bias: bool,
) -> Result<SemanticConv> {
    let [out, _, kernel] = shape;
    let pad = ((kernel - 1) / 2)
        .checked_mul(dilation)
        .and_then(|n| i64::try_from(n).ok())
        .with_context(|| format!("Higgs semantic convolution {stem} padding exceeds Int64"))?;
    Ok(SemanticConv {
        stride: i64::try_from(stride)
            .with_context(|| format!("Higgs semantic {stem} stride exceeds Int64"))?,
        dilation: i64::try_from(dilation)
            .with_context(|| format!("Higgs semantic {stem} dilation exceeds Int64"))?,
        pad,
        weight: roles.take_parameter(&format!("{stem}.weight"), &shape)?,
        bias: bias
            .then(|| roles.take_parameter(&format!("{stem}.bias"), &[out]))
            .transpose()?,
    })
}
