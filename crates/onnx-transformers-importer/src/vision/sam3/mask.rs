use super::geometry::{attention, linear, norm};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, resolver::checkpoint_identity, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Parameter,
    models::prompt_pixel_decoder::{PixelDecoderStage, PromptPixelDecoder},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    vision_config: Option<Vision>,
    mask_decoder_config: Option<Decoder>,
}

#[derive(Deserialize)]
struct Vision {
    scale_factors: Option<Vec<f32>>,
    auto_map: Option<serde_json::Value>,
}

#[derive(Deserialize, Default)]
struct Decoder {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    hidden_size: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    num_upsampling_stages: Option<usize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedSam3MaskDecoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
    pub skip_levels: usize,
}

/// Import prompt-conditioned mask decoding from an image checkpoint.
/// Feed encoded image memory in BHWC, final decoder queries, and prepared
/// prompts with a Boolean mask. Supply `skip_features.{i}` in NCHW,
/// starting with the next finer detector map and ending at the finest.
pub fn import_sam3_mask_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3MaskDecoder> {
    let bytes = vision_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = bind(&bytes, &source, "")?;
    let width = component.width.get();
    let skip_levels = component.stages.len();
    let graph = component
        .build(options.graph_limits)
        .context("build the SAM3 prompt-conditioned mask decoder")?;
    let (artifact, weights) = bind_component(
        "sam3_mask_decoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3MaskDecoder {
        graph: artifact.into_parts().0,
        weights,
        width,
        skip_levels,
    })
}

pub(super) fn bind(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    prefix: &str,
) -> Result<PromptPixelDecoder> {
    let (architecture, decoder_type) = match checkpoint_identity(bytes)?.model_type.as_str() {
        "sam3" => ("Sam3Model", "sam3_mask_decoder"),
        "sam3_lite_text" => ("Sam3LiteTextModel", "sam3_lite_text_mask_decoder"),
        name => anyhow::bail!(
            "SAM3 mask decoding does not support model_type={name:?}; use a full Sam3Model or Sam3LiteTextModel checkpoint"
        ),
    };
    let config: Config = serde_json::from_slice(bytes).context("read SAM3 mask decoder config")?;
    let decoder = config.mask_decoder_config.unwrap_or_default();
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == architecture))
            && decoder
                .model_type
                .as_deref()
                .is_none_or(|name| name == decoder_type)
            && decoder.auto_map.is_none()
            && config
                .vision_config
                .as_ref()
                .is_none_or(|v| v.auto_map.is_none()),
        "SAM3 mask decoding requires a built-in {architecture} and its original vision and mask decoder configs"
    );
    let model_dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let decoder_dtype = declared_dtype(decoder.dtype.as_deref(), decoder.torch_dtype.as_deref())?;
    ensure!(
        [model_dtype, decoder_dtype]
            .into_iter()
            .flatten()
            .all(|d| d == DataType::Float32),
        "SAM3 mask decoding requires original Float32 weights, got model dtype {model_dtype:?} and decoder dtype {decoder_dtype:?}"
    );
    let width = decoder
        .hidden_size
        .unwrap_or(NonZeroUsize::new(256).unwrap());
    let hidden = width.get();
    let heads = decoder
        .num_attention_heads
        .unwrap_or(NonZeroUsize::new(8).unwrap());
    ensure!(
        hidden.is_multiple_of(8)
            && hidden.is_multiple_of(heads.get())
            && i64::try_from(hidden).is_ok(),
        "SAM3 mask decoder hidden_size={hidden} must fit Int64 and be divisible by eight and num_attention_heads={heads}"
    );
    let scales = config
        .vision_config
        .and_then(|v| v.scale_factors)
        .unwrap_or_else(|| vec![4., 2., 1., 0.5]);
    ensure!(
        scales.len() >= 2 && scales.iter().all(|s| matches!(*s, 4. | 2. | 1. | 0.5)),
        "SAM3 mask decoding requires at least two supported pyramid levels before dropping the final tracker level"
    );
    // The parent drops the final FPN level, and the coarsest retained level is replaced by encoded memory.
    let skip_levels = scales.len() - 2;
    let available = decoder.num_upsampling_stages.unwrap_or(3);
    ensure!(
        skip_levels <= available && available <= 64,
        "SAM3 mask decoder needs {skip_levels} upsampling stages but config declares {available}; restore the matching pyramid and decoder settings (at most 64 stages)"
    );
    let namespace = format!("{prefix}mask_decoder.");
    let mut roles = Roles::in_namespace(
        source,
        &namespace,
        "instance_projection.weight",
        Some(DataType::Float32),
    )?;
    let mut stages = (0..available)
        .map(|i| {
            let norm = format!("pixel_decoder.norms.{i}");
            Ok(PixelDecoderStage {
                conv: conv(
                    &mut roles,
                    &format!("pixel_decoder.conv_layers.{i}"),
                    hidden,
                    hidden,
                    3,
                )?,
                norm: [
                    roles.take_parameter(&format!("{norm}.weight"), &[hidden])?,
                    roles.take_parameter(&format!("{norm}.bias"), &[hidden])?,
                ],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    stages.truncate(skip_levels);
    let component = PromptPixelDecoder {
        width,
        heads,
        stages,
        prompt_attention: attention(&mut roles, "prompt_cross_attn", hidden)?,
        prompt_norm: norm(&mut roles, "prompt_cross_attn_norm", hidden)?,
        mask_embedder: [
            linear(&mut roles, "mask_embedder.layers.0", hidden, hidden)?,
            linear(&mut roles, "mask_embedder.layers.1", hidden, hidden)?,
            linear(&mut roles, "mask_embedder.layers.2", hidden, hidden)?,
        ],
        instance: conv(&mut roles, "instance_projection", hidden, hidden, 1)?,
        semantic: conv(&mut roles, "semantic_projection", 1, hidden, 1)?,
    };
    if let Some(key) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected SAM3 mask decoder tensor {key:?}; restore original mask decoder weights"
        );
    }
    Ok(component)
}

fn conv(
    roles: &mut Roles<'_>,
    name: &str,
    out: usize,
    input: usize,
    size: usize,
) -> Result<[Parameter; 2]> {
    Ok([
        roles.take_parameter(&format!("{name}.weight"), &[out, input, size, size])?,
        roles.take_parameter(&format!("{name}.bias"), &[out])?,
    ])
}
