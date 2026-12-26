use super::{
    ImageFamily,
    geometry::{activation, bind_layers, validate_layers},
};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::spatial_prompt_encoder::PromptConditionedVisionEncoder;
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    detr_encoder_config: Option<Encoder>,
}

#[derive(Deserialize, Default)]
struct Encoder {
    model_type: Option<String>,
    auto_map: Option<serde_json::Value>,
    hidden_size: Option<usize>,
    #[serde(alias = "num_hidden_layers")]
    num_layers: Option<usize>,
    num_attention_heads: Option<NonZeroUsize>,
    intermediate_size: Option<usize>,
    hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedSam3DetrEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
}

/// Import SAM3's prompt-conditioned DETR vision encoder. Supply flattened
/// raster features and matching positions in level order as `vision_features`
/// and `vision_positions`, plus `prompt_features` and a Boolean `prompt_mask`.
/// The output `last_hidden_state` preserves the input vision row order.
pub fn import_sam3_detr_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3DetrEncoder> {
    let bytes = vision_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let encoder = bind(&bytes, &source, "")?;
    let width = encoder.width.get();
    let graph = encoder
        .build(options.graph_limits)
        .context("build the SAM3 prompt-conditioned DETR encoder")?;
    let (artifact, weights) = bind_component(
        "sam3_detr_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3DetrEncoder {
        graph: artifact.into_parts().0,
        weights,
        width,
    })
}

pub(super) fn bind(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    prefix: &str,
) -> Result<PromptConditionedVisionEncoder> {
    let family = ImageFamily::read(bytes)?;
    let encoder_type = match family {
        ImageFamily::Standard => "sam3_detr_encoder",
        ImageFamily::LiteText => "sam3_lite_text_detr_encoder",
    };
    let config: Config = serde_json::from_slice(bytes).context("read SAM3 DETR encoder config")?;
    let encoder = config.detr_encoder_config.unwrap_or_default();
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == family.architecture()))
            && encoder
                .model_type
                .as_deref()
                .is_none_or(|name| name == encoder_type)
            && encoder.auto_map.is_none(),
        "SAM3 DETR encoder requires built-in {} and {encoder_type} configs without custom code",
        family.architecture()
    );
    let root_dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let dtype = declared_dtype(encoder.dtype.as_deref(), encoder.torch_dtype.as_deref())?;
    ensure!(
        [root_dtype, dtype]
            .into_iter()
            .flatten()
            .all(|d| d == DataType::Float32),
        "SAM3 DETR encoder requires original Float32 weights; got model dtype {root_dtype:?} and encoder dtype {dtype:?}"
    );
    let width = encoder.hidden_size.unwrap_or(256);
    let heads = encoder
        .num_attention_heads
        .unwrap_or(NonZeroUsize::new(8).unwrap());
    let inner = encoder.intermediate_size.unwrap_or(2048);
    let depth = encoder.num_layers.unwrap_or(6);
    let width_type = validate_layers(width, inner, heads, depth)?;
    let activation = activation(encoder.hidden_act.as_deref())?;
    let namespace = format!("{prefix}detr_encoder.");
    let mut roles = Roles::in_namespace(
        source,
        &namespace,
        "layers.0.layer_norm1.weight",
        Some(DataType::Float32),
    )?;
    let layers = bind_layers(&mut roles, width, inner, depth, activation)?;
    if let Some(key) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected SAM3 DETR encoder tensor {key:?}; restore the original encoder weights"
        );
    }
    Ok(PromptConditionedVisionEncoder {
        width: width_type,
        heads,
        layers,
    })
}
