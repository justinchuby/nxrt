//! The post-vision-tower Idefics3 connector.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::spatial_fold_projection::SpatialFoldProjection, nn::Linear};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("idefics3")
    .with_explicit_component("import_idefics3_connector_checkpoint");

pub struct ImportedIdefics3Connector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
}

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    scale_factor: Option<usize>,
    vision_config: Width,
    text_config: Width,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Width {
    hidden_size: usize,
}

/// Import the original post-tower connector, not the encoders or decoder.
/// `vision_features` is `[images, side, side, vision_hidden_size]` in the
/// checkpoint's dtype, with a positive side divisible by `scale_factor`.
/// `projected_features` is `[images, (side/scale_factor)^2, text_hidden_size]`.
pub fn import_idefics3_connector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedIdefics3Connector> {
    ensure!(
        options.context_limit.is_none(),
        "Idefics3 connector takes vision feature grids, not a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    ensure!(
        identity.model_type == "idefics3",
        "Idefics3 connector requires model_type=idefics3, got {:?}; use the original checkpoint",
        identity.model_type
    );
    let config: Config = serde_json::from_slice(&bytes).context("read original Idefics3 config")?;
    ensure!(
        config.architectures.as_deref().is_none_or(|a| matches!(a, [name] if name == "Idefics3Model" || name == "Idefics3ForConditionalGeneration")),
        "Idefics3 connector does not recognize architectures={:?}; restore the original Idefics3 checkpoint",
        config.architectures
    );
    let channels = config.vision_config.hidden_size;
    let factor = config.scale_factor.unwrap_or(2);
    let width = config.text_config.hidden_size;
    let packed = channels.checked_mul(factor).and_then(|n| n.checked_mul(factor))
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .with_context(|| format!("Idefics3 vision width {channels} and scale_factor {factor} must produce positive Int64 packed channels; restore the original config"))?;
    ensure!(
        width > 0 && i64::try_from(width).is_ok(),
        "Idefics3 text width {width} must be positive and fit Int64; restore the original config"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    const BARE: &str = "connector.modality_projection.proj.weight";
    const WRAPPED: &str = "model.connector.modality_projection.proj.weight";
    let mut keys = source
        .tensors()
        .filter_map(|(name, _)| matches!(name, BARE | WRAPPED).then_some(name));
    let key = keys.next().filter(|_| keys.next().is_none()).context(
        "Idefics3 needs exactly one original connector.modality_projection.proj.weight, bare or model-prefixed",
    )?;
    let declared = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let mut roles = Roles::new(&source, key, declared)?;
    let weight = roles.take_parameter(key, &[width, packed])?;
    if let Some(extra) = roles
        .source
        .keys()
        .find(|name| name.starts_with("connector.") || name.starts_with("model.connector."))
    {
        anyhow::bail!(
            "unexpected Idefics3 connector tensor {extra:?}; restore the original bias-free projection layout"
        );
    }
    let dtype = roles.dtype;
    let graph = SpatialFoldProjection {
        channels,
        factor,
        projection: Linear::new(weight, None, DataType::Float32)?,
        dtype,
    }
    .build(options.graph_limits)
    .context("build the standard ONNX Idefics3 connector")?;
    let (artifact, weights) = bind_component(
        "idefics3_connector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedIdefics3Connector {
        graph: artifact.into_parts().0,
        weights,
        dtype,
    })
}
