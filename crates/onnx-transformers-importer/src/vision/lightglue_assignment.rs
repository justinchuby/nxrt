use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::mutual_descriptor_assignment::MutualDescriptorAssignment, nn::Linear};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("lightglue")
    .with_explicit_component("import_lightglue_assignment_checkpoint");

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    descriptor_dim: Option<usize>,
    num_hidden_layers: Option<usize>,
    filter_threshold: Option<f32>,
}

pub struct ImportedLightGlueAssignment {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub descriptor_dim: usize,
}

/// Import descriptor assignment from a selected LightGlue layer (default: last).
/// Feed Float32 descriptors shaped `[pairs, 2, keypoints, dim]`, with at least
/// one padded keypoint slot per side. The optional Bool mask uses `true` for
/// valid rows. Outputs index the supplied descriptors, without unpruning.
pub fn import_lightglue_assignment_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: Option<usize>,
    masked: bool,
) -> Result<ImportedLightGlueAssignment> {
    ensure!(
        options.context_limit.is_none(),
        "LightGlue assignment does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "lightglue",
        "LightGlue assignment requires the original LightGlueForKeypointMatching checkpoint"
    );
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read the original LightGlue descriptor assignment configuration")?;
    ensure!(
        cfg.architectures
            .as_deref()
            .is_none_or(|a| a == ["LightGlueForKeypointMatching"]),
        "LightGlue assignment requires the original LightGlueForKeypointMatching architecture"
    );
    let dim = cfg.descriptor_dim.unwrap_or(256);
    let layers = cfg.num_hidden_layers.unwrap_or(9);
    let threshold = cfg.filter_threshold.unwrap_or(0.1);
    ensure!(
        dim > 0
            && i64::try_from(dim).is_ok()
            && (1..=512).contains(&layers)
            && (0. ..=1.).contains(&threshold),
        "invalid LightGlue descriptor_dim={dim}, num_hidden_layers={layers}, filter_threshold={threshold}; restore the original geometry and threshold"
    );
    let layer = layer.unwrap_or(layers - 1);
    ensure!(
        layer < layers,
        "LightGlue assignment layer {layer} is outside 0..{layers}; select an existing layer"
    );
    let dtype = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "LightGlue assignment requires explicitly declared original Float32 weights"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let prefix = format!("match_assignment_layers.{layer}.");
    let mut roles = Roles::in_namespace(&source, &prefix, "final_projection.weight", dtype)?;
    let mut affine = |name, out| -> Result<Linear> {
        Ok(Linear::new(
            roles.take_parameter(&format!("{name}.weight"), &[out, dim])?,
            Some(roles.take_parameter(&format!("{name}.bias"), &[out])?),
            DataType::Float32,
        )?)
    };
    let assignment = MutualDescriptorAssignment {
        projection: affine("final_projection", dim)?,
        matchability: affine("matchability", 1)?,
        threshold,
    };
    ensure!(
        roles.source.is_empty(),
        "unused LightGlue tensor in {prefix}: {:?}; restore the original assignment weights",
        roles.source.keys().next()
    );
    let graph = assignment
        .build(options.graph_limits, masked)
        .context("build the LightGlue descriptor assignment with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "lightglue_assignment",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedLightGlueAssignment {
        graph: artifact.into_parts().0,
        weights,
        descriptor_dim: dim,
    })
}
