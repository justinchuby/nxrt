use super::{Size, vision_config};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::offset_patch_stem::{OffsetPatchGrid, OffsetPatchStem};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

pub(crate) const POSE: FamilyRegistration = FamilyRegistration::new("vitpose")
    .with_explicit_component("import_vitpose_patch_stem_checkpoint");
pub(crate) const BACKBONE: FamilyRegistration = FamilyRegistration::new("vitpose_backbone")
    .with_explicit_component("import_vitpose_patch_stem_checkpoint");
const WEIGHT: &str = "embeddings.patch_embeddings.projection.weight";

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    backbone_config: Option<BackboneConfig>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(flatten)]
    standalone: BackboneConfig,
}

#[derive(Deserialize)]
struct BackboneConfig {
    model_type: Option<String>,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    num_channels: Option<usize>,
    hidden_size: Option<usize>,
}

pub struct ImportedVitPosePatchStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_shape: [usize; 3],
    pub patch_grid: [usize; 2],
}

/// Import ViTPose's positioned patch embeddings from an original Float32 checkpoint.
/// Feed prepared NCHW `pixel_values` at `image_shape`; output rows are raster ordered.
pub fn import_vitpose_patch_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedVitPosePatchStem> {
    let bytes = vision_config(directory, options)?;
    resolver::checkpoint_identity(&bytes)?;
    let cfg: Config =
        serde_json::from_slice(&bytes).context("read original ViTPose config.json")?;
    let (backbone, namespace, architecture) = match cfg.model_type.as_str() {
        "vitpose_backbone" => (cfg.standalone, "", "VitPoseBackbone"),
        "vitpose" => (
            cfg.backbone_config
                .context("ViTPose pose checkpoint needs its original backbone_config")?,
            "backbone.",
            "VitPoseForPoseEstimation",
        ),
        other => anyhow::bail!(
            "ViTPose patch import rejects model_type={other:?}; supply a vitpose or vitpose_backbone checkpoint"
        ),
    };
    ensure!(
        cfg.architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == architecture))
            && backbone
                .model_type
                .as_deref()
                .is_none_or(|m| m == "vitpose_backbone"),
        "ViTPose patch import needs architecture {architecture} and an original VitPoseBackbone config"
    );
    let dtype = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|d| d == DataType::Float32),
        "ViTPose patch import does not support {dtype:?}; supply original Float32 weights"
    );
    let pair = |n| match n {
        Size::Scalar(n) => [n; 2],
        Size::Pair(pair) => pair,
    };
    let [h, w] = pair(backbone.image_size.unwrap_or(Size::Pair([256, 192])));
    let patch = pair(backbone.patch_size.unwrap_or(Size::Pair([16, 16])));
    let image_shape = [backbone.num_channels.unwrap_or(3), h, w];
    let grid = OffsetPatchGrid::new(image_shape,patch,2)
        .with_context(|| format!("ViTPose image {image_shape:?} and patch {patch:?} must support the source two-pixel padding"))?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let stem = bind_stem(
        &source,
        namespace,
        image_shape[0],
        patch,
        backbone.hidden_size.unwrap_or(768),
        grid,
    )?;
    let graph = stem
        .build(options.graph_limits)
        .context("build the ViTPose patch and two positional additions")?;
    let (artifact, weights) = bind_component(
        "vitpose_patch_stem",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedVitPosePatchStem {
        graph: artifact.into_parts().0,
        weights,
        image_shape,
        patch_grid: grid.grid_shape(),
    })
}

fn bind_stem(
    source: &AdmittedSafeTensors,
    namespace: &str,
    channels: usize,
    [ph, pw]: [usize; 2],
    hidden: usize,
    grid: OffsetPatchGrid,
) -> Result<OffsetPatchStem> {
    let mut roles = Roles::in_namespace(source, namespace, WEIGHT, Some(DataType::Float32))?;
    Ok(OffsetPatchStem {
        grid,
        weight: roles.take_parameter(WEIGHT, &[hidden, channels, ph, pw])?,
        bias: roles.take_parameter("embeddings.patch_embeddings.projection.bias", &[hidden])?,
        positions: roles.take_parameter(
            "embeddings.position_embeddings",
            &[1, grid.position_rows(), hidden],
        )?,
    })
}
