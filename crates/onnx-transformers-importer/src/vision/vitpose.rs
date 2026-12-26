use super::{Size, vision_config};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::offset_patch_stem::{OffsetPatchGrid, OffsetPatchStem};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

mod backbone;
mod heatmap;
pub use backbone::{ImportedVitPoseBackbone, import_vitpose_backbone_checkpoint};
pub use heatmap::{ImportedVitPoseHeatmaps, import_vitpose_heatmaps_checkpoint};

pub(crate) const POSE: FamilyRegistration = FamilyRegistration::new("vitpose")
    .with_explicit_component("import_vitpose_heatmaps_checkpoint");
pub(crate) const BACKBONE: FamilyRegistration = FamilyRegistration::new("vitpose_backbone")
    .with_explicit_component("import_vitpose_backbone_checkpoint");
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
    #[serde(flatten)]
    head: heatmap::HeadConfig,
}

#[derive(Deserialize)]
struct BackboneConfig {
    model_type: Option<String>,
    image_size: Option<Size>,
    patch_size: Option<Size>,
    num_channels: Option<usize>,
    hidden_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    mlp_ratio: Option<usize>,
    num_experts: Option<usize>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    qkv_bias: Option<bool>,
    #[serde(alias = "_out_features")]
    out_features: Option<Vec<String>>,
    #[serde(alias = "_out_indices")]
    out_indices: Option<Vec<i64>>,
    stage_names: Option<Vec<String>>,
}

struct ImageGeometry {
    shape: [usize; 3],
    patch: [usize; 2],
    hidden: usize,
    grid: OffsetPatchGrid,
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
    let (backbone, namespace) = read_backbone_config(directory, options)?;
    let image = backbone.image_geometry()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::in_namespace(&source, namespace, WEIGHT, Some(DataType::Float32))?;
    let stem = image.bind(&mut roles)?;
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
        image_shape: image.shape,
        patch_grid: image.grid.grid_shape(),
    })
}

fn read_backbone_config(
    directory: &Path,
    options: ImportOptions,
) -> Result<(BackboneConfig, &'static str)> {
    let (backbone, namespace, _) = read_config(directory, options)?;
    Ok((backbone, namespace))
}

fn read_config(
    directory: &Path,
    options: ImportOptions,
) -> Result<(BackboneConfig, &'static str, heatmap::HeadConfig)> {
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
    Ok((backbone, namespace, cfg.head))
}

impl BackboneConfig {
    fn image_geometry(&self) -> Result<ImageGeometry> {
        let pair = |n: Option<&Size>, default| match n {
            None => default,
            Some(Size::Scalar(n)) => [*n; 2],
            Some(Size::Pair(pair)) => *pair,
        };
        let [h, w] = pair(self.image_size.as_ref(), [256, 192]);
        let patch = pair(self.patch_size.as_ref(), [16, 16]);
        let shape = [self.num_channels.unwrap_or(3), h, w];
        let hidden = self.hidden_size.unwrap_or(768);
        ensure!(
            hidden > 0 && i64::try_from(hidden).is_ok(),
            "ViTPose hidden_size={hidden} must be a positive ONNX Int64 dimension"
        );
        let grid = OffsetPatchGrid::new(shape,patch,2)
            .with_context(|| format!("ViTPose image {shape:?} and patch {patch:?} must support the source two-pixel padding"))?;
        Ok(ImageGeometry {
            shape,
            patch,
            hidden,
            grid,
        })
    }
}

impl ImageGeometry {
    fn bind(&self, roles: &mut Roles<'_>) -> Result<OffsetPatchStem> {
        let [channels, _, _] = self.shape;
        let [ph, pw] = self.patch;
        let hidden = self.hidden;
        Ok(OffsetPatchStem {
            grid: self.grid,
            weight: roles.take_parameter(WEIGHT, &[hidden, channels, ph, pw])?,
            bias: roles.take_parameter("embeddings.patch_embeddings.projection.bias", &[hidden])?,
            positions: roles.take_parameter(
                "embeddings.position_embeddings",
                &[1, self.grid.position_rows(), hidden],
            )?,
        })
    }
}
