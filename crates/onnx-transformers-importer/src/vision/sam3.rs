use super::{Size, vision_config};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::tiled_patch_stem::TiledPatchStem;
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const VIT: FamilyRegistration = FamilyRegistration::new("sam3_vit_model")
    .with_explicit_component("import_sam3_vit_patch_stem_checkpoint");

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    image_size: Option<Size>,
    pretrain_image_size: Option<NonZeroUsize>,
    patch_size: Option<NonZeroUsize>,
    num_channels: Option<NonZeroUsize>,
    hidden_size: Option<NonZeroUsize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedSam3VitPatchStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_shape: [usize; 3],
    pub patch_grid: [usize; 2],
}

/// Import patch embeddings and tiled learned positions from an original
/// standalone Float32 SAM3 ViT checkpoint. Feed prepared NCHW `pixel_values`
/// at the reported image shape. This graph does not run attention or an FPN.
pub fn import_sam3_vit_patch_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3VitPatchStem> {
    let bytes = vision_config(directory, options)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "sam3_vit_model",
        "SAM3 ViT patch stem requires a standalone sam3_vit_model checkpoint"
    );
    let c: Config =
        serde_json::from_slice(&bytes).context("read original SAM3 ViT patch geometry")?;
    ensure!(
        c.architectures
            .as_deref()
            .is_none_or(|a| matches!(a, [name] if name == "Sam3ViTModel")),
        "SAM3 ViT patch stem rejects architectures={:?}; supply Sam3ViTModel weights",
        c.architectures
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|d| d == DataType::Float32),
        "SAM3 ViT patch stem does not support {dtype:?}; supply original Float32 weights"
    );
    let [h, w] = match c.image_size.unwrap_or(Size::Scalar(1008)) {
        Size::Scalar(n) => [n; 2],
        Size::Pair(hw) => hw,
    };
    let patch = c.patch_size.unwrap_or(NonZeroUsize::new(14).unwrap());
    let channels = c.num_channels.map_or(3, NonZeroUsize::get);
    let hidden = c.hidden_size.map_or(1024, NonZeroUsize::get);
    let p = patch.get();
    let pretrain = c.pretrain_image_size.map_or(336, NonZeroUsize::get);
    let side = NonZeroUsize::new(pretrain / p).with_context(|| {
        format!("SAM3 ViT pretrain_image_size={pretrain} must accommodate patch_size={p}")
    })?;
    let position_rows = side
        .get()
        .checked_mul(side.get())
        .context("SAM3 ViT learned position grid is too large")?;
    let patch_grid = [h / p, w / p];
    ensure!(
        patch_grid.into_iter().all(|n| n > 0)
            && [h, w, p, channels, hidden, position_rows]
                .into_iter()
                .all(|n| i64::try_from(n).is_ok()),
        "SAM3 ViT image {h}x{w}, patch {p}, and channel widths must yield a positive Int64 patch grid"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::in_namespace(
        &source,
        "embeddings.",
        "patch_embeddings.projection.weight",
        Some(DataType::Float32),
    )?;
    let image_shape = [channels, h, w];
    let builder = TiledPatchStem {
        image: image_shape,
        patch,
        position_side: side,
        weight: roles.take_parameter(
            "patch_embeddings.projection.weight",
            &[hidden, channels, p, p],
        )?,
        positions: roles.take_parameter("position_embeddings", &[1, position_rows, hidden])?,
    };
    if let Some(role) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected SAM3 ViT embedding tensor {role:?}; restore the original bias-free patch stem and position table"
        );
    }
    let graph = builder
        .build(options.graph_limits)
        .context("build SAM3 ViT tiled patch embeddings")?;
    let (artifact, weights) = bind_component(
        "sam3_vit_patch_stem",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3VitPatchStem {
        graph: artifact.into_parts().0,
        weights,
        image_shape,
        patch_grid,
    })
}
