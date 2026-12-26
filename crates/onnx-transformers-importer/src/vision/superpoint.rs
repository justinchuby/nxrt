use super::{spatial_projection, vision_config};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::keypoint_descriptor::{DenseImageDescriptors, SparseImageDescriptors};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("superpoint").with_explicit_component("import_superpoint_checkpoint");

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    encoder_hidden_sizes: [usize; 4],
    decoder_hidden_size: usize,
    keypoint_decoder_dim: usize,
    descriptor_decoder_dim: usize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    nms_radius: Option<i64>,
    border_removal_distance: Option<i64>,
    keypoint_threshold: Option<f32>,
    max_keypoints: Option<i64>,
}

/// Import SuperPoint's dense maps before NMS and sparse descriptor sampling.
/// Feed Float32 NCHW `pixel_values` with three channels; the graph reads channel 0.
/// Each spatial axis must be at least eight pixels long.
pub fn import_superpoint_dense_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    import_maps(directory, admission, options, false)
}

/// Import sparse SuperPoint keypoints and descriptors for a single prepared image.
/// Returns relative `(x,y)` keypoints, scores, descriptors and an Int32 validity mask.
pub fn import_superpoint_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    import_maps(directory, admission, options, true)
}

fn import_maps(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    sparse: bool,
) -> Result<(Graph, Arc<WeightStore>)> {
    let bytes = vision_config(directory, options)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "superpoint",
        "SuperPoint dense import requires the original superpoint config"
    );
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read SuperPoint encoder and dense decoder geometry")?;
    ensure!(
        cfg.architectures.as_deref().is_none_or(|a| {
            a == ["SuperPointModel"] || a == ["SuperPointForKeypointDetection"]
        }),
        "SuperPoint dense import needs the original SuperPoint architecture"
    );
    ensure!(
        cfg.keypoint_decoder_dim == 65
            && cfg
                .encoder_hidden_sizes
                .into_iter()
                .chain([cfg.decoder_hidden_size, cfg.descriptor_decoder_dim])
                .all(|w| w > 0 && i64::try_from(w).is_ok()),
        "SuperPoint needs positive channel widths and 64 subpixel offsets plus one dustbin"
    );
    ensure!(
        declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?
            .is_none_or(|d| d == DataType::Float32),
        "SuperPoint dense maps require the original Float32 checkpoint; do not retype its tensors"
    );
    let radius = cfg.nms_radius.unwrap_or(4);
    let border = cfg.border_removal_distance.unwrap_or(4);
    let threshold = cfg.keypoint_threshold.unwrap_or(0.005);
    let cap = cfg.max_keypoints.unwrap_or(-1);
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let dense = bind_dense(cfg, &source)?;
    let (graph, name) = if sparse {
        let model = SparseImageDescriptors {
            dense,
            radius,
            border,
            threshold,
            max_points: (cap >= 0).then_some(cap),
        };
        (
            model
                .build(options.graph_limits)
                .context("build SuperPoint sparse keypoints and descriptors")?,
            "superpoint",
        )
    } else {
        (
            dense
                .build(options.graph_limits)
                .context("build the SuperPoint dense score and descriptor maps")?,
            "superpoint_dense",
        )
    };
    let (artifact, weights) = bind_component(
        name,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}

fn bind_dense(cfg: Config, source: &AdmittedSafeTensors) -> Result<DenseImageDescriptors> {
    let mut roles = Roles::new(
        source,
        "encoder.conv_blocks.0.conv_a.weight",
        Some(DataType::Float32),
    )?;
    let mut stages = Vec::new();
    let mut channels = 1;
    for (i, width) in cfg.encoder_hidden_sizes.into_iter().enumerate() {
        let prefix = format!("encoder.conv_blocks.{i}");
        stages.push([
            spatial_projection(
                &mut roles,
                &format!("{prefix}.conv_a"),
                [width, channels, 3, 3],
                1,
                1,
                1,
            )?,
            spatial_projection(
                &mut roles,
                &format!("{prefix}.conv_b"),
                [width, width, 3, 3],
                1,
                1,
                1,
            )?,
        ]);
        channels = width;
    }
    let mut head = |prefix, width| {
        let inner = cfg.decoder_hidden_size;
        Ok::<_, anyhow::Error>([
            spatial_projection(
                &mut roles,
                &format!("{prefix}_a"),
                [inner, channels, 3, 3],
                1,
                1,
                1,
            )?,
            spatial_projection(
                &mut roles,
                &format!("{prefix}_b"),
                [width, inner, 1, 1],
                1,
                0,
                1,
            )?,
        ])
    };
    let scores = head("keypoint_decoder.conv_score", cfg.keypoint_decoder_dim)?;
    let descriptors = head(
        "descriptor_decoder.conv_descriptor",
        cfg.descriptor_decoder_dim,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected SuperPoint tensor {:?}; restore the original encoder, score and descriptor tensors",
        roles.source.keys().next()
    );
    Ok(DenseImageDescriptors {
        stages,
        scores,
        descriptors,
        tensors: roles.bindings,
    })
}
