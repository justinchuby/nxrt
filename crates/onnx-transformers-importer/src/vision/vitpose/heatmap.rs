use super::{WEIGHT, read_config};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::label_rows,
    open_checkpoint_weights,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::pose_heatmap::BilinearHeatmap;
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
pub(super) struct HeadConfig {
    scale_factor: Option<NonZeroUsize>,
    use_simple_decoder: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
}

pub struct ImportedVitPoseHeatmaps {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_shape: [usize; 3],
    pub feature_stage: usize,
}

/// Import a dense Float32 ViTPose pose-estimation checkpoint using the simple decoder.
/// Feed prepared NCHW `pixel_values`. Output `heatmaps` is NCHW with one channel
/// per keypoint, before flip ensembling and coordinate postprocessing.
pub fn import_vitpose_heatmaps_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedVitPoseHeatmaps> {
    let (backbone, namespace, head) = read_config(directory, options)?;
    ensure!(
        namespace == "backbone.",
        "ViTPose heatmaps require a vitpose pose-estimation checkpoint with a head, not a standalone backbone"
    );
    ensure!(
        head.use_simple_decoder.unwrap_or(true),
        "ViTPose classic decoder is unsupported by the heatmap importer; supply a checkpoint with use_simple_decoder=true"
    );
    let joints = label_rows(
        "ViTPose",
        head.num_labels,
        head.id2label.as_ref(),
        head.label2id.as_ref(),
    )?;
    let scale = head.scale_factor.unwrap_or(NonZeroUsize::new(4).unwrap());
    let image = backbone.image_geometry()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let dtype = Some(DataType::Float32);
    let roles = Roles::in_namespace(&source, namespace, WEIGHT, dtype)?;
    let mut encoder = backbone.bind_dense_encoder(&image, roles)?;
    let feature_stage = *encoder
        .taps
        .last()
        .context("ViTPose heatmaps require a selected feature stage")?;
    encoder.taps = vec![feature_stage];
    let mut roles = Roles::in_namespace(&source, "head.", "conv.weight", dtype)?;
    let head = BilinearHeatmap {
        scale,
        weight: roles.take_parameter("conv.weight", &[joints, image.hidden, 3, 3])?,
        bias: roles.take_parameter("conv.bias", &[joints])?,
    };
    let graph = head
        .build(&encoder, options.graph_limits)
        .context("build the ViTPose simple heatmap decoder")?;
    let (artifact, weights) = bind_component(
        "vitpose_heatmaps",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedVitPoseHeatmaps {
        graph: artifact.into_parts().0,
        weights,
        image_shape: image.shape,
        feature_stage,
    })
}
