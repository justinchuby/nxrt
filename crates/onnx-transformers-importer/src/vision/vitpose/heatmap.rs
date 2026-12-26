use super::{WEIGHT, read_config};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::label_rows,
    open_checkpoint_weights,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::pose_heatmap::{
    HeatmapDecoder, HeatmapUpsampling, TransposedHeatmapStage,
};
use serde::Deserialize;
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct HeadConfig {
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
    /// If present, feed one Int64 `dataset_index` per image.
    pub dataset_experts: Option<usize>,
}

/// Import a Float32 ViTPose pose-estimation checkpoint with its original decoder.
/// Feed prepared NCHW `pixel_values`. Output `heatmaps` is NCHW with one channel
/// per keypoint, before flip ensembling and coordinate postprocessing.
pub fn import_vitpose_heatmaps_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedVitPoseHeatmaps> {
    let (backbone, namespace, bytes) = read_config(directory, options)?;
    ensure!(
        namespace == "backbone.",
        "ViTPose heatmaps require a vitpose pose-estimation checkpoint with a head, not a standalone backbone"
    );
    let head: HeadConfig = serde_json::from_slice(&bytes)
        .context("read the original ViTPose pose-estimation head config")?;
    let joints = label_rows(
        "ViTPose",
        head.num_labels,
        head.id2label.as_ref(),
        head.label2id.as_ref(),
    )?;
    let image = backbone.image_geometry()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let dtype = Some(DataType::Float32);
    let roles = Roles::in_namespace(&source, namespace, WEIGHT, dtype)?;
    let mut encoder = backbone.bind_encoder(&image, roles)?;
    let feature_stage = *encoder
        .taps
        .last()
        .context("ViTPose heatmaps require a selected feature stage")?;
    encoder.taps = vec![feature_stage];
    let mut roles = Roles::in_namespace(&source, "head.", "conv.weight", dtype)?;
    let (upsampling, channels, kernel) = if head.use_simple_decoder.unwrap_or(true) {
        let scale = head.scale_factor.unwrap_or(NonZeroUsize::new(4).unwrap());
        (HeatmapUpsampling::Bilinear(scale), image.hidden, 3)
    } else {
        // The source classic head fixes both transposed layers at 256 output channels.
        let channels = 256;
        let stages = [
            bind_transposed_stage(&mut roles, 1, image.hidden, channels)?,
            bind_transposed_stage(&mut roles, 2, channels, channels)?,
        ];
        (HeatmapUpsampling::Transposed(Box::new(stages)), channels, 1)
    };
    let head = HeatmapDecoder {
        upsampling,
        weight: roles.take_parameter("conv.weight", &[joints, channels, kernel, kernel])?,
        bias: roles.take_parameter("conv.bias", &[joints])?,
    };
    if let Some(role) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected ViTPose head tensor {role:?}; restore the weights matching use_simple_decoder"
        );
    }
    let graph = head
        .build(&encoder, options.graph_limits)
        .context("build the ViTPose heatmap decoder")?;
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
        dataset_experts: encoder.dataset_experts(),
    })
}

fn bind_transposed_stage(
    roles: &mut Roles<'_>,
    stage: usize,
    input: usize,
    output: usize,
) -> Result<TransposedHeatmapStage> {
    let norm = format!("batchnorm{stage}");
    let counter = format!("{norm}.num_batches_tracked");
    if let Some(tensor) = roles.source.remove(counter.as_str()) {
        ensure!(
            tensor.dtype == DataType::Int64 && tensor.shape.is_empty(),
            "ViTPose head.{counter} must be an original Int64 scalar; restore the BatchNorm counter"
        );
    }
    Ok(TransposedHeatmapStage {
        weight: roles.take_parameter(&format!("deconv{stage}.weight"), &[input, output, 4, 4])?,
        norm: [
            roles.take_parameter(&format!("{norm}.weight"), &[output])?,
            roles.take_parameter(&format!("{norm}.bias"), &[output])?,
            roles.take_parameter(&format!("{norm}.running_mean"), &[output])?,
            roles.take_parameter(&format!("{norm}.running_var"), &[output])?,
        ],
    })
}
