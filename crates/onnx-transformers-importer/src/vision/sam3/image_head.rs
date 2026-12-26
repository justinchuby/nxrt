use super::{detr_decoder, detr_encoder, mask, scoring};
use crate::{
    ComponentArtifact, ImportOptions, bind_component, open_checkpoint_weights,
    resolver::checkpoint_identity, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::prompted_image_head::PromptedImageHead;
use std::{path::Path, sync::Arc};

pub struct ImportedSam3ImageHead {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub width: usize,
    pub num_queries: usize,
    pub skip_levels: usize,
}

/// Import the full SAM3 detector and mask head over prepared prompts and
/// NCHW pyramid maps. Supply the coarsest retained detector map as
/// `vision_features`, its `vision_positions`, and successively finer
/// `skip_features.{i}`. This graph does not prepare the image or prompts.
pub fn import_sam3_image_head_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3ImageHead> {
    let bytes = vision_config(directory, options)?;
    ensure!(
        checkpoint_identity(&bytes)?.model_type == "sam3",
        "SAM3 image head requires a full built-in Sam3Model checkpoint"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = PromptedImageHead {
        encoder: detr_encoder::bind(&bytes, &source)?,
        decoder: detr_decoder::bind(&bytes, &source)?,
        scoring: scoring::bind(&bytes, &source)?,
        masks: mask::bind(&bytes, &source)?,
    };
    let graph = component
        .build(options.graph_limits)
        .context("compose the SAM3 detector and mask head")?;
    let (artifact, weights) = bind_component(
        "sam3_image_head",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3ImageHead {
        graph: artifact.into_parts().0,
        weights,
        width: component.encoder.width.get(),
        num_queries: component.decoder.queries.get(),
        skip_levels: component.masks.stages.len(),
    })
}
