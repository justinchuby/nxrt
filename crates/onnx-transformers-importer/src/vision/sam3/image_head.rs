use super::{detr_decoder, detr_encoder, geometry, mask, pyramid, scoring};
use crate::{
    ComponentArtifact, ImportOptions, bind_component, encoder::clip_text::bind_sam3_prompt,
    open_checkpoint_weights, resolver::checkpoint_identity, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::prompted_image_head::{GeometricPrompts, PromptedImageHead};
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
    let component = bind_head(&bytes, &source)?;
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

pub struct ImportedSam3TextPromptedImage {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_shape: [usize; 3],
    pub max_sequence_length: usize,
    pub vocab_size: usize,
    pub num_queries: usize,
}

/// Import SAM3 image segmentation with text prompts. Supply normalized
/// NCHW `pixel_values`, Int64 `input_ids`, and binary Int64 `attention_mask`.
/// All inputs share the same batch size. Box prompts are not part of this graph.
pub fn import_sam3_text_prompted_image_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TextPromptedImage> {
    import_image(directory, admission, options, false)
}

/// Import SAM3 image segmentation with text and box prompts. In addition
/// to pixels and tokens, supply nonempty normalized `input_boxes` in
/// center-size format and Int64 `input_boxes_labels`: 0 for negative,
/// 1 for positive, and -10 for right padding. All inputs share the batch.
pub fn import_sam3_text_and_box_prompted_image_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TextPromptedImage> {
    import_image(directory, admission, options, true)
}

fn import_image(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    boxes: bool,
) -> Result<ImportedSam3TextPromptedImage> {
    let bytes = vision_config(directory, options)?;
    ensure!(
        checkpoint_identity(&bytes)?.model_type == "sam3",
        "SAM3 text-prompted images require a full built-in Sam3Model checkpoint"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = bind_head(&bytes, &source)?;
    let pyramid = pyramid::PyramidConfig::read(&bytes)?.bind(&source)?;
    let text = bind_sam3_prompt(&bytes, &source)?;
    ensure!(
        text.projection_width == component.encoder.width.get(),
        "SAM3 projected prompt width {} differs from DETR hidden width {}; restore matching text and detector weights",
        text.projection_width,
        component.encoder.width
    );
    let vision = (&pyramid.tower, pyramid.levels.as_slice(), pyramid.width);
    let prompt = (&text.sequence, &text.stack, &text.projector);
    let (graph, name) = if boxes {
        let config = geometry::read_geometry(&bytes)?;
        let geometry = GeometricPrompts {
            embedding: config.bind_embedding(&source)?,
            encoder: config.bind_encoder(&source)?,
        };
        (
            component
                .build_text_and_box_prompted(vision, prompt, &geometry, options.graph_limits)
                .context("compose SAM3 image segmentation with text and box prompts")?,
            "sam3_text_and_box_prompted_image",
        )
    } else {
        (
            component
                .build_text_prompted(vision, prompt, options.graph_limits)
                .context("compose SAM3 image segmentation with text prompts")?,
            "sam3_text_prompted_image",
        )
    };
    let (artifact, weights) = bind_component(
        name,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TextPromptedImage {
        graph: artifact.into_parts().0,
        weights,
        image_shape: pyramid.tower.stem.image,
        max_sequence_length: text.positions,
        vocab_size: text.vocab,
        num_queries: component.decoder.queries.get(),
    })
}

fn bind_head(bytes: &[u8], source: &AdmittedSafeTensors) -> Result<PromptedImageHead> {
    Ok(PromptedImageHead {
        encoder: detr_encoder::bind(bytes, source)?,
        decoder: detr_decoder::bind(bytes, source)?,
        scoring: scoring::bind(bytes, source)?,
        masks: mask::bind(bytes, source)?,
    })
}
