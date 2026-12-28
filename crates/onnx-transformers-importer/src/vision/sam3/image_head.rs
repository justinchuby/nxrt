use super::{ImageFamily, detr_decoder, detr_encoder, geometry, mask, pyramid, scoring};
use crate::{
    ComponentArtifact, ImportOptions, bind_component, encoder::clip_text::bind_sam3_prompt,
    encoder::sam3_lite_text::bind_lite_text_prompt, open_checkpoint_weights,
    resolver::checkpoint_identity, vision::vision_config,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::prompted_image_head::{
    GeometricPrompts, ImageTextAttention, PromptedImageHead,
};
use serde_json::Value;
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
/// `skip_features.{i}`. For a `Sam3VideoModel` checkpoint, uses its nested
/// detector configuration and original `detector_model.*` weights. This
/// graph does not prepare the image or prompts or run tracking.
pub fn import_sam3_image_head_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3ImageHead> {
    let bytes = vision_config(directory, options)?;
    let (bytes, prefix) = detector_config(bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = bind_head(&bytes, &source, prefix)?;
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

pub(super) fn parent_detector_config(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut root: Value = serde_json::from_slice(bytes).context("read SAM3 Video config")?;
    pyramid::check_config(&root, "sam3_video", "Sam3VideoModel")?;
    let detector = root["detector_config"].take();
    pyramid::check_config(&detector, "sam3", "Sam3Model")?;
    let mut detector = detector;
    detector
        .as_object_mut()
        .context("SAM3 Video detector_config must be an object")?
        .entry("model_type")
        .or_insert(Value::String("sam3".into()));
    serde_json::to_vec(&detector).context("resolve nested SAM3 Video detector config")
}

pub(crate) fn detector_config(bytes: Vec<u8>) -> Result<(Vec<u8>, &'static str)> {
    if checkpoint_identity(&bytes)?.model_type == "sam3_video" {
        Ok((parent_detector_config(&bytes)?, "detector_model."))
    } else {
        Ok((bytes, ""))
    }
}

pub struct ImportedSam3TextPromptedImage {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_shape: [usize; 3],
    /// Learned position table length; only fixed-position CLIP uses it as a limit.
    pub position_rows: usize,
    /// Maximum text length for fixed-position towers; `None` for interpolation.
    pub max_sequence_length: Option<usize>,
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
    let (bytes, prefix) = detector_config(bytes)?;
    let family = ImageFamily::read(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let component = bind_head(&bytes, &source, prefix)?;
    let pyramid = if prefix.is_empty() {
        pyramid::PyramidConfig::read(&bytes)?
    } else {
        pyramid::PyramidConfig::read_parent_detector(&bytes)?
    }
    .bind(&source)?;
    let clip;
    let lite;
    let (prompt, attention, projection_width, vocab_size, position_rows, max_sequence_length) =
        match family {
            ImageFamily::Standard => {
                clip = bind_sam3_prompt(&bytes, &source, prefix)?;
                (
                    (&clip.sequence, &clip.stack, &clip.projector),
                    ImageTextAttention::Causal,
                    clip.projection_width,
                    clip.vocab,
                    clip.positions,
                    Some(clip.positions),
                )
            }
            ImageFamily::LiteText => {
                lite = bind_lite_text_prompt(&bytes, &source)?;
                let projector = lite
                    .prompt_projection
                    .as_ref()
                    .context("SAM3 LiteText image requires the parent text projection")?;
                (
                    (&lite.sequence, &lite.stack, projector),
                    ImageTextAttention::Bidirectional(lite.mixers.as_ref()),
                    lite.projection_width,
                    lite.vocab,
                    lite.rows,
                    None,
                )
            }
        };
    ensure!(
        projection_width == component.encoder.width.get(),
        "SAM3 projected prompt width {} differs from DETR hidden width {}; restore matching text and detector weights",
        projection_width,
        component.encoder.width
    );
    let vision = (&pyramid.tower, pyramid.levels.as_slice(), pyramid.width);
    let geometry = if boxes {
        let config = geometry::read_geometry(&bytes)?;
        Some(GeometricPrompts {
            embedding: config.bind_embedding(&source, prefix)?,
            encoder: config.bind_encoder(&source, prefix)?,
        })
    } else {
        None
    };
    let graph = component
        .build_image(
            vision,
            prompt,
            attention,
            geometry.as_ref(),
            options.graph_limits,
        )
        .with_context(|| {
            format!(
                "compose {} image segmentation (box prompts: {boxes})",
                family.architecture()
            )
        })?;
    let name = if boxes {
        "sam3_text_and_box_prompted_image"
    } else {
        "sam3_text_prompted_image"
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
        position_rows,
        max_sequence_length,
        vocab_size,
        num_queries: component.decoder.queries.get(),
    })
}

fn bind_head(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    prefix: &str,
) -> Result<PromptedImageHead> {
    Ok(PromptedImageHead {
        encoder: detr_encoder::bind(bytes, source, prefix)?,
        decoder: detr_decoder::bind(bytes, source, prefix)?,
        scoring: scoring::bind(bytes, source, prefix)?,
        masks: mask::bind(bytes, source, prefix)?,
    })
}
