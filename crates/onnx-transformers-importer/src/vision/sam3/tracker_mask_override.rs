use super::{
    tracker_memory::{memory_namespace, tracker_video_config},
    tracker_prompts::read_prompt_config_for,
};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{builder::Parameter, models::spatial_mask_override};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub struct ImportedSam3TrackerMaskOverride {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
}

/// Prepare an external Float32 binary `input_masks` tensor `[batch, 1, H, W]`
/// as the video prediction. Outputs include low- and high-resolution logits,
/// unit IoUs, object scores from mask presence, and the learned downsampled
/// `pointer_mask_input`. This graph does not run the pointer decoder.
pub fn import_sam3_tracker_video_mask_override_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerMaskOverride> {
    let bytes = tracker_video_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (side, logits_side, downsample) = bind_mask_override(&bytes, &source)?;
    let graph = spatial_mask_override::build(side, logits_side, &downsample, options.graph_limits)
        .context("build SAM3 Tracker Video external mask override preparation")?;
    let (artifact, weights) = bind_component(
        "sam3_tracker_video_mask_override",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerMaskOverride {
        graph: artifact.into_parts().0,
        weights,
    })
}

pub(super) fn bind_mask_override(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
) -> Result<(NonZeroUsize, NonZeroUsize, [Parameter; 2])> {
    let prompt = read_prompt_config_for(bytes, true)?;
    let (image, patch, _) = prompt.geometry()?;
    let side = NonZeroUsize::new(image).filter(|side| side.get() >= 4)
        .context("Tracker Video external mask override requires an image side of at least four for learned pointer downsampling")?;
    let logits_side = image
        .checked_mul(4)
        .and_then(|n| NonZeroUsize::new(n / patch))
        .context("Tracker Video mask override cannot represent the configured prompt mask side")?;
    let namespace = memory_namespace(source, "mask_downsample")?;
    let mut roles = Roles::in_namespace(source, &namespace, "weight", Some(DataType::Float32))?;
    let downsample = [
        roles.take_parameter("weight", &[1, 1, 4, 4])?,
        roles.take_parameter("bias", &[1])?,
    ];
    Ok((side, logits_side, downsample))
}
