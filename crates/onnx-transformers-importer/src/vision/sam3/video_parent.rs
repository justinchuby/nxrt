use super::{
    ImportedSam3ImageHead, ImportedSam3TrackerMaskOverride, ImportedSam3TrackerVideoComponents,
    ImportedSam3Vision, Sam3TrackerSparsePrompts, Sam3VideoDetectionFilter, Sam3VideoFramePlanner,
    import_sam3_image_head_checkpoint, import_sam3_tracker_video_components,
    import_sam3_tracker_video_external_mask_checkpoint, import_sam3_video_detection_filter,
    import_sam3_video_detector_vision_checkpoint, import_sam3_video_frame_planner,
    import_sam3_video_frame_program,
};
use crate::{
    ImportOptions,
    encoder::clip_text::{ImportedSam3Prompt, import_sam3_prompt_checkpoint},
};
use anyhow::{Result, ensure};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_metadata::VisionPreprocessingProgram;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

/// Prepared streaming SAM3 Video components and host policies from one parent.
/// The caller chooses execution providers, tokenizes prompts, and owns state
/// placement and publication.
pub struct ImportedSam3VideoParent {
    pub frame_program: VisionPreprocessingProgram,
    pub prompt: ImportedSam3Prompt,
    pub detector_vision: ImportedSam3Vision,
    pub detector_head: ImportedSam3ImageHead,
    pub detection_filter: Sam3VideoDetectionFilter,
    pub tracker: ImportedSam3TrackerVideoComponents,
    pub external_mask: ImportedSam3TrackerMaskOverride,
    pub planner: Sam3VideoFramePlanner,
}

/// Import the streaming image, detector, and tracker stages together.
/// Keeps the detector and tracker neck bindings separate and does not execute
/// checkpoint code or create runtime sessions.
pub fn import_sam3_video_parent(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    capacity: NonZeroUsize,
    initial_prompts: Sam3TrackerSparsePrompts,
    initial_multimask: bool,
    options: ImportOptions,
) -> Result<ImportedSam3VideoParent> {
    let frame_program = import_sam3_video_frame_program(directory, options)?;
    let detection_filter = import_sam3_video_detection_filter(directory, options)?;
    let planner = import_sam3_video_frame_planner(directory, options)?;
    let prompt = import_sam3_prompt_checkpoint(directory, admission.clone(), options)?;
    let detector_head = import_sam3_image_head_checkpoint(directory, admission.clone(), options)?;
    ensure!(
        prompt.projection_width == detector_head.width,
        "SAM3 Video text projection width {} differs from detector head width {}; use detector and text weights from the same parent checkpoint",
        prompt.projection_width,
        detector_head.width
    );
    let detector_vision =
        import_sam3_video_detector_vision_checkpoint(directory, admission.clone(), options)?;
    let tracker = import_sam3_tracker_video_components(
        directory,
        admission.clone(),
        capacity,
        initial_prompts,
        initial_multimask,
        options,
    )?;
    ensure!(
        detector_vision.image_shape == tracker.vision.image_shape,
        "SAM3 Video detector and tracker expect different frame shapes ({:?} and {:?}); use matching vision geometry from one parent checkpoint",
        detector_vision.image_shape,
        tracker.vision.image_shape
    );
    let external_mask =
        import_sam3_tracker_video_external_mask_checkpoint(directory, admission, options)?;
    Ok(ImportedSam3VideoParent {
        frame_program,
        prompt,
        detector_vision,
        detector_head,
        detection_filter,
        tracker,
        external_mask,
        planner,
    })
}
