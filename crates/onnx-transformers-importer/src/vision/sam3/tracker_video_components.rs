use super::{
    ImportedSam3TrackerFrameBank, ImportedSam3TrackerMaskDecoder, ImportedSam3TrackerMaskOverride,
    ImportedSam3TrackerMemoryAttention, ImportedSam3TrackerMemoryEncoder,
    ImportedSam3TrackerPointerStage, ImportedSam3Vision, Sam3TrackerFrameSelector,
    Sam3TrackerSparsePrompts, import_sam3_tracker_frame_reader_checkpoint,
    import_sam3_tracker_frame_readout_checkpoint, import_sam3_tracker_frame_selector,
    import_sam3_tracker_frame_writer_checkpoint, import_sam3_tracker_memory_entry_checkpoint,
    import_sam3_tracker_pointer_packing_checkpoint,
    import_sam3_tracker_video_initial_masks_checkpoint,
    import_sam3_tracker_video_mask_feedback_checkpoint,
    import_sam3_tracker_video_mask_override_checkpoint, import_sam3_tracker_video_masks_checkpoint,
    import_sam3_tracker_video_override_pointer_gate_checkpoint,
    import_sam3_tracker_video_vision_checkpoint, tracker_memory_attention::import_attention_pair,
};
use crate::ImportOptions;
use anyhow::{Result, ensure};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

/// Graphs and weights for sparse initialization and unprompted tracking.
/// The caller chooses execution providers, initializes the frame bank and
/// publishes state. Mask corrections and overrides are separate imports.
pub struct ImportedSam3TrackerVideoComponents {
    pub vision: ImportedSam3Vision,
    pub initial_masks: ImportedSam3TrackerMaskDecoder,
    pub propagation_masks: ImportedSam3TrackerMaskDecoder,
    pub readout: ImportedSam3TrackerPointerStage,
    pub point_memory: ImportedSam3TrackerMemoryEncoder,
    pub predicted_memory: ImportedSam3TrackerMemoryEncoder,
    /// Propagation with one or more selected pointer rows.
    pub attention: ImportedSam3TrackerMemoryAttention,
    /// Propagation when frame selection returns no pointer rows.
    pub attention_without_pointers: ImportedSam3TrackerMemoryAttention,
    pub pointer_packing: ImportedSam3TrackerPointerStage,
    pub reader: ImportedSam3TrackerFrameBank,
    pub writer: ImportedSam3TrackerFrameBank,
    pub selector: Sam3TrackerFrameSelector,
}

/// Optional stages for initializing a video track from an external mask.
/// Reuse `ImportedSam3TrackerVideoComponents::readout` to project the pointer
/// decoder's selected token before applying `pointer_gate`.
pub struct ImportedSam3TrackerVideoExternalMaskComponents {
    pub prepare: ImportedSam3TrackerMaskOverride,
    pub pointer_decoder: ImportedSam3TrackerMaskDecoder,
    pub pointer_gate: ImportedSam3TrackerPointerStage,
}

/// Import the external mask preparation, mask-only multimask decoder, and
/// pointer gate from one Tracker Video checkpoint.
pub fn import_sam3_tracker_video_external_mask_components(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerVideoExternalMaskComponents> {
    let prepare =
        import_sam3_tracker_video_mask_override_checkpoint(directory, admission.clone(), options)?;
    let pointer_decoder = import_sam3_tracker_video_mask_feedback_checkpoint(
        directory,
        admission.clone(),
        None,
        true,
        options,
    )?;
    let pointer_gate =
        import_sam3_tracker_video_override_pointer_gate_checkpoint(directory, admission, options)?;
    ensure!(
        pointer_decoder.width == pointer_gate.pointer_width,
        "SAM3 Tracker Video external-mask decoder and pointer gate widths disagree; use the original matching tracker decoder and pointer configs"
    );
    Ok(ImportedSam3TrackerVideoExternalMaskComponents {
        prepare,
        pointer_decoder,
        pointer_gate,
    })
}

/// Import compatible tracker stages from one local video checkpoint.
/// Select the attention graph according to whether frame selection returns pointers.
pub fn import_sam3_tracker_video_components(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    capacity: NonZeroUsize,
    initial_prompts: Sam3TrackerSparsePrompts,
    initial_multimask: bool,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerVideoComponents> {
    let selector = import_sam3_tracker_frame_selector(directory, options)?;
    let vision =
        import_sam3_tracker_video_vision_checkpoint(directory, admission.clone(), options)?;
    let initial_masks = import_sam3_tracker_video_initial_masks_checkpoint(
        directory,
        admission.clone(),
        initial_prompts,
        initial_multimask,
        options,
    )?;
    let propagation_masks = import_sam3_tracker_video_masks_checkpoint(
        directory,
        admission.clone(),
        None,
        false,
        options,
    )?;
    let readout =
        import_sam3_tracker_frame_readout_checkpoint(directory, admission.clone(), options)?;
    let point_memory =
        import_sam3_tracker_memory_entry_checkpoint(directory, admission.clone(), true, options)?;
    let predicted_memory =
        import_sam3_tracker_memory_entry_checkpoint(directory, admission.clone(), false, options)?;
    let [attention, attention_without_pointers] =
        import_attention_pair(directory, admission.clone(), options)?;
    let pointer_packing =
        import_sam3_tracker_pointer_packing_checkpoint(directory, admission.clone(), options)?;
    ensure!(
        attention.grid == predicted_memory.grid
            && attention.memory_width == predicted_memory.width
            && attention.memory_width == pointer_packing.pointer_width
            && attention.width == propagation_masks.width
            && attention.width == readout.pointer_width,
        "SAM3 Tracker Video memory and mask graph geometry disagree; use the original matching vision, attention, memory encoder, and decoder configs"
    );
    let reader =
        import_sam3_tracker_frame_reader_checkpoint(directory, admission, capacity, options)?;
    let writer = import_sam3_tracker_frame_writer_checkpoint(directory, capacity, options)?;
    Ok(ImportedSam3TrackerVideoComponents {
        vision,
        initial_masks,
        propagation_masks,
        readout,
        point_memory,
        predicted_memory,
        attention,
        attention_without_pointers,
        pointer_packing,
        reader,
        writer,
        selector,
    })
}
