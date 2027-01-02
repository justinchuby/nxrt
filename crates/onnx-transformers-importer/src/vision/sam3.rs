use super::{Size, vision_config};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::tiled_patch_stem::TiledPatchStem;
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

mod detr_decoder;
mod detr_encoder;
pub use detr_decoder::{ImportedSam3DetrDecoder, import_sam3_detr_decoder_checkpoint};
mod geometry;
mod image_head;
pub(crate) use image_head::detector_config;
pub use image_head::{
    ImportedSam3ImageHead, ImportedSam3TextPromptedImage, import_sam3_image_head_checkpoint,
    import_sam3_text_and_box_prompted_image_checkpoint, import_sam3_text_prompted_image_checkpoint,
};
mod mask;
pub use detr_encoder::{ImportedSam3DetrEncoder, import_sam3_detr_encoder_checkpoint};
pub use mask::{ImportedSam3MaskDecoder, import_sam3_mask_decoder_checkpoint};
mod pyramid;
mod scoring;
pub use geometry::{
    ImportedSam3BoxEmbedding, ImportedSam3GeometryEncoder, import_sam3_box_embedding_checkpoint,
    import_sam3_geometry_encoder_checkpoint,
};
pub use scoring::{ImportedSam3QueryScoring, import_sam3_query_scoring_checkpoint};
mod tower;
mod tracker_decoder;
mod tracker_frame_bank;
mod tracker_frame_selection;
mod tracker_mask_override;
mod tracker_memory;
mod tracker_memory_attention;
mod tracker_pointers;
mod tracker_video_components;
pub use tracker_video_components::{
    ImportedSam3TrackerVideoComponents, ImportedSam3TrackerVideoExternalMaskComponents,
    import_sam3_tracker_video_components, import_sam3_tracker_video_external_mask_components,
};
mod video_association;
mod video_detections;
mod video_frame_plan;
mod video_mask_cleanup;
mod video_preprocessing;
pub use video_frame_plan::{
    Sam3VideoFrame, Sam3VideoFrameObservation, Sam3VideoFramePlan, Sam3VideoFramePlanner,
    Sam3VideoFrameState, Sam3VideoMemoryBatch, Sam3VideoPreparedUpdate, Sam3VideoTrackPrediction,
    import_sam3_video_frame_planner,
};
pub use video_preprocessing::import_sam3_video_frame_program;
mod video_parent;
pub use video_parent::{ImportedSam3VideoParent, import_sam3_video_parent};
mod video_results;
pub use video_results::{Sam3VideoObjectResult, Sam3VideoObjectScore, finish_sam3_video_results};
mod video_lifecycle;
mod video_memory_masks;
pub use video_memory_masks::prepare_sam3_video_memory_masks;
mod video_occlusion;
pub use video_occlusion::{
    Sam3VideoOcclusionPolicy, Sam3VideoOcclusionUpdate, import_sam3_video_occlusion_policy,
};
mod video_update;
pub use tracker_frame_bank::{
    ImportedSam3TrackerFrameBank, import_sam3_tracker_frame_bank_checkpoint,
    import_sam3_tracker_frame_reader_checkpoint, import_sam3_tracker_frame_writer_checkpoint,
};
pub use tracker_frame_selection::{
    Sam3TrackerFrameSelection, Sam3TrackerFrameSelector, Sam3TrackerStoredFrame,
    import_sam3_tracker_frame_selector,
};
pub use tracker_mask_override::{
    ImportedSam3TrackerMaskOverride, import_sam3_tracker_video_mask_override_checkpoint,
};
pub use video_association::{
    Sam3VideoAssociation, Sam3VideoAssociationDetection, Sam3VideoAssociationTrack,
    Sam3VideoAssociator, import_sam3_video_associator,
};
pub use video_detections::{
    Sam3VideoDetection, Sam3VideoDetectionFilter, Sam3VideoPromptDetections, Sam3VideoSelectedMask,
    import_sam3_video_detection_filter,
};
pub use video_lifecycle::{
    Sam3VideoLifecycle, Sam3VideoLifecycleState, Sam3VideoLifecycleUpdate,
    import_sam3_video_lifecycle,
};
pub use video_update::{
    Sam3VideoNewObject, Sam3VideoReconditioningMask, Sam3VideoUpdatePlan, Sam3VideoUpdatePlanner,
    import_sam3_video_update_planner,
};
mod tracker_prompts;

pub use pyramid::{
    ImportedSam3Vision, import_sam3_tracker_video_vision_checkpoint,
    import_sam3_video_detector_vision_checkpoint, import_sam3_vision_checkpoint,
};
pub use tower::{ImportedSam3Vit, import_sam3_vit_checkpoint};
pub use tracker_decoder::{
    ImportedSam3TrackerImageFeatures, ImportedSam3TrackerImageMasks,
    ImportedSam3TrackerMaskDecoder, ImportedSam3TrackerTwoWay,
    import_sam3_tracker_guided_masks_checkpoint, import_sam3_tracker_guided_two_way_checkpoint,
    import_sam3_tracker_image_features_checkpoint,
    import_sam3_tracker_image_mask_feedback_checkpoint, import_sam3_tracker_image_masks_checkpoint,
    import_sam3_tracker_mask_decoder_checkpoint, import_sam3_tracker_mask_feedback_checkpoint,
    import_sam3_tracker_selected_masks_checkpoint, import_sam3_tracker_sparse_mask_checkpoint,
    import_sam3_tracker_two_way_checkpoint, import_sam3_tracker_video_external_mask_checkpoint,
    import_sam3_tracker_video_initial_masks_checkpoint,
    import_sam3_tracker_video_mask_feedback_checkpoint, import_sam3_tracker_video_masks_checkpoint,
};
pub use tracker_memory::{
    ImportedSam3TrackerMemoryEncoder, ImportedSam3TrackerMemoryMask,
    import_sam3_tracker_memory_encoder_checkpoint, import_sam3_tracker_memory_entry_checkpoint,
    import_sam3_tracker_memory_mask_checkpoint,
};
pub use tracker_memory_attention::{
    ImportedSam3TrackerMemoryAttention, import_sam3_tracker_memory_attention_checkpoint,
};
pub use tracker_pointers::{
    ImportedSam3TrackerPointerStage, import_sam3_tracker_frame_readout_checkpoint,
    import_sam3_tracker_pointer_packing_checkpoint,
    import_sam3_tracker_pointer_projection_checkpoint,
    import_sam3_tracker_video_override_pointer_gate_checkpoint,
};
pub use tracker_prompts::{
    ImportedSam3TrackerMaskPrompt, ImportedSam3TrackerPrompts, Sam3TrackerSparsePrompts,
    import_sam3_tracker_mask_prompt_checkpoint, import_sam3_tracker_prompts_checkpoint,
};

#[derive(Clone, Copy)]
enum ImageFamily {
    Standard,
    LiteText,
}

impl ImageFamily {
    fn read(bytes: &[u8]) -> Result<Self> {
        match resolver::checkpoint_identity(bytes)?.model_type.as_str() {
            "sam3" => Ok(Self::Standard),
            "sam3_lite_text" => Ok(Self::LiteText),
            name => anyhow::bail!(
                "model_type={name:?} is not a built-in Sam3Model or Sam3LiteTextModel checkpoint"
            ),
        }
    }

    fn architecture(self) -> &'static str {
        match self {
            Self::Standard => "Sam3Model",
            Self::LiteText => "Sam3LiteTextModel",
        }
    }
}

pub(crate) const VIT: FamilyRegistration =
    FamilyRegistration::new("sam3_vit_model").with_explicit_component("import_sam3_vit_checkpoint");
pub(crate) const VISION: FamilyRegistration = FamilyRegistration::new("sam3_vision_model")
    .with_explicit_component("import_sam3_vision_checkpoint");
pub(crate) const IMAGE: FamilyRegistration = FamilyRegistration::new("sam3")
    .with_explicit_component("import_sam3_text_prompted_image_checkpoint");
pub(crate) const TRACKER: FamilyRegistration = FamilyRegistration::new("sam3_tracker")
    .with_explicit_component("import_sam3_vision_checkpoint");
pub(crate) const TRACKER_VIDEO: FamilyRegistration = FamilyRegistration::new("sam3_tracker_video")
    .with_explicit_component("import_sam3_tracker_video_vision_checkpoint");
pub(crate) const VIDEO: FamilyRegistration = FamilyRegistration::new("sam3_video")
    .with_explicit_component("import_sam3_tracker_video_vision_checkpoint");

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
    let (config, _) = read_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let builder = config.bind_stem(&source, "")?;
    let image_shape = builder.image;
    let [_, h, w] = image_shape;
    let p = builder.patch.get();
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
        patch_grid: [h / p, w / p],
    })
}

fn read_config(directory: &Path, options: ImportOptions) -> Result<(Config, Vec<u8>)> {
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
    Ok((c, bytes))
}

impl Config {
    fn image_shape(&self) -> [usize; 3] {
        let [h, w] = match self.image_size.as_ref() {
            None => [1008; 2],
            Some(Size::Scalar(n)) => [*n; 2],
            Some(Size::Pair(hw)) => *hw,
        };
        let channels = self.num_channels.map_or(3, NonZeroUsize::get);
        [channels, h, w]
    }

    fn bind_stem(&self, source: &AdmittedSafeTensors, namespace: &str) -> Result<TiledPatchStem> {
        let [channels, h, w] = self.image_shape();
        let patch = self.patch_size.unwrap_or(NonZeroUsize::new(14).unwrap());
        let hidden = self.hidden_size.map_or(1024, NonZeroUsize::get);
        let p = patch.get();
        let pretrain = self.pretrain_image_size.map_or(336, NonZeroUsize::get);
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
        let embeddings = format!("{namespace}embeddings.");
        let mut roles = Roles::in_namespace(
            source,
            &embeddings,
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
        Ok(builder)
    }
}
