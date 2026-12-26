use super::{
    geometry::linear,
    tracker_memory::{memory_namespace, read_video_config},
};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Parameter,
    models::{
        spatial_memory_pointers::{
            SpatialPointerPacking, SpatialPointerProjection, build_pointer_gate,
        },
        spatial_tracking_readout,
        two_way_spatial_attention::SpatialFeedForward,
    },
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    image_size: Option<NonZeroUsize>,
    vision_config: Option<VisionGeometry>,
    memory_encoder_output_channels: Option<NonZeroUsize>,
    enable_temporal_pos_encoding_for_object_pointers: Option<bool>,
}

#[derive(Deserialize)]
struct VisionGeometry {
    fpn_hidden_size: Option<NonZeroUsize>,
}

impl Config {
    fn width(&self) -> NonZeroUsize {
        self.vision_config
            .as_ref()
            .and_then(|c| c.fpn_hidden_size)
            .unwrap_or(NonZeroUsize::new(256).unwrap())
    }
}

pub struct ImportedSam3TrackerPointerStage {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub pointer_width: usize,
}

/// Import pointer projection from the already selected Float32 SAM mask
/// token `[batch, width]` and its `object_score_logits` `[batch, 1]`.
/// Nonpositive scores replace the projected token with the learned absent pointer.
pub fn import_sam3_tracker_pointer_projection_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerPointerStage> {
    import_pointer_stage(directory, admission, options, |config, source| {
        let width = config.width().get();
        let graph = bind_pointer_projection(source, width)?
            .build(options.graph_limits)
            .context("build SAM3 Tracker Video pointer projection")?;
        Ok((graph, width, "sam3_tracker_pointer_projection"))
    })
}

/// Read out one best mask per batch lane from the video decoder's outputs
/// (one prompt set per lane). Uses the first maximum IoU and projects the
/// corresponding mask token. Nonpositive object scores replace the mask
/// and pointer with the checkpoint's absent-object values.
pub fn import_sam3_tracker_frame_readout_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerPointerStage> {
    import_pointer_stage(directory, admission, options, |config, source| {
        let width = config.width().get();
        let pointer = bind_pointer_projection(source, width)?;
        let image_size = config
            .image_size
            .unwrap_or(NonZeroUsize::new(1008).unwrap());
        let graph =
            spatial_tracking_readout::build(&pointer, image_size, -1024., options.graph_limits)
                .context("build SAM3 Tracker Video selected mask and pointer readout")?;
        Ok((graph, width, "sam3_tracker_frame_readout"))
    })
}

pub(super) fn bind_pointer_projection(
    source: &AdmittedSafeTensors,
    width: usize,
) -> Result<SpatialPointerProjection> {
    let namespace = memory_namespace(source, "object_pointer_proj")?;
    let mut roles = Roles::in_namespace(
        source,
        &namespace,
        "proj_in.weight",
        Some(DataType::Float32),
    )?;
    let projection = SpatialFeedForward {
        input: linear(&mut roles, "proj_in", width, width)?,
        middle: vec![linear(&mut roles, "layers.0", width, width)?],
        output: linear(&mut roles, "proj_out", width, width)?,
    };
    check_roles(&roles, &namespace)?;
    let absent = bind_absent_pointer(source, &namespace, width)?;
    Ok(SpatialPointerProjection { projection, absent })
}

/// Apply external mask presence to the candidate pointer from video readout.
/// Feed its Float32 `object_pointer` as `decoded_object_pointer`, and the
/// override preparation's `object_score_logits`. A positive override score
/// preserves the candidate, including any previous decoder absence decision.
pub fn import_sam3_tracker_video_override_pointer_gate_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerPointerStage> {
    import_pointer_stage(directory, admission, options, |config, source| {
        let width = config.width();
        let namespace = memory_namespace(source, "object_pointer_proj")?;
        let absent = bind_absent_pointer(source, &namespace, width.get())?;
        let graph = build_pointer_gate(width, &absent, options.graph_limits)
            .context("build SAM3 Tracker Video external-mask pointer gate")?;
        Ok((graph, width.get(), "sam3_tracker_override_pointer_gate"))
    })
}

fn bind_absent_pointer(
    source: &AdmittedSafeTensors,
    namespace: &str,
    width: usize,
) -> Result<Parameter> {
    let prefix = namespace
        .strip_suffix("object_pointer_proj.")
        .context("resolve absent pointer namespace")?;
    let name = format!("{prefix}no_object_pointer");
    Roles::new(source, &name, Some(DataType::Float32))?.take_parameter(&name, &[1, width])
}

/// Pack selected Float32 `frame_pointers` `[frames, batch, width]` into
/// `[frames * splits, batch, memory_width]` attention rows and positions.
/// If temporal positions are enabled in the checkpoint, pass
/// `normalized_temporal_offsets` `[frames]`, divided by the caller's
/// selected pointer window size minus one. No frames are selected here.
pub fn import_sam3_tracker_pointer_packing_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerPointerStage> {
    import_pointer_stage(directory, admission, options, |config, source| {
        let width = config.width();
        let memory_width = config
            .memory_encoder_output_channels
            .unwrap_or(NonZeroUsize::new(64).unwrap());
        let temporal_projection = if config
            .enable_temporal_pos_encoding_for_object_pointers
            .unwrap_or(true)
        {
            let namespace =
                memory_namespace(source, "temporal_positional_encoding_projection_layer")?;
            let mut roles =
                Roles::in_namespace(source, &namespace, "weight", Some(DataType::Float32))?;
            let projection = nxrt_mobius::nn::Linear::new(
                roles.take_parameter("weight", &[memory_width.get(), width.get()])?,
                Some(roles.take_parameter("bias", &[memory_width.get()])?),
                DataType::Float32,
            )?;
            check_roles(&roles, &namespace)?;
            Some(projection)
        } else {
            None
        };
        let graph = SpatialPointerPacking {
            width,
            memory_width,
            temporal_projection,
        }
        .build(options.graph_limits)
        .context("build SAM3 Tracker Video pointer packing")?;
        Ok((graph, memory_width.get(), "sam3_tracker_pointer_packing"))
    })
}

fn import_pointer_stage(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    build: impl FnOnce(&Config, &AdmittedSafeTensors) -> Result<(Graph, usize, &'static str)>,
) -> Result<ImportedSam3TrackerPointerStage> {
    let config: Config = read_video_config(directory, options)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (graph, pointer_width, name) = build(&config, &source)?;
    let (artifact, weights) = bind_component(
        name,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerPointerStage {
        graph: artifact.into_parts().0,
        weights,
        pointer_width,
    })
}

fn check_roles(roles: &Roles<'_>, namespace: &str) -> Result<()> {
    if let Some(key) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected tracker pointer tensor {namespace}{key}; restore the matching checkpoint configuration and original weights"
        );
    }
    Ok(())
}
