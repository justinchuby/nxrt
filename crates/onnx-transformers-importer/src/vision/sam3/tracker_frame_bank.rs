use super::tracker_memory::read_video_config;
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, bail};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::builder::Parameter;
use nxrt_mobius::models::spatial_frame_bank::SpatialFrameBank;
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    num_maskmem: Option<NonZeroUsize>,
    memory_encoder_output_channels: Option<NonZeroUsize>,
    vision_config: Option<VisionGeometry>,
}

#[derive(Deserialize)]
struct VisionGeometry {
    fpn_hidden_size: Option<NonZeroUsize>,
    backbone_feature_sizes: Option<Vec<[usize; 2]>>,
}

pub struct ImportedSam3TrackerFrameBank {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub temporal_rows: usize,
}

/// Import an indexed Tracker Video memory bank with an explicit TensorBundle
/// seed. The caller owns frame-to-slot mapping and may read only initialized
/// slots. Supply nonnegative `read_slots`, `read_pointer_slots`, and a single `write_slot`, all below
/// capacity. `relative_offsets` are zero for conditioning frames and otherwise
/// in `1..temporal_rows`. Reads use the parent state, even at the write slot.
pub fn import_sam3_tracker_frame_bank_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    capacity: NonZeroUsize,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerFrameBank> {
    import_frame_bank(directory, admission, capacity, options, true)
}

/// Import a read-only view of the same frame bank and capacity. Bind
/// `prior_frames` with the same bundle owner as the writer and supply the
/// selected slots and relative offsets. No replacement entry is required.
pub fn import_sam3_tracker_frame_reader_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    capacity: NonZeroUsize,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerFrameBank> {
    import_frame_bank(directory, admission, capacity, options, false)
}

fn import_frame_bank(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    capacity: NonZeroUsize,
    options: ImportOptions,
    writable: bool,
) -> Result<ImportedSam3TrackerFrameBank> {
    let config: Config = read_video_config(directory, options)?;
    let temporal_rows = config.num_maskmem.map_or(7, NonZeroUsize::get);
    let model = config.bind_geometry(capacity)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let temporal = temporal_parameter(&source, temporal_rows, model.memory_width.get())?;
    let (graph, name) = if writable {
        (
            model.build(&temporal, options.graph_limits),
            "sam3_tracker_frame_bank",
        )
    } else {
        (
            model.build_read(&temporal, options.graph_limits),
            "sam3_tracker_frame_reader",
        )
    };
    let graph = graph.context("build SAM3 Tracker Video frame bank")?;
    let (artifact, weights) = bind_component(
        name,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3TrackerFrameBank {
        graph: artifact.into_parts().0,
        weights,
        temporal_rows,
    })
}

/// Import a weight-free, write-only view of the frame bank. Bind
/// `prior_frames` with the reader's bundle owner and capacity. Supply
/// the entry tensors and the slot to replace; returns only `next_frames`.
pub fn import_sam3_tracker_frame_writer_checkpoint(
    directory: &Path,
    capacity: NonZeroUsize,
    options: ImportOptions,
) -> Result<ImportedSam3TrackerFrameBank> {
    let config: Config = read_video_config(directory, options)?;
    let temporal_rows = config.num_maskmem.map_or(7, NonZeroUsize::get);
    let graph = config
        .bind_geometry(capacity)?
        .build_write(options.graph_limits)
        .context("build SAM3 Tracker Video frame writer")?;
    Ok(ImportedSam3TrackerFrameBank {
        graph,
        weights: Arc::new(WeightStore::new()),
        temporal_rows,
    })
}

impl Config {
    fn bind_geometry(&self, capacity: NonZeroUsize) -> Result<SpatialFrameBank> {
        let memory_width = self
            .memory_encoder_output_channels
            .unwrap_or(NonZeroUsize::new(64).unwrap());
        let vision = self.vision_config.as_ref();
        let pointer_width = vision
            .and_then(|v| v.fpn_hidden_size)
            .unwrap_or(NonZeroUsize::new(256).unwrap());
        let [h, w] = match vision.and_then(|v| v.backbone_feature_sizes.as_deref()) {
            Some(sizes) => *sizes
                .last()
                .context("frame bank requires a coarsest vision feature grid")?,
            None => [72; 2],
        };
        let pixels = h.checked_mul(w).and_then(NonZeroUsize::new).context(
            "frame bank requires a positive vision grid with a representable raster size",
        )?;
        Ok(SpatialFrameBank {
            capacity,
            pixels,
            memory_width,
            pointer_width,
        })
    }
}

fn temporal_parameter(
    source: &AdmittedSafeTensors,
    temporal_rows: usize,
    memory_width: usize,
) -> Result<Parameter> {
    let canonical = "memory_temporal_positional_encoding";
    let wrapped = "tracker_model.memory_temporal_positional_encoding";
    let mut found = source
        .tensors()
        .filter_map(|(key, _)| (key == canonical || key == wrapped).then_some(key));
    let name = found.next().context("missing tracker memory_temporal_positional_encoding; use the original Tracker Video weights")?;
    if found.next().is_some() {
        bail!(
            "both canonical and wrapped tracker temporal positions exist; use an unmixed Tracker Video checkpoint"
        );
    }
    Roles::new(source, name, Some(DataType::Float32))?
        .take_parameter(name, &[temporal_rows, 1, 1, memory_width])
}
