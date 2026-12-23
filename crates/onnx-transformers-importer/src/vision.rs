pub(crate) mod vit;

use crate::{
    CONFIG, ImportOptions, open_checkpoint_weights, read_checkpoint_metadata, registry, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::Graph;
use nxrt_loader::{AdmittedSafeTensors, WeightStore, bind_graph_keyed_weights};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::clip::{self, ClipDefinition, ClipModel, VisionTask};
use std::{path::Path, sync::Arc};

pub(crate) type PreparedVisionClassifier =
    Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<ClipDefinition>>;

/// A batch-one image classifier with Float32 `pixel_values` and raw `logits`.
pub struct ImportedImageClassifier {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    /// Width and height in pixels in the original checkpoint configuration.
    pub pixel_dimensions: (usize, usize),
    pub num_labels: usize,
}

/// Import an image classification graph from a local data-only Transformers checkpoint.
/// The caller supplies already resized and normalized CHW pixels as a batch of one.
pub fn import_image_classification_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedImageClassifier> {
    ensure!(
        options.context_limit.is_none(),
        "image classification uses the original fixed pixel dimensions; omit the text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let prepare = registry::image_classifier(&identity.model_type).with_context(|| {
        format!("model_type {:?} is not a supported image classifier; supply a documented vision checkpoint", identity.model_type)
    })?;
    let define = prepare(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let definition = define(&source)?;
    let resolved = clip::resolve(definition, 512, 16_384)
        .context("resolve vision classifier geometry and original weight roles")?;
    let model = ClipModel::new(resolved)?;
    let built = VisionTask::default().build(&model, options.graph_limits)?;
    let (graph, _) = built.artifact.into_parts();
    let (graph, weights) = bind_graph_keyed_weights(
        graph,
        &source.keyed_files(),
        Some(admission),
        &Default::default(),
    )?;
    Ok(ImportedImageClassifier {
        graph,
        weights,
        pixel_dimensions: built.pixel_dimensions,
        num_labels: built.projected_width,
    })
}
