//! Source binding for the biased Compass vision patch projection.

use super::open_component_weights;
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::grid_rotary_vision::patch_projection::VideoPatchProjection;
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};
pub use tower::{
    CohereCompassVisionInputs, ImportedCohereCompassVision, import_cohere_compass_vision_checkpoint,
};

const ENTRY: &str = "import_cohere_compass_vision_checkpoint";
pub(crate) const DEFAULT_DEEPSTACK_LAYERS: [usize; 3] = [8, 16, 24];
mod block;
mod merger;
mod positions;
mod tower;
pub use block::import_cohere_compass_frame_block_checkpoint;
pub use merger::{CohereCompassMerger, import_cohere_compass_merger_checkpoint};
pub use positions::{
    CohereCompassPositionInputs, ImportedCohereCompassPositions,
    import_cohere_compass_positions_checkpoint,
};
pub(crate) const PARENT: FamilyRegistration =
    FamilyRegistration::new("cohere_compass").with_explicit_component(ENTRY);
pub(crate) const VISION: FamilyRegistration =
    FamilyRegistration::new("cohere_compass_vision").with_explicit_component(ENTRY);

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Vision {
    model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: NonZeroUsize,
    in_channels: NonZeroUsize,
    patch_size: NonZeroUsize,
    temporal_patch_size: NonZeroUsize,
    spatial_merge_size: Option<NonZeroUsize>,
    out_hidden_size: Option<NonZeroUsize>,
    deepstack_visual_indexes: Option<Vec<usize>>,
    num_position_embeddings: Option<NonZeroUsize>,
    #[serde(alias = "num_hidden_layers")]
    depth: Option<NonZeroUsize>,
    #[serde(alias = "num_attention_heads")]
    num_heads: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    hidden_act: Option<String>,
    rope_parameters: Option<tower::Rope>,
    rope_theta: Option<f64>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedCohereCompassPatchStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    /// Flattened input rows use channel/time/height/width order.
    pub patch_shape: [usize; 4],
}

/// Import a parent or standalone Compass vision patch projection with scalar geometry.
/// Feed prepared Float32 rows; positions and attention are not part of this graph.
pub fn import_cohere_compass_patch_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCohereCompassPatchStem> {
    ensure!(
        options.context_limit.is_none(),
        "Compass vision patch projection does not use a text context_limit; omit it"
    );
    let (v, dtype, prefix) = read_vision(directory)?;
    let namespace = format!("{prefix}patch_embed.proj.");
    let keys = [format!("{namespace}weight"), format!("{namespace}bias")];
    let source = open_component_weights(
        directory,
        &namespace,
        &keys.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let (stem, patch_shape) = bind_stem(&v, &source, &namespace, dtype)?;
    let graph = stem
        .build(options.graph_limits)
        .context("build the Compass vision patch projection")?;
    let (graph, weights) = bind_graph("cohere_compass_patch_stem", graph, &source, admission)?;
    Ok(ImportedCohereCompassPatchStem {
        graph,
        weights,
        dtype: stem.dtype(),
        patch_shape,
    })
}

fn bind_stem(
    v: &Vision,
    source: &nxrt_loader::AdmittedSafeTensors,
    namespace: &str,
    dtype: Option<DataType>,
) -> Result<(VideoPatchProjection, [usize; 4])> {
    let mut roles = Roles::in_namespace(source, namespace, "weight", dtype)?;
    let p = v.patch_size.get();
    let patch_shape = [v.in_channels.get(), v.temporal_patch_size.get(), p, p];
    let width = v.hidden_size.get();
    let [c, t, h, w] = patch_shape;
    let weight = roles.take_parameter("weight", &[width, c, t, h, w])?;
    let bias = roles.take_parameter("bias", &[width])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Compass patch tensor {:?}; restore the original Conv3d kernel and bias",
        roles.source.keys().next()
    );
    Ok((VideoPatchProjection::temporal(weight, bias)?, patch_shape))
}

fn read_vision(directory: &Path) -> Result<(Vision, Option<DataType>, &'static str)> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (v, parent_dtype, namespace): (Vision, _, _) = match resolver::checkpoint_identity(&bytes)?
        .model_type
        .as_str()
    {
        "cohere_compass" => {
            let cfg: Parent = serde_json::from_slice(&bytes)
                .context("read Compass parent with scalar vision patch geometry")?;
            ensure!(
                cfg.architectures
                    .as_deref()
                    .is_none_or(|a| a == ["CohereCompassForConditionalGeneration"]),
                "Compass patch stem needs the original CohereCompassForConditionalGeneration parent"
            );
            (
                cfg.vision_config,
                declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?,
                "model.visual.",
            )
        }
        "cohere_compass_vision" => (
            serde_json::from_slice(&bytes)
                .context("read standalone Compass scalar vision patch geometry")?,
            None,
            "",
        ),
        other => anyhow::bail!(
            "Compass patch stem cannot import model_type {other:?}; supply a cohere_compass parent or cohere_compass_vision checkpoint"
        ),
    };
    ensure!(
        v.model_type == "cohere_compass_vision"
            && v.architectures
                .as_deref()
                .is_none_or(|a| a == ["CohereCompassVisionModel"]),
        "Compass patch stem needs the original cohere_compass_vision config"
    );
    let dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(parent_dtype);
    Ok((v, dtype, namespace))
}

fn bind_graph(
    name: &str,
    graph: Graph,
    source: &nxrt_loader::AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<(Graph, Arc<WeightStore>)> {
    let (artifact, weights) = bind_component(
        name,
        ComponentArtifact::from_graph(graph),
        source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}
