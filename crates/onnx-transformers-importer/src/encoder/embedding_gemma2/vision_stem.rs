use super::PARENT_TYPE;
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::axial_patch_stem::AxialPatchStem, nn::Linear};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    pub(crate) patch_size: NonZeroUsize,
    pub(crate) position_embedding_size: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedEmbeddingGemma2VisionStem {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub patch_size: NonZeroUsize,
    pub position_embedding_size: NonZeroUsize,
}

/// Import patch projection and learned XY embedding from the original parent.
/// Feed Float32 patchified RGB values in `[0, 1]` and Int64 XY coordinates:
/// use `[-1, -1]` for padding or coordinates below `position_embedding_size`.
pub fn import_embedding_gemma2_vision_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEmbeddingGemma2VisionStem> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 vision does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (stem, patch_size, position_embedding_size, _) = bind_stem(&bytes, &source)?;
    let graph = stem
        .build(options.graph_limits)
        .context("build the EmbeddingGemma 2 patch stem with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_vision_stem",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2VisionStem {
        graph: artifact.into_parts().0,
        weights,
        dtype: stem.dtype,
        patch_size,
        position_embedding_size,
    })
}

pub(super) fn bind_stem(
    bytes: &[u8],
    source: &crate::AdmittedSafeTensors,
) -> Result<(AxialPatchStem, NonZeroUsize, NonZeroUsize, &'static str)> {
    ensure!(
        resolver::checkpoint_identity(bytes)?.model_type == PARENT_TYPE,
        "EmbeddingGemma 2 vision patch stem requires the original parent config"
    );
    let parent: Parent = serde_json::from_slice(bytes)
        .context("read the original EmbeddingGemma 2 patch embedding config")?;
    let v = parent.vision_config;
    ensure!(
        parent
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["EmbeddingGemma2Model"])
            && v.model_type == "gemma4_vision",
        "EmbeddingGemma 2 patch stem requires the original Gemma 4 vision configuration"
    );
    let declared = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(
        declared_dtype(parent.dtype.as_deref(), parent.torch_dtype.as_deref())?,
    );
    let mut found = [
        "vision_tower.patch_embedder.",
        "model.vision_tower.patch_embedder.",
    ]
    .into_iter()
    .filter(|p| {
        source
            .tensors()
            .any(|(key, _)| key == format!("{p}input_proj.weight"))
    });
    let (Some(prefix), None) = (found.next(), found.next()) else {
        bail!(
            "EmbeddingGemma 2 needs one original vision patch embedder namespace; restore input_proj.weight"
        );
    };
    let stem = v.bind(source, prefix, declared)?;
    Ok((stem, v.patch_size, v.position_embedding_size, prefix))
}

impl Vision {
    pub(crate) fn bind(
        &self,
        source: &crate::AdmittedSafeTensors,
        prefix: &str,
        declared: Option<DataType>,
    ) -> Result<AxialPatchStem> {
        let pixels = self
            .patch_size
            .get()
            .checked_pow(2)
            .and_then(|n| n.checked_mul(3))
            .filter(|&n| i64::try_from(n).is_ok())
            .context("Gemma 4 vision RGB patch width must fit Int64")?;
        let width = self.hidden_size.get();
        let rows = self.position_embedding_size.get();
        ensure!(
            [width, rows].into_iter().all(|n| i64::try_from(n).is_ok()),
            "Gemma 4 vision position table geometry must fit Int64"
        );
        let mut roles = Roles::in_namespace(source, prefix, "input_proj.weight", declared)?;
        let dtype = roles.dtype;
        let projection = Linear::new(
            roles.take_parameter("input_proj.weight", &[width, pixels])?,
            None,
            dtype,
        )?;
        let positions = roles.take_parameter("position_embedding_table", &[2, rows, width])?;
        ensure!(
            roles.source.is_empty(),
            "unexpected Gemma 4 vision tensor under {prefix}: {:?}",
            roles.source.keys().next()
        );
        Ok(AxialPatchStem {
            projection,
            positions,
            dtype,
        })
    }
}
