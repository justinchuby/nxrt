use super::PARENT_TYPE;
use super::{vision_encoder::bind_encoder, vision_stem::bind_stem};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::position_pool::{PositionPool, PositionPooling};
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
struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    pooling_kernel_size: NonZeroUsize,
    position_embedding_size: NonZeroUsize,
    standardize: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedEmbeddingGemma2VisionPool {
    pub graph: Graph,
    pub dtype: DataType,
    pub width: NonZeroUsize,
    geometry: PoolGeometry,
}

pub(crate) struct PoolGeometry {
    pub(crate) width: NonZeroUsize,
    pub(crate) kernel: NonZeroUsize,
    pub(crate) position_count: NonZeroUsize,
}

impl ImportedEmbeddingGemma2VisionPool {
    /// Check coordinate geometry and bound the pooling membership matrix.
    pub fn validate_inputs(
        &self,
        shape: [usize; 3],
        positions: &[[i64; 2]],
        max_pool_elements: usize,
    ) -> Result<()> {
        self.geometry
            .validate_inputs(shape, positions, max_pool_elements)
    }
}

impl PoolGeometry {
    pub(crate) fn pool(&self, dtype: DataType) -> PositionPool {
        PositionPool {
            hidden: self.width,
            // With no averaging, Transformers passes the padding mask
            // through unchanged to the outer row selection.
            pooling: if self.kernel == NonZeroUsize::MIN {
                PositionPooling::KeepZeroedPadding
            } else {
                PositionPooling::Average(self.kernel)
            },
            dtype,
        }
    }

    pub(crate) fn validate_inputs(
        &self,
        shape: [usize; 3],
        positions: &[[i64; 2]],
        max_pool_elements: usize,
    ) -> Result<()> {
        let [batch, patches, hidden] = shape;
        let k = self.kernel.get();
        let area = k
            .checked_mul(k)
            .context("vision pooling kernel area overflows")?;
        ensure!(
            batch != 0
                && patches != 0
                && hidden == self.width.get()
                && patches.is_multiple_of(area)
                && batch.checked_mul(patches) == Some(positions.len()),
            "vision pool expects [batch, patches, {}] and matching XY coordinates, with a nonzero patch count divisible by {area}; got {shape:?}",
            self.width
        );
        let slots = patches / area;
        ensure!(
            k == 1
                || positions
                    .len()
                    .checked_mul(slots)
                    .is_some_and(|n| n <= max_pool_elements),
            "vision pooling exceeds the {max_pool_elements}-element budget; split the feature batch"
        );
        for (lane, xy) in positions.chunks_exact(patches).enumerate() {
            let mut extent = 0;
            for &[x, y] in xy {
                if [x, y] != [-1, -1] {
                    ensure!(
                        [x, y].into_iter().all(
                            |v| usize::try_from(v).is_ok_and(|v| v < self.position_count.get())
                        ),
                        "vision image {lane} has invalid position [{x}, {y}]; use in-range XY coordinates or [-1, -1] padding"
                    );
                    extent = extent.max(x as usize + 1);
                }
            }
            ensure!(
                extent > 0 && extent.is_multiple_of(k),
                "vision image {lane} must contain a nonempty patch width divisible by pooling kernel {k}; got {extent}"
            );
            if k == 1 {
                continue;
            }
            for &[x, y] in xy.iter().filter(|p| **p != [-1, -1]) {
                let index = (y as usize / k)
                    .checked_mul(extent / k)
                    .and_then(|n| n.checked_add(x as usize / k));
                ensure!(
                    index.is_some_and(|n| n < slots),
                    "vision image {lane} position [{x}, {y}] lies outside the {slots}-row pooled raster"
                );
            }
        }
        Ok(())
    }
}

/// Import spatial pooling from the original unstandardized vision configuration.
/// Validate `patch_hidden_states` and `pixel_position_ids` before execution.
/// The weightless graph returns packed `last_hidden_state` in checkpoint dtype.
pub fn import_embedding_gemma2_vision_pool_checkpoint(
    directory: &Path,
    options: ImportOptions,
) -> Result<ImportedEmbeddingGemma2VisionPool> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 spatial pooling does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (pool, geometry) = pool_config(&bytes)?;
    let graph = pool
        .build(options.graph_limits)
        .context("build the EmbeddingGemma 2 vision spatial readout")?;
    Ok(ImportedEmbeddingGemma2VisionPool {
        graph,
        dtype: pool.dtype,
        width: pool.hidden,
        geometry,
    })
}

fn pool_config(bytes: &[u8]) -> Result<(PositionPool, PoolGeometry)> {
    ensure!(
        resolver::checkpoint_identity(bytes)?.model_type == PARENT_TYPE,
        "EmbeddingGemma 2 spatial pooling requires the original parent config"
    );
    let parent: Parent = serde_json::from_slice(bytes)
        .context("read the original EmbeddingGemma 2 vision pooling config")?;
    let vision = parent.vision_config;
    ensure!(
        parent
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["EmbeddingGemma2Model"])
            && vision.model_type == "gemma4_vision"
            && vision.standardize != Some(true),
        "EmbeddingGemma 2 spatial pooling requires the original unstandardized Gemma 4 vision profile"
    );
    let dtype = declared_dtype(vision.dtype.as_deref(), vision.torch_dtype.as_deref())?
        .or(declared_dtype(
            parent.dtype.as_deref(),
            parent.torch_dtype.as_deref(),
        )?)
        .context("EmbeddingGemma 2 spatial pooling needs the original vision dtype declaration")?;
    let geometry = PoolGeometry {
        width: vision.hidden_size,
        kernel: vision.pooling_kernel_size,
        position_count: vision.position_embedding_size,
    };
    Ok((geometry.pool(dtype), geometry))
}

pub struct ImportedEmbeddingGemma2VisionTower {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub patch_size: NonZeroUsize,
    patch_width: usize,
    heads: NonZeroUsize,
    geometry: PoolGeometry,
}

impl ImportedEmbeddingGemma2VisionTower {
    /// Check patch shape, XY coordinates and the two dense workspace budgets.
    pub fn validate_inputs(
        &self,
        shape: [usize; 3],
        positions: &[[i64; 2]],
        max_attention_elements: usize,
        max_pool_elements: usize,
    ) -> Result<()> {
        let [batch, patches, pixels] = shape;
        ensure!(
            pixels == self.patch_width,
            "EmbeddingGemma 2 vision tower expects {} pixel channels per RGB patch, got {pixels}",
            self.patch_width
        );
        self.geometry.validate_inputs(
            [batch, patches, self.geometry.width.get()],
            positions,
            max_pool_elements,
        )?;
        ensure!(
            positions
                .len()
                .checked_mul(patches)
                .and_then(|n| n.checked_mul(self.heads.get()))
                .is_some_and(|n| n <= max_attention_elements),
            "EmbeddingGemma 2 dense vision attention exceeds the {max_attention_elements}-element budget; split the batch"
        );
        Ok(())
    }
}

/// Import patch projection, axial transformer and spatial pooling as one graph.
/// Pass Float32 RGB patches in `[0, 1]` and Int64 XY coordinates. The packed
/// `last_hidden_state` output feeds the standalone vision connector.
pub fn import_embedding_gemma2_vision_tower_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEmbeddingGemma2VisionTower> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 vision tower does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (pool, geometry) = pool_config(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (stem, patch_size, _, stem_prefix) = bind_stem(&bytes, &source)?;
    let (encoder, encoder_prefix) = bind_encoder(&bytes, &source)?;
    ensure!(
        stem_prefix.strip_suffix("patch_embedder.") == encoder_prefix.strip_suffix("encoder."),
        "EmbeddingGemma 2 patch embedder and encoder must belong to the same original vision tower namespace"
    );
    let graph = encoder
        .build_tower(&stem, &pool, options.graph_limits)
        .context("build the EmbeddingGemma 2 vision tower with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_vision_tower",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2VisionTower {
        graph: artifact.into_parts().0,
        weights,
        dtype: encoder.dtype,
        patch_size,
        patch_width: stem.projection.input_width(),
        heads: encoder.heads,
        geometry,
    })
}
