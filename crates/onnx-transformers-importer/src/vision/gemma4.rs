use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component,
    config::declared_dtype,
    encoder::embedding_gemma2::{
        vision_encoder::Vision as EncoderConfig, vision_pool::PoolGeometry,
        vision_stem::Vision as StemConfig,
    },
    family_registry::FamilyRegistration,
    open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::position_pool::PositionPool;
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const MODEL: &str = "gemma4_vision";
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new(MODEL).with_explicit_component("import_gemma4_vision_checkpoint");

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    pooling_kernel_size: Option<NonZeroUsize>,
    standardize: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

pub struct ImportedGemma4Vision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub patch_size: NonZeroUsize,
    patch_width: usize,
    heads: NonZeroUsize,
    pool: PoolGeometry,
}

impl ImportedGemma4Vision {
    /// Check processor shape and coordinate bounds before dispatch. Budgets
    /// cover the dense attention scores and pooling membership separately.
    pub fn validate_inputs(
        &self,
        shape: [usize; 3],
        positions: &[[i64; 2]],
        max_attention_elements: usize,
        max_pool_elements: usize,
    ) -> Result<()> {
        let [batch, patches, width] = shape;
        ensure!(
            width == self.patch_width,
            "Gemma 4 vision expects {} RGB values per processor patch, got {width}",
            self.patch_width
        );
        self.pool.validate_inputs(
            [batch, patches, self.pool.width.get()],
            positions,
            max_pool_elements,
        )?;
        ensure!(
            positions
                .len()
                .checked_mul(patches)
                .and_then(|n| n.checked_mul(self.heads.get()))
                .is_some_and(|n| n <= max_attention_elements),
            "Gemma 4 vision attention exceeds the {max_attention_elements}-element budget; split the patch batch"
        );
        Ok(())
    }
}

/// Import a standalone unclipped Gemma4VisionModel from its original weights.
/// Pass Float32 RGB patches in `[0, 1]` and Int64 XY coordinates; `[-1, -1]`
/// indicates padding. The graph returns packed `last_hidden_state`.
pub fn import_gemma4_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedGemma4Vision> {
    ensure!(
        options.context_limit.is_none(),
        "Gemma 4 vision does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        checkpoint_identity(&bytes)?.model_type == MODEL,
        "Gemma 4 vision requires a standalone checkpoint with model_type={MODEL}"
    );
    let config: Config =
        serde_json::from_slice(&bytes).context("read standalone Gemma 4 vision config")?;
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["Gemma4VisionModel"]),
        "Gemma 4 vision requires Gemma4VisionModel, got {:?}",
        config.architectures
    );
    let stem_config: StemConfig =
        serde_json::from_slice(&bytes).context("read Gemma 4 patch stem geometry")?;
    let encoder_config: EncoderConfig =
        serde_json::from_slice(&bytes).context("read Gemma 4 axial encoder geometry")?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let declared = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let stem = stem_config.bind(&source, "patch_embedder.", declared)?;
    let encoder = encoder_config.bind(&source, "encoder.", declared)?;
    let pool = PositionPool {
        hidden: encoder.hidden,
        kernel: config
            .pooling_kernel_size
            .unwrap_or(NonZeroUsize::new(3).unwrap()),
        dtype: encoder.dtype,
    };
    let standardization = if config.standardize == Some(true) {
        let mut roles = Roles::new(&source, "std_bias", declared)?;
        let shape = [encoder.hidden.get()];
        Some([
            roles.take_parameter("std_bias", &shape)?,
            roles.take_parameter("std_scale", &shape)?,
        ])
    } else {
        None
    };
    let graph = encoder
        .build_tower_with_standardization(
            &stem,
            &pool,
            standardization.as_ref(),
            options.graph_limits,
        )
        .context("build the standalone Gemma 4 vision encoder and pool")?;
    let (artifact, weights) = bind_component(
        MODEL,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedGemma4Vision {
        graph: artifact.into_parts().0,
        weights,
        dtype: encoder.dtype,
        patch_size: stem_config.patch_size,
        patch_width: stem.projection.input_width(),
        heads: encoder.heads,
        pool: PoolGeometry {
            width: pool.hidden,
            kernel: pool.kernel,
            position_count: stem_config.position_embedding_size,
        },
    })
}
