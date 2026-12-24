//! Standalone latent encoding with the original GLM Image codebook.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::spatial_vector_quantizer::SpatialVectorQuantizer;
use serde::{Deserialize, de::IgnoredAny};
use std::{path::Path, sync::Arc};

const MODEL: &str = "glm_image_vqmodel";
const CODEBOOK: &str = "quantize.embedding.weight";
pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new(MODEL)
    .with_explicit_component("import_glm_image_vq_encoder_checkpoint");

pub struct ImportedGlmImageVqEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub latent_channels: usize,
}

/// Import the standalone `GlmImageVQVAE.encode` with original Float32 weights.
/// `hidden_states` is a batch of NCHW latents, not RGB pixels.
/// `image_tokens` are flat indices in batch, height, then width order.
pub fn import_glm_image_vq_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedGlmImageVqEncoder> {
    ensure!(
        options.context_limit.is_none(),
        "GLM Image VQ encoding has no text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let config: Config = serde_json::from_slice(&bytes).context(
        "read GLM Image VQ config.json; supply the original standalone GlmImageVQVAE config",
    )?;
    config.validate()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let tensors = source.tensors().count();
    ensure!(
        tensors == 5,
        "GLM Image VQ needs exactly the original five standalone tensors, got {tensors}; supply the original GlmImageVQVAE checkpoint rather than the parent model"
    );
    let mut roles = Roles::new(&source, CODEBOOK, Some(DataType::Float32))?;
    let Config {
        embed_dim,
        num_embeddings,
        latent_channels,
        beta,
        ..
    } = config;
    let quantizer = SpatialVectorQuantizer {
        projection: roles
            .take_parameter("quant_conv.weight", &[embed_dim, latent_channels, 1, 1])?,
        bias: roles.take_parameter("quant_conv.bias", &[embed_dim])?,
        codebook: roles.take_parameter(CODEBOOK, &[num_embeddings, embed_dim])?,
        commitment: beta,
    };
    // Validate the source's retained inverse projection without adding it to the encoder graph.
    roles.take(
        "post_quant_conv.weight",
        &[latent_channels, embed_dim, 1, 1],
    )?;
    roles.take("post_quant_conv.bias", &[latent_channels])?;
    let graph = quantizer.build(options.graph_limits).context(
        "build GLM Image latent quantization; check the original quant_conv and quantize.embedding tensors",
    )?;
    let (artifact, weights) = bind_component(
        "glm_image_vq_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedGlmImageVqEncoder {
        graph: artifact.into_parts().0,
        weights,
        latent_channels,
    })
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    embed_dim: usize,
    num_embeddings: usize,
    latent_channels: usize,
    beta: f32,
    #[serde(rename = "in_channels")]
    _in_channels: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: None,
            dtype: None,
            torch_dtype: None,
            embed_dim: 2048,
            num_embeddings: 16384,
            latent_channels: 1536,
            beta: 0.25,
            _in_channels: None,
            _initializer_range: None,
            _name_or_path: None,
            _transformers_version: None,
        }
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.model_type == MODEL
                && self
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["GlmImageVQVAE"]),
            "expected the original standalone {MODEL} / GlmImageVQVAE config; got model_type={:?}, architectures={:?}",
            self.model_type,
            self.architectures
        );
        let dtype = declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?;
        ensure!(
            dtype == Some(DataType::Float32),
            "GLM Image VQ needs explicitly declared original Float32 weights, got {dtype:?}; do not retype checkpoint tensors",
        );
        ensure!(
            [self.embed_dim, self.num_embeddings, self.latent_channels]
                .iter()
                .all(|&n| n > 0 && i64::try_from(n).is_ok())
                && self.beta.is_finite()
                && self.beta >= 0.,
            "invalid GLM Image VQ embed_dim={}, num_embeddings={}, latent_channels={}, beta={}; restore positive Int64 dimensions and finite nonnegative beta",
            self.embed_dim,
            self.num_embeddings,
            self.latent_channels,
            self.beta
        );
        Ok(())
    }
}
