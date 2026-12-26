use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::causal_waveform_embedder::{CausalWaveformEmbedder, CausalWaveformStage},
    nn::Linear,
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

const ENTRY: &str = "import_moonshine_streaming_frontend_checkpoint";
pub(crate) const MODEL: FamilyRegistration =
    FamilyRegistration::new("moonshine_streaming").with_explicit_component(ENTRY);
pub(crate) const ENCODER: FamilyRegistration =
    FamilyRegistration::new("moonshine_streaming_encoder").with_explicit_component(ENTRY);

#[derive(Deserialize)]
struct Config {
    model_type: String,
    encoder_config: Option<Encoder>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(flatten)]
    standalone: Encoder,
}

#[derive(Deserialize)]
struct Encoder {
    model_type: Option<String>,
    hidden_size: Option<usize>,
    sample_rate: Option<usize>,
    frame_ms: Option<f64>,
}

pub struct ImportedMoonshineStreamingFrontend {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub sample_rate: usize,
    pub frame_samples: usize,
}

/// Import the stateless Moonshine Streaming waveform embedding stage.
/// Feed matching `[batch, samples]` Float32 `input_values` and binary Int64
/// `attention_mask`, padded to a positive multiple of `frame_samples`.
pub fn import_moonshine_streaming_frontend_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMoonshineStreamingFrontend> {
    ensure!(
        options.context_limit.is_none(),
        "Moonshine Streaming waveform frontend has no text context_limit; omit that option"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    resolver::checkpoint_identity(&bytes)?;
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read Moonshine Streaming encoder framing configuration")?;
    let encoder = match cfg.model_type.as_str() {
        "moonshine_streaming" => cfg
            .encoder_config
            .context("Moonshine Streaming parent needs its original encoder_config")?,
        "moonshine_streaming_encoder" => cfg.standalone,
        other => anyhow::bail!(
            "Moonshine Streaming frontend rejects model_type={other:?}; supply a Moonshine Streaming checkpoint"
        ),
    };
    ensure!(
        encoder
            .model_type
            .as_deref()
            .is_none_or(|x| x == "moonshine_streaming_encoder"),
        "Moonshine Streaming encoder_config must describe moonshine_streaming_encoder"
    );
    let dtype = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    ensure!(
        dtype.is_none_or(|d| d == DataType::Float32),
        "Moonshine Streaming frontend does not support {dtype:?}; supply original Float32 checkpoint weights"
    );
    let sample_rate = encoder.sample_rate.unwrap_or(16_000);
    let frame_ms = encoder.frame_ms.unwrap_or(5.);
    let samples = (sample_rate as f64 * frame_ms / 1_000.).round_ties_even();
    ensure!(
        samples.is_finite()
            && samples >= 1.
            && samples < i64::MAX as f64
            && samples < usize::MAX as f64,
        "Moonshine Streaming sample_rate={sample_rate} and frame_ms={frame_ms} must yield a positive representable frame length"
    );
    let frame_samples = samples as usize;
    let hidden = encoder.hidden_size.unwrap_or(320);
    let doubled = hidden
        .checked_mul(2)
        .filter(|&x| x > 0 && i64::try_from(x).is_ok())
        .with_context(|| {
            format!(
                "Moonshine Streaming hidden_size={hidden} must yield a positive doubled Conv width"
            )
        })?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let key = "linear.weight";
    let prefixes = ["model.encoder.embedder.", "encoder.embedder.", "embedder."];
    let matching = prefixes
        .into_iter()
        .filter(|p| {
            let weight = format!("{p}{key}");
            source.tensors().any(|(name, _)| name == weight)
        })
        .collect::<Vec<_>>();
    let [namespace] = matching.as_slice() else {
        anyhow::bail!(
            "Moonshine Streaming needs exactly one original embedder namespace; found {matching:?}"
        );
    };
    let mut roles = Roles::in_namespace(&source, namespace, key, Some(DataType::Float32))?;
    let projection = Linear::new(
        roles.take_parameter(key, &[hidden, frame_samples])?,
        None,
        DataType::Float32,
    )?;
    let log_scale = roles.take_parameter("comp.log_k", &[])?;
    let mut stage = |index, out, input| -> Result<_> {
        Ok(CausalWaveformStage {
            weight: roles.take_parameter(&format!("conv{index}.weight"), &[out, input, 5])?,
            bias: roles.take_parameter(&format!("conv{index}.bias"), &[out])?,
        })
    };
    let stages = [stage(1, doubled, hidden)?, stage(2, hidden, doubled)?];
    if let Some(role) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected Moonshine Streaming embedder tensor {role:?}; restore the original frontend weights"
        );
    }
    let graph = CausalWaveformEmbedder {
        projection,
        log_scale,
        stages,
    }
    .build(options.graph_limits)
    .context("build the Moonshine Streaming waveform frontend")?;
    let (artifact, weights) = bind_component(
        "moonshine_streaming_frontend",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedMoonshineStreamingFrontend {
        graph: artifact.into_parts().0,
        weights,
        sample_rate,
        frame_samples,
    })
}
