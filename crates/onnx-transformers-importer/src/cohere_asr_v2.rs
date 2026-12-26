//! Original Cohere ASR v2 encoder parameter binding.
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
    models::mel_subsample::{DepthwiseMelStage, DepthwiseMelSubsample},
    nn::{Activation, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("cohere_asr_v2")
    .with_explicit_component("import_cohere_asr_v2_subsampler_checkpoint");

#[derive(Deserialize)]
struct Config {
    encoder_config: Encoder,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Encoder {
    model_type: String,
    hidden_size: NonZeroUsize,
    num_mel_bins: NonZeroUsize,
    subsampling_factor: NonZeroUsize,
    subsampling_conv_channels: NonZeroUsize,
    subsampling_conv_kernel_size: NonZeroUsize,
    subsampling_conv_stride: NonZeroUsize,
    #[serde(alias = "subsampling_act")]
    subsampler_hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

/// Import the parent checkpoint's mel subsampler, before the encoder blocks.
/// Feed checkpoint-dtype `[batch,frames,mel_bins]` and a Boolean right-padding
/// mask. Return hidden rows and their downsampled mask.
pub fn import_cohere_asr_v2_subsampler_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Cohere ASR v2 mel subsampling does not take a context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "cohere_asr_v2",
        "Cohere ASR v2 subsampler requires the original cohere_asr_v2 parent config"
    );
    let cfg: Config =
        serde_json::from_slice(&bytes).context("read original Cohere ASR v2 subsampler config")?;
    let enc = cfg.encoder_config;
    let factor = enc.subsampling_factor.get();
    let channels = enc.subsampling_conv_channels.get();
    let kernel = enc.subsampling_conv_kernel_size.get();
    let stride = enc.subsampling_conv_stride;
    ensure!(
        enc.model_type == "cohere_asr_v2_encoder"
            && factor >= 2
            && factor.is_power_of_two()
            && kernel % 2 == 1,
        "Cohere ASR v2 subsampler requires the original encoder with a power-of-two factor >= 2 and an odd kernel"
    );
    let count = factor.ilog2();
    let aggregate = stride.get().checked_pow(count)
        .context("Cohere ASR v2 subsampler aggregate stride is too large; check the original stride and factor")?;
    let bins = enc.num_mel_bins.get();
    ensure!(
        bins.is_multiple_of(aggregate),
        "Cohere ASR v2 mel bins {bins} must be divisible by aggregate stride {aggregate}; restore the original subsampler geometry"
    );
    let width = channels
        .checked_mul(bins / aggregate)
        .context("Cohere ASR v2 subsampler channel/frequency projection width overflow")?;
    let activation = match enc.subsampler_hidden_act.as_deref().unwrap_or("silu") {
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "unsupported Cohere ASR v2 subsampler activation {other:?}; use the original SiLU configuration"
        ),
    };
    let declared = declared_dtype(enc.dtype.as_deref(), enc.torch_dtype.as_deref())?.or(
        declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?,
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::in_namespace(&source, "encoder.pre_encode.", "conv.0.weight", declared)?;
    let dtype = roles.dtype;
    let mut conv = |i, shape: &[usize]| -> Result<_> {
        Ok((
            roles.take_parameter(&format!("conv.{i}.weight"), shape)?,
            roles.take_parameter(&format!("conv.{i}.bias"), &[channels])?,
        ))
    };
    let mut stages = vec![DepthwiseMelStage {
        spatial: conv(0, &[channels, 1, kernel, kernel])?,
        pointwise: None,
    }];
    for i in 0..count - 1 {
        stages.push(DepthwiseMelStage {
            spatial: conv(2 + 3 * i, &[channels, 1, kernel, kernel])?,
            pointwise: Some(conv(3 + 3 * i, &[channels, channels, 1, 1])?),
        });
    }
    let hidden = enc.hidden_size.get();
    let projection = Linear::new(
        roles.take_parameter("out.weight", &[hidden, width])?,
        Some(roles.take_parameter("out.bias", &[hidden])?),
        DataType::Float32,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Cohere ASR v2 subsampler tensor {:?}; restore the original pre_encode namespace",
        roles.source.keys().next()
    );
    let graph = DepthwiseMelSubsample {
        mel_bins: enc.num_mel_bins,
        stride,
        stages,
        activation,
        projection,
        dtype,
    }
    .build(options.graph_limits)
    .context("build Cohere ASR v2 mask-aware mel subsampling")?;
    let (artifact, weights) = bind_component(
        "cohere_asr_v2_subsampler",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}
