//! Original Cohere ASR v2 encoder parameter binding.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::conformer_convolution::{AffineConv1d, ConformerConvolution},
    models::mel_subsample::{DepthwiseMelStage, DepthwiseMelSubsample},
    nn::{Activation, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

mod attention;
mod boundary;
mod cross_attention;
mod decoder;
mod encoder;
pub use attention::import_cohere_asr_v2_attention_checkpoint;
pub use boundary::{ImportedCohereAsrV2Boundary, import_cohere_asr_v2_boundary_checkpoint};
pub use cross_attention::import_cohere_asr_v2_cross_attention_checkpoint;
pub use decoder::import_cohere_asr_v2_decoder_checkpoint;
pub use encoder::{
    import_cohere_asr_v2_alignment_encoder_checkpoint, import_cohere_asr_v2_encoder_checkpoint,
    import_cohere_asr_v2_projected_encoder_checkpoint,
    import_cohere_asr_v2_timestamp_encoder_checkpoint,
};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("cohere_asr_v2")
    .with_explicit_component("import_cohere_asr_v2_encoder_checkpoint");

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
    num_hidden_layers: Option<NonZeroUsize>,
    conv_kernel_size: Option<NonZeroUsize>,
    convolution_bias: Option<bool>,
    hidden_act: Option<String>,
}

impl Config {
    fn read(directory: &Path) -> Result<Self> {
        let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
        Self::parse(&bytes)
    }

    fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(
            resolver::checkpoint_identity(bytes)?.model_type == "cohere_asr_v2",
            "Cohere ASR v2 encoder requires the original cohere_asr_v2 parent config"
        );
        let cfg: Self =
            serde_json::from_slice(bytes).context("read original Cohere ASR v2 encoder config")?;
        ensure!(
            cfg.encoder_config.model_type == "cohere_asr_v2_encoder",
            "Cohere ASR v2 parent must declare the original cohere_asr_v2_encoder"
        );
        Ok(cfg)
    }

    fn dtype(&self) -> Result<Option<DataType>> {
        Ok(declared_dtype(
            self.encoder_config.dtype.as_deref(),
            self.encoder_config.torch_dtype.as_deref(),
        )?
        .or(declared_dtype(
            self.dtype.as_deref(),
            self.torch_dtype.as_deref(),
        )?))
    }
}

/// Import one Conformer convolution branch from the original parent.
/// The caller supplies the branch's already normalized states and a valid-row mask.
pub fn import_cohere_asr_v2_convolution_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Cohere ASR v2 convolution does not take a context_limit"
    );
    let cfg = Config::read(directory)?;
    let enc = &cfg.encoder_config;
    let depth = enc
        .num_hidden_layers
        .context("Cohere ASR v2 convolution requires encoder_config.num_hidden_layers")?
        .get();
    ensure!(
        layer < depth,
        "Cohere ASR v2 convolution layer {layer} is outside encoder depth {depth}"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = bind_convolution(&cfg, &source, layer)?
        .build(options.graph_limits)
        .context("build Cohere ASR v2 Conformer convolution")?;
    let (artifact, weights) = bind_component(
        "cohere_asr_v2_convolution",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}

fn bind_convolution(
    cfg: &Config,
    source: &AdmittedSafeTensors,
    layer: usize,
) -> Result<ConformerConvolution> {
    let enc = &cfg.encoder_config;
    let kernel = enc
        .conv_kernel_size
        .context("Cohere ASR v2 convolution requires encoder_config.conv_kernel_size")?
        .get();
    let activation = match enc.hidden_act.as_deref().unwrap_or("silu") {
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "unsupported Cohere ASR v2 Conformer activation {other:?}; restore the original SiLU configuration"
        ),
    };
    let width = enc.hidden_size.get();
    let expanded = width
        .checked_mul(2)
        .context("Cohere ASR v2 convolution expansion width overflow")?;
    let name = format!("encoder.layers.{layer}.conv.");
    let mut roles = Roles::in_namespace(source, &name, "pointwise_conv1.weight", cfg.dtype()?)?;
    let mut conv = |role: &str, shape: [usize; 3]| -> Result<_> {
        Ok(AffineConv1d {
            weight: roles.take_parameter(&format!("{role}.weight"), &shape)?,
            bias: enc
                .convolution_bias
                .unwrap_or(true)
                .then(|| roles.take_parameter(&format!("{role}.bias"), &[shape[0]]))
                .transpose()?,
        })
    };
    let (expand, depthwise, project) = (
        conv("pointwise_conv1", [expanded, width, 1])?,
        conv("depthwise_conv", [width, 1, kernel])?,
        conv("pointwise_conv2", [width, width, 1])?,
    );
    let mut batch_norm = |role: &str| roles.take_parameter(&format!("batch_norm.{role}"), &[width]);
    let normalization = [
        batch_norm("weight")?,
        batch_norm("bias")?,
        batch_norm("running_mean")?,
        batch_norm("running_var")?,
    ];
    if let Some(counter) = roles.source.remove("batch_norm.num_batches_tracked") {
        ensure!(
            counter.dtype == DataType::Int64 && counter.shape.is_empty(),
            "Cohere ASR v2 {name}batch_norm.num_batches_tracked must be an original Int64 scalar"
        );
    }
    ensure!(
        roles.source.is_empty(),
        "unexpected original Cohere ASR v2 convolution tensor in {name}: {:?}",
        roles.source.keys().next()
    );
    Ok(ConformerConvolution {
        expand,
        depthwise,
        project,
        normalization,
        activation,
        dtype: roles.dtype,
    })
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
    let cfg = Config::read(directory)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = bind_subsampler(&cfg, &source)?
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

fn bind_subsampler(cfg: &Config, source: &AdmittedSafeTensors) -> Result<DepthwiseMelSubsample> {
    let enc = &cfg.encoder_config;
    let factor = enc.subsampling_factor.get();
    let channels = enc.subsampling_conv_channels.get();
    let kernel = enc.subsampling_conv_kernel_size.get();
    let stride = enc.subsampling_conv_stride;
    ensure!(
        factor >= 2 && factor.is_power_of_two() && kernel % 2 == 1,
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
    let declared = cfg.dtype()?;
    let mut roles = Roles::in_namespace(source, "encoder.pre_encode.", "conv.0.weight", declared)?;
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
    Ok(DepthwiseMelSubsample {
        mel_bins: enc.num_mel_bins,
        stride,
        stages,
        activation,
        projection,
        dtype,
    })
}
