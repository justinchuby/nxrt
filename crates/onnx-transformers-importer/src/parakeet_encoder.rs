//! Source binding for the original NVIDIA Parakeet TDT mel subsampler.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component,
    config::declared_dtype,
    family_registry::FamilyRegistration,
    mel_subsampling::{SubsamplingGeometry, bind_depthwise_subsampler},
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::mel_subsample::DepthwiseMelSubsample, nn::Activation};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

mod attention;
mod encoder;
mod preprocessing;
mod tdt;
pub use attention::import_parakeet_attention_checkpoint;
pub use encoder::{
    ImportedParakeetCtc, import_parakeet_ctc_checkpoint, import_parakeet_encoder_checkpoint,
};
pub use preprocessing::import_parakeet_preprocessing;
pub use tdt::{
    ImportedParakeetRnntStep, ImportedParakeetTdtStep, import_parakeet_rnnt_step_checkpoint,
    import_parakeet_tdt_step_checkpoint,
};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("parakeet_tdt")
    .with_explicit_component("import_parakeet_encoder_checkpoint");
pub(crate) const ENCODER_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("parakeet_encoder")
        .with_explicit_component("import_parakeet_encoder_checkpoint");
pub(crate) const CTC_REGISTRATION: FamilyRegistration = FamilyRegistration::new("parakeet_ctc")
    .with_explicit_component("import_parakeet_ctc_checkpoint");
pub(crate) const RNNT_REGISTRATION: FamilyRegistration = FamilyRegistration::new("parakeet_rnnt")
    .with_explicit_component("import_parakeet_rnnt_step_checkpoint");

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    encoder_config: Encoder,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Encoder {
    architectures: Option<Vec<String>>,
    model_type: String,
    hidden_size: NonZeroUsize,
    num_mel_bins: NonZeroUsize,
    subsampling_factor: NonZeroUsize,
    subsampling_conv_channels: NonZeroUsize,
    subsampling_conv_kernel_size: NonZeroUsize,
    subsampling_conv_stride: NonZeroUsize,
    subsampler_hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

impl Parent {
    fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(
            resolver::checkpoint_identity(bytes)?.model_type == "parakeet_tdt",
            "Parakeet TDT import requires the original parakeet_tdt parent config"
        );
        let cfg = Self::parse_layout(bytes, "ParakeetForTDT")?;
        require_float32(cfg.encoder_dtype()?)?;
        Ok(cfg)
    }

    fn parse_layout(bytes: &[u8], class: &str) -> Result<Self> {
        let cfg: Self =
            serde_json::from_slice(bytes).context("read original Parakeet encoder config")?;
        ensure!(
            cfg.architectures.as_deref().is_none_or(|a| a == [class])
                && cfg.encoder_config.model_type == "parakeet_encoder",
            "Parakeet parent must declare {class} with nested parakeet_encoder config"
        );
        Ok(cfg)
    }

    fn encoder_dtype(&self) -> Result<Option<DataType>> {
        self.encoder_config.declared_dtype(declared_dtype(
            self.dtype.as_deref(),
            self.torch_dtype.as_deref(),
        )?)
    }
}

impl Encoder {
    fn declared_dtype(&self, parent: Option<DataType>) -> Result<Option<DataType>> {
        Ok(declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?.or(parent))
    }
}

fn require_float32(dtype: Option<DataType>) -> Result<()> {
    ensure!(
        dtype == Some(DataType::Float32),
        "Parakeet import requires the original Float32 checkpoint, got {dtype:?}"
    );
    Ok(())
}

/// Import the original Float32 TDT mel subsampler, before encoder input scaling.
/// Inputs are `[batch, frames, mel_bins]` and a Boolean right-padding mask.
pub fn import_parakeet_subsampler_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Parakeet TDT subsampling does not take a context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let parent = Parent::parse(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = bind_stem(&parent.encoder_config, &source, "encoder.")?
        .build(options.graph_limits)
        .context("build the Parakeet TDT mel subsampler")?;
    bind_output("parakeet_subsampler", graph, &source, admission)
}

fn bind_output(
    name: &str,
    graph: Graph,
    source: &AdmittedSafeTensors,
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

fn bind_stem(
    enc: &Encoder,
    source: &AdmittedSafeTensors,
    namespace: &str,
) -> Result<DepthwiseMelSubsample> {
    let factor = enc.subsampling_factor.get();
    let channels = enc.subsampling_conv_channels.get();
    let kernel = enc.subsampling_conv_kernel_size.get();
    let stride = enc.subsampling_conv_stride;
    ensure!(
        factor >= 2 && factor.is_power_of_two() && kernel % 2 == 1,
        "Parakeet subsampling requires the original TDT encoder with a power-of-two factor >= 2 and an odd kernel"
    );
    let stages = factor.ilog2();
    let aggregate = stride.get().checked_pow(stages).context(
        "Parakeet aggregate subsampling stride overflows; restore the original encoder geometry",
    )?;
    let bins = enc.num_mel_bins.get();
    ensure!(
        bins.is_multiple_of(aggregate),
        "Parakeet mel bins {bins} must divide evenly into aggregate stride {aggregate}"
    );
    let width = channels.checked_mul(bins / aggregate).context(
        "Parakeet subsampling projection width overflows; check mel and channel geometry",
    )?;
    ensure!(
        enc.subsampler_hidden_act.as_deref().unwrap_or("relu") == "relu",
        "Parakeet TDT subsampler expects the original ReLU configuration"
    );
    let prefix = format!("{namespace}subsampling.");
    let roles = Roles::in_namespace(source, &prefix, "layers.0.weight", Some(DataType::Float32))?;
    bind_depthwise_subsampler(
        roles,
        SubsamplingGeometry {
            mel_bins: enc.num_mel_bins,
            stride,
            stages,
            channels,
            kernel,
            projection: [enc.hidden_size.get(), width],
            activation: Activation::Relu,
            mask_input: false,
        },
        ["layers", "linear"],
    )
}
