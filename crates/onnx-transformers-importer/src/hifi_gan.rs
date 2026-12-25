//! HiFi-GAN vocoders at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component,
    config::{checkpoint_metadata_field, declared_dtype},
    family_registry::FamilyRegistration,
    open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
pub use nxrt_mobius::models::hifi_gan::VocoderGeometry;
use nxrt_mobius::models::{
    audio_convolution::AudioConvolution,
    hifi_gan::{HifiGanVocoder, VocoderNormalization, VocoderResidualPair, VocoderUpsample},
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

const FLOAT: DataType = DataType::Float32;
const ORIGINAL: &str = "hifigan";
const PAIRED: &str = "fastspeech2_conformer_with_hifigan";
const PAIRED_CLASS: &str = "FastSpeech2ConformerWithHifiGan";

struct Profile {
    key: &'static str,
    class: &'static str,
    rates: &'static [usize],
    kernels: &'static [usize],
    default_sample_rate: Option<u32>,
}

const SPEECHT5: Profile = Profile {
    key: "speecht5_hifigan",
    class: "SpeechT5HifiGan",
    rates: &[4; 4],
    kernels: &[8; 4],
    default_sample_rate: Some(16_000),
};
const FASTSPEECH2: Profile = Profile {
    key: "fastspeech2_conformer_hifigan",
    class: "FastSpeech2ConformerHifiGan",
    rates: &[8, 8, 2, 2],
    kernels: &[16, 16, 4, 4],
    default_sample_rate: None,
};

pub(crate) const SPEECHT5_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new(SPEECHT5.key).with_explicit_component("import_hifi_gan_checkpoint");
pub(crate) const LEGACY: FamilyRegistration =
    FamilyRegistration::new(ORIGINAL).with_explicit_component("import_hifi_gan_checkpoint");
pub(crate) const FASTSPEECH2_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new(FASTSPEECH2.key).with_explicit_component("import_hifi_gan_checkpoint");
pub(crate) const FASTSPEECH2_PAIRED: FamilyRegistration =
    FamilyRegistration::new(PAIRED).with_explicit_component("import_hifi_gan_checkpoint");

pub struct ImportedHifiGan {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub geometry: VocoderGeometry,
    /// Omitted when the source configuration does not specify a rate.
    pub sampling_rate: Option<u32>,
}

/// Import SpeechT5 or FastSpeech2-Conformer HiFi-GAN from Float32 dense SafeTensors.
/// A paired FastSpeech2-Conformer checkpoint contributes only its vocoder.
/// `spectrogram` is Float32 `[batch, frames, mel_bins]` in the checkpoint's
/// log-mel format, with a nonempty frame axis. `waveform` is Float32
/// `[batch, samples]`. This graph does not synthesize mel frames from text.
pub fn import_hifi_gan_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedHifiGan> {
    ensure!(
        options.context_limit.is_none(),
        "HiFi-GAN vocoding does not take a text context_limit; supply the log-mel spectrogram"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    let (config, profile, prefix, outer_dtype, outer_rate) = if identity.model_type == PAIRED {
        let paired: PairedConfig = serde_json::from_slice(&bytes).context(
            "read paired FastSpeech2-Conformer config.json; supply the original checkpoint",
        )?;
        ensure!(
            paired.architectures.as_slice() == [PAIRED_CLASS],
            "expected {PAIRED_CLASS}, got {:?}; use the original paired checkpoint",
            paired.architectures
        );
        let dtype = declared_dtype(paired.dtype.as_deref(), paired.torch_dtype.as_deref())?;
        (
            paired.vocoder_config,
            &FASTSPEECH2,
            "vocoder.",
            dtype,
            paired.sampling_rate,
        )
    } else {
        let config: Config = serde_json::from_slice(&bytes)
            .context("read HiFi-GAN config.json; supply the original vocoder config")?;
        let profile = match identity.model_type.as_str() {
            key if key == SPEECHT5.key => &SPEECHT5,
            key if key == FASTSPEECH2.key => &FASTSPEECH2,
            ORIGINAL
                if config
                    .architectures
                    .as_deref()
                    .is_some_and(|a| a == [FASTSPEECH2.class]) =>
            {
                &FASTSPEECH2
            }
            ORIGINAL => &SPEECHT5,
            model => anyhow::bail!(
                "HiFi-GAN does not support model_type={model:?}; supply a SpeechT5 or FastSpeech2-Conformer vocoder"
            ),
        };
        (config, profile, "", None, None)
    };
    let layout = config.validate(profile, outer_dtype, outer_rate)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (graph, geometry) = config
        .bind(&source, &layout, prefix)?
        .build(options.graph_limits)
        .context("build the standard ONNX HiFi-GAN graph; check convolution and mel geometry")?;
    let (artifact, weights) = bind_component(
        profile.key,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedHifiGan {
        graph: artifact.into_parts().0,
        weights,
        geometry,
        sampling_rate: layout.sampling_rate,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairedConfig {
    #[serde(rename = "model_type")]
    _model_type: IgnoredAny,
    #[serde(rename = "model_config")]
    _model_config: IgnoredAny,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    architectures: Vec<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    sampling_rate: Option<u32>,
    vocoder_config: Config,
}

#[derive(Deserialize)]
#[serde(default)]
struct Config {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    model_in_dim: usize,
    sampling_rate: Option<u32>,
    upsample_initial_channel: usize,
    upsample_rates: Option<Vec<usize>>,
    upsample_kernel_sizes: Option<Vec<usize>>,
    resblock_kernel_sizes: Vec<usize>,
    resblock_dilation_sizes: Option<Vec<Vec<usize>>>,
    leaky_relu_slope: f32,
    normalize_before: bool,
    add_cross_attention: Option<bool>,
    is_decoder: Option<bool>,
    is_encoder_decoder: Option<bool>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    use_bfloat16: Option<bool>,
    chunk_size_feed_forward: Option<usize>,
    pruned_heads: Option<BTreeMap<usize, Vec<usize>>>,
    #[serde(flatten)]
    metadata: BTreeMap<String, IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: None,
            architectures: None,
            dtype: None,
            torch_dtype: None,
            model_in_dim: 80,
            sampling_rate: None,
            upsample_initial_channel: 512,
            upsample_rates: None,
            upsample_kernel_sizes: None,
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: None,
            leaky_relu_slope: 0.1,
            normalize_before: true,
            add_cross_attention: None,
            is_decoder: None,
            is_encoder_decoder: None,
            output_attentions: None,
            output_hidden_states: None,
            use_bfloat16: None,
            chunk_size_feed_forward: None,
            pruned_heads: None,
            metadata: BTreeMap::new(),
        }
    }
}

struct Layout<'a> {
    model: &'static str,
    rates: &'a [usize],
    kernels: &'a [usize],
    dilations: Vec<&'a [usize]>,
    sampling_rate: Option<u32>,
}

impl Config {
    fn validate<'a>(
        &'a self,
        profile: &'a Profile,
        outer_dtype: Option<DataType>,
        outer_rate: Option<u32>,
    ) -> Result<Layout<'a>> {
        let model = profile.class;
        ensure!(
            self.architectures.as_deref().is_none_or(|a| a == [model])
                && self
                    .model_type
                    .as_deref()
                    .is_none_or(|t| t == profile.key || t == ORIGINAL),
            "expected {model} config, got architectures={:?}, model_type={:?}; supply the original vocoder config",
            self.architectures,
            self.model_type
        );
        ensure!(
            self.add_cross_attention != Some(true)
                && self.is_decoder != Some(true)
                && self.is_encoder_decoder != Some(true)
                && self.output_attentions != Some(true)
                && self.output_hidden_states != Some(true)
                && self.use_bfloat16 != Some(true)
                && self.chunk_size_feed_forward.unwrap_or(0) == 0
                && self.pruned_heads.as_ref().is_none_or(BTreeMap::is_empty),
            "{model} supports the original dense Float32 generator without cross-attention, decoder, pruning, auxiliary output or execution overrides"
        );
        if let Some(key) = self.metadata.keys().find(|key| {
            !checkpoint_metadata_field(key)
                && !matches!(
                    key.as_str(),
                    "eos_token_id"
                        | "begin_suppress_tokens"
                        | "suppress_tokens"
                        | "exponential_decay_length_penalty"
                        | "tf_legacy_loss"
                )
        }) {
            anyhow::bail!(
                "unsupported {model} config field {key:?}; restore the original vocoder metadata"
            );
        }
        let dtype = declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?;
        ensure!(
            dtype.or(outer_dtype) == Some(FLOAT)
                && dtype
                    .zip(outer_dtype)
                    .is_none_or(|(local, root)| local == root),
            "{model} needs explicitly declared original Float32 weights; got root {outer_dtype:?}, vocoder {dtype:?}"
        );
        ensure!(
            self.sampling_rate
                .zip(outer_rate)
                .is_none_or(|(local, root)| local == root),
            "{model} sampling_rate={:?} disagrees with paired rate {outer_rate:?}; restore the matching configuration",
            self.sampling_rate,
        );
        let sampling_rate = self
            .sampling_rate
            .or(outer_rate)
            .or(profile.default_sample_rate);
        let rates = self.upsample_rates.as_deref().unwrap_or(profile.rates);
        let kernels = self
            .upsample_kernel_sizes
            .as_deref()
            .unwrap_or(profile.kernels);
        let dilations = self.resblock_dilation_sizes.as_ref().map_or_else(
            || vec![&[1, 3, 5][..]; 3],
            |values| values.iter().map(Vec::as_slice).collect(),
        );
        let positive = |n: usize| n > 0 && i64::try_from(n).is_ok();
        ensure!(
            positive(self.model_in_dim)
                && positive(self.upsample_initial_channel)
                && sampling_rate.is_none_or(|rate| rate > 0)
                && self.leaky_relu_slope.is_finite(),
            "{model} requires positive mel bins, initial channels, a positive sample rate when specified and a finite slope; got {}, {}, {sampling_rate:?}, {}",
            self.model_in_dim,
            self.upsample_initial_channel,
            self.leaky_relu_slope,
        );
        ensure!(
            (1..=16).contains(&rates.len())
                && rates.len() == kernels.len()
                && rates.iter().zip(kernels).all(|(&stride, &kernel)| {
                    stride > 0 && stride <= kernel && positive(kernel)
                })
                && self.upsample_initial_channel >> rates.len() > 0,
            "{model} needs 1..=16 matching upsampling stages with positive channels after each halving and 0 < stride <= kernel; got strides {rates:?}, kernels {kernels:?}, initial channels {}",
            self.upsample_initial_channel
        );
        ensure!(
            (1..=16).contains(&self.resblock_kernel_sizes.len())
                && self.resblock_kernel_sizes.len() == dilations.len()
                && self
                    .resblock_kernel_sizes
                    .iter()
                    .zip(&dilations)
                    .all(|(&kernel, d)| {
                        positive(kernel)
                            && !kernel.is_multiple_of(2)
                            && (1..=32).contains(&d.len())
                            && d.iter().all(|&n| {
                                positive(n)
                                    && (kernel - 1)
                                        .checked_mul(n)
                                        .is_some_and(|p| i64::try_from(p).is_ok())
                            })
                    }),
            "{model} residual branches require matching odd kernel sizes and positive Int64-representable dilation schedules; got {:?} and {dilations:?}",
            self.resblock_kernel_sizes
        );
        Ok(Layout {
            model,
            rates,
            kernels,
            dilations,
            sampling_rate,
        })
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        layout: &Layout<'_>,
        prefix: &str,
    ) -> Result<HifiGanVocoder> {
        let model = layout.model;
        let role = |name| format!("{prefix}{name}");
        ensure!(
            source.tensors().count() <= 16_384,
            "{model} checkpoint exceeds the 16384-tensor limit; select a smaller original generator"
        );
        let mut roles = Roles {
            source: source.tensors().collect(),
            bindings: Default::default(),
            dtype: FLOAT,
            namespace: "",
        };
        let mean = roles.take_parameter(&role("mean"), &[self.model_in_dim])?;
        let scale = roles.take_parameter(&role("scale"), &[self.model_in_dim])?;
        let normalization = if self.normalize_before {
            for name in ["mean", "scale"] {
                let bytes = source
                    .tensor_bytes(&role(name))
                    .with_context(|| format!("restore original {model} {name} buffer"))?;
                ensure!(
                    bytes.chunks_exact(4).all(|bytes| {
                        let x = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                        x.is_finite() && (name != "scale" || x > 0.)
                    }),
                    "{model} normalization {name} must be finite (scale must also be positive); restore the original mel statistics"
                );
            }
            Some(VocoderNormalization { mean, scale })
        } else {
            None
        };
        let input = convolution(
            &mut roles,
            &role("conv_pre"),
            [self.upsample_initial_channel, self.model_in_dim, 7],
            self.upsample_initial_channel,
        )?;
        let mut stages = Vec::new();
        let mut channels = self.upsample_initial_channel;
        let mut block = 0;
        for (i, (&stride, &kernel)) in layout.rates.iter().zip(layout.kernels).enumerate() {
            let out = channels / 2;
            let upsample = convolution(
                &mut roles,
                &format!("{prefix}upsampler.{i}"),
                [channels, out, kernel],
                out,
            )?;
            let mut branches = Vec::new();
            for (&kernel, dilations) in self.resblock_kernel_sizes.iter().zip(&layout.dilations) {
                let shape = [out, out, kernel];
                let mut pairs = Vec::new();
                for (j, &dilation) in dilations.iter().enumerate() {
                    pairs.push(VocoderResidualPair {
                        dilated: convolution(
                            &mut roles,
                            &format!("{prefix}resblocks.{block}.convs1.{j}"),
                            shape,
                            out,
                        )?,
                        plain: convolution(
                            &mut roles,
                            &format!("{prefix}resblocks.{block}.convs2.{j}"),
                            shape,
                            out,
                        )?,
                        dilation,
                    });
                }
                branches.push(pairs);
                block += 1;
            }
            stages.push(VocoderUpsample {
                convolution: upsample,
                stride,
                branches,
            });
            channels = out;
        }
        let output = convolution(&mut roles, &role("conv_post"), [1, channels, 7], 1)?;
        let unexpected = roles
            .source
            .keys()
            .find(|key| prefix.is_empty() || !key.starts_with("model."));
        ensure!(
            unexpected.is_none(),
            "unexpected {model} checkpoint tensor {unexpected:?}; supply the original dense vocoder without weight parametrizations"
        );
        Ok(HifiGanVocoder {
            normalization,
            input,
            upsample: stages,
            output,
            residual_slope: self.leaky_relu_slope,
        })
    }
}

fn convolution(
    roles: &mut Roles<'_>,
    stem: &str,
    shape: [usize; 3],
    output: usize,
) -> Result<AudioConvolution> {
    Ok(AudioConvolution {
        weight: roles.take_parameter(&format!("{stem}.weight"), &shape)?,
        bias: roles.take_parameter(&format!("{stem}.bias"), &[output])?,
    })
}
