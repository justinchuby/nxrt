//! EnCodec chunk coding at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Parameter,
    models::encodec::{
        CodecAlignment, CodecConvolution, CodecConvolutionPolicy, CodecDownsample, CodecLstm,
        CodecPadding, CodecResidual, CodecUpsample, CodecWeights, EncodecDecoder, EncodecEncoder,
    },
};
use serde::{Deserialize, de::IgnoredAny};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const FLOAT: DataType = DataType::Float32;
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("encodec").with_explicit_component("import_encodec_decoder_checkpoint");

pub struct ImportedEncodecDecoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub codebooks: NonZeroUsize,
    pub codebook_size: usize,
    pub hop_length: usize,
    pub sampling_rate: u32,
    pub audio_channels: usize,
    pub requires_audio_scale: bool,
}

pub struct EncodecChunking {
    pub samples: usize,
    pub stride: usize,
}

pub struct ImportedEncodecEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub codebooks: NonZeroUsize,
    pub codebook_size: usize,
    pub hop_length: usize,
    pub sampling_rate: u32,
    pub audio_channels: usize,
    pub returns_audio_scale: bool,
    pub chunking: Option<EncodecChunking>,
}

/// Import a one-chunk EnCodec encoder. Supply Float32 `input_values` as
/// `[batch, audio_channels, samples]`, with padded samples already zeroed.
/// Select a checkpoint-supported bandwidth in kb/s, or omit it to use the
/// first configured bandwidth. `audio_codes` has shape
/// `[batch, codebooks, ceil(samples / hop_length)]`; scaled profiles also
/// return `audio_scale` `[batch, 1]`. The caller schedules audio chunks.
pub fn import_encodec_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    bandwidth: Option<f64>,
) -> Result<ImportedEncodecEncoder> {
    let config = read_config(directory, options)?;
    let profile = config.validate(Selection::Bandwidth(bandwidth))?;
    let chunking = config.chunking()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = profile
        .bind_encoder(&source)?
        .build(options.graph_limits)
        .context("build the standard ONNX EnCodec chunk encoder; check original codec geometry")?;
    let (artifact, weights) = bind_component(
        "encodec_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEncodecEncoder {
        graph: artifact.into_parts().0,
        weights,
        codebooks: profile.codebooks,
        codebook_size: config.codebook_size,
        hop_length: profile.hop_length,
        sampling_rate: config.sampling_rate,
        audio_channels: config.audio_channels,
        returns_audio_scale: config.normalize,
        chunking,
    })
}

/// Import one chunk's EnCodec decode graph.
/// `audio_codes` is Int64 `[batch, codebooks, frames]` with nonempty frames and
/// code IDs in `0..codebook_size`. `audio_values` is Float32
/// `[batch, audio_channels, frames * hop_length]`. The number of codebooks is
/// fixed to the selected prefix. Chunk overlap-add and final trimming belong
/// to the caller; each invocation starts with zero recurrent state.
/// For checkpoints with `normalize=true`, supply Float32 `audio_scale` as
/// `[batch, 1]`, using the corresponding chunk scale from the encoder.
pub fn import_encodec_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    codebooks: NonZeroUsize,
) -> Result<ImportedEncodecDecoder> {
    let config = read_config(directory, options)?;
    let profile = config.validate(Selection::Prefix(codebooks))?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = profile
        .bind_decoder(&source)?
        .build(options.graph_limits)
        .context("build the standard ONNX EnCodec chunk decoder; check original codec geometry")?;
    let (artifact, weights) = bind_component(
        "encodec_decoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEncodecDecoder {
        graph: artifact.into_parts().0,
        weights,
        codebooks,
        codebook_size: config.codebook_size,
        hop_length: profile.hop_length,
        sampling_rate: config.sampling_rate,
        audio_channels: config.audio_channels,
        requires_audio_scale: config.normalize,
    })
}

fn read_config(directory: &Path, options: ImportOptions) -> Result<Config> {
    ensure!(
        options.context_limit.is_none(),
        "EnCodec does not take a text context_limit; supply the audio or code chunk"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    ensure!(
        identity.model_type == "encodec",
        "EnCodec requires model_type=\"encodec\", got {:?}",
        identity.model_type
    );
    serde_json::from_slice(&bytes)
        .context("read EnCodec config.json; supply the original codec config")
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: Option<IgnoredAny>,
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    target_bandwidths: Vec<f64>,
    sampling_rate: u32,
    audio_channels: usize,
    normalize: bool,
    hidden_size: usize,
    num_filters: usize,
    num_residual_layers: usize,
    upsampling_ratios: Vec<usize>,
    norm_type: String,
    kernel_size: usize,
    last_kernel_size: usize,
    residual_kernel_size: usize,
    dilation_growth_rate: usize,
    use_causal_conv: bool,
    pad_mode: String,
    compress: usize,
    num_lstm_layers: usize,
    trim_right_ratio: f64,
    codebook_size: usize,
    codebook_dim: Option<usize>,
    use_conv_shortcut: bool,
    chunk_length_s: Option<f64>,
    overlap: Option<f64>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            _model_type: None,
            architectures: None,
            dtype: None,
            torch_dtype: None,
            target_bandwidths: vec![1.5, 3., 6., 12., 24.],
            sampling_rate: 24_000,
            audio_channels: 1,
            normalize: false,
            hidden_size: 128,
            num_filters: 32,
            num_residual_layers: 1,
            upsampling_ratios: vec![8, 5, 4, 2],
            norm_type: "weight_norm".into(),
            kernel_size: 7,
            last_kernel_size: 7,
            residual_kernel_size: 3,
            dilation_growth_rate: 2,
            use_causal_conv: true,
            pad_mode: "reflect".into(),
            compress: 2,
            num_lstm_layers: 2,
            trim_right_ratio: 1.,
            codebook_size: 1024,
            codebook_dim: None,
            use_conv_shortcut: true,
            chunk_length_s: None,
            overlap: None,
            _name_or_path: None,
            _transformers_version: None,
        }
    }
}

struct Profile<'a> {
    config: &'a Config,
    codebooks: NonZeroUsize,
    stored_codebooks: usize,
    hop_length: usize,
    initial_channels: usize,
    convolution_policy: CodecConvolutionPolicy,
    normalization: Normalization,
    dilations: Vec<usize>,
}

#[derive(Clone, Copy)]
enum Normalization {
    Weight,
    TimeGroup,
}

enum Selection {
    Prefix(NonZeroUsize),
    Bandwidth(Option<f64>),
}

impl Config {
    fn chunking(&self) -> Result<Option<EncodecChunking>> {
        let Some(seconds) = self.chunk_length_s else {
            return Ok(None);
        };
        let samples = (seconds * f64::from(self.sampling_rate)).trunc();
        let overlap = self.overlap.unwrap_or(0.);
        ensure!(
            samples >= 1.
                && samples < i64::MAX as f64
                && samples < usize::MAX as f64
                && (0. ..1.).contains(&overlap),
            "EnCodec requires a positive representable chunk_length_s and overlap in [0, 1); got {seconds} seconds and overlap {overlap}"
        );
        Ok(Some(EncodecChunking {
            samples: samples as usize,
            stride: ((1. - overlap) * samples).max(1.) as usize,
        }))
    }

    fn validate(&self, selection: Selection) -> Result<Profile<'_>> {
        ensure!(
            self.architectures
                .as_deref()
                .is_none_or(|a| a == ["EncodecModel"]),
            "expected original EncodecModel architecture, got {:?}",
            self.architectures
        );
        let dtype = declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?;
        ensure!(
            dtype == Some(FLOAT),
            "EnCodec chunk decode requires explicitly declared original Float32 weights, got {dtype:?}"
        );
        let normalization = match self.norm_type.as_str() {
            "weight_norm" => Normalization::Weight,
            "time_group_norm" => Normalization::TimeGroup,
            mode => anyhow::bail!(
                "unsupported EnCodec normalization {mode:?}; supply original weight_norm or time_group_norm weights"
            ),
        };
        let alignment = if self.use_causal_conv {
            CodecAlignment::Causal
        } else {
            ensure!(
                self.trim_right_ratio == 1.,
                "noncausal EnCodec requires the original trim_right_ratio=1.0, got {}",
                self.trim_right_ratio
            );
            CodecAlignment::Centered
        };
        let padding = match self.pad_mode.as_str() {
            "reflect" => CodecPadding::Reflect,
            "constant" => CodecPadding::Constant,
            pad => anyhow::bail!(
                "unsupported EnCodec decoder pad_mode={pad:?}; supply original reflect or constant padding"
            ),
        };
        let positive = |n: usize| n > 0 && i64::try_from(n).is_ok();
        ensure!(
            self.sampling_rate > 0
                && [
                    self.hidden_size,
                    self.num_filters,
                    self.audio_channels,
                    self.kernel_size,
                    self.last_kernel_size,
                    self.residual_kernel_size,
                    self.dilation_growth_rate
                ]
                .into_iter()
                .all(positive)
                && self.codebook_dim.is_none_or(|n| n == self.hidden_size)
                && self.codebook_size > 1
                && self.codebook_size.is_power_of_two()
                && positive(self.codebook_size)
                && (1..=16).contains(&self.num_lstm_layers)
                && self.num_residual_layers <= 32
                && (1..=16).contains(&self.upsampling_ratios.len())
                && (0. ..=1.).contains(&self.trim_right_ratio),
            "invalid EnCodec config: hidden/codebook widths {}/{:?}, vocabulary {}, channels {}/{}, sampling rate {}, kernels [{}, {}, {}], dilation rate {}, layers {}/{}, upsampling {:?}, trim ratio {}; restore original positive codec geometry",
            self.hidden_size,
            self.codebook_dim,
            self.codebook_size,
            self.num_filters,
            self.audio_channels,
            self.sampling_rate,
            self.kernel_size,
            self.last_kernel_size,
            self.residual_kernel_size,
            self.dilation_growth_rate,
            self.num_lstm_layers,
            self.num_residual_layers,
            self.upsampling_ratios,
            self.trim_right_ratio
        );
        ensure!(
            self.num_residual_layers == 0
                || (self.compress > 0 && self.compress <= self.num_filters),
            "EnCodec compress={} must preserve a positive residual bottleneck for final width {}; restore the original compression",
            self.compress,
            self.num_filters
        );
        let initial_channels = self
            .num_filters
            .checked_mul(1 << self.upsampling_ratios.len())
            .filter(|&n| positive(n))
            .context("EnCodec initial decoder channels exceed Int64")?;
        let hop_length = self.upsampling_ratios.iter().try_fold(1usize, |hop, &ratio| {
            ratio.checked_mul(2).filter(|&n| positive(n))?;
            hop.checked_mul(ratio).filter(|&n| positive(n))
        }).context("EnCodec upsampling ratios must be positive and their kernels and product must fit Int64")?;
        let frame_rate = (self.sampling_rate as usize).div_ceil(hop_length);
        ensure!(
            !self.target_bandwidths.is_empty()
                && self
                    .target_bandwidths
                    .iter()
                    .all(|n| n.is_finite() && *n > 0.),
            "EnCodec target_bandwidths must have finite positive rates, got {:?}",
            self.target_bandwidths
        );
        let max_bandwidth = self.target_bandwidths[self.target_bandwidths.len() - 1];
        let bits_per_frame = frame_rate as f64 * self.codebook_size.ilog2() as f64;
        let count = |bandwidth: f64| (1000. * bandwidth / bits_per_frame).floor();
        let stored = count(max_bandwidth);
        ensure!(
            (1. ..=512.).contains(&stored),
            "EnCodec maximum bandwidth {max_bandwidth} declares {stored} codebooks; select a valid original checkpoint"
        );
        let codebooks = match selection {
            Selection::Prefix(codebooks) => codebooks,
            Selection::Bandwidth(requested) => {
                let bandwidth = requested.unwrap_or(self.target_bandwidths[0]);
                ensure!(
                    self.target_bandwidths.contains(&bandwidth),
                    "EnCodec bandwidth {bandwidth} kb/s is unsupported; select one of {:?}",
                    self.target_bandwidths
                );
                let selected = count(bandwidth).max(1.);
                ensure!(
                    selected <= stored,
                    "EnCodec bandwidth {bandwidth} requires {selected} codebooks but the config declares {stored}"
                );
                NonZeroUsize::new(selected as usize)
                    .context("EnCodec selected an empty codebook prefix")?
            }
        };
        ensure!(
            codebooks.get() as f64 <= stored,
            "EnCodec requested {codebooks} codebooks; the config bandlimit {max_bandwidth} declares {stored}; select a valid original codebook prefix"
        );
        let dilations = (0..self.num_residual_layers)
            .map(|i| {
                self.dilation_growth_rate
                    .checked_pow(i as u32)
                    .filter(|&d| {
                        positive(d)
                            && (self.residual_kernel_size - 1)
                                .checked_mul(d)
                                .is_some_and(|n| n.checked_add(1).is_some_and(positive))
                    })
                    .with_context(|| {
                        format!(
                            "EnCodec residual effective kernel at dilation layer {i} exceeds Int64"
                        )
                    })
            })
            .collect::<Result<_>>()?;
        Ok(Profile {
            config: self,
            codebooks,
            stored_codebooks: stored as usize,
            hop_length,
            initial_channels,
            convolution_policy: CodecConvolutionPolicy { padding, alignment },
            normalization,
            dilations,
        })
    }
}

impl Profile<'_> {
    fn roles(source: &AdmittedSafeTensors) -> Result<Roles<'_>> {
        ensure!(
            source.tensors().count() <= 16_384,
            "EnCodec checkpoint exceeds the 16384-tensor limit; supply a smaller original codec"
        );
        Ok(Roles {
            source: source.tensors().collect(),
            bindings: Default::default(),
            dtype: FLOAT,
            namespace: "",
        })
    }

    fn bind_codebooks(&self, roles: &mut Roles<'_>) -> Result<Vec<Parameter>> {
        (0..self.codebooks.get())
            .map(|i| {
                roles.take_parameter(
                    &format!("quantizer.layers.{i}.codebook.embed"),
                    &[self.config.codebook_size, self.config.hidden_size],
                )
            })
            .collect()
    }

    fn bind_recurrent(
        &self,
        roles: &mut Roles<'_>,
        prefix: &str,
        channels: usize,
    ) -> Result<Vec<CodecLstm>> {
        let gates = channels
            .checked_mul(4)
            .filter(|&n| i64::try_from(n).is_ok())
            .context(
                "EnCodec recurrent gate width exceeds Int64; restore the original codec filters",
            )?;
        (0..self.config.num_lstm_layers)
            .map(|i| {
                Ok(CodecLstm {
                    input_weight: roles
                        .take_parameter(&format!("{prefix}.weight_ih_l{i}"), &[gates, channels])?,
                    hidden_weight: roles
                        .take_parameter(&format!("{prefix}.weight_hh_l{i}"), &[gates, channels])?,
                    input_bias: roles
                        .take_parameter(&format!("{prefix}.bias_ih_l{i}"), &[gates])?,
                    hidden_bias: roles
                        .take_parameter(&format!("{prefix}.bias_hh_l{i}"), &[gates])?,
                })
            })
            .collect()
    }

    fn bind_residuals(
        &self,
        roles: &mut Roles<'_>,
        prefix: &str,
        layer: &mut usize,
        channels: usize,
    ) -> Result<Vec<CodecResidual>> {
        let c = self.config;
        self.dilations
            .iter()
            .map(|&dilation| {
                let stem = format!("{prefix}.{}", *layer);
                *layer += 1;
                let bottleneck = channels / c.compress;
                Ok(CodecResidual {
                    dilated: convolution(
                        roles,
                        &format!("{stem}.block.1"),
                        [bottleneck, channels, c.residual_kernel_size],
                        bottleneck,
                        self.normalization,
                    )?,
                    pointwise: convolution(
                        roles,
                        &format!("{stem}.block.3"),
                        [channels, bottleneck, 1],
                        channels,
                        self.normalization,
                    )?,
                    shortcut: c
                        .use_conv_shortcut
                        .then(|| {
                            convolution(
                                roles,
                                &format!("{stem}.shortcut"),
                                [channels, channels, 1],
                                channels,
                                self.normalization,
                            )
                        })
                        .transpose()?,
                    dilation,
                })
            })
            .collect()
    }

    fn bind_encoder(&self, source: &AdmittedSafeTensors) -> Result<EncodecEncoder> {
        let c = self.config;
        let mut roles = Self::roles(source)?;
        let codebooks = self.bind_codebooks(&mut roles)?;
        let mut channels = c.num_filters;
        let input = convolution(
            &mut roles,
            "encoder.layers.0",
            [channels, c.audio_channels, c.kernel_size],
            channels,
            self.normalization,
        )?;
        let mut layer = 1;
        let mut downsample = Vec::new();
        for &stride in c.upsampling_ratios.iter().rev() {
            let residuals =
                self.bind_residuals(&mut roles, "encoder.layers", &mut layer, channels)?;
            layer += 1; // ELU before the strided convolution.
            let out = channels * 2;
            let convolution = convolution(
                &mut roles,
                &format!("encoder.layers.{layer}"),
                [out, channels, 2 * stride],
                out,
                self.normalization,
            )?;
            downsample.push(CodecDownsample {
                convolution,
                stride,
                residuals,
            });
            channels = out;
            layer += 1;
        }
        let recurrent = self.bind_recurrent(
            &mut roles,
            &format!("encoder.layers.{layer}.lstm"),
            channels,
        )?;
        let output = convolution(
            &mut roles,
            &format!("encoder.layers.{}", layer + 2),
            [c.hidden_size, channels, c.last_kernel_size],
            c.hidden_size,
            self.normalization,
        )?;
        self.verify_roles(&roles, "decoder.", "encoder")?;
        Ok(EncodecEncoder {
            audio_channels: c.audio_channels,
            input,
            downsample,
            recurrent,
            output,
            codebooks,
            convolution_policy: self.convolution_policy,
            audio_scale: c.normalize,
        })
    }

    fn bind_decoder(&self, source: &AdmittedSafeTensors) -> Result<EncodecDecoder> {
        let c = self.config;
        let mut roles = Self::roles(source)?;
        let codebooks = self.bind_codebooks(&mut roles)?;
        let mut channels = self.initial_channels;
        let input = convolution(
            &mut roles,
            "decoder.layers.0",
            [channels, c.hidden_size, c.kernel_size],
            channels,
            self.normalization,
        )?;
        let recurrent = self.bind_recurrent(&mut roles, "decoder.layers.1.lstm", channels)?;
        let mut layer = 2;
        let mut upsample = Vec::new();
        for &stride in &c.upsampling_ratios {
            layer += 1; // ELU is an unweighted entry in the source ModuleList.
            let out = channels / 2;
            let up = convolution(
                &mut roles,
                &format!("decoder.layers.{layer}"),
                [channels, out, 2 * stride],
                out,
                self.normalization,
            )?;
            layer += 1;
            let residuals = self.bind_residuals(&mut roles, "decoder.layers", &mut layer, out)?;
            upsample.push(CodecUpsample {
                convolution: up,
                stride,
                trim_right: match self.convolution_policy.alignment {
                    CodecAlignment::Causal => (stride as f64 * c.trim_right_ratio).ceil() as usize,
                    CodecAlignment::Centered => stride / 2,
                },
                residuals,
            });
            channels = out;
        }
        let output = convolution(
            &mut roles,
            &format!("decoder.layers.{}", layer + 1),
            [c.audio_channels, channels, c.last_kernel_size],
            c.audio_channels,
            self.normalization,
        )?;
        self.verify_roles(&roles, "encoder.", "decoder")?;
        Ok(EncodecDecoder {
            codebooks,
            input,
            recurrent,
            upsample,
            output,
            convolution_policy: self.convolution_policy,
            audio_scale: c.normalize,
        })
    }

    fn verify_roles(&self, roles: &Roles<'_>, unused_prefix: &str, component: &str) -> Result<()> {
        if let Some(key) = roles
            .source
            .keys()
            .find(|key| !key.starts_with(unused_prefix) && !self.unused_quantizer_role(key))
        {
            anyhow::bail!(
                "unexpected EnCodec {component} tensor {key:?}; restore the original checkpoint normalization layout"
            );
        }
        Ok(())
    }

    fn unused_quantizer_role(&self, name: &str) -> bool {
        let Some((index, role)) = name
            .strip_prefix("quantizer.layers.")
            .and_then(|s| s.split_once(".codebook."))
        else {
            return false;
        };
        let Ok(index) = index.parse::<usize>() else {
            return false;
        };
        index < self.stored_codebooks
            && (matches!(role, "inited" | "cluster_size" | "embed_avg")
                || (index >= self.codebooks.get() && role == "embed"))
    }
}

fn convolution(
    roles: &mut Roles<'_>,
    stem: &str,
    shape: [usize; 3],
    out: usize,
    normalization: Normalization,
) -> Result<CodecConvolution> {
    let conv = format!("{stem}.conv");
    let bias = roles.take_parameter(&format!("{conv}.bias"), &[out])?;
    let weights = match normalization {
        Normalization::Weight => normalized_weights(roles, &conv, shape)?,
        Normalization::TimeGroup => CodecWeights::TimeGroupNormalized {
            weight: roles.take_parameter(&format!("{conv}.weight"), &shape)?,
            scale: roles.take_parameter(&format!("{stem}.norm.weight"), &[out])?,
            shift: roles.take_parameter(&format!("{stem}.norm.bias"), &[out])?,
        },
    };
    Ok(CodecConvolution { weights, bias })
}

fn normalized_weights(
    roles: &mut Roles<'_>,
    stem: &str,
    shape: [usize; 3],
) -> Result<CodecWeights> {
    let legacy = [format!("{stem}.weight_g"), format!("{stem}.weight_v")];
    let modern = [
        format!("{stem}.parametrizations.weight.original0"),
        format!("{stem}.parametrizations.weight.original1"),
    ];
    let has = |names: &[String; 2]| {
        names
            .iter()
            .any(|name| roles.source.contains_key(name.as_str()))
    };
    let [g, v] = match (has(&legacy), has(&modern)) {
        (true, false) => legacy,
        (false, true) => modern,
        _ => anyhow::bail!(
            "EnCodec {stem} requires one original weight-normalization pair; do not mix legacy and parametrized weights"
        ),
    };
    Ok(CodecWeights::WeightNormalized {
        magnitude: roles.take_parameter(&g, &[shape[0], 1, 1])?,
        direction: roles.take_parameter(&v, &shape)?,
    })
}
