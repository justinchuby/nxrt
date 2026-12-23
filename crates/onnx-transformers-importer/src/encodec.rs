//! Causal EnCodec decoding at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::encodec::{
    CodecAlignment, CodecConvolution, CodecConvolutionPolicy, CodecLstm, CodecPadding,
    CodecResidual, CodecUpsample, CodecWeights, EncodecDecoder,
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
    ensure!(
        options.context_limit.is_none(),
        "EnCodec decoding does not take a text context_limit; supply the code chunk"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    ensure!(
        identity.model_type == "encodec",
        "EnCodec decoder requires model_type=\"encodec\", got {:?}",
        identity.model_type
    );
    let config: Config = serde_json::from_slice(&bytes)
        .context("read EnCodec config.json; supply the original codec config")?;
    let profile = config.validate(codebooks)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = profile
        .bind(&source)?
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
    #[serde(rename = "chunk_length_s")]
    _chunk_length_s: Option<IgnoredAny>,
    #[serde(rename = "overlap")]
    _overlap: Option<IgnoredAny>,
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
            _chunk_length_s: None,
            _overlap: None,
            _name_or_path: None,
            _transformers_version: None,
        }
    }
}

struct Profile<'a> {
    config: &'a Config,
    codebooks: usize,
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

impl Config {
    fn validate(&self, codebooks: NonZeroUsize) -> Result<Profile<'_>> {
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
        let stored = (1000. * max_bandwidth
            / (frame_rate as f64 * self.codebook_size.ilog2() as f64))
            .floor();
        ensure!(
            (1. ..=512.).contains(&stored) && codebooks.get() as f64 <= stored,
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
            codebooks: codebooks.get(),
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
    fn bind(&self, source: &AdmittedSafeTensors) -> Result<EncodecDecoder> {
        ensure!(
            source.tensors().count() <= 16_384,
            "EnCodec checkpoint exceeds the 16384-tensor limit; supply a smaller original codec"
        );
        let c = self.config;
        let mut roles = Roles {
            source: source.tensors().collect(),
            bindings: Default::default(),
            dtype: FLOAT,
        };
        let codebooks = (0..self.codebooks)
            .map(|i| {
                roles.take_parameter(
                    &format!("quantizer.layers.{i}.codebook.embed"),
                    &[c.codebook_size, c.hidden_size],
                )
            })
            .collect::<Result<_>>()?;
        let mut channels = self.initial_channels;
        let input = convolution(
            &mut roles,
            "decoder.layers.0",
            [channels, c.hidden_size, c.kernel_size],
            channels,
            self.normalization,
        )?;
        let gates = channels
            .checked_mul(4)
            .filter(|&n| i64::try_from(n).is_ok())
            .context(
                "EnCodec recurrent gate width exceeds Int64; restore the original decoder filters",
            )?;
        let recurrent = (0..c.num_lstm_layers)
            .map(|i| {
                let prefix = "decoder.layers.1.lstm";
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
            .collect::<Result<_>>()?;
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
            let mut residuals = Vec::new();
            for &dilation in &self.dilations {
                let stem = format!("decoder.layers.{layer}");
                let bottleneck = out / c.compress;
                residuals.push(CodecResidual {
                    dilated: convolution(
                        &mut roles,
                        &format!("{stem}.block.1"),
                        [bottleneck, out, c.residual_kernel_size],
                        bottleneck,
                        self.normalization,
                    )?,
                    pointwise: convolution(
                        &mut roles,
                        &format!("{stem}.block.3"),
                        [out, bottleneck, 1],
                        out,
                        self.normalization,
                    )?,
                    shortcut: c
                        .use_conv_shortcut
                        .then(|| {
                            convolution(
                                &mut roles,
                                &format!("{stem}.shortcut"),
                                [out, out, 1],
                                out,
                                self.normalization,
                            )
                        })
                        .transpose()?,
                    dilation,
                });
                layer += 1;
            }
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
        if let Some(key) = roles.source.keys().find(|key| !self.unused(key)) {
            anyhow::bail!(
                "unexpected EnCodec decoder tensor {key:?}; restore the original checkpoint normalization layout"
            );
        }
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

    fn unused(&self, name: &str) -> bool {
        if name.starts_with("encoder.") {
            return true;
        }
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
                || (index >= self.codebooks && role == "embed"))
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
