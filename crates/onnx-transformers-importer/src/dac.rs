//! DAC waveform coding at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::{
    audio_convolution::AudioConvolution,
    dac::{
        DacAnalysis, DacCodebook, DacDecoder, DacDownsample, DacEncoder, DacQuantizer, DacResidual,
        DacUpsample,
    },
};
use serde::{Deserialize, de::IgnoredAny};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const FLOAT: DataType = DataType::Float32;
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("dac").with_explicit_component("import_dac_decoder_checkpoint");

#[derive(Clone, Copy, Debug)]
pub enum DacDecoderInput {
    /// Int64 `audio_codes` `[batch, codebooks, frames]`; IDs must be in the
    /// checkpoint vocabulary. Only this prefix's weights are bound.
    Codes(NonZeroUsize),
    /// Float32 `quantized_representation` `[batch, hidden_size, frames]`.
    QuantizedRepresentation,
}

pub struct ImportedDacDecoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub sampling_rate: u32,
}

pub struct ImportedDacEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub sampling_rate: u32,
    /// Smallest input length that gives every downsampling stage a nonempty output.
    pub minimum_samples: usize,
}

/// Import inference-only DAC encoding from original dense Float32 SafeTensors.
/// Supply Float32 `input_values` `[batch, 1, samples]` of at least
/// `minimum_samples`. Select a nonempty prefix or omit it to use every
/// configured codebook. The outputs are Float32 `quantized_representation`
/// `[batch, hidden_size, frames]`, Int64 `audio_codes` `[batch, codebooks, frames]`,
/// and Float32 `projected_latents` `[batch, codebooks * codebook_dim, frames]`.
pub fn import_dac_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    codebooks: Option<NonZeroUsize>,
) -> Result<ImportedDacEncoder> {
    let config = read_config(directory, options)?;
    let (width, minimum_samples) = config.validate(codebooks)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = config
        .bind_encoder(
            &source,
            width,
            codebooks.map_or(config.n_codebooks, NonZeroUsize::get),
        )?
        .build(options.graph_limits)
        .context(
            "build the standard ONNX DAC encoder; check original waveform and codebook geometry",
        )?;
    let (artifact, weights) = bind_component(
        "dac_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedDacEncoder {
        graph: artifact.into_parts().0,
        weights,
        sampling_rate: config.sampling_rate,
        minimum_samples,
    })
}

/// Import inference-only waveform decoding from original dense Float32 DAC
/// SafeTensors. The selected input has a nonempty frame axis. `audio_values`
/// is Float32 `[batch, samples]`; each upsampling stage of stride `s`
/// produces `frames * s - (s % 2)` samples from its input frames.
pub fn import_dac_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    input: DacDecoderInput,
) -> Result<ImportedDacDecoder> {
    let config = read_config(directory, options)?;
    let count = match input {
        DacDecoderInput::Codes(count) => Some(count),
        DacDecoderInput::QuantizedRepresentation => None,
    };
    let (width, _) = config.validate(count)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = roles(&source)?;
    let decoder = config.bind_decoder(&mut roles, width)?;
    let codebooks = count
        .map(|count| {
            (0..count.get())
                .map(|i| config.bind_codebook(&mut roles, i, width))
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let graph = decoder
        .build(options.graph_limits, codebooks.as_deref())
        .context(
            "build the standard ONNX DAC decoder; check original waveform and codebook geometry",
        )?;
    let (artifact, weights) = bind_component(
        "dac_decoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedDacDecoder {
        graph: artifact.into_parts().0,
        weights,
        sampling_rate: config.sampling_rate,
    })
}

fn read_config(directory: &Path, options: ImportOptions) -> Result<Config> {
    ensure!(
        options.context_limit.is_none(),
        "DAC waveform coding does not take a text context_limit; supply waveform samples, audio codes, or quantized frames"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    ensure!(
        identity.model_type == "dac",
        "DAC requires model_type=\"dac\", got {:?}; use the original DAC config",
        identity.model_type
    );
    serde_json::from_slice(&bytes)
        .context("read DAC config.json; supply the original dense codec config")
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: Option<IgnoredAny>,
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    encoder_hidden_size: usize,
    decoder_hidden_size: usize,
    downsampling_ratios: Vec<usize>,
    upsampling_ratios: Option<Vec<usize>>,
    hidden_size: Option<usize>,
    n_codebooks: usize,
    codebook_size: usize,
    codebook_dim: usize,
    sampling_rate: u32,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    // Some original configs serialize a stale hop length. Use convolution geometry.
    #[serde(rename = "hop_length")]
    _hop_length: Option<IgnoredAny>,
    #[serde(rename = "quantizer_dropout")]
    _quantizer_dropout: Option<IgnoredAny>,
    #[serde(rename = "commitment_loss_weight")]
    _commitment_loss_weight: Option<IgnoredAny>,
    #[serde(rename = "codebook_loss_weight")]
    _codebook_loss_weight: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            _model_type: None,
            architectures: None,
            dtype: None,
            torch_dtype: None,
            encoder_hidden_size: 64,
            decoder_hidden_size: 1536,
            downsampling_ratios: vec![2, 4, 8, 8],
            upsampling_ratios: None,
            hidden_size: None,
            n_codebooks: 9,
            codebook_size: 1024,
            codebook_dim: 8,
            sampling_rate: 16_000,
            _name_or_path: None,
            _transformers_version: None,
            _hop_length: None,
            _quantizer_dropout: None,
            _commitment_loss_weight: None,
            _codebook_loss_weight: None,
        }
    }
}

impl Config {
    fn upsampling(&self) -> impl Iterator<Item = usize> + '_ {
        self.downsampling_ratios.iter().rev().copied()
    }

    fn validate(&self, count: Option<NonZeroUsize>) -> Result<(usize, usize)> {
        ensure!(
            self.architectures
                .as_deref()
                .is_none_or(|a| a == ["DacModel"]),
            "DAC expects DacModel, got {:?}; restore the original codec config",
            self.architectures
        );
        let dtype = declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?;
        ensure!(
            dtype == Some(FLOAT),
            "DAC requires explicitly declared original Float32 weights, got {dtype:?}; do not retype model tensors"
        );
        if let Some(count) = count {
            ensure!(
                count.get() <= self.n_codebooks,
                "DAC selected {count} codebooks but the config declares {}; select a nonempty original prefix",
                self.n_codebooks
            );
        }
        let positive = |n: usize| n > 0 && i64::try_from(n).is_ok();
        let stages = self.downsampling_ratios.len();
        let factor = u32::try_from(stages)
            .ok()
            .and_then(|shift| 1usize.checked_shl(shift));
        let width = factor
            .and_then(|factor| self.encoder_hidden_size.checked_mul(factor))
            .filter(|&n| positive(n))
            .context("DAC encoder_hidden_size times 2^stages must be positive and fit Int64; restore the original codec geometry")?;
        ensure!(
            stages > 0
                && positive(self.decoder_hidden_size)
                && factor.is_some_and(|factor| self.decoder_hidden_size >= factor)
                && self.hidden_size.is_none_or(|declared| declared == width)
                && self.sampling_rate > 0
                && (1..=16_384 / 3).contains(&self.n_codebooks)
                && positive(self.codebook_size)
                && self.codebook_size.is_power_of_two()
                && positive(self.codebook_dim),
            "invalid DAC config: decoder width {}, {stages} stages, hidden_size {:?} (derived {width}), sampling rate {}, codebooks {} of size {} and width {}; restore the original positive codec geometry",
            self.decoder_hidden_size,
            self.hidden_size,
            self.sampling_rate,
            self.n_codebooks,
            self.codebook_size,
            self.codebook_dim
        );
        ensure!(
            self.upsampling_ratios
                .as_ref()
                .is_none_or(|declared| declared.iter().copied().eq(self.upsampling()))
                && self
                    .upsampling()
                    .try_fold(1usize, |product, stride| {
                        if stride < 2 || !stride.checked_mul(2).is_some_and(positive) {
                            return None;
                        }
                        product.checked_mul(stride).filter(|&n| positive(n))
                    })
                    .is_some(),
            "DAC downsampling_ratios {:?} must be >= 2 with Int64 kernel and length products; upsampling_ratios {:?} must match their reverse",
            self.downsampling_ratios,
            self.upsampling_ratios
        );
        let minimum_samples = self
            .upsampling()
            .fold(1, |frames, stride| frames * stride - (stride % 2));
        Ok((width, minimum_samples))
    }

    fn bind_decoder(&self, roles: &mut Roles<'_>, width: usize) -> Result<DacDecoder> {
        let mut channels = self.decoder_hidden_size;
        let stem = convolution(roles, "decoder.conv1", [channels, width, 7], channels)?;
        let mut upsample = Vec::new();
        for (i, stride) in self.upsampling().enumerate() {
            let prefix = format!("decoder.block.{i}");
            let out = channels / 2;
            let alpha =
                roles.take_parameter(&format!("{prefix}.snake1.alpha"), &[1, channels, 1])?;
            let transposed = convolution(
                roles,
                &format!("{prefix}.conv_t1"),
                [channels, out, 2 * stride],
                out,
            )?;
            let residuals = bind_residuals(roles, &prefix, out)?;
            upsample.push(DacUpsample {
                alpha,
                convolution: transposed,
                stride,
                residuals,
            });
            channels = out;
        }
        let output_alpha = roles.take_parameter("decoder.snake1.alpha", &[1, channels, 1])?;
        let output = convolution(roles, "decoder.conv2", [1, channels, 7], 1)?;
        reject_leftover(roles, "decoder.")?;
        Ok(DacDecoder {
            input: stem,
            upsample,
            output_alpha,
            output,
        })
    }

    fn bind_encoder(
        &self,
        source: &AdmittedSafeTensors,
        width: usize,
        codebooks: usize,
    ) -> Result<DacEncoder> {
        let mut roles = roles(source)?;
        let analysis = bind_analysis(
            &mut roles,
            "encoder",
            self.encoder_hidden_size,
            width,
            &self.downsampling_ratios,
        )?;
        let mut quantizers = Vec::new();
        for i in 0..codebooks {
            let quantizer_input = convolution(
                &mut roles,
                &format!("quantizer.quantizers.{i}.in_proj"),
                [self.codebook_dim, width, 1],
                self.codebook_dim,
            )?;
            let codebook = self.bind_codebook(&mut roles, i, width)?;
            quantizers.push(DacQuantizer {
                input: quantizer_input,
                codebook,
            });
        }
        Ok(DacEncoder {
            analysis,
            quantizers,
        })
    }

    fn bind_codebook(&self, roles: &mut Roles<'_>, i: usize, width: usize) -> Result<DacCodebook> {
        let prefix = format!("quantizer.quantizers.{i}");
        Ok(DacCodebook {
            table: roles.take_parameter(
                &format!("{prefix}.codebook.weight"),
                &[self.codebook_size, self.codebook_dim],
            )?,
            projection: convolution(
                roles,
                &format!("{prefix}.out_proj"),
                [width, self.codebook_dim, 1],
                width,
            )?,
        })
    }
}

pub(crate) fn bind_analysis(
    roles: &mut Roles<'_>,
    root: &str,
    mut channels: usize,
    width: usize,
    ratios: &[usize],
) -> Result<DacAnalysis> {
    let input = convolution(roles, &format!("{root}.conv1"), [channels, 1, 7], channels)?;
    let mut downsample = Vec::with_capacity(ratios.len());
    for (i, &stride) in ratios.iter().enumerate() {
        let prefix = format!("{root}.block.{i}");
        let out = channels
            .checked_mul(2)
            .filter(|&n| i64::try_from(n).is_ok())
            .context("DAC encoder channel width exceeds Int64; restore checkpoint geometry")?;
        let kernel = stride
            .checked_mul(2)
            .filter(|&n| stride >= 2 && i64::try_from(n).is_ok())
            .context(
                "DAC encoder stride must be at least two and its doubled kernel must fit Int64",
            )?;
        downsample.push(DacDownsample {
            residuals: bind_residuals(roles, &prefix, channels)?,
            alpha: roles.take_parameter(&format!("{prefix}.snake1.alpha"), &[1, channels, 1])?,
            convolution: convolution(
                roles,
                &format!("{prefix}.conv1"),
                [out, channels, kernel],
                out,
            )?,
            stride,
        });
        channels = out;
    }
    let output_alpha = roles.take_parameter(&format!("{root}.snake1.alpha"), &[1, channels, 1])?;
    let output = convolution(roles, &format!("{root}.conv2"), [width, channels, 3], width)?;
    reject_leftover(roles, &format!("{root}."))?;
    Ok(DacAnalysis {
        input,
        downsample,
        output_alpha,
        output,
    })
}

fn roles(source: &AdmittedSafeTensors) -> Result<Roles<'_>> {
    ensure!(
        source.tensors().count() <= 16_384,
        "DAC checkpoint exceeds 16384 tensors; supply a smaller original codec"
    );
    Ok(Roles {
        source: source.tensors().collect(),
        bindings: Default::default(),
        dtype: FLOAT,
        namespace: "",
    })
}

pub(crate) fn bind_residuals(
    roles: &mut Roles<'_>,
    prefix: &str,
    width: usize,
) -> Result<Vec<DacResidual>> {
    [1, 3, 9]
        .into_iter()
        .enumerate()
        .map(|(i, dilation)| {
            let stem = format!("{prefix}.res_unit{}", i + 1);
            Ok(DacResidual {
                first_alpha: roles
                    .take_parameter(&format!("{stem}.snake1.alpha"), &[1, width, 1])?,
                dilated: convolution(roles, &format!("{stem}.conv1"), [width, width, 7], width)?,
                second_alpha: roles
                    .take_parameter(&format!("{stem}.snake2.alpha"), &[1, width, 1])?,
                pointwise: convolution(roles, &format!("{stem}.conv2"), [width, width, 1], width)?,
                dilation,
            })
        })
        .collect()
}

fn reject_leftover(roles: &Roles<'_>, namespace: &str) -> Result<()> {
    if let Some(key) = roles.source.keys().find(|key| key.starts_with(namespace)) {
        anyhow::bail!(
            "unexpected DAC tensor {key:?}; restore the original dense {namespace} layout"
        );
    }
    Ok(())
}

pub(crate) fn convolution(
    roles: &mut Roles<'_>,
    stem: &str,
    shape: [usize; 3],
    out: usize,
) -> Result<AudioConvolution> {
    Ok(AudioConvolution {
        weight: roles.take_parameter(&format!("{stem}.weight"), &shape)?,
        bias: roles.take_parameter(&format!("{stem}.bias"), &[out])?,
    })
}
