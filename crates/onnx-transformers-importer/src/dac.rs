//! DAC waveform synthesis at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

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
    dac::{DacCodebook, DacDecoder, DacResidual, DacUpsample},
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
    ensure!(
        options.context_limit.is_none(),
        "DAC waveform decoding does not take a text context_limit; supply audio codes or quantized frames"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    ensure!(
        identity.model_type == "dac",
        "DAC decoding requires model_type=\"dac\", got {:?}; use the original DAC config",
        identity.model_type
    );
    let config: Config = serde_json::from_slice(&bytes)
        .context("read DAC config.json; supply the original dense codec config")?;
    let width = config.validate(input)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (decoder, codebooks) = config.bind(&source, width, input)?;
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
    // Some original configs serialize a stale hop length. Decode geometry is
    // determined by the actual transpose convolutions and their padding.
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

    fn validate(&self, input: DacDecoderInput) -> Result<usize> {
        ensure!(
            self.architectures
                .as_deref()
                .is_none_or(|a| a == ["DacModel"]),
            "DAC decoding expects DacModel, got {:?}; restore the original codec config",
            self.architectures
        );
        let dtype = declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?;
        ensure!(
            dtype == Some(FLOAT),
            "DAC decoding requires explicitly declared original Float32 weights, got {dtype:?}; do not retype model tensors"
        );
        if let DacDecoderInput::Codes(count) = input {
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
        Ok(width)
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        width: usize,
        input: DacDecoderInput,
    ) -> Result<(DacDecoder, Option<Vec<DacCodebook>>)> {
        ensure!(
            source.tensors().count() <= 16_384,
            "DAC checkpoint exceeds 16384 tensors; supply a smaller original codec"
        );
        let mut roles = Roles {
            source: source.tensors().collect(),
            bindings: Default::default(),
            dtype: FLOAT,
        };
        let mut channels = self.decoder_hidden_size;
        let stem = convolution(&mut roles, "decoder.conv1", [channels, width, 7], channels)?;
        let mut upsample = Vec::new();
        for (i, stride) in self.upsampling().enumerate() {
            let prefix = format!("decoder.block.{i}");
            let out = channels / 2;
            let alpha =
                roles.take_parameter(&format!("{prefix}.snake1.alpha"), &[1, channels, 1])?;
            let transposed = convolution(
                &mut roles,
                &format!("{prefix}.conv_t1"),
                [channels, out, 2 * stride],
                out,
            )?;
            let mut residuals = Vec::new();
            for (i, dilation) in [1, 3, 9].into_iter().enumerate() {
                let stem = format!("{prefix}.res_unit{}", i + 1);
                residuals.push(DacResidual {
                    first_alpha: roles
                        .take_parameter(&format!("{stem}.snake1.alpha"), &[1, out, 1])?,
                    dilated: convolution(&mut roles, &format!("{stem}.conv1"), [out, out, 7], out)?,
                    second_alpha: roles
                        .take_parameter(&format!("{stem}.snake2.alpha"), &[1, out, 1])?,
                    pointwise: convolution(
                        &mut roles,
                        &format!("{stem}.conv2"),
                        [out, out, 1],
                        out,
                    )?,
                    dilation,
                });
            }
            upsample.push(DacUpsample {
                alpha,
                convolution: transposed,
                stride,
                residuals,
            });
            channels = out;
        }
        let output_alpha = roles.take_parameter("decoder.snake1.alpha", &[1, channels, 1])?;
        let output = convolution(&mut roles, "decoder.conv2", [1, channels, 7], 1)?;
        if let Some(key) = roles.source.keys().find(|key| key.starts_with("decoder.")) {
            anyhow::bail!(
                "unexpected DAC decoder tensor {key:?}; restore the original dense decoder layout"
            );
        }
        let codebooks = match input {
            DacDecoderInput::Codes(count) => {
                let mut codebooks = Vec::new();
                for i in 0..count.get() {
                    let prefix = format!("quantizer.quantizers.{i}");
                    codebooks.push(DacCodebook {
                        table: roles.take_parameter(
                            &format!("{prefix}.codebook.weight"),
                            &[self.codebook_size, self.codebook_dim],
                        )?,
                        projection: convolution(
                            &mut roles,
                            &format!("{prefix}.out_proj"),
                            [width, self.codebook_dim, 1],
                            width,
                        )?,
                    });
                }
                Some(codebooks)
            }
            DacDecoderInput::QuantizedRepresentation => None,
        };
        Ok((
            DacDecoder {
                input: stem,
                upsample,
                output_alpha,
                output,
            },
            codebooks,
        ))
    }
}

fn convolution(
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
