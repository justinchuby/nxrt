//! SpeechT5 HiFi-GAN at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
pub use nxrt_mobius::models::hifi_gan::VocoderGeometry;
use nxrt_mobius::models::hifi_gan::{
    HifiGanVocoder, VocoderConvolution, VocoderNormalization, VocoderResidualPair, VocoderUpsample,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{path::Path, sync::Arc};

const MODEL: &str = "SpeechT5HifiGan";
const FLOAT: DataType = DataType::Float32;
const CURRENT: &str = "speecht5_hifigan";
const ORIGINAL: &str = "hifigan";

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new(CURRENT).with_explicit_component("import_speecht5_vocoder_checkpoint");
pub(crate) const LEGACY: FamilyRegistration =
    FamilyRegistration::new(ORIGINAL).with_explicit_component("import_speecht5_vocoder_checkpoint");

pub struct ImportedSpeechT5Vocoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub geometry: VocoderGeometry,
    pub sampling_rate: u32,
}

/// Import SpeechT5 HiFi-GAN from local original Float32 dense SafeTensors weights.
/// `spectrogram` is Float32 `[batch, frames, mel_bins]` in the checkpoint's
/// log-mel format, with a nonempty frame axis. `waveform` is Float32
/// `[batch, samples]`. This graph does not synthesize mel frames from text.
pub fn import_speecht5_vocoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSpeechT5Vocoder> {
    ensure!(
        options.context_limit.is_none(),
        "SpeechT5 vocoding does not take a text context_limit; supply the log-mel spectrogram"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    ensure!(
        matches!(identity.model_type.as_str(), CURRENT | ORIGINAL),
        "SpeechT5 vocoding requires {CURRENT:?} or original {ORIGINAL:?}, got {:?}; supply a vocoder rather than a SpeechT5 encoder-decoder checkpoint",
        identity.model_type
    );
    let config: Config = serde_json::from_slice(&bytes)
        .context("read SpeechT5 HiFi-GAN config.json; supply the original vocoder config")?;
    config.validate()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (graph, geometry) = config
        .bind(&source)?
        .build(options.graph_limits)
        .context("build the standard ONNX HiFi-GAN graph; check convolution and mel geometry")?;
    let (artifact, weights) = bind_component(
        CURRENT,
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSpeechT5Vocoder {
        graph: artifact.into_parts().0,
        weights,
        geometry,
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
    model_in_dim: usize,
    sampling_rate: u32,
    upsample_initial_channel: usize,
    upsample_rates: Vec<usize>,
    upsample_kernel_sizes: Vec<usize>,
    resblock_kernel_sizes: Vec<usize>,
    resblock_dilation_sizes: Vec<Vec<usize>>,
    leaky_relu_slope: f32,
    normalize_before: bool,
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
            _model_type: None,
            architectures: None,
            dtype: None,
            torch_dtype: None,
            model_in_dim: 80,
            sampling_rate: 16_000,
            upsample_initial_channel: 512,
            upsample_rates: vec![4; 4],
            upsample_kernel_sizes: vec![8; 4],
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5]; 3],
            leaky_relu_slope: 0.1,
            normalize_before: true,
            _initializer_range: None,
            _name_or_path: None,
            _transformers_version: None,
        }
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.architectures.as_deref().is_none_or(|a| a == [MODEL]),
            "expected {MODEL} architectures, got {:?}; supply the original vocoder config",
            self.architectures
        );
        let dtype = declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?;
        ensure!(
            dtype == Some(FLOAT),
            "{MODEL} needs explicitly declared original Float32 weights, got {dtype:?}; do not retype the checkpoint"
        );
        let positive = |n: usize| n > 0 && i64::try_from(n).is_ok();
        ensure!(
            positive(self.model_in_dim)
                && positive(self.upsample_initial_channel)
                && self.sampling_rate > 0
                && self.leaky_relu_slope.is_finite(),
            "{MODEL} requires positive mel bins, initial channels and sample rate and a finite slope; got {}, {}, {}, {}",
            self.model_in_dim,
            self.upsample_initial_channel,
            self.sampling_rate,
            self.leaky_relu_slope,
        );
        ensure!(
            (1..=16).contains(&self.upsample_rates.len())
                && self.upsample_rates.len() == self.upsample_kernel_sizes.len()
                && self
                    .upsample_rates
                    .iter()
                    .zip(&self.upsample_kernel_sizes)
                    .all(|(&stride, &kernel)| {
                        stride > 0 && stride <= kernel && positive(kernel)
                    })
                && self.upsample_initial_channel >> self.upsample_rates.len() > 0,
            "{MODEL} needs 1..=16 matching upsampling stages with positive channels after each halving and 0 < stride <= kernel; got strides {:?}, kernels {:?}, initial channels {}",
            self.upsample_rates,
            self.upsample_kernel_sizes,
            self.upsample_initial_channel
        );
        ensure!(
            (1..=16).contains(&self.resblock_kernel_sizes.len())
                && self.resblock_kernel_sizes.len() == self.resblock_dilation_sizes.len()
                && self
                    .resblock_kernel_sizes
                    .iter()
                    .zip(&self.resblock_dilation_sizes)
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
            "{MODEL} residual branches require matching odd kernel sizes and positive Int64-representable dilation schedules; got {:?} and {:?}",
            self.resblock_kernel_sizes,
            self.resblock_dilation_sizes
        );
        Ok(())
    }

    fn bind(&self, source: &AdmittedSafeTensors) -> Result<HifiGanVocoder> {
        ensure!(
            source.tensors().count() <= 16_384,
            "{MODEL} checkpoint exceeds the 16384-tensor limit; select a smaller original generator"
        );
        let mut roles = Roles {
            source: source.tensors().collect(),
            bindings: Default::default(),
            dtype: FLOAT,
        };
        let mean = roles.take_parameter("mean", &[self.model_in_dim])?;
        let scale = roles.take_parameter("scale", &[self.model_in_dim])?;
        let normalization = if self.normalize_before {
            for name in ["mean", "scale"] {
                let bytes = source
                    .tensor_bytes(name)
                    .with_context(|| format!("restore original {MODEL} {name} buffer"))?;
                ensure!(
                    bytes.chunks_exact(4).all(|bytes| {
                        let x = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                        x.is_finite() && (name != "scale" || x > 0.)
                    }),
                    "{MODEL} normalization {name} must be finite (scale must also be positive); restore the original mel statistics"
                );
            }
            Some(VocoderNormalization { mean, scale })
        } else {
            None
        };
        let input = convolution(
            &mut roles,
            "conv_pre",
            [self.upsample_initial_channel, self.model_in_dim, 7],
            self.upsample_initial_channel,
        )?;
        let mut stages = Vec::new();
        let mut channels = self.upsample_initial_channel;
        let mut block = 0;
        for (i, (&stride, &kernel)) in self
            .upsample_rates
            .iter()
            .zip(&self.upsample_kernel_sizes)
            .enumerate()
        {
            let out = channels / 2;
            let upsample = convolution(
                &mut roles,
                &format!("upsampler.{i}"),
                [channels, out, kernel],
                out,
            )?;
            let mut branches = Vec::new();
            for (&kernel, dilations) in self
                .resblock_kernel_sizes
                .iter()
                .zip(&self.resblock_dilation_sizes)
            {
                let shape = [out, out, kernel];
                let mut pairs = Vec::new();
                for (j, &dilation) in dilations.iter().enumerate() {
                    pairs.push(VocoderResidualPair {
                        dilated: convolution(
                            &mut roles,
                            &format!("resblocks.{block}.convs1.{j}"),
                            shape,
                            out,
                        )?,
                        plain: convolution(
                            &mut roles,
                            &format!("resblocks.{block}.convs2.{j}"),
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
        let output = convolution(&mut roles, "conv_post", [1, channels, 7], 1)?;
        ensure!(
            roles.source.is_empty(),
            "unexpected {MODEL} checkpoint tensor {:?}; supply the original dense vocoder without weight parametrizations",
            roles.source.keys().next()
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
) -> Result<VocoderConvolution> {
    Ok(VocoderConvolution {
        weight: roles.take_parameter(&format!("{stem}.weight"), &shape)?,
        bias: roles.take_parameter(&format!("{stem}.bias"), &[output])?,
    })
}
