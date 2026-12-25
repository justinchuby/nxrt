use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype, dac,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::dac::{
        DacDecoder, DacUpsample,
        projected_rvq::{ProjectedCodebook, decode_projected_rvq},
    },
    nn::Linear,
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const MODEL: &str = "higgs_audio_v2_tokenizer";
pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new(MODEL)
    .with_explicit_component("import_higgs_audio_v2_decoder_checkpoint");

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    acoustic_model_config: Acoustic,
    semantic_model_config: Semantic,
    codebook_dim: NonZeroUsize,
    codebook_size: NonZeroUsize,
    sample_rate: NonZeroUsize,
    target_bandwidths: Vec<f64>,
}

#[derive(Deserialize)]
struct Acoustic {
    model_type: String,
    hidden_size: NonZeroUsize,
    decoder_hidden_size: NonZeroUsize,
    downsampling_ratios: Vec<usize>,
    upsampling_ratios: Vec<usize>,
}

#[derive(Deserialize)]
struct Semantic {
    hidden_size: NonZeroUsize,
}

pub struct ImportedHiggsAudioV2Decoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub sample_rate: usize,
    pub hop_length: usize,
    pub codebooks: usize,
}

/// Import original projected RVQ and unclipped DAC synthesis. Pass Int64
/// `audio_codes` in `[batch, codebooks, frames]` order; output is mono
/// `audio_values` with shape `[batch, 1, frames * hop_length]`.
pub fn import_higgs_audio_v2_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    codebooks: Option<NonZeroUsize>,
) -> Result<ImportedHiggsAudioV2Decoder> {
    ensure!(
        options.context_limit.is_none(),
        "Higgs Audio V2 decoder does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == MODEL,
        "Higgs Audio V2 decoder requires the original tokenizer config"
    );
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read original Higgs Audio V2 tokenizer and DAC geometry")?;
    ensure!(
        cfg.architectures
            .as_deref()
            .is_none_or(|a| a == ["HiggsAudioV2TokenizerModel"])
            && cfg.acoustic_model_config.model_type == "dac",
        "Higgs Audio V2 requires the original tokenizer architecture and DAC synthesis topology"
    );
    let dtype = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "Higgs Audio V2 decoder requires the original explicitly declared Float32 checkpoint"
    );
    let acoustic = cfg.acoustic_model_config;
    let stages = acoustic.upsampling_ratios.len();
    let decoder_width = acoustic.decoder_hidden_size.get();
    let product = |strides: &[usize]| strides.iter().try_fold(1usize, |a, &b| a.checked_mul(b));
    let hop = product(&acoustic.downsampling_ratios)
        .filter(|&x| x > 0 && i64::try_from(x).is_ok())
        .context("Higgs Audio V2 acoustic hop must be positive and fit Int64")?;
    ensure!(
        (1..=16).contains(&stages)
            && decoder_width.is_multiple_of(1 << stages)
            && product(&acoustic.upsampling_ratios) == Some(hop)
            && acoustic
                .upsampling_ratios
                .iter()
                .all(|&n| n >= 2 && n.checked_mul(2).is_some_and(|x| i64::try_from(x).is_ok())),
        "Higgs Audio V2 upsamples by the source hop using kernel twice the stride and halves channels at each stage"
    );
    let hidden = acoustic.hidden_size.get();
    let joined = hidden
        .checked_add(cfg.semantic_model_config.hidden_size.get())
        .filter(|&n| i64::try_from(n).is_ok())
        .context("Higgs Audio V2 latent width exceeds Int64")?;
    let sample_rate = cfg.sample_rate.get();
    let vocab = cfg.codebook_size.get();
    ensure!(
        vocab >= 2 && vocab.is_power_of_two() && i64::try_from(vocab).is_ok(),
        "Higgs Audio V2 codebook_size must be a power of two fitting Int64, got {vocab}"
    );
    let bandwidth = *cfg
        .target_bandwidths
        .last()
        .context("Higgs Audio V2 requires original target_bandwidths")?;
    let available = (1000. * bandwidth
        / (sample_rate.div_ceil(hop) as f64 * f64::from(vocab.ilog2())))
    .floor() as usize;
    let count = codebooks.map_or(available, NonZeroUsize::get);
    ensure!(
        bandwidth.is_finite()
            && bandwidth > 0.
            && (1..=512).contains(&available)
            && count <= available,
        "Higgs Audio V2 codebook prefix {count} does not fit the original bandwidth-derived count {available}"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::new(&source, "quantizer.quantizers.0.codebook.embed", dtype)?;
    let code_dim = cfg.codebook_dim.get();
    let mut books = Vec::with_capacity(count);
    for i in 0..count {
        let prefix = format!("quantizer.quantizers.{i}");
        books.push(ProjectedCodebook {
            table: roles.take_parameter(&format!("{prefix}.codebook.embed"), &[vocab, code_dim])?,
            output: linear(
                &mut roles,
                &format!("{prefix}.project_out"),
                joined,
                code_dim,
            )?,
        });
    }
    let projection = linear(&mut roles, "fc2", hidden, joined)?;
    let input = dac::convolution(
        &mut roles,
        "acoustic_decoder.conv1",
        [decoder_width, hidden, 7],
        decoder_width,
    )?;
    let mut channels = decoder_width;
    let mut upsample = Vec::with_capacity(stages);
    for (i, stride) in acoustic.upsampling_ratios.into_iter().enumerate() {
        let prefix = format!("acoustic_decoder.block.{i}");
        let out = channels / 2;
        upsample.push(DacUpsample {
            alpha: roles.take_parameter(&format!("{prefix}.snake1.alpha"), &[1, channels, 1])?,
            convolution: dac::convolution(
                &mut roles,
                &format!("{prefix}.conv_t1"),
                [channels, out, 2 * stride],
                out,
            )?,
            stride,
            residuals: dac::bind_residuals(&mut roles, &prefix, out)?,
        });
        channels = out;
    }
    let decoder = DacDecoder {
        input,
        upsample,
        output_alpha: roles.take_parameter("acoustic_decoder.snake1.alpha", &[1, channels, 1])?,
        output: dac::convolution(&mut roles, "acoustic_decoder.conv2", [1, channels, 7], 1)?,
    };
    let graph = decode_projected_rvq(&books, &projection, &decoder, options.graph_limits)
        .context("build the Higgs Audio V2 projected RVQ waveform with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "higgs_audio_v2_decoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedHiggsAudioV2Decoder {
        graph: artifact.into_parts().0,
        weights,
        sample_rate,
        hop_length: hop,
        codebooks: count,
    })
}

fn linear(roles: &mut Roles<'_>, stem: &str, out: usize, input: usize) -> Result<Linear> {
    Ok(Linear::new(
        roles.take_parameter(&format!("{stem}.weight"), &[out, input])?,
        Some(roles.take_parameter(&format!("{stem}.bias"), &[out])?),
        DataType::Float32,
    )?)
}
