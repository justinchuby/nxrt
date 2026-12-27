use super::{Config, VoxtralRealtimePadding, padding};
use crate::read_checkpoint_metadata;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path};

#[derive(Deserialize)]
struct Processor {
    processor_class: String,
    feature_extractor: FeatureExtractor,
}

#[derive(Deserialize)]
struct FeatureExtractor {
    feature_extractor_type: String,
    feature_size: NonZeroUsize,
    sampling_rate: u32,
    hop_length: NonZeroUsize,
    n_fft: NonZeroUsize,
    win_length: NonZeroUsize,
    padding_value: f32,
    padding_side: Option<String>,
    #[serde(default = "default_reference")]
    global_log_mel_max: Option<f32>,
}

fn default_reference() -> Option<f32> {
    Some(1.5)
}

/// Waveform padding and centered periodic-Hann, Slaney log-mel geometry.
/// `log_reference: None` selects clip-peak normalization.
pub struct VoxtralRealtimeInputProfile {
    pub padding: VoxtralRealtimePadding,
    pub sample_rate: u32,
    pub mel_bins: usize,
    pub hop_length: usize,
    pub fft_length: usize,
    pub log_reference: Option<f32>,
    /// Group this many contiguous mel frames per audio-graph input block.
    pub mel_frames_per_token: usize,
}

/// Read and cross-check the original processor, tokenizer and model geometry.
/// No checkpoint weights are opened.
pub fn import_voxtral_realtime_input_profile(
    directory: &Path,
) -> Result<VoxtralRealtimeInputProfile> {
    let model = Config::read(directory)?;
    let (padding, tokenizer_window) = padding::read_padding(directory, &model)?;
    let bytes = read_checkpoint_metadata(directory, "processor_config.json", 1024 * 1024)?;
    let processor: Processor = serde_json::from_slice(&bytes)
        .context("read Voxtral Realtime feature_extractor from processor_config.json")?;
    let cfg = processor.feature_extractor;
    ensure!(
        processor.processor_class == "VoxtralRealtimeProcessor"
            && cfg.feature_extractor_type == "VoxtralRealtimeFeatureExtractor",
        "Voxtral Realtime requires VoxtralRealtimeProcessor/VoxtralRealtimeFeatureExtractor; use the original processor_config.json"
    );
    ensure!(
        cfg.padding_side
            .as_deref()
            .is_none_or(|side| side == "right")
            && cfg.padding_value == 0.
            && cfg.n_fft == cfg.win_length
            && cfg.n_fft.get() >= 2
            && cfg.n_fft.get().is_multiple_of(2)
            && cfg.hop_length <= cfg.n_fft
            && cfg.global_log_mel_max.is_none_or(f32::is_finite),
        "Voxtral Realtime requires zero right padding, equal even FFT/window lengths, hop no larger than FFT, and a finite or null log-mel reference; check processor_config.json"
    );
    let (projector_group, _, _) = model.projector_geometry()?;
    let mel_frames_per_token = projector_group.get().checked_mul(super::STEM_STRIDE)
        .context("Voxtral Realtime mel frames per token overflow; restore the original projector geometry")?;
    ensure!(
        cfg.win_length == tokenizer_window,
        "Voxtral Realtime processor window {} disagrees with Tekken window_size {}; use processor_config.json and tekken.json from the same revision",
        cfg.win_length,
        tokenizer_window
    );
    ensure!(
        cfg.sampling_rate == 16_000,
        "Voxtral Realtime processor rate {} is unsupported: its fixed 8 kHz mel limit must equal Nyquist; use the original 16 kHz processor",
        cfg.sampling_rate
    );
    ensure!(
        cfg.feature_size.get() == model.mel_bins()
            && usize::try_from(cfg.sampling_rate).ok() == Some(padding.sample_rate)
            && cfg.hop_length.get().checked_mul(mel_frames_per_token)
                == Some(padding.samples_per_token.get()),
        "Voxtral Realtime processor rate {}, mel bins {} or hop {} disagree with the tokenizer and model; use processor_config.json, tekken.json and config.json from the same revision",
        cfg.sampling_rate,
        cfg.feature_size,
        cfg.hop_length
    );
    Ok(VoxtralRealtimeInputProfile {
        padding,
        sample_rate: cfg.sampling_rate,
        mel_bins: cfg.feature_size.get(),
        hop_length: cfg.hop_length.get(),
        fft_length: cfg.n_fft.get(),
        log_reference: cfg.global_log_mel_max,
        mel_frames_per_token,
    })
}
