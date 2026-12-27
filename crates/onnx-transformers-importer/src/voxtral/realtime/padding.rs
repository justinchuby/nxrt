use super::Config;
use crate::read_checkpoint_metadata;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path};

// Offline transcription gives the final word time to finish after the delay.
const OFFLINE_TAIL_TOKENS: usize = 10;

#[derive(Deserialize)]
struct Tekken {
    audio: Audio,
    special_tokens: Vec<SpecialToken>,
}

#[derive(Deserialize)]
struct Audio {
    sampling_rate: NonZeroUsize,
    frame_rate: f64,
    audio_encoding_config: Spectrogram,
    transcription_delay_ms: f64,
    streaming_n_left_pad_tokens: usize,
    transcription_format: String,
}

#[derive(Deserialize)]
struct Spectrogram {
    num_mel_bins: NonZeroUsize,
    hop_length: NonZeroUsize,
    window_size: NonZeroUsize,
}

#[derive(Deserialize)]
struct SpecialToken {
    rank: i64,
    token_str: String,
    is_control: bool,
}

/// Offline transcription padding from the checkpoint's original Tekken asset.
pub struct VoxtralRealtimePadding {
    pub sample_rate: usize,
    pub samples_per_token: NonZeroUsize,
    pub delay_tokens: usize,
    pub left_pad_tokens: usize,
    pub bos_id: i64,
    pub streaming_pad_id: i64,
}

/// Source-rate sample windows and token-prefix size for a single utterance.
#[derive(Debug, PartialEq, Eq)]
pub struct VoxtralRealtimeOfflinePlan {
    pub left_samples: usize,
    pub right_samples: usize,
    pub padded_samples: usize,
    /// One BOS followed by this many streaming-pad tokens.
    pub streaming_pad_tokens: usize,
}

impl VoxtralRealtimePadding {
    /// Resolve offline waveform padding without allocating PCM or token buffers.
    pub fn offline_plan(&self, samples: NonZeroUsize) -> Result<VoxtralRealtimeOfflinePlan> {
        let block = self.samples_per_token.get();
        let prompt_pads = self.left_pad_tokens.checked_add(self.delay_tokens)
            .context("Voxtral Realtime prefix count overflows; use the original tokenizer padding configuration")?;
        let left = self.left_pad_tokens.checked_mul(block)
            .context("Voxtral Realtime left padding overflows; use the original tokenizer padding configuration")?;
        let tail = self.delay_tokens.checked_add(1 + OFFLINE_TAIL_TOKENS)
            .and_then(|tokens| tokens.checked_mul(block))
            .context("Voxtral Realtime right padding overflows; use the original tokenizer delay configuration")?;
        let align = (block - samples.get() % block) % block;
        let right = tail
            .checked_add(align)
            .context("Voxtral Realtime aligned right padding overflows; shorten the input")?;
        let padded_samples = samples
            .get()
            .checked_add(left)
            .and_then(|n| n.checked_add(right))
            .context("Voxtral Realtime padded waveform length overflows; shorten the input")?;
        Ok(VoxtralRealtimeOfflinePlan {
            left_samples: left,
            right_samples: right,
            padded_samples,
            streaming_pad_tokens: prompt_pads,
        })
    }
}

/// Read the realtime audio timing and special-token IDs, without opening weights.
pub fn import_voxtral_realtime_padding(directory: &Path) -> Result<VoxtralRealtimePadding> {
    let model = Config::read(directory)?;
    Ok(read_padding(directory, &model)?.0)
}

pub(super) fn read_padding(
    directory: &Path,
    model: &Config,
) -> Result<(VoxtralRealtimePadding, NonZeroUsize)> {
    let bytes = read_checkpoint_metadata(directory, "tekken.json", 32 * 1024 * 1024)?;
    let tekken: Tekken = serde_json::from_slice(&bytes)
        .context("read Voxtral Realtime audio timing and special tokens from tekken.json")?;
    let audio = tekken.audio;
    let sample_rate = audio.sampling_rate.get();
    let samples_per_token = sample_rate as f64 / audio.frame_rate;
    let delay_tokens = audio.transcription_delay_ms / 1_000. * audio.frame_rate;
    ensure!(
        audio.transcription_format == "streaming"
            && samples_per_token.is_finite()
            && samples_per_token >= 1.
            && samples_per_token < usize::MAX as f64
            && samples_per_token.fract() == 0.
            && delay_tokens.is_finite()
            && delay_tokens >= 1.
            && delay_tokens < usize::MAX as f64
            && delay_tokens.fract() == 0.,
        "Voxtral Realtime tekken.json needs streaming format with an integral sample block and positive whole-token delay; got rate {sample_rate}, frame rate {}, delay {} ms",
        audio.frame_rate,
        audio.transcription_delay_ms
    );
    let samples_per_token = NonZeroUsize::new(samples_per_token as usize)
        .context("Voxtral Realtime sample block must be nonzero")?;
    let hop = audio.audio_encoding_config.hop_length.get();
    // The stem subsamples once by two, then the projector groups encoder rows.
    let (group, _, _) = model.projector_geometry()?;
    ensure!(
        hop.checked_mul(super::STEM_STRIDE)
            .and_then(|n| n.checked_mul(group.get()))
            == Some(samples_per_token.get())
            && audio.audio_encoding_config.num_mel_bins.get() == model.mel_bins(),
        "Voxtral Realtime tekken.json audio hop or mel bins disagree with config.json stem/projector geometry; use assets from the same checkpoint"
    );
    let id = |label| -> Result<i64> {
        let mut matches = tekken
            .special_tokens
            .iter()
            .filter(|token| token.token_str == label);
        let token = matches.next().with_context(|| {
            format!("missing Voxtral Realtime control token {label:?} in tekken.json")
        })?;
        ensure!(
            token.is_control && token.rank >= 0 && matches.next().is_none(),
            "Voxtral Realtime needs one nonnegative control ID for {label:?}; restore the original tekken.json"
        );
        Ok(token.rank)
    };
    let bos_id = id("<s>")?;
    let streaming_pad_id = id("[STREAMING_PAD]")?;
    ensure!(
        bos_id != streaming_pad_id,
        "Voxtral Realtime BOS and streaming-pad IDs must be distinct; restore the original tekken.json"
    );
    Ok((
        VoxtralRealtimePadding {
            sample_rate,
            samples_per_token,
            delay_tokens: delay_tokens as usize,
            left_pad_tokens: audio.streaming_n_left_pad_tokens,
            bos_id,
            streaming_pad_id,
        },
        audio.audio_encoding_config.window_size,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn voxtral_realtime_padding_resolves_prompt_and_offline_silence_windows() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), json!({
            "model_type": "voxtral_realtime",
            "audio_config": {"model_type": "voxtral_realtime_encoder", "hidden_size": 8, "num_mel_bins": 128},
            "text_config": {"model_type": "voxtral_realtime_text", "hidden_size": 8},
            "downsample_factor": 4
        }).to_string()).unwrap();
        let mut tekken = json!({
            "audio": {
                "sampling_rate": 16000, "frame_rate": 12.5,
                "audio_encoding_config": {"num_mel_bins": 128, "hop_length": 160, "window_size": 400},
                "transcription_delay_ms": 480,
                "streaming_n_left_pad_tokens": 32, "transcription_format": "streaming"
            },
            "special_tokens": [
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 32, "token_str": "[STREAMING_PAD]", "is_control": true}
            ]
        });
        let path = dir.path().join("tekken.json");
        std::fs::write(&path, tekken.to_string()).unwrap();
        let imported = import_voxtral_realtime_padding(dir.path()).unwrap();
        assert_eq!(
            (
                imported.sample_rate,
                imported.samples_per_token.get(),
                imported.delay_tokens
            ),
            (16_000, 1280, 6)
        );
        assert_eq!((imported.bos_id, imported.streaming_pad_id), (1, 32));
        assert_eq!(
            imported
                .offline_plan(NonZeroUsize::new(1280).unwrap())
                .unwrap(),
            VoxtralRealtimeOfflinePlan {
                left_samples: 40_960,
                right_samples: 21_760,
                padded_samples: 64_000,
                streaming_pad_tokens: 38
            }
        );
        let unaligned = imported
            .offline_plan(NonZeroUsize::new(1281).unwrap())
            .unwrap();
        assert_eq!(
            (unaligned.right_samples, unaligned.padded_samples),
            (23_039, 65_280)
        );
        assert!(imported.offline_plan(NonZeroUsize::MAX).is_err());

        tekken["audio"]["audio_encoding_config"]["hop_length"] = json!(320);
        std::fs::write(path, tekken.to_string()).unwrap();
        let error = import_voxtral_realtime_padding(dir.path())
            .err()
            .expect("incompatible mel hop");
        assert!(error.to_string().contains("stem/projector geometry"));
    }
}
