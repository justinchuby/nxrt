use super::VoxtralRealtimeInputProfile;
use anyhow::{Context, Result, ensure};
use std::{num::NonZeroUsize, ops::Range};

/// Sample windows for one stream of mono PCM at the admitted processor rate.
/// Offsets are relative to the real waveform, excluding prepended silence.
#[derive(Debug)]
pub struct VoxtralRealtimeStreamingPlan {
    /// Silence to prepend to the first window only.
    pub left_samples: usize,
    /// Real samples required for the first, centered analysis.
    pub first_samples: usize,
    /// Number of mel frames returned by that first analysis.
    pub first_mel_frames: usize,
    first_continuation_start: usize,
    continuation_samples: usize,
    samples_per_token: usize,
}

/// Final bounds for a nonempty live utterance with an offline-equivalent
/// generation budget. Does not change the live PCM analysis recipe.
#[derive(Debug, PartialEq, Eq)]
pub struct VoxtralRealtimeStreamEnd {
    /// Total continuation windows after prefill, including already processed windows.
    pub continuation_count: usize,
    /// Minimum silence to append after the last real sample so every planned
    /// window is available. Does not include the left prefill silence.
    pub right_samples: usize,
}

impl VoxtralRealtimeStreamingPlan {
    /// Return the uncentered PCM window for a zero-based continuation after
    /// the first window. Adjacent windows deliberately overlap.
    pub fn continuation_range(&self, index: usize) -> Result<Range<usize>> {
        let start = index
            .checked_mul(self.samples_per_token)
            .and_then(|delta| self.first_continuation_start.checked_add(delta))
            .context("Voxtral Realtime continuation start overflows; bound the stream length")?;
        let end = start
            .checked_add(self.continuation_samples)
            .context("Voxtral Realtime continuation end overflows; bound the stream length")?;
        Ok(start..end)
    }
}

impl VoxtralRealtimeInputProfile {
    /// Close a live stream using the offline plan's generation budget.
    /// A stream that closes before prefill is ready may complete it with silence.
    pub fn streaming_end(&self, samples: NonZeroUsize) -> Result<VoxtralRealtimeStreamEnd> {
        let live = self.streaming_plan()?;
        let offline = self.padding.offline_plan(samples)?;
        let audio_tokens = offline.padded_samples / live.samples_per_token;
        let prefill_tokens = live.first_mel_frames / self.mel_frames_per_token;
        // Prefill itself produces one token; the final prediction needs no next audio row.
        let continuation_count = audio_tokens
            .checked_sub(prefill_tokens)
            .and_then(|tokens| tokens.checked_sub(1))
            .context("Voxtral Realtime stream has no generation room after prefill; check padding geometry")?;
        let end = match continuation_count.checked_sub(1) {
            Some(last) => live.continuation_range(last)?.end.max(live.first_samples),
            None => live.first_samples,
        };
        Ok(VoxtralRealtimeStreamEnd {
            continuation_count,
            right_samples: end.saturating_sub(samples.get()),
        })
    }

    /// Resolve the reference live PCM overlap and the centered prefill window.
    /// The live path does not quantize PCM through the offline WAV conversion.
    pub fn streaming_plan(&self) -> Result<VoxtralRealtimeStreamingPlan> {
        let hop = self.hop_length;
        let half_fft = self.fft_length / 2;
        let frames_per_token = self.mel_frames_per_token;
        let samples_per_token = self.padding.samples_per_token.get();
        ensure!(
            half_fft.checked_div(hop) == Some(1)
                && frames_per_token.checked_mul(hop) == Some(samples_per_token),
            "Voxtral Realtime live prefill requires FFT/2 between one and two hops and an integral mel group; got FFT {}, hop {hop} and {frames_per_token} frames per token; use matching streaming processor and Tekken metadata",
            self.fft_length
        );
        let left_samples = self
            .padding
            .left_pad_tokens
            .checked_mul(samples_per_token)
            .context(
                "Voxtral Realtime live left padding overflows; check Tekken left-pad tokens",
            )?;
        let real_mel_frames = self
            .padding
            .delay_tokens
            .checked_add(1)
            .and_then(|tokens| tokens.checked_mul(frames_per_token))
            .context("Voxtral Realtime live prefill frame count overflows; check Tekken delay")?;
        let first_samples = (real_mel_frames - 1)
            .checked_mul(hop)
            .and_then(|last_center| last_center.checked_add(half_fft))
            .context("Voxtral Realtime live prefill length overflows; check Tekken delay and FFT geometry")?;
        let first_mel_frames = (left_samples / hop)
            .checked_add(real_mel_frames)
            .context("Voxtral Realtime total live prefill frames overflow; check Tekken padding")?;
        // Start the first uncentered window at the next hop's center minus half an FFT.
        let first_continuation_start = real_mel_frames
            .checked_mul(hop)
            .and_then(|next_center| next_center.checked_sub(half_fft))
            .context("Voxtral Realtime live continuation is outside the real waveform; check Tekken delay and FFT geometry")?;
        let continuation_samples = samples_per_token.checked_add(self.fft_length).context(
            "Voxtral Realtime continuation window overflows; check FFT and token sample lengths",
        )?;
        Ok(VoxtralRealtimeStreamingPlan {
            left_samples,
            first_samples,
            first_mel_frames,
            first_continuation_start,
            continuation_samples,
            samples_per_token,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VoxtralRealtimePadding;
    use nxrt_preprocess::audio::{
        AnalysisFrameCount, AnalysisWindow, CenterPadding, LogMelConfig, LogMelExtractor,
        MelLogarithm, SpectrumProjection, WindowFunction, WindowSampling,
    };

    fn release_profile() -> VoxtralRealtimeInputProfile {
        VoxtralRealtimeInputProfile {
            padding: VoxtralRealtimePadding {
                sample_rate: 16000,
                samples_per_token: 1280.try_into().unwrap(),
                delay_tokens: 6,
                left_pad_tokens: 32,
                bos_id: 1,
                streaming_pad_id: 32,
            },
            sample_rate: 16000,
            mel_bins: 128,
            hop_length: 160,
            fft_length: 400,
            log_reference: Some(1.5),
            mel_frames_per_token: 8,
        }
    }

    #[test]
    fn voxtral_realtime_streaming_windows_keep_global_frame_centers_aligned() {
        let mut profile = release_profile();
        let plan = profile.streaming_plan().unwrap();
        assert_eq!(
            (plan.left_samples, plan.first_samples, plan.first_mel_frames),
            (40960, 9000, 312)
        );
        assert_eq!(plan.continuation_range(0).unwrap(), 8760..10440);
        assert_eq!(plan.continuation_range(1).unwrap(), 10040..11720);
        assert!(plan.continuation_range(usize::MAX).is_err());

        profile.fft_length = 960;
        assert!(
            profile
                .streaming_plan()
                .unwrap_err()
                .to_string()
                .contains("between one and two hops")
        );
    }

    #[test]
    fn voxtral_realtime_stream_end_supplies_the_last_window_without_an_extra_prediction() {
        let profile = release_profile();
        let live = profile.streaming_plan().unwrap();
        for (samples, count, right) in [(1, 10, 21959), (1280, 10, 20680), (1281, 11, 21959)] {
            let samples = NonZeroUsize::new(samples).unwrap();
            let end = profile.streaming_end(samples).unwrap();
            assert_eq!(
                end,
                VoxtralRealtimeStreamEnd {
                    continuation_count: count,
                    right_samples: right,
                }
            );
            assert!(samples.get() < live.first_samples);
            let available = samples.get() + end.right_samples;
            assert!(available >= live.first_samples);
            assert_eq!(available, live.continuation_range(count - 1).unwrap().end);
            assert!(available < live.continuation_range(count).unwrap().end);
        }
        assert!(profile.streaming_end(NonZeroUsize::MAX).is_err());
    }

    #[test]
    fn voxtral_realtime_streaming_features_match_reference_across_the_prefill_boundary() {
        let profile = release_profile();
        let plan = profile.streaming_plan().unwrap();
        let wave = (0..12000)
            .map(|i| ((i * 31 % 101) - 50) as f32 / 100.)
            .collect::<Vec<_>>();
        let mut padded = vec![0.; plan.left_samples];
        padded.extend_from_slice(&wave);
        let cfg = LogMelConfig {
            projection: SpectrumProjection::Power,
            logarithm: MelLogarithm::default(),
            center_padding: CenterPadding::Reflect,
            frame_count: AnalysisFrameCount::HopFloor,
            window: AnalysisWindow {
                function: WindowFunction::Hann,
                sampling: WindowSampling::Periodic,
            },
            n_mels: profile.mel_bins,
            sample_rate: profile.sample_rate,
            n_fft: profile.fft_length,
            hop_length: profile.hop_length,
            win_length: profile.fft_length,
        };
        let centered = LogMelExtractor::from_config(cfg).unwrap();
        let uncentered = LogMelExtractor::from_config(LogMelConfig {
            center_padding: CenterPadding::None,
            frame_count: AnalysisFrameCount::CompleteWindows,
            ..cfg
        })
        .unwrap();
        let reference = profile.log_reference.unwrap();
        let whole = centered
            .extract_with_log_reference(&padded, profile.sample_rate, reference)
            .unwrap();
        let first = centered
            .extract_with_log_reference(
                &padded[..plan.left_samples + plan.first_samples],
                profile.sample_rate,
                reference,
            )
            .unwrap();
        assert_eq!(first.shape(), [1, 128, 312]);
        for (chunk, full) in first
            .data
            .chunks_exact(first.n_frames)
            .zip(whole.data.chunks_exact(whole.n_frames))
        {
            assert_eq!(chunk, &full[..first.n_frames]);
        }
        for (index, expected) in [
            [
                1.0375068, 1.0369356, 1.0366684, 1.0376709, 1.0360717, 1.0377398, 1.0365167,
                1.0370916,
            ],
            [
                1.037379, 1.0362623, 1.0378119, 1.0361931, 1.0374658, 1.0369884, 1.0366166,
                1.0376955,
            ],
        ]
        .into_iter()
        .enumerate()
        {
            let range = plan.continuation_range(index).unwrap();
            let last = range.end - profile.hop_length;
            let next = uncentered
                .extract_with_log_reference(
                    &wave[range.start..last],
                    profile.sample_rate,
                    reference,
                )
                .unwrap();
            assert_eq!(next.shape(), [1, 128, 8]);
            let start_frame = first.n_frames + index * next.n_frames;
            for (chunk, full) in next
                .data
                .chunks_exact(next.n_frames)
                .zip(whole.data.chunks_exact(whole.n_frames))
            {
                assert_eq!(chunk, &full[start_frame..start_frame + next.n_frames]);
            }
            // Band 51 from the released processor, Transformers 5.27.1.
            for (frame, expected) in expected.into_iter().enumerate() {
                let actual = next.data[51 * next.n_frames + frame];
                assert!(
                    (actual - expected).abs() <= 5e-5,
                    "chunk {index} frame {frame}: {actual} vs {expected}"
                );
            }
        }
    }
}
