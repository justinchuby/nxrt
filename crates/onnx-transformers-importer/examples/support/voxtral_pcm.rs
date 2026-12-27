use anyhow::{Context, Result, ensure};
use onnx_transformers_importer::{VoxtralRealtimeInputProfile, VoxtralRealtimeStreamingPlan};
use std::{io::Read, num::NonZeroUsize};

/// Pull samples only as far as the next window requires. An incomplete
/// two-byte sample is corruption, not an end-of-stream marker.
pub(super) fn pcm16(mut input: impl Read) -> impl Iterator<Item = Result<f32>> {
    std::iter::from_fn(move || {
        let mut bytes = [0; 2];
        loop {
            match input.read(&mut bytes[..1]) {
                Ok(0) => return None,
                Ok(_) => break,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Some(Err(error).context("read PCM16 input")),
            }
        }
        Some(
            input
                .read_exact(&mut bytes[1..])
                .context(
                    "read the second byte of a PCM16 sample; supply complete little-endian samples",
                )
                .map(|()| f32::from(i16::from_le_bytes(bytes)) / 32768.),
        )
    })
    .fuse()
}

pub(super) struct Windows<'a, I> {
    profile: &'a VoxtralRealtimeInputProfile,
    plan: VoxtralRealtimeStreamingPlan,
    source: I,
    buffer: Vec<f32>,
    start: usize,
    consumed: usize,
    step: usize,
    final_step: Option<usize>,
}

impl<'a, I: Iterator<Item = Result<f32>>> Windows<'a, I> {
    pub(super) fn new(profile: &'a VoxtralRealtimeInputProfile, source: I) -> Result<Self> {
        let plan = profile.streaming_plan()?;
        ensure!(
            plan.left_samples
                .checked_add(plan.first_samples)
                .is_some_and(|n| n <= 1_048_576)
                && plan.continuation_range(0)?.len() <= 1_048_576
                && profile.mel_bins <= 256
                && profile.fft_length <= 2048,
            "Voxtral processor exceeds the example's PCM or feature geometry limits; use the original checkpoint processor"
        );
        Ok(Self {
            profile,
            plan,
            source,
            buffer: Vec::new(),
            start: 0,
            consumed: 0,
            step: 0,
            final_step: None,
        })
    }

    pub(super) fn prefill_frames(&self) -> usize {
        self.plan.first_mel_frames
    }

    pub(super) fn next(&mut self) -> Result<Option<(bool, Vec<f32>)>> {
        if self.final_step.is_some_and(|last| self.step > last) {
            return Ok(None);
        }
        let first = self.step == 0;
        let range = if first {
            0..self.plan.first_samples
        } else {
            self.plan.continuation_range(self.step - 1)?
        };
        let discard = range.start - self.start;
        ensure!(
            discard <= self.buffer.len(),
            "Voxtral continuation skipped the available PCM window"
        );
        self.buffer.drain(..discard);
        self.start = range.start;
        while self.buffer.len() < range.len() && self.final_step.is_none() {
            if let Some(sample) = self.source.next() {
                let sample = sample?;
                ensure!(
                    sample.is_finite(),
                    "Voxtral input sample {} is nonfinite; supply finite PCM",
                    self.consumed
                );
                ensure!(
                    self.consumed < self.profile.sample_rate as usize * 30,
                    "audio exceeds 30 seconds; split the clip"
                );
                self.buffer.push(sample);
                self.consumed += 1;
            } else {
                let count = NonZeroUsize::new(self.consumed).context("audio has no samples")?;
                self.final_step = Some(self.profile.streaming_end(count)?.continuation_count);
                if self.final_step.is_some_and(|last| self.step > last) {
                    return Ok(None);
                }
            }
        }
        self.buffer.resize(range.len(), 0.);
        let window = if first {
            let mut pcm = vec![0.; self.plan.left_samples];
            pcm.extend_from_slice(&self.buffer);
            pcm
        } else {
            self.buffer[..range.len() - self.profile.hop_length].to_vec()
        };
        self.step += 1;
        Ok(Some((first, window)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_transformers_importer::VoxtralRealtimePadding;

    #[test]
    fn windows_match_full_clip_slices_at_prefill_and_eof_boundaries() {
        let profile = VoxtralRealtimeInputProfile {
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
        };
        let plan = profile.streaming_plan().unwrap();
        for count in [1, 1280, 1281, 8999, 9000, 10440, 11721, 45121] {
            let mut samples: Vec<_> = (0..count).map(|i| (i + 1) as f32).collect();
            let end = profile.streaming_end(count.try_into().unwrap()).unwrap();
            let reads = std::cell::Cell::new(0);
            let mut windows = Windows::new(
                &profile,
                samples.clone().into_iter().map(|sample| {
                    reads.set(reads.get() + 1);
                    Ok(sample)
                }),
            )
            .unwrap();
            samples.resize(count + end.right_samples, 0.);
            let first = windows.next().unwrap().unwrap();
            let mut expected = vec![0.; plan.left_samples];
            expected.extend_from_slice(&samples[..plan.first_samples]);
            assert_eq!(first, (true, expected));
            assert_eq!(reads.get(), count.min(plan.first_samples));
            for index in 0..end.continuation_count {
                let range = plan.continuation_range(index).unwrap();
                let next = windows.next().unwrap().unwrap();
                assert_eq!(
                    next,
                    (
                        false,
                        samples[range.start..range.end - profile.hop_length].to_vec()
                    )
                );
            }
            assert!(windows.next().unwrap().is_none());
            assert_eq!(reads.get(), count);
        }
    }

    #[test]
    fn pcm16_accepts_short_reads_but_rejects_a_truncated_sample() {
        let data = [0, 128, 255, 127, 1];
        let mut samples = pcm16(std::io::BufReader::with_capacity(1, data.as_slice()));
        assert_eq!(samples.next().unwrap().unwrap(), -1.);
        assert_eq!(samples.next().unwrap().unwrap(), 32767. / 32768.);
        assert!(
            samples
                .next()
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("second byte")
        );
        assert!(samples.next().is_none());
    }
}
