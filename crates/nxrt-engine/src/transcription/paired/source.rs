//! Maintain one rational sample clock and one filter across all packets.
//! The framer always operates on frontend samples starting at zero.
use super::window::CaptionWindow;
use crate::pipeline::StreamingResampler;
use anyhow::{Context, Result, ensure};
use std::{num::NonZeroU32, ops::Range};

pub(super) struct Source {
    clock: Clock,
    filter: Option<StreamingResampler>,
}

#[derive(Clone, Copy)]
pub(super) struct Clock {
    source_rate: u32,
    target_rate: u32,
    origin: u64,
    end: u64,
    final_target: Option<u64>,
}

impl Clock {
    fn position(self, target: u64) -> u64 {
        if self.final_target == Some(target) {
            return self.end;
        }
        let denominator = u128::from(self.target_rate);
        let offset =
            (u128::from(target) * u128::from(self.source_rate) + denominator / 2) / denominator;
        self.origin + offset.min(u128::from(self.end - self.origin)) as u64
    }

    fn range(self, range: Range<u64>) -> Range<u64> {
        self.position(range.start)..self.position(range.end)
    }

    pub(super) fn project(self, mut window: CaptionWindow) -> CaptionWindow {
        window.sample_rate = self.source_rate;
        window.context = self.range(window.context);
        window.coverage = self.range(window.coverage);
        if let Some(units) = &mut window.units {
            for unit in units {
                unit.samples = self.range(unit.samples.clone());
            }
        }
        window
    }
}

impl Source {
    pub(super) fn new(
        origin: u64,
        source_rate: u32,
        target_rate: u32,
        resample: bool,
    ) -> Result<Self> {
        let filter = if source_rate == target_rate && source_rate > 0 {
            None
        } else {
            let supported = 8000..=192000;
            ensure!(
                resample
                    && supported.contains(&source_rate)
                    && supported.contains(&target_rate)
                    && source_rate <= target_rate * 16,
                "PCM rate {source_rate} Hz, provide mono audio at {target_rate} Hz or enable resampling with both rates in 8000..=192000 Hz and at most 16:1 downsampling"
            );
            Some(StreamingResampler::new(
                NonZeroU32::new(source_rate).context("missing input rate")?,
                NonZeroU32::new(target_rate).context("missing frontend rate")?,
            ))
        };
        Ok(Self {
            clock: Clock {
                source_rate,
                target_rate,
                origin,
                end: origin,
                final_target: None,
            },
            filter,
        })
    }

    pub(super) fn push(
        &mut self,
        offset: u64,
        pcm: &[f32],
        mut emit: impl FnMut(Clock, &[f32]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            offset == self.clock.end,
            "PCM starts at sample {offset}, expected {}, start a new stream after a discontinuity",
            self.clock.end
        );
        ensure!(
            !pcm.is_empty() && pcm.iter().all(|x| x.is_finite() && x.abs() <= 1.0),
            "send a nonempty normalized mono PCM packet in [-1, 1] or finish the input"
        );
        let end = offset
            .checked_add(pcm.len() as u64)
            .context("PCM sample position overflow, start a new stream")?;
        if let Some(filter) = &mut self.filter {
            // Bound scratch even if the input lease spans an entire recording.
            for part in pcm.chunks(1024) {
                self.clock.end += part.len() as u64;
                Self::converted(self.clock, filter.push(part)?, &mut emit)?;
            }
        } else {
            self.clock.end = end;
            emit(self.clock, pcm)?;
        }
        Ok(())
    }

    fn converted(
        clock: Clock,
        mut block: Vec<f32>,
        emit: impl FnOnce(Clock, &[f32]) -> Result<()>,
    ) -> Result<()> {
        if !block.is_empty() {
            // Band-limited interpolation can overshoot at sharp edges.
            for sample in &mut block {
                *sample = sample.clamp(-1., 1.);
            }
            emit(clock, &block)?;
        }
        Ok(())
    }

    pub(super) fn finish(
        mut self,
        target: u64,
        emit: impl FnOnce(Clock, &[f32]) -> Result<()>,
    ) -> Result<Clock> {
        if let Some(filter) = self.filter {
            let tail = filter.finish()?;
            let count = target
                .checked_add(tail.len() as u64)
                .context("resampled sample position overflow, shorten the recording")?;
            ensure!(
                count > 0 || self.clock.end == self.clock.origin,
                "recording resampled to zero samples, provide a longer clip"
            );
            self.clock.final_target = Some(count);
            Self::converted(self.clock, tail, emit)?;
        }
        Ok(self.clock)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_conversion_preserves_phase_and_absolute_clock() -> Result<()> {
        let origin = u64::MAX - 100_000;
        for rate in [8000, 44100, 48000, 96000] {
            let samples = (0..rate + 1)
                .map(|i| ((i % 173) as f32 - 86.) / 86.)
                .collect::<Vec<_>>();
            let convert = |width| -> Result<Vec<f32>> {
                let mut stream = Source::new(origin, rate, 16000, true)?;
                let mut converted = Vec::new();
                for (i, block) in samples.chunks(width).enumerate() {
                    stream.push(origin + (i * width) as u64, block, |clock, pcm| {
                        converted.extend_from_slice(pcm);
                        let cursor = converted.len() as u64;
                        assert_eq!(
                            clock.position(cursor),
                            origin + (cursor * u64::from(rate) + 8000) / 16000
                        );
                        Ok(())
                    })?;
                }
                let clock = stream.finish(converted.len() as u64, |_, pcm| {
                    converted.extend_from_slice(pcm);
                    Ok(())
                })?;
                assert_eq!(
                    clock.range(0..converted.len() as u64),
                    origin..origin + samples.len() as u64
                );
                assert_eq!(clock.position(8000), origin + u64::from(rate) / 2);
                assert!(converted.iter().all(|v| v.abs() <= 1.));
                Ok(converted)
            };
            let whole = convert(samples.len())?;
            for width in [17, 811, 4800] {
                assert_eq!(convert(width)?, whole);
            }
        }
        Ok(())
    }

    #[test]
    fn conversion_rejects_invalid_source_before_advancing() -> Result<()> {
        assert!(Source::new(0, 44100, 16000, false).is_err());
        assert!(Source::new(0, 0, 16000, true).is_err());
        let mut source = Source::new(u64::MAX - 1, 48000, 16000, true)?;
        for (offset, block) in [
            (0, &[0.][..]),
            (u64::MAX - 1, &[0., 0.]),
            (u64::MAX - 1, &[f32::NAN]),
        ] {
            assert!(source.push(offset, block, |_, _| panic!()).is_err());
        }
        source.push(u64::MAX - 1, &[0.], |_, _| panic!())?;
        assert!(source.finish(0, |_, _| panic!()).is_err());
        Ok(())
    }
}
