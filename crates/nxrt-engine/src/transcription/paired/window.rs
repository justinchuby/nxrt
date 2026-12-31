//! Windowed recognition over contiguous source samples. The model sees
//! bounded clips. Transport packet boundaries never affect clip boundaries.
use super::{SpeechModel, Stop, source::Source};
use anyhow::{Context, Result, ensure};
use std::{num::NonZeroUsize, ops::Range};

#[derive(Debug, PartialEq)]
pub struct SampleUnit {
    pub text: String,
    pub samples: Range<u64>,
}

/// The transcript describes the entire context, including overlap. Consumers
/// must not concatenate context transcripts. Only coverage advances the clock.
#[derive(Debug, PartialEq)]
pub struct CaptionWindow {
    pub context: Range<u64>,
    pub coverage: Range<u64>,
    pub sample_rate: u32,
    pub transcript: String,
    pub stop: Stop,
    /// Absolute sample intervals for the complete context, when requested.
    pub units: Option<Vec<SampleUnit>>,
}

#[derive(Clone, Copy)]
pub struct SpeechOptions<'a> {
    pub language: Option<&'a str>,
    pub mode: Option<&'a str>,
    pub timing: bool,
    /// Permit continuous conversion to the declared frontend rate.
    pub resample: bool,
    /// Caller policy. Reject packages whose declared clip exceeds this limit.
    pub max_window_samples: NonZeroUsize,
}

struct Framer {
    pcm: Vec<f32>,
    size: usize,
    overlap: usize,
    minimum: usize,
    next: u64,
    covered: u64,
}

struct Clip<'a> {
    pcm: &'a [f32],
    context: Range<u64>,
    coverage: Range<u64>,
}

impl Framer {
    fn new(origin: u64, size: usize, overlap: usize, minimum: usize, limit: usize) -> Result<Self> {
        ensure!(
            overlap < size && size >= minimum && minimum > 0,
            "invalid speech window of {size} samples with overlap {overlap}, require at least {minimum} samples and a positive stride"
        );
        ensure!(
            size <= limit,
            "speech window requires {size} samples, raise max_window_samples from {limit} or choose a smaller clip contract"
        );
        let mut pcm = Vec::new();
        pcm.try_reserve_exact(size).with_context(|| {
            format!("allocate a {size}-sample speech window, reduce the clip duration")
        })?;
        Ok(Self {
            pcm,
            size,
            overlap,
            minimum,
            next: origin,
            covered: origin,
        })
    }

    fn push(
        &mut self,
        offset: u64,
        mut samples: &[f32],
        mut emit: impl FnMut(Clip<'_>) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            offset == self.next,
            "PCM starts at sample {offset}, expected {}, start a new stream after a discontinuity",
            self.next
        );
        ensure!(
            !samples.is_empty() && samples.iter().all(|x| x.is_finite() && x.abs() <= 1.0),
            "send a nonempty normalized mono PCM packet in [-1, 1] or finish the input"
        );
        offset
            .checked_add(samples.len() as u64)
            .context("PCM sample position overflow, start a new stream")?;
        while !samples.is_empty() {
            let count = samples.len().min(self.size - self.pcm.len());
            self.pcm.extend_from_slice(&samples[..count]);
            samples = &samples[count..];
            self.next += count as u64;
            if self.pcm.len() == self.size {
                emit(self.clip())?;
                self.covered = self.next;
                self.pcm.copy_within(self.size - self.overlap.., 0);
                self.pcm.truncate(self.overlap);
            }
        }
        Ok(())
    }

    fn clip(&self) -> Clip<'_> {
        Clip {
            pcm: &self.pcm,
            context: self.next - self.pcm.len() as u64..self.next,
            coverage: self.covered..self.next,
        }
    }

    fn finish(self, emit: impl FnOnce(Clip<'_>) -> Result<()>) -> Result<()> {
        if self.next != self.covered {
            ensure!(
                self.pcm.len() >= self.minimum,
                "speech tail has {} samples, provide at least {} samples for two feature frames",
                self.pcm.len(),
                self.minimum
            );
            emit(self.clip())?;
        }
        Ok(())
    }
}

/// One exclusive recognition run. Dropping it discards the unflushed tail.
/// A failed callback ends the run and never replays earlier deliveries.
pub struct SpeechStream<'a> {
    model: &'a mut SpeechModel,
    options: SpeechOptions<'a>,
    framer: Option<Framer>,
    source: Source,
}

impl SpeechModel {
    pub fn stream<'a>(
        &'a mut self,
        origin: u64,
        rate: u32,
        options: SpeechOptions<'a>,
    ) -> Result<SpeechStream<'a>> {
        let f = &self.profile.frontend;
        let source = Source::new(origin, rate, f.sampling_rate, options.resample)?;
        if let Some(language) = options.language {
            ensure!(
                self.profile.languages.contains_key(language),
                "unsupported speech language {language:?}, use automatic detection or choose from {:?}",
                self.profile.languages.keys()
            );
        }
        if let Some(mode) = options.mode {
            ensure!(
                self.profile.modes.contains_key(mode),
                "unsupported speech mode {mode:?}, choose from {:?}",
                self.profile.modes.keys()
            );
        }
        let samples = |seconds: usize| {
            seconds
                .checked_mul(f.sampling_rate as usize)
                .context("speech clip exceeds platform sample range, shorten the package window")
        };
        let framer = Framer::new(
            0,
            samples(f.max_audio_clip_s)?,
            samples(f.overlap_chunk_second)?,
            2 * f.hop_length,
            options.max_window_samples.get(),
        )?;
        Ok(SpeechStream {
            model: self,
            options,
            framer: Some(framer),
            source,
        })
    }

    fn recognize_window(
        &mut self,
        options: SpeechOptions<'_>,
        clip: Clip<'_>,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<CaptionWindow> {
        check()?;
        let sample_rate = self.profile.frontend.sampling_rate;
        let audio = self.encode(clip.pcm, sample_rate)?;
        let cursor =
            self.transcribe_with_control(&audio, options.language, options.mode, None, &mut check)?;
        check()?;
        let stop = cursor
            .stop()
            .context("speech window ended without a stop reason, reopen the stream")?;
        let transcript = self.text(&cursor)?;
        let units = if options.timing {
            let origin = clip.context.start;
            Some(
                self.timestamps(&cursor)?
                    .into_iter()
                    .map(|unit| SampleUnit {
                        text: unit.text,
                        samples: origin + unit.samples.start as u64
                            ..origin + unit.samples.end as u64,
                    })
                    .collect(),
            )
        } else {
            None
        };
        check()?;
        Ok(CaptionWindow {
            context: clip.context,
            coverage: clip.coverage,
            sample_rate,
            transcript,
            stop,
            units,
        })
    }
}

impl SpeechStream<'_> {
    pub fn push(
        &mut self,
        offset: u64,
        samples: &[f32],
        mut check: impl FnMut() -> Result<()>,
        mut emit: impl FnMut(CaptionWindow) -> Result<()>,
    ) -> Result<()> {
        let mut framer = self
            .framer
            .take()
            .context("speech stream already failed, open a fresh run")?;
        check()?;
        self.source.push(offset, samples, |clock, block| {
            check()?;
            framer.push(framer.next, block, |clip| {
                emit(
                    clock.project(
                        self.model
                            .recognize_window(self.options, clip, &mut check)?,
                    ),
                )
            })
        })?;
        self.framer = Some(framer);
        Ok(())
    }

    pub fn finish(
        mut self,
        mut check: impl FnMut() -> Result<()>,
        mut emit: impl FnMut(CaptionWindow) -> Result<()>,
    ) -> Result<()> {
        let mut framer = self
            .framer
            .take()
            .context("speech stream already failed, open a fresh run")?;
        check()?;
        let clock = self.source.finish(framer.next, |clock, block| {
            framer.push(framer.next, block, |clip| {
                emit(
                    clock.project(
                        self.model
                            .recognize_window(self.options, clip, &mut check)?,
                    ),
                )
            })
        })?;
        framer.finish(|clip| {
            emit(clock.project(self.model.recognize_window(self.options, clip, check)?))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partitions_preserve_context_coverage_and_tail() -> Result<()> {
        let input = (0..48139)
            .map(|n| {
                if n < 10000 {
                    0.0
                } else {
                    (n % 97) as f32 / 97.
                }
            })
            .collect::<Vec<_>>();
        let run = |sizes: &[usize]| -> Result<Vec<_>> {
            let mut framer = Framer::new(123, 16000, 4000, 320, 16000)?;
            let mut windows = vec![];
            let mut offset = 0;
            for &width in sizes.iter().cycle() {
                let end = input.len().min(offset + width);
                framer.push(123 + offset as u64, &input[offset..end], |c| {
                    windows.push((c.context, c.coverage, c.pcm.to_vec()));
                    Ok(())
                })?;
                if end >= 16000 {
                    assert!(!windows.is_empty());
                }
                offset = end;
                if end == input.len() {
                    break;
                }
            }
            framer.finish(|c| {
                windows.push((c.context, c.coverage, c.pcm.to_vec()));
                Ok(())
            })?;
            Ok(windows)
        };
        let expected = run(&[input.len()])?;
        assert_eq!(expected.len(), 4);
        for sizes in [&[16][..], &[272], &[1600], &[3, 191, 17, 4009, 1, 706]] {
            assert_eq!(run(sizes)?, expected);
        }
        let mut covered = 123;
        for (context, coverage, pcm) in expected {
            assert_eq!(coverage.start, covered);
            covered = coverage.end;
            assert_eq!(
                pcm,
                input[context.start as usize - 123..context.end as usize - 123]
            );
        }
        assert_eq!(covered, 123 + input.len() as u64);
        Ok(())
    }

    #[test]
    fn exact_boundary_never_replays_overlap_and_invalid_packets_fail() -> Result<()> {
        assert!(Framer::new(0, 8, 8, 2, 8).is_err());
        assert!(Framer::new(0, 8, 2, 2, 7).is_err());
        let mut f = Framer::new(0, 8, 2, 2, 8)?;
        assert!(f.push(1, &[0.], |_| Ok(())).is_err());
        assert!(f.push(0, &[f32::NAN], |_| Ok(())).is_err());
        f.push(0, &[0.; 8], |c| {
            assert_eq!(c.coverage, 0..8);
            Ok(())
        })?;
        f.finish(|_| panic!("overlap is not new audio"))?;
        let mut f = Framer::new(0, 8, 0, 2, 8)?;
        f.push(0, &[0.], |_| Ok(()))?;
        assert!(f.finish(|_| panic!()).is_err());
        let mut f = Framer::new(u64::MAX, 8, 0, 2, 8)?;
        assert!(f.push(u64::MAX, &[0.], |_| Ok(())).is_err());
        Ok(())
    }
}
