//! Speech-specific setup for the shared stream runner.
use super::{CaptionWindow, PcmPacket, SpeechModel, SpeechOptions, SpeechOutcome};
use crate::application::{
    StreamRequest, StreamRun,
    transport::{Control, Limits},
};
use anyhow::Result;
use std::num::NonZeroUsize;

pub type SpeechControl = Control<PcmPacket, CaptionWindow, SpeechOutcome>;

pub struct SpeechRequest {
    pub origin: u64,
    pub sample_rate: u32,
    pub language: Option<String>,
    pub mode: Option<String>,
    pub timing: bool,
    pub resample: bool,
    pub max_window_samples: NonZeroUsize,
    pub input: Limits,
    pub output: Limits,
}

impl StreamRequest for SpeechRequest {
    type Input = PcmPacket;
    type Output = CaptionWindow;
    type Outcome = SpeechOutcome;
    type Model = SpeechModel;

    fn open<'a>(
        &'a self,
        model: &'a mut SpeechModel,
    ) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
        let options = SpeechOptions {
            language: self.language.as_deref(),
            mode: self.mode.as_deref(),
            timing: self.timing,
            resample: self.resample,
            max_window_samples: self.max_window_samples,
        };
        let stream = model.stream(self.origin, self.sample_rate, options)?;
        let endpoints = stream.endpoints(self.input, self.output);
        Ok(StreamRun::bind(endpoints, move |worker| {
            stream.drive(worker)
        }))
    }
}
