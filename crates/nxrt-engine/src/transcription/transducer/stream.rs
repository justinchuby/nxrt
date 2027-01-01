//! Each run owns a fresh private cursor. Never retain the entire transcript.
use super::{Cursor, Transducer};
use crate::application::{
    StreamOutcome, StreamRequest, StreamRun,
    transport::{self, Input, Limits, Payload, Rejected, Worker},
};
use crate::transcription::paired::PcmPacket;
use anyhow::{Context, Result, ensure};
use std::{
    num::NonZeroUsize,
    time::{Duration, Instant},
};

pub struct Request {
    pub sample_rate: u32,
    pub max_window_samples: NonZeroUsize,
    pub line_break_after: Option<NonZeroUsize>,
    pub input: Limits,
    pub output: Limits,
}

#[derive(Debug, PartialEq)]
pub struct Step {
    pub delta: String,
    pub flushing: bool,
    pub elapsed: Duration,
}
impl Payload for Step {
    fn retained_bytes(&self) -> usize {
        self.delta.capacity()
    }
}
type Owner = Worker<PcmPacket, Step, StreamOutcome>;
impl StreamRequest for Request {
    type Model = Transducer;
    type Input = PcmPacket;
    type Output = Step;
    type Outcome = StreamOutcome;
    fn open<'a>(
        &'a self,
        model: &'a mut Transducer,
    ) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
        let p = model.profile();
        ensure!(
            self.sample_rate == p.sample_rate
                && p.window <= self.max_window_samples.get()
                && p.flush <= self.max_window_samples.get(),
            "transducer needs {} Hz, {} context samples and {} padding samples, check source and window limit {}",
            p.sample_rate,
            p.window,
            p.flush,
            self.max_window_samples
        );
        let mut pcm = Vec::new();
        pcm.try_reserve_exact(p.window)
            .context("allocate transducer context, reduce the window")?;
        pcm.resize(p.reflect, 0.);
        let cursor = model.start()?;
        let ports = transport::open(
            self.input,
            self.output,
            StreamOutcome::Failed(anyhow::anyhow!(
                "transducer worker stopped, reopen the model"
            )),
        );
        Ok(StreamRun::bind(ports, move |mut worker| {
            let outcome = self
                .drive(model, cursor, pcm, &mut worker)
                .unwrap_or_else(StreamOutcome::Failed);
            worker.complete(outcome);
        }))
    }
}
impl Request {
    fn drive(
        &self,
        model: &mut Transducer,
        mut cursor: Cursor,
        mut pcm: Vec<f32>,
        owner: &mut Owner,
    ) -> Result<StreamOutcome> {
        let control = owner.control();
        let mut next = 0u64;
        let mut first = true;
        let mut padding = model.profile.flush;
        let mut flushing = false;
        loop {
            let epoch = control.epoch();
            let packet = match owner.try_input() {
                Input::Cancelled => return Ok(StreamOutcome::Cancelled),
                Input::Pending => {
                    control.wait(epoch);
                    continue;
                }
                Input::Finished => {
                    if next == 0 || padding == 0 {
                        return Ok(StreamOutcome::Completed);
                    }
                    flushing = true;
                    None
                }
                Input::Packet(packet) => {
                    ensure!(
                        packet.offset == next
                            && !packet.samples.is_empty()
                            && packet.samples.iter().all(|s| (-1.0..=1.0).contains(s)),
                        "supply nonempty normalized PCM at sample {next}, got {} samples at {}",
                        packet.samples.len(),
                        packet.offset
                    );
                    next = next
                        .checked_add(packet.samples.len() as u64)
                        .context("sample position overflow, open a fresh run")?;
                    Some(packet)
                }
            };
            let mut samples = packet.as_ref().map_or(&[][..], |p| &p.samples[..]);
            while !samples.is_empty() || (flushing && padding > 0) {
                if control.cancelled() {
                    return Ok(StreamOutcome::Cancelled);
                }
                let remaining = model.profile.window - pcm.len();
                if flushing {
                    let n = padding.min(remaining);
                    padding -= n;
                    pcm.resize(pcm.len() + n, 0.);
                } else {
                    let n = samples.len().min(remaining);
                    pcm.extend_from_slice(&samples[..n]);
                    samples = &samples[n..];
                }
                if pcm.len() < model.profile.window {
                    break;
                }
                if first {
                    let n = model.profile.reflect;
                    for i in 0..n {
                        pcm[i] = pcm[2 * n - 1 - i]
                    }
                    first = false;
                }
                let start = Instant::now();
                let delta = match model.advance(&mut cursor, &pcm, self, || control.cancelled()) {
                    Err(_) if control.cancelled() => return Ok(StreamOutcome::Cancelled),
                    result => result?,
                };
                let mut step = Step {
                    delta,
                    flushing,
                    elapsed: start.elapsed(),
                };
                pcm.drain(..model.profile.hop);
                loop {
                    let epoch = control.epoch();
                    match owner.try_publish(step) {
                        Ok(()) => break,
                        Err(Rejected::Closed(_)) => return Ok(StreamOutcome::Cancelled),
                        Err(Rejected::WouldBlock(s)) => {
                            step = s;
                            control.wait(epoch)
                        }
                        Err(Rejected::Oversized { bytes, limit, .. }) => anyhow::bail!(
                            "transducer delta needs {bytes} bytes, increase output limit from {limit}"
                        ),
                    }
                }
            }
        }
    }
}
