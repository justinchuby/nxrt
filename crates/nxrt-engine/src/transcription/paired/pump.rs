//! Drive a prepared windowed recognizer on its owner. Each clip uses private
//! acoustic and decoder state. Publishing a complete window is the only
//! externally visible effect, with no retained text history across clips.
use super::{CaptionWindow, SpeechStream};
use crate::application::transport::{self, Input, Limits, Payload, Rejected};
use anyhow::Result;

#[derive(Debug)]
pub struct PcmPacket {
    pub offset: u64,
    pub samples: Box<[f32]>,
}
impl Payload for PcmPacket {
    fn retained_bytes(&self) -> usize {
        std::mem::size_of_val(&*self.samples)
    }
}
impl Payload for CaptionWindow {
    fn retained_bytes(&self) -> usize {
        let mut bytes = self.transcript.capacity();
        if let Some(units) = &self.units {
            bytes += units.capacity() * std::mem::size_of::<super::SampleUnit>();
            for unit in units {
                bytes += unit.text.capacity();
            }
        }
        bytes
    }
}

#[derive(Debug)]
pub enum SpeechStatus {
    Completed,
    Cancelled,
    Failed(anyhow::Error),
}

#[derive(Debug)]
pub struct SpeechOutcome {
    pub status: SpeechStatus,
    /// Exclusive end of the last successfully published window. A source
    /// checkpoint cannot be reconstructed from this position alone.
    pub published_end: Option<u64>,
}

pub type SpeechEndpoints = transport::Endpoints<PcmPacket, CaptionWindow, SpeechOutcome>;
type Owner = transport::Worker<PcmPacket, CaptionWindow, SpeechOutcome>;

#[derive(Debug, thiserror::Error)]
#[error("caption run cancelled, open a fresh run to resume")]
struct Cancelled;

impl SpeechStream<'_> {
    pub fn endpoints(&self, input: Limits, output: Limits) -> SpeechEndpoints {
        transport::open(
            input,
            output,
            SpeechOutcome {
                status: SpeechStatus::Failed(anyhow::anyhow!(
                    "caption worker exited unexpectedly, reopen the recognizer"
                )),
                published_end: None,
            },
        )
    }

    /// Run on the thread owning the model. Start the source and reader on
    /// independent tasks before entering this blocking method.
    pub fn drive(self, mut owner: Owner) {
        let mut published_end = None;
        let status = match self.pump(&mut owner, &mut published_end) {
            Ok(()) => SpeechStatus::Completed,
            Err(e) if e.is::<Cancelled>() => SpeechStatus::Cancelled,
            Err(e) => SpeechStatus::Failed(e),
        };
        owner.complete(SpeechOutcome {
            status,
            published_end,
        });
    }

    fn pump(mut self, owner: &mut Owner, published_end: &mut Option<u64>) -> Result<()> {
        let control = owner.control();
        let check = || -> Result<()> {
            if control.cancelled() {
                return Err(Cancelled.into());
            }
            Ok(())
        };
        let mut emit = |owner: &mut Owner, mut window: CaptionWindow| -> Result<()> {
            let end = window.coverage.end;
            loop {
                let epoch = control.epoch();
                match owner.try_publish(window) {
                    Ok(()) => {
                        *published_end = Some(end);
                        return Ok(());
                    }
                    Err(Rejected::Closed(_)) => return Err(Cancelled.into()),
                    Err(Rejected::Oversized { bytes, limit, .. }) => anyhow::bail!(
                        "caption needs {bytes} bytes, increase output capacity above {limit} bytes or disable timing"
                    ),
                    Err(Rejected::WouldBlock(value)) => {
                        window = value;
                        control.wait(epoch);
                    }
                }
            }
        };
        loop {
            let epoch = control.epoch();
            match owner.try_input() {
                Input::Cancelled => return Err(Cancelled.into()),
                Input::Pending => control.wait(epoch),
                Input::Finished => return self.finish(check, |window| emit(owner, window)),
                Input::Packet(p) => {
                    self.push(p.offset, &p.samples, check, |window| emit(owner, window))?
                }
            }
        }
    }
}
