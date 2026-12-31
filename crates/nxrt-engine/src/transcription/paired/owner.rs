//! Prepare once on a private owner thread. Only owned packets, immutable
//! outcomes and control handles cross its boundary.
use super::{CaptionWindow, PcmPacket, SpeechOptions, SpeechOutcome};
use crate::application::{
    InspectedModel,
    transport::{Control, Limits, Reader, Sender},
};
use anyhow::{Context, Result, ensure};
use nxrt_session::admission::Admission;
use std::{
    num::NonZeroUsize,
    sync::mpsc::{SyncSender, sync_channel},
    thread::{Builder, JoinHandle},
};

pub type SpeechControl = Control<PcmPacket, CaptionWindow, SpeechOutcome>;
pub struct SpeechRun {
    pub input: Sender<PcmPacket, CaptionWindow, SpeechOutcome>,
    pub output: Reader<PcmPacket, CaptionWindow, SpeechOutcome>,
    pub control: SpeechControl,
}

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

struct Command {
    request: SpeechRequest,
    reply: SyncSender<Result<SpeechRun>>,
}

/// Exclusive writer. Dropping the owner requests cooperative cancellation,
/// waits for the running kernel and releases the model on its own thread.
pub struct SpeechOwner {
    commands: Option<SyncSender<Command>>,
    thread: Option<JoinHandle<()>>,
    active: Option<SpeechControl>,
}

impl SpeechOwner {
    pub fn prepare(inspected: InspectedModel, admission: Option<Admission>) -> Result<Self> {
        let (commands, work) = sync_channel::<Command>(0);
        let (ready, opened) = sync_channel(0);
        let thread = Builder::new()
            .name("nxrt-speech".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || serve(inspected, admission, ready, work))
            .context("start speech owner thread, check worker and memory limits")?;
        let mut owner = Self {
            commands: Some(commands),
            thread: Some(thread),
            active: None,
        };
        if let Err(e) = opened
            .recv()
            .context("speech owner exited during preparation, reopen the package")
            .and_then(|r| r)
        {
            owner.close();
            return Err(e);
        }
        Ok(owner)
    }

    pub fn start(&mut self, request: SpeechRequest) -> Result<SpeechRun> {
        ensure!(
            self.active.as_ref().is_none_or(|a| a.outcome().is_some()),
            "speech owner busy, finish or cancel the active run before starting another"
        );
        let (reply, receive) = sync_channel(0);
        self.commands
            .as_ref()
            .context("speech owner closed, prepare a new model")?
            .send(Command { request, reply })
            .map_err(|_| anyhow::anyhow!("speech worker stopped, reopen the package"))?;
        let run = receive
            .recv()
            .context("speech worker exited while starting a run, reopen the package")??;
        self.active = Some(run.control.clone());
        Ok(run)
    }

    pub fn close(&mut self) {
        if let Some(control) = self.active.take() {
            control.cancel();
        }
        self.commands.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
impl Drop for SpeechOwner {
    fn drop(&mut self) {
        self.close();
    }
}

fn serve(
    inspected: InspectedModel,
    admission: Option<Admission>,
    ready: SyncSender<Result<()>>,
    work: std::sync::mpsc::Receiver<Command>,
) {
    let mut model = match inspected.prepare_speech() {
        Ok(model) => model,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    while let Ok(Command { request, reply }) = work.recv() {
        let permit = admission.as_ref().map(Admission::try_enter).transpose();
        let _permit = match permit {
            Ok(permit) => permit,
            Err(counts) => {
                let _=reply.send(Err(anyhow::anyhow!("speech admission denied with {} active calls and limit {}, retry after capacity becomes available",counts.active,counts.limit)));
                continue;
            }
        };
        let options = SpeechOptions {
            language: request.language.as_deref(),
            mode: request.mode.as_deref(),
            timing: request.timing,
            resample: request.resample,
            max_window_samples: request.max_window_samples,
        };
        let stream = match model.stream(request.origin, request.sample_rate, options) {
            Ok(stream) => stream,
            Err(e) => {
                let _ = reply.send(Err(e));
                continue;
            }
        };
        let endpoints = stream.endpoints(request.input, request.output);
        let run = SpeechRun {
            input: endpoints.sender,
            output: endpoints.reader,
            control: endpoints.control,
        };
        if reply.send(Ok(run)).is_ok() {
            stream.drive(endpoints.worker);
        }
    }
}
