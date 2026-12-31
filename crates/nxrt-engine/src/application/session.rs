//! A model lives on its own execution thread. Requests cross the thread
//! boundary, while a driver can borrow both the request and the model.
use super::transport::{Control, Endpoints, Payload, Reader, Sender, Worker};
use anyhow::{Context, Result, ensure};
use nxrt_session::admission::Admission;
use std::{
    sync::mpsc::{SyncSender, sync_channel},
    thread::{Builder, JoinHandle},
};

pub trait StreamRequest: Sized + Send + 'static {
    type Input: Payload + Send + 'static;
    type Output: Payload + Send + 'static;
    type Outcome: Send + Sync + 'static;
    type Model: 'static;

    /// Validate before returning. The session runs the closure only after
    /// handing both endpoints to the caller.
    fn open<'a>(&'a self, model: &'a mut Self::Model) -> Result<(Run<Self>, impl FnOnce() + 'a)>;
}
type RunControl<R> = Control<
    <R as StreamRequest>::Input,
    <R as StreamRequest>::Output,
    <R as StreamRequest>::Outcome,
>;
pub struct Run<R: StreamRequest> {
    pub input: Sender<R::Input, R::Output, R::Outcome>,
    pub output: Reader<R::Input, R::Output, R::Outcome>,
    pub control: RunControl<R>,
}
impl<R: StreamRequest> Run<R> {
    pub fn bind<'a>(
        ports: Endpoints<R::Input, R::Output, R::Outcome>,
        drive: impl FnOnce(Worker<R::Input, R::Output, R::Outcome>) + 'a,
    ) -> (Self, impl FnOnce() + 'a) {
        (
            Self {
                input: ports.sender,
                output: ports.reader,
                control: ports.control,
            },
            move || drive(ports.worker),
        )
    }
}
struct Command<R: StreamRequest> {
    request: R,
    reply: SyncSender<Result<Run<R>>>,
}

/// Exclusive writer. Dropping the owner requests cooperative cancellation,
/// waits for the running kernel and releases the model on its own thread.
pub struct Session<R: StreamRequest> {
    commands: Option<SyncSender<Command<R>>>,
    thread: Option<JoinHandle<()>>,
    active: Option<RunControl<R>>,
}

impl<R: StreamRequest> Session<R> {
    pub fn prepare(
        prepare: impl FnOnce() -> Result<R::Model> + Send + 'static,
        admission: Option<Admission>,
    ) -> Result<Self> {
        let (commands, work) = sync_channel::<Command<R>>(0);
        let (ready, opened) = sync_channel(0);
        let thread = Builder::new()
            .name("nxrt-stream".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || serve::<R>(prepare, admission, ready, work))
            .context("start stream owner thread, check worker and memory limits")?;
        let mut owner = Self {
            commands: Some(commands),
            thread: Some(thread),
            active: None,
        };
        if let Err(e) = opened
            .recv()
            .context("stream owner exited during preparation, reopen the package")
            .and_then(|r| r)
        {
            owner.close();
            return Err(e);
        }
        Ok(owner)
    }

    pub fn start(&mut self, request: R) -> Result<Run<R>> {
        ensure!(
            self.active.as_ref().is_none_or(|a| a.outcome().is_some()),
            "stream owner busy, finish or cancel the active run before starting another"
        );
        let (reply, receive) = sync_channel(0);
        self.commands
            .as_ref()
            .context("stream owner closed, prepare a new model")?
            .send(Command { request, reply })
            .map_err(|_| anyhow::anyhow!("stream worker stopped, reopen the package"))?;
        let run = receive
            .recv()
            .context("stream worker exited while starting a run, reopen the package")??;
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
impl<R: StreamRequest> Drop for Session<R> {
    fn drop(&mut self) {
        self.close();
    }
}

fn serve<R: StreamRequest>(
    prepare: impl FnOnce() -> Result<R::Model> + Send + 'static,
    admission: Option<Admission>,
    ready: SyncSender<Result<()>>,
    work: std::sync::mpsc::Receiver<Command<R>>,
) {
    let mut model = match prepare() {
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
                let _=reply.send(Err(anyhow::anyhow!("stream admission denied with {} active calls and limit {}, retry after capacity becomes available",counts.active,counts.limit)));
                continue;
            }
        };
        match request.open(&mut model) {
            Ok((run, drive)) => {
                if reply.send(Ok(run)).is_ok() {
                    drive();
                }
            }
            Err(error) => {
                let _ = reply.send(Err(error));
            }
        }
    }
}
