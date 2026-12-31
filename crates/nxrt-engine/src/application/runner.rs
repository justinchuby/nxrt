//! A model lives on its own execution thread. Requests cross the thread
//! boundary, while a driver can borrow both the request and the model.
use super::transport::{Control, Endpoints, Payload, Reader, Sender, Worker};
use anyhow::{Context, Result, ensure};
use nxrt_session::admission::ConcurrencyLimiter;
use std::{
    sync::mpsc::{SyncSender, sync_channel},
    thread::{Builder, JoinHandle},
};

pub trait StreamRequest: Sized + Send + 'static {
    type Input: Payload + Send + 'static;
    type Output: Payload + Send + 'static;
    type Outcome: Send + Sync + 'static;
    type Model: 'static;

    /// Validate before returning. The runner runs the closure only after
    /// handing both endpoints to the caller.
    fn open<'a>(
        &'a self,
        model: &'a mut Self::Model,
    ) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)>;
}
type RunControl<R> = Control<
    <R as StreamRequest>::Input,
    <R as StreamRequest>::Output,
    <R as StreamRequest>::Outcome,
>;
/// Caller endpoints for one invocation.
pub struct StreamRun<R: StreamRequest> {
    pub input: Sender<R::Input, R::Output, R::Outcome>,
    pub output: Reader<R::Input, R::Output, R::Outcome>,
    pub control: RunControl<R>,
}
impl<R: StreamRequest> StreamRun<R> {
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
    reply: SyncSender<Result<StreamRun<R>>>,
}

/// Prepares one thread-affine model and executes one stream at a time.
/// Closing or dropping the runner cancels the active run and joins the thread.
pub struct StreamRunner<R: StreamRequest> {
    worker: Option<RunnerThread<R>>,
}

struct RunnerThread<R: StreamRequest> {
    commands: SyncSender<Command<R>>,
    thread: JoinHandle<()>,
    active: Option<RunControl<R>>,
}

impl<R: StreamRequest> StreamRunner<R> {
    pub fn prepare(
        prepare: impl FnOnce() -> Result<R::Model> + Send + 'static,
        admission: Option<ConcurrencyLimiter>,
    ) -> Result<Self> {
        let (commands, work) = sync_channel::<Command<R>>(0);
        let (ready, opened) = sync_channel(0);
        let thread = Builder::new()
            .name("nxrt-stream".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || serve::<R>(prepare, admission, ready, work))
            .context("start stream runner thread, check worker and memory limits")?;
        let mut runner = Self {
            worker: Some(RunnerThread {
                commands,
                thread,
                active: None,
            }),
        };
        if let Err(e) = opened
            .recv()
            .context("stream runner exited during preparation, reopen the package")
            .and_then(|r| r)
        {
            runner.close();
            return Err(e);
        }
        Ok(runner)
    }

    pub fn start(&mut self, request: R) -> Result<StreamRun<R>> {
        let worker = self
            .worker
            .as_mut()
            .context("stream runner closed, prepare a new runner")?;
        ensure!(
            worker.active.as_ref().is_none_or(|a| a.outcome().is_some()),
            "stream runner busy, finish or cancel the active run before starting another"
        );
        let (reply, receive) = sync_channel(0);
        worker
            .commands
            .send(Command { request, reply })
            .map_err(|_| anyhow::anyhow!("stream worker stopped, reopen the package"))?;
        let run = receive
            .recv()
            .context("stream worker exited while starting a run, reopen the package")??;
        worker.active = Some(run.control.clone());
        Ok(run)
    }

    pub fn close(&mut self) {
        let Some(worker) = self.worker.take() else {
            return;
        };
        if let Some(control) = worker.active {
            control.cancel();
        }
        // Disconnect before joining so an idle worker wakes up.
        drop(worker.commands);
        let _ = worker.thread.join();
    }
}
impl<R: StreamRequest> Drop for StreamRunner<R> {
    fn drop(&mut self) {
        self.close();
    }
}

fn serve<R: StreamRequest>(
    prepare: impl FnOnce() -> Result<R::Model> + Send + 'static,
    admission: Option<ConcurrencyLimiter>,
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
        let permit = admission
            .as_ref()
            .map(ConcurrencyLimiter::try_enter)
            .transpose();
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
