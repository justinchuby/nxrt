//! A model lives on its own execution thread. Requests cross the thread
//! boundary, while a driver can borrow both the request and the model.
use super::transport::{Control, Endpoints, Payload, Reader, Sender, Worker};
use anyhow::{Context, Result, ensure};
use nxrt_session::admission::{CallPermit, ConcurrencyLimiter};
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
trait Active: Send {
    fn finished(&self) -> bool;
    fn stop(&self);
}
impl<I: Send, O: Send, S: Send + Sync> Active for Control<I, O, S> {
    fn finished(&self) -> bool {
        self.outcome().is_some()
    }
    fn stop(&self) {
        self.cancel();
    }
}

// Only the work crosses the channel. M may own thread-affine device state.
type Command<M> = Box<dyn FnOnce(&mut M, Result<Option<CallPermit<'_>>>) + Send>;

/// Prepare one thread-affine model. A finite call or a stream exclusively
/// borrows it until completion. Closing cancels the active run and joins.
pub struct StreamRunner<M> {
    worker: Option<RunnerThread<M>>,
}

struct RunnerThread<M> {
    commands: SyncSender<Command<M>>,
    thread: JoinHandle<()>,
    active: Option<Box<dyn Active>>,
}

impl<M: 'static> StreamRunner<M> {
    pub fn prepare(
        prepare: impl FnOnce() -> Result<M> + Send + 'static,
        admission: Option<ConcurrencyLimiter>,
    ) -> Result<Self> {
        let (commands, work) = sync_channel::<Command<M>>(0);
        let (ready, opened) = sync_channel(0);
        let thread = Builder::new()
            .name("nxrt-stream".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || serve::<M>(prepare, admission, ready, work))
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

    fn idle(&mut self) -> Result<&mut RunnerThread<M>> {
        let worker = self
            .worker
            .as_mut()
            .context("stream runner closed, prepare a new runner")?;
        ensure!(
            worker.active.as_ref().is_none_or(|a| a.finished()),
            "stream runner busy, finish or cancel the active run before starting another"
        );
        worker.active = None;
        Ok(worker)
    }

    /// Execute a finite operation on the same model under the same admission policy.
    pub fn call<T: Send + 'static>(
        &mut self,
        call: impl FnOnce(&mut M) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let worker = self.idle()?;
        let (reply, receive) = sync_channel(0);
        worker
            .commands
            .send(Box::new(move |model, admitted| {
                // Release admission before the caller can observe the result.
                let result = admitted.and_then(|_permit| call(model));
                let _ = reply.send(result);
            }))
            .map_err(|_| anyhow::anyhow!("model worker stopped, reopen the package"))?;
        receive
            .recv()
            .context("model worker exited during execution, reopen the package")?
    }

    pub fn start<R: StreamRequest<Model = M>>(&mut self, request: R) -> Result<StreamRun<R>> {
        self.start_on(request, |model| Ok(model))
    }

    pub(super) fn start_on<R: StreamRequest>(
        &mut self,
        request: R,
        select: fn(&mut M) -> Result<&mut R::Model>,
    ) -> Result<StreamRun<R>> {
        let worker = self.idle()?;
        let (reply, receive) = sync_channel(0);
        worker
            .commands
            .send(Box::new(move |model, admitted| {
                let opened = admitted.and_then(|permit| {
                    let (run, drive) = request.open(select(model)?)?;
                    Ok((run, drive, permit))
                });
                match opened {
                    Ok((run, drive, permit)) => {
                        // Locals drop in reverse order, including on unwind. The driver
                        // can commit an outcome before its cleanup has finished.
                        let _terminal = permit.as_ref().map(|_| run.control.defer_terminal());
                        let _permit = permit;
                        if reply.send(Ok(run)).is_ok() {
                            drive();
                        }
                    }
                    Err(error) => {
                        let _ = reply.send(Err(error));
                    }
                }
            }))
            .map_err(|_| anyhow::anyhow!("stream worker stopped, reopen the package"))?;
        let run = receive
            .recv()
            .context("stream worker exited while starting a run, reopen the package")??;
        worker.active = Some(Box::new(run.control.clone()));
        Ok(run)
    }
}
impl<M> StreamRunner<M> {
    pub fn close(&mut self) {
        let Some(worker) = self.worker.take() else {
            return;
        };
        if let Some(control) = worker.active {
            control.stop();
        }
        // Disconnect before joining so an idle worker wakes up.
        drop(worker.commands);
        let _ = worker.thread.join();
    }
}
impl<M> Drop for StreamRunner<M> {
    fn drop(&mut self) {
        self.close();
    }
}

fn serve<M>(
    prepare: impl FnOnce() -> Result<M> + Send + 'static,
    admission: Option<ConcurrencyLimiter>,
    ready: SyncSender<Result<()>>,
    work: std::sync::mpsc::Receiver<Command<M>>,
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
    while let Ok(command) = work.recv() {
        let permit = admission
            .as_ref()
            .map(ConcurrencyLimiter::try_enter)
            .transpose();
        match permit {
            Ok(permit) => command(&mut model, Ok(permit)),
            Err(counts) => command(
                &mut model,
                Err(anyhow::anyhow!(
                    "stream admission denied with {} active calls and limit {}, retry after capacity becomes available",
                    counts.active,
                    counts.limit
                )),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::{
        NoInput,
        transport::{self, Delivery, Limits},
    };
    use std::{num::NonZeroUsize, sync::mpsc, time::Duration};

    struct SlowCleanup {
        settled: SyncSender<()>,
        resume: mpsc::Receiver<()>,
    }

    impl StreamRequest for SlowCleanup {
        type Model = ();
        type Input = NoInput;
        type Output = NoInput;
        type Outcome = bool;

        fn open<'a>(&'a self, _: &'a mut ()) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
            let limit = Limits {
                items: NonZeroUsize::MIN,
                bytes: NonZeroUsize::MIN,
            };
            let ports = transport::open(limit, limit, false);
            Ok(StreamRun::bind(ports, |worker| {
                worker.complete(true);
                self.settled.send(()).unwrap();
                self.resume.recv_timeout(Duration::from_secs(5)).unwrap();
            }))
        }
    }

    #[test]
    fn terminal_delivery_releases_admission_before_retry() -> Result<()> {
        let host = ConcurrencyLimiter::new(1);
        let mut runner = StreamRunner::prepare(|| Ok(()), Some(host.clone()))?;
        let (settled, ready) = sync_channel(0);
        let (release, resume) = sync_channel(0);
        let mut run = runner.start(SlowCleanup { settled, resume })?;
        ready.recv_timeout(Duration::from_secs(5))?;
        let active = host.snapshot().active;
        let pending =
            run.control.outcome().is_none() && matches!(run.output.try_next(), Delivery::Pending);
        release.send(())?;
        assert_eq!(active, 1);
        assert!(
            pending,
            "terminal outcome escaped while the worker still held the permit"
        );
        loop {
            let epoch = run.control.epoch();
            if run.control.outcome().is_some() {
                break;
            }
            run.control.wait(epoch);
        }
        let _permit = host.try_enter().expect("capacity available at terminal");
        assert!(matches!(run.output.try_next(), Delivery::Terminal(value) if *value));
        assert!(matches!(run.output.try_next(), Delivery::End));
        Ok(())
    }
}
