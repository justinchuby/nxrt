//! Transport-independent residency for SDK contracts. Every preparation
//! creates a distinct generation. Sharing resources never shares a state key.
use crate::Runtime;
use anyhow::{Context, Result, bail, ensure};
use nxrt_engine::{
    application::{
        Descriptor, FiniteModel, InspectedModel, Preview, Selection, StreamRequest, StreamRun,
        StreamRunner, TensorMap, TensorPacket, TensorRegistry, UploadRequest,
        completion::Completion, synthesis::Waveform,
    },
    transcription::{paired::SpeechRequest, transducer},
};
use std::{
    path::Path,
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::JoinHandle,
};

trait Retire: Send + Sync {
    fn retire(&self);
}

struct Generation<T> {
    retiring: AtomicBool,
    owner: Mutex<Option<T>>,
}
impl<T: Send> Retire for Generation<T> {
    fn retire(&self) {
        // All callers and shutdown observe completion of the same teardown.
        self.retiring.store(true, Ordering::Release);
        let mut owner = self.owner.lock().unwrap_or_else(|e| e.into_inner());
        drop(owner.take());
    }
}

#[derive(Default)]
struct Directory {
    stopping: bool,
    preparing: usize,
    entries: Vec<Weak<dyn Retire>>,
}

#[derive(Default)]
pub(crate) struct Residents {
    state: Mutex<Directory>,
    drained: Condvar,
}
struct Preparing(Arc<Residents>);
impl Drop for Preparing {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.preparing -= 1;
        self.0.drained.notify_all();
    }
}
impl Retire for nxrt_memory_governor::pressure::WorkspaceTicket {
    fn retire(&self) {
        self.cancel();
    }
}

impl Residents {
    fn track(&self, entry: Arc<dyn Retire>) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            !state.stopping,
            "host stopped during preparation, reload on a live host"
        );
        state.entries.retain(|entry| entry.strong_count() != 0);
        state.entries.push(Arc::downgrade(&entry));
        Ok(())
    }

    pub(crate) fn stop(&self) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stopping = true;
    }
    pub(crate) fn drain(&self) {
        let entries = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let state = self
                .drained
                .wait_while(state, |s| s.preparing != 0)
                .unwrap_or_else(|e| e.into_inner());
            state
                .entries
                .iter()
                .filter_map(Weak::upgrade)
                .collect::<Vec<_>>()
        };
        for entry in entries {
            entry.retire();
        }
    }
    fn begin(self: &Arc<Self>) -> Result<Preparing> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(!state.stopping, "host is stopping, prepare on a live host");
        state.preparing += 1;
        Ok(Preparing(self.clone()))
    }
}

type Lease<T> = Arc<ClientInterest<T>>;

struct ClientInterest<T: Send + 'static> {
    host: Weak<Residents>,
    generation: Arc<Generation<T>>,
}
impl<T: Send + 'static> Drop for ClientInterest<T> {
    fn drop(&mut self) {
        // The directory can still upgrade its weak reference during teardown.
        // A racing shutdown must join the last client's retirement.
        self.generation.retire();
    }
}
impl<T: Send + 'static> ClientInterest<T> {
    async fn with<U: Send + 'static>(
        self: &Arc<Self>,
        call: impl FnOnce(&mut T) -> Result<U> + Send + 'static,
    ) -> Result<U> {
        let lease = self.clone();
        tokio::task::spawn_blocking(move || {
            let mut owner = lease.generation.owner.try_lock().map_err(|e| match e {
                std::sync::TryLockError::WouldBlock => anyhow::anyhow!(
                    "worker busy, retry after the current call or prepare another worker"
                ),
                std::sync::TryLockError::Poisoned(_) => {
                    anyhow::anyhow!("model worker failed, reload the package")
                }
            })?;
            ensure!(
                !lease.generation.retiring.load(Ordering::Acquire),
                "model generation retired, prepare a fresh selection"
            );
            let host = lease
                .host
                .upgrade()
                .context("model host closed, reload on a live host")?;
            ensure!(
                !host
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .stopping,
                "host is stopping, no new calls can start"
            );
            call(
                owner
                    .as_mut()
                    .context("model generation unloaded, prepare a fresh selection")?,
            )
        })
        .await
        .context("model call worker stopped")?
    }
    async fn unload(&self) -> Result<()> {
        let generation = self.generation.clone();
        generation.retiring.store(true, Ordering::Release);
        tokio::task::spawn_blocking(move || generation.retire())
            .await
            .context("model retirement worker stopped")
    }
}

/// A cold, inspected package. No graph worker or resident weights yet.
pub struct Package {
    host: Weak<Residents>,
    model: InspectedModel,
}
impl Runtime {
    pub fn resources(&self) -> Arc<nxrt_engine::ResourceManager> {
        self.registry.resources()
    }
    /// Schedule a host workspace reservation. Wait on a blocking worker at a
    /// safe execution boundary, outside allocator callbacks and registry locks.
    pub fn request_workspace(
        &self,
        bytes: u64,
        priority: u8,
    ) -> anyhow::Result<Arc<nxrt_memory_governor::pressure::WorkspaceTicket>> {
        let host = &self.registry.residents;
        let _preparing = host.begin()?;
        let ticket = self
            .resources()
            .host_ledger()?
            .workspace_queue()
            .request(bytes, priority)?;
        host.track(ticket.clone())?;
        Ok(ticket)
    }
    pub fn inspect_package(
        &self,
        path: impl AsRef<Path>,
        registry: &TensorRegistry,
    ) -> Result<Package> {
        let host = &self.registry.residents;
        let _preparing = host.begin()?;
        let mut config = self.config.engine_config.clone();
        self.resources().bind(&mut config)?;
        let model = InspectedModel::inspect_with(path.as_ref(), config, registry)?;
        Ok(Package {
            host: Arc::downgrade(host),
            model,
        })
    }
}

impl Package {
    pub fn descriptors(&self) -> &[Descriptor] {
        self.model.descriptors()
    }
    pub fn resolve(self, entry: Option<&str>, contract: (&str, u32)) -> Result<Selected> {
        Ok(Selected {
            host: self.host,
            selection: self.model.resolve(entry, Some(contract))?,
        })
    }
}

pub struct Selected {
    host: Weak<Residents>,
    selection: Selection,
}
impl Selected {
    pub fn descriptor(&self) -> &Descriptor {
        self.selection.descriptor()
    }
    async fn install<T: Send + 'static>(
        self,
        prepare: impl FnOnce(Selection) -> Result<T> + Send + 'static,
    ) -> Result<Lease<T>> {
        let host = self
            .host
            .upgrade()
            .context("model host closed before preparation")?;
        let pending = host.begin()?;
        tokio::task::spawn_blocking(move || {
            let _pending = pending;
            let generation = Arc::new(Generation {
                owner: Mutex::new(Some(prepare(self.selection)?)),
                retiring: AtomicBool::new(false),
            });
            host.track(generation.clone())?;
            Ok(Arc::new(ClientInterest {
                host: self.host,
                generation,
            }))
        })
        .await
        .context("model preparation worker stopped")?
    }

    pub async fn finite(self) -> Result<PreparedModel> {
        self.install(FiniteWorker::open).await.map(PreparedModel)
    }
    async fn streaming<R: StreamRequest>(
        self,
        prepare: fn(Selection) -> Result<R::Model>,
    ) -> Result<PreparedStream<R>> {
        self.install(move |s| StreamRunner::prepare(move || prepare(s), None))
            .await
            .map(PreparedStream)
    }
    pub async fn tensor_map(self) -> Result<PreparedStream<TensorMap>> {
        self.streaming(Selection::prepare_tensors).await
    }
    pub async fn upload(self) -> Result<PreparedStream<UploadRequest>> {
        self.streaming(Selection::prepare_tensors).await
    }
    pub async fn preview(self) -> Result<PreparedStream<Preview>> {
        self.streaming(Selection::prepare_preview).await
    }
    pub async fn speech(self) -> Result<PreparedStream<SpeechRequest>> {
        self.streaming(Selection::prepare_speech).await
    }
    pub async fn transducer(self) -> Result<PreparedStream<transducer::Request>> {
        self.streaming(Selection::prepare_transducer).await
    }
    pub async fn completion(self) -> Result<PreparedStream<Completion>> {
        self.streaming(Selection::prepare_completion).await
    }
}

pub struct PreparedStream<R: StreamRequest>(Lease<StreamRunner<R>>);
impl<R: StreamRequest> Clone for PreparedStream<R> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
impl<R: StreamRequest> PreparedStream<R> {
    /// Use the direct transport. The authoritative outcome remains readable
    /// even when cancellation loses a race with publication.
    pub async fn start(&self, request: R) -> Result<StreamRun<R>> {
        self.0.with(move |runner| runner.start(request)).await
    }
    pub async fn unload(&self) -> Result<()> {
        self.0.unload().await
    }
}

type Job = Box<dyn FnOnce(&mut FiniteModel) + Send>;
struct FiniteWorker {
    submit: Option<mpsc::SyncSender<Job>>,
    thread: Option<JoinHandle<()>>,
}
impl FiniteWorker {
    fn open(selection: Selection) -> Result<Self> {
        let (submit, work) = mpsc::sync_channel::<Job>(0);
        let (ready, opened) = mpsc::sync_channel(0);
        let thread = std::thread::Builder::new()
            .name("nxrt-model".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || match selection.prepare_finite() {
                Err(e) => {
                    let _ = ready.send(Err(e));
                }
                Ok(mut model) => {
                    if ready.send(Ok(())).is_ok() {
                        while let Ok(call) = work.recv() {
                            call(&mut model);
                        }
                    }
                }
            })
            .context("start model owner, check worker and memory limits")?;
        let worker = Self {
            submit: Some(submit),
            thread: Some(thread),
        };
        opened
            .recv()
            .context("model owner exited during preparation")??;
        Ok(worker)
    }
    fn call<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut FiniteModel) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (send, reply) = mpsc::sync_channel(0);
        self.submit
            .as_ref()
            .context("model owner closed")?
            .send(Box::new(move |model| {
                let _ = send.send(f(model));
            }))
            .map_err(|_| anyhow::anyhow!("model owner exited, reload the package"))?;
        reply
            .recv()
            .context("model owner exited during execution, reload the package")?
    }
}
impl Drop for FiniteWorker {
    fn drop(&mut self) {
        drop(self.submit.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Clone)]
pub struct PreparedModel(Lease<FiniteWorker>);
impl PreparedModel {
    pub async fn unload(&self) -> Result<()> {
        self.0.unload().await
    }
    pub async fn run(
        &self,
        inputs: Vec<(String, TensorPacket)>,
        outputs: Vec<String>,
    ) -> Result<Vec<TensorPacket>> {
        self.run_entry(None, inputs, outputs).await
    }

    /// Call a public projection on the same resident program and worker.
    pub async fn run_projection(
        &self,
        key: String,
        inputs: Vec<(String, TensorPacket)>,
        outputs: Vec<String>,
    ) -> Result<Vec<TensorPacket>> {
        self.run_entry(Some(key), inputs, outputs).await
    }

    async fn run_entry(
        &self,
        projection: Option<String>,
        inputs: Vec<(String, TensorPacket)>,
        outputs: Vec<String>,
    ) -> Result<Vec<TensorPacket>> {
        self.0
            .with(move |worker| {
                worker.call(move |model| {
                    let inputs = inputs
                        .iter()
                        .map(|(name, packet)| (name.as_str(), packet.tensor()))
                        .collect::<Vec<_>>();
                    let outputs = outputs.iter().map(String::as_str).collect::<Vec<_>>();
                    match projection {
                        Some(key) => model.run_projection(&key, &inputs, &outputs),
                        None => model.run(&inputs, &outputs),
                    }?
                    .iter()
                    .map(TensorPacket::copy)
                    .collect()
                })
            })
            .await
    }
    pub async fn transcribe(&self, pcm: TensorPacket, rate: u32) -> Result<String> {
        self.0
            .with(move |worker| {
                worker.call(move |model| {
                    let FiniteModel::Acoustic(model) = model else {
                        bail!("select a finite acoustic contract before transcribing")
                    };
                    model.transcribe(pcm.tensor(), rate)
                })
            })
            .await
    }
    pub async fn synthesize(&self, text: String) -> Result<Waveform> {
        self.0
            .with(move |worker| {
                worker.call(move |model| {
                    let FiniteModel::Synthesis(model) = model else {
                        bail!("select a synthesis contract before requesting audio")
                    };
                    model.synthesize(&text)
                })
            })
            .await
    }
}
