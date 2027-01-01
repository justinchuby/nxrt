//! Transport-independent residency for SDK contracts. Every preparation
//! creates a distinct generation. Sharing resources never shares a state key.
use crate::Runtime;
use anyhow::{Context, Result, bail, ensure};
use nxrt_engine::{
    application::{
        Descriptor, FiniteModel, InspectedModel, Preview, Selection, StreamRequest, StreamRun,
        StreamRunner, TensorMap, TensorPacket, TensorRegistry, TokenStream, UploadRequest,
        synthesis::Waveform,
    },
    transcription::{paired::SpeechRequest, transducer},
};
use std::{
    path::Path,
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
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
    fn install<T: Send + 'static>(self: &Arc<Self>, owner: T) -> Result<Lease<T>> {
        let generation = Arc::new(Generation {
            owner: Mutex::new(Some(owner)),
            retiring: AtomicBool::new(false),
        });
        self.track(generation.clone())?;
        Ok(Arc::new(ClientInterest {
            host: Arc::downgrade(self),
            generation,
        }))
    }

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
    /// Resolve a delivery contract before allocating a text worker.
    pub fn find_audio(
        &self,
        format: nxrt_engine::AudioOutputFormat,
        delivery: nxrt_metadata::MediaDelivery,
    ) -> Result<Option<String>> {
        self.selection.find_audio(format, delivery)
    }
    /// Select a unique buffered audio view before allocating a resident.
    pub fn buffered_audio_interface(
        &self,
        format: nxrt_engine::AudioOutputFormat,
    ) -> Result<String> {
        self.selection.buffered_audio_interface(format)
    }
    async fn prepare<T: Send + 'static>(
        self,
        prepare: impl FnOnce(Selection, &Arc<Residents>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let host = self
            .host
            .upgrade()
            .context("model host closed before preparation")?;
        let pending = host.begin()?;
        tokio::task::spawn_blocking(move || {
            let _pending = pending;
            prepare(self.selection, &host)
        })
        .await
        .context("model preparation worker stopped")?
    }

    async fn install<T: Send + 'static>(
        self,
        prepare: impl FnOnce(Selection) -> Result<T> + Send + 'static,
    ) -> Result<Lease<T>> {
        self.prepare(move |selection, host| host.install(prepare(selection)?))
            .await
    }

    /// Prepare independent text owners from one pinned package. Failure
    /// retires every owner built by this call before returning.
    pub async fn text_workers(self, count: std::num::NonZeroUsize) -> Result<Vec<PreparedModel>> {
        self.prepare(move |selection, host| {
            let factory = Arc::new(selection.text_worker_factory()?);
            let mut workers = Vec::new();
            for _ in 0..count.get() {
                let factory = factory.clone();
                let runner = StreamRunner::prepare(
                    move || Ok(FiniteModel::Text(Box::new(factory.build_worker()?))),
                    None,
                )?;
                workers.push(PreparedModel(host.install(runner)?));
            }
            Ok(workers)
        })
        .await
    }

    pub async fn finite(self) -> Result<PreparedModel> {
        self.install(|selection| StreamRunner::prepare(move || selection.prepare_finite(), None))
            .await
            .map(PreparedModel)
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
}

pub struct PreparedStream<R: StreamRequest>(Lease<StreamRunner<R::Model>>);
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

#[derive(Clone)]
pub struct PreparedModel(Lease<StreamRunner<FiniteModel>>);
/// Request history and tool authority for either complete replies or logits.
/// Only the logits path accepts sampling options and a generation limit.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolTurn {
    pub messages: Vec<crate::ChatMessage>,
    pub tools: Vec<crate::types::ChatTool>,
    pub tool_choice: Option<crate::types::ToolChoice>,
    pub parallel_tool_calls: Option<bool>,
}

impl ToolTurn {
    fn prepare(
        self,
        dialect: nxrt_metadata::ToolProtocol,
    ) -> Result<(
        crate::ChatCompletionRequest,
        crate::tool_protocol::ToolProtocol,
        nxrt_engine::ToolCallPolicy,
    )> {
        let protocol = crate::tool_protocol::ToolProtocol::from_resolved(dialect);
        let mut request = crate::ChatCompletionRequest::new(self.messages);
        request.tools = Some(self.tools);
        request.tool_choice = self.tool_choice;
        request.parallel_tool_calls = self.parallel_tool_calls;
        crate::tool_protocol::validate_request(&request, Some(&protocol), None)?;
        let policy = crate::tool_protocol::request_policy(&request, Some(&protocol))?;
        Ok((request, protocol, policy))
    }
}

impl PreparedModel {
    /// Apply the package's chat template and the caller's tool authority to
    /// the resident logits program. No provisional calls leave the worker.
    pub async fn generate_tools(
        &self,
        interface: String,
        turn: ToolTurn,
        limit: usize,
        selection: nxrt_engine::pipeline::program::SelectionRequest,
        limits: nxrt_model_io::TemplateLimits,
    ) -> Result<(
        nxrt_engine::application::GeneratedTokens,
        nxrt_engine::application::tools::ToolReply,
    )> {
        let (cancel, receiver) = tokio::sync::oneshot::channel::<()>();
        let result = self
            .0
            .with(move |worker| {
                worker.call(move |model| {
                    let FiniteModel::Tensors(model) = model else {
                        bail!("prepare the logits program for tool generation")
                    };
                    let budget = model.generation_budget()?;
                    let mut generator = model.generator(&interface)?;
                    let dialect = generator.tool_protocol()?;
                    let (request, protocol, policy) = turn.prepare(dialect)?;
                    let rendered = protocol.render(&request)?;
                    let messages = request
                        .messages
                        .iter()
                        .map(|message| {
                            crate::prompt::template_message(message, None, Some(dialect))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let prompt =
                        generator.encode_chat(&messages, rendered.tools_json.as_deref(), limits)?;
                    generator.generate_tools(
                        &prompt,
                        limit,
                        selection,
                        policy,
                        budget,
                        nxrt_engine::GenerationControl::from_cancellation_probe(move || {
                            cancel.is_closed()
                        }),
                    )
                })
            })
            .await;
        drop(receiver);
        result
    }

    /// Render and validate on the owner thread. Dropping the future cancels
    /// uncommitted work. The caller controls any subsequent tool invocation.
    pub async fn tool_reply(
        &self,
        turn: ToolTurn,
    ) -> Result<nxrt_engine::application::tools::ToolReply> {
        let (cancel, receiver) = tokio::sync::oneshot::channel::<()>();
        let result = self
            .0
            .with(move |worker| {
                worker.call(move |model| {
                    let FiniteModel::Tools(model) = model else {
                        bail!("select a chat tools interface")
                    };
                    let (request, protocol, policy) = turn.prepare(model.protocol())?;
                    let rendered = protocol.render(&request)?;
                    let prompt = crate::prompt::build_prompt_with_tool_prefix(
                        &request,
                        &rendered.fallback_prefix,
                        None,
                        Some(model.protocol()),
                    )?;
                    model.reply(
                        &prompt,
                        policy,
                        nxrt_engine::GenerationControl::from_cancellation_probe(move || {
                            cancel.is_closed()
                        }),
                    )
                })
            })
            .await;
        drop(receiver);
        result
    }

    /// Start bounded generation using the same resident as tensor calls.
    pub async fn start_tokens(&self, request: TokenStream) -> Result<StreamRun<TokenStream>> {
        self.0
            .with(move |worker| worker.start_tokens(request))
            .await
    }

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
            .with(move |worker| worker.run_tensors(projection, inputs, outputs))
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
    /// Stage raw PCM under an aggregate response limit. Dropping the future
    /// cancels uncommitted work at the next program cancellation boundary.
    pub async fn render_pcm(
        &self,
        request: nxrt_engine::application::text::AudioRender,
        id: nxrt_engine::pipeline::program::RevisionId,
    ) -> Result<(
        nxrt_engine::pipeline::AudioStreamFormat,
        Vec<nxrt_engine::pipeline::PcmWindow>,
    )> {
        let (cancel, receiver) = tokio::sync::oneshot::channel::<()>();
        let result = self
            .0
            .with(move |worker| {
                worker.call(move |model| {
                    let FiniteModel::Text(model) = model else {
                        bail!("select a text assembly contract before rendering PCM")
                    };
                    model.render_pcm(
                        request,
                        model.revision_budget()?,
                        &|| cancel.is_closed(),
                        id,
                    )
                })
            })
            .await;
        drop(receiver);
        result
    }

    /// Assemble text and encode the selected audio interface on the resident owner.
    pub async fn render_audio(
        &self,
        request: nxrt_engine::application::text::AudioRender,
    ) -> Result<nxrt_engine::EncodedAudio> {
        self.0
            .with(move |worker| {
                worker.call(move |model| {
                    let FiniteModel::Text(model) = model else {
                        bail!("select a text assembly contract before rendering audio")
                    };
                    model.render_audio(request)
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
