//! Async entry points shared by applications with different transports.
use crate::{
    ParallelWorkerCount, Runtime, RuntimeConfig,
    completion_control::{Registration, new_id},
    conversation::{ChatTarget, NamedVersion, SubmittedChat, lease_owner, submit_chat},
    driver::{DriverEvent, DriverEventReceiver, DriverGeneration, GenerationDelivery, TurnReceipt},
    prompt::{ChannelDelta, ChannelGate},
    registry::ModelRequestLease,
    types::{ChatCompletionRequest, ChatMessage},
};
use anyhow::{Context, Result};
use nxrt_engine::{
    GeneratePrompt, GenerateRequest, GenerateResult, SessionPromptMode, SessionVersion,
    ToolCallPolicy,
};
use std::path::PathBuf;

/// Configure a single model. Use Runtime::load_from_specs for a catalog.
#[derive(Default)]
pub struct RuntimeBuilder {
    path: Option<PathBuf>,
    resources: Option<std::sync::Arc<nxrt_engine::ResourceManager>>,
    memory_limit: Option<u64>,
    parallel: Option<usize>,
    config: RuntimeConfig,
}
impl RuntimeBuilder {
    pub fn resources(mut self, resources: std::sync::Arc<nxrt_engine::ResourceManager>) -> Self {
        self.resources = Some(resources);
        self
    }
    pub fn memory_limit(mut self, bytes: u64) -> Self {
        self.memory_limit = Some(bytes);
        self
    }
    pub fn model(mut self, path: impl Into<PathBuf>) -> Self {
        self.path = Some(path.into());
        self
    }
    pub fn config(mut self, config: RuntimeConfig) -> Self {
        self.config = config;
        self
    }
    pub fn parallel(mut self, count: usize) -> Self {
        self.parallel = Some(count);
        self
    }
    pub fn max_batch(mut self, rows: usize) -> Self {
        self.config.max_batch = Some(rows);
        self
    }
    /// Keep model initialization and owner handshakes off async executor threads.
    pub async fn build(mut self) -> Result<Runtime> {
        if let Some(count) = self.parallel {
            self.config.parallel = ParallelWorkerCount::new(count).map_err(anyhow::Error::msg)?;
        }
        anyhow::ensure!(
            self.memory_limit.is_none()
                || (self.resources.is_none() && self.config.engine_config.resources.is_none()),
            "choose either memory_limit or a shared resource manager"
        );
        let resources = match self.memory_limit {
            Some(bytes) => Some(nxrt_engine::ResourceManager::host_memory(bytes)?),
            None => self.resources.or_else(|| {
                self.config
                    .engine_config
                    .resources
                    .as_ref()
                    .map(|r| r.manager())
            }),
        };
        if let Some(resources) = resources {
            resources.bind(&mut self.config.engine_config)?;
        }
        tokio::task::spawn_blocking(move || match self.path {
            Some(path) => Runtime::load_with_config(&path, None, self.config),
            None => Runtime::load_from_specs(Vec::new(), self.config),
        })
        .await
        .context("model initialization worker stopped")?
    }
}

impl Runtime {
    pub fn builder() -> RuntimeBuilder {
        RuntimeBuilder::default()
    }
    pub fn chat(&self, messages: Vec<ChatMessage>) -> Chat<'_> {
        self.chat_request(ChatCompletionRequest::new(messages))
    }
    pub fn chat_request(&self, request: ChatCompletionRequest) -> Chat<'_> {
        Chat {
            runtime: self,
            request,
            session: None,
            expected: None,
            prefix_scope: None,
        }
    }
    /// Run a raw prompt on the default model. The caller owns sampling options.
    pub async fn generate(&self, request: GenerateRequest) -> Result<Generation> {
        self.generate_on("", request).await
    }
    pub async fn generate_on(&self, model: &str, request: GenerateRequest) -> Result<Generation> {
        self.generate_prompt(model, request, None).await
    }

    /// Submit a standalone Native prompt in a host-authorized prefix partition.
    /// Use an empty model name for the default model. This never opens a
    /// persistent conversation or accepts a scope from a transport payload.
    pub async fn generate_in_scope(
        &self,
        model: &str,
        scope: nxrt_engine::PrefixCacheScope,
        request: GenerateRequest,
    ) -> Result<Generation> {
        self.generate_prompt(model, request, Some(scope)).await
    }

    fn validate_raw_budget(&self, request: &GenerateRequest) -> Result<()> {
        anyhow::ensure!(
            request.options.max_new_tokens <= self.config.max_output_tokens,
            "max_new_tokens exceeds the configured output limit of {}, reduce the request budget",
            self.config.max_output_tokens
        );
        Ok(())
    }

    /// Run a buffered raw turn on the registered owner. Native requests
    /// default to Append and require exact new token IDs. Set Full for an
    /// edit or raw text. Workflow inputs retain their declared semantics.
    /// The returned receipt belongs to this turn even after the next edit.
    pub async fn generate_at_version(
        &self,
        target: NamedVersion<'_>,
        request: GenerateRequest,
    ) -> Result<(Generation, TurnReceipt)> {
        self.validate_raw_budget(&request)?;
        if matches!(target.version, SessionVersion::Native(_))
            && request.options.session_prompt_mode == SessionPromptMode::Append
        {
            anyhow::ensure!(
                matches!(request.prompt, GeneratePrompt::TokenIds(_)),
                "Native Append requires exact new token IDs. Use SessionPromptMode::Full with the complete prompt for text or edits"
            );
        }
        let (handle, session) = lease_owner(self, target.id)?;
        let _lease = handle.acquire_lease();
        let (generation, receipt) = handle
            .engine
            .generate_at_version(
                session,
                target.version.clone(),
                request,
                ToolCallPolicy::Disabled,
                None,
                GenerationDelivery::Buffered,
            )
            .await?;
        Ok((collect(admit(generation).await?).await?, receipt))
    }

    async fn generate_prompt(
        &self,
        model: &str,
        request: GenerateRequest,
        scope: Option<nxrt_engine::PrefixCacheScope>,
    ) -> Result<Generation> {
        self.validate_raw_budget(&request)?;
        let handle = self.registry.resolve_or_load(model).await?;
        let _lease = handle.acquire_lease();
        let generation = match scope {
            Some(scope) => {
                handle
                    .engine
                    .submit_in_scope(
                        scope,
                        request,
                        ToolCallPolicy::Disabled,
                        GenerationDelivery::Buffered,
                        None,
                    )
                    .await?
            }
            None => {
                handle
                    .engine
                    .generate_on(
                        None,
                        request,
                        ToolCallPolicy::Disabled,
                        None,
                        GenerationDelivery::Buffered,
                        None,
                    )
                    .await?
            }
        };
        collect(admit(generation).await?).await
    }
}

/// Terminal generation and any committed auxiliary workflow records.
pub struct Generation {
    pub result: GenerateResult,
    pub publications: Vec<serde_json::Value>,
}

async fn admit(generation: DriverGeneration) -> Result<DriverEventReceiver> {
    generation
        .admission
        .await
        .context("model worker exited before admission, check worker status")??;
    Ok(generation.events)
}

async fn collect(mut events: DriverEventReceiver) -> Result<Generation> {
    let mut publications = Vec::new();
    while let Some(event) = events.recv().await {
        match event {
            DriverEvent::PromptProgress(_) | DriverEvent::Token(_) => {}
            DriverEvent::WorkflowPublications(batch) => publications.extend(batch),
            DriverEvent::Finished(result) => {
                return Ok(Generation {
                    result,
                    publications,
                });
            }
            DriverEvent::Error(error) => return Err(error.into()),
        }
    }
    anyhow::bail!(
        "generation ended without a terminal result, check worker health and output backpressure"
    )
}

pub struct Chat<'a> {
    runtime: &'a Runtime,
    request: ChatCompletionRequest,
    session: Option<String>,
    expected: Option<&'a nxrt_engine::SessionVersion>,
    prefix_scope: Option<nxrt_engine::PrefixCacheScope>,
}
impl<'a> Chat<'a> {
    pub fn model(mut self, id: impl Into<String>) -> Self {
        self.request.model = id.into();
        self
    }
    /// Require a registered conversation. Missing or evicted names fail before generation.
    pub fn session(mut self, id: impl Into<String>) -> Self {
        self.session = Some(id.into());
        self
    }
    /// Require the named session to still be at this exact committed version.
    /// Use the receipt from the previous response after waiting for a tool.
    pub fn if_version(mut self, expected: &'a nxrt_engine::SessionVersion) -> Self {
        self.expected = Some(expected);
        self
    }

    /// Authorize prefix sharing for standalone Native text chat. A named
    /// session already owns its partition and cannot be relabeled here.
    pub fn prefix_scope(mut self, scope: nxrt_engine::PrefixCacheScope) -> Self {
        self.prefix_scope = Some(scope);
        self
    }
    pub fn max_tokens(mut self, limit: usize) -> Self {
        self.request.max_completion_tokens = Some(limit);
        self
    }
    async fn submit(
        mut self,
        delivery: GenerationDelivery,
    ) -> Result<(String, ModelRequestLease, SubmittedChat)> {
        let target = match (self.session.as_deref(), self.prefix_scope, self.expected) {
            (Some(id), None, Some(base)) => ChatTarget::AtVersion(id, base),
            (Some(id), None, None) => ChatTarget::Existing(id),
            (None, scope, None) => ChatTarget::Standalone(scope),
            (None, _, Some(_)) => anyhow::bail!(
                "if_version requires a named session. Supply the session ID that issued this version"
            ),
            (Some(_), Some(_), _) => anyhow::bail!(
                "a named session owns its prefix scope. Remove prefix_scope or submit a standalone chat"
            ),
        };
        let handle = self
            .runtime
            .registry
            .resolve_or_load(&self.request.model)
            .await?;
        let lease = handle.acquire_lease();
        self.request.model = handle.id.clone();
        self.request.stream = delivery == GenerationDelivery::Streaming;
        if let Some(default) = &handle.output_constraint {
            default.apply_typed_chat(&mut self.request)?;
        }
        let id = new_id("chatcmpl-")?;
        let turn = submit_chat(self.runtime, &handle, &self.request, target, &id, delivery).await?;
        Ok((id, lease, turn))
    }
    pub async fn generate(self) -> Result<ChatResponse> {
        let (_, _lease, turn) = self.submit(GenerationDelivery::Buffered).await?;
        let events = admit(turn.generation).await?;
        if let Some((_, prefilled)) = turn.usage.prepared() {
            crate::metrics::add_prompt_tokens(prefilled);
        }
        let generation = collect(events).await?;
        let (prompt_tokens, prefilled_tokens) = turn.usage.completed(&generation.result)?;
        if turn.usage.prepared().is_none() {
            crate::metrics::add_prompt_tokens(prefilled_tokens);
        }
        let output = turn.projection.buffered(&generation.result)?;
        Ok(ChatResponse {
            output,
            generation,
            receipt: turn.receipt,
            prompt_tokens,
        })
    }
    /// Dropping the stream closes the bounded receiver, signalling cancellation
    /// to the owner. No relay task or unbounded per-token channel is created.
    pub async fn stream(self) -> Result<ChatStream> {
        let (id, lease, turn) = self.submit(GenerationDelivery::Streaming).await?;
        let events = admit(turn.generation).await?;
        let (prompt_tokens, prefilled_tokens) = turn.usage.prepared().context(
            "streaming Chat needs prompt usage before dispatch; use buffered Chat for single-window audio",
        )?;
        crate::metrics::add_prompt_tokens(prefilled_tokens);
        Ok(ChatStream {
            id,
            prompt_tokens,
            active: Some(Active {
                events,
                gate: turn.initial_gate,
                _registration: turn.registration,
                _lease: lease,
            }),
            receipt: turn.receipt,
            finished: None,
            publications: Vec::new(),
        })
    }
}
pub struct ChatResponse {
    pub output: ChannelDelta,
    pub generation: Generation,
    /// Captured by the worker before it released the named session.
    pub receipt: Option<TurnReceipt>,
    pub prompt_tokens: usize,
}

struct Active {
    events: DriverEventReceiver,
    gate: ChannelGate,
    _registration: Registration,
    _lease: ModelRequestLease,
}

pub struct ChatStream {
    pub id: String,
    pub prompt_tokens: usize,
    active: Option<Active>,
    receipt: Option<TurnReceipt>,
    finished: Option<GenerateResult>,
    publications: Vec<serde_json::Value>,
}
impl ChatStream {
    /// Yield only visible channel deltas. The final call flushes incomplete
    /// stop boundaries. Errors terminate the stream and release the route.
    pub async fn next(&mut self) -> Option<Result<ChannelDelta>> {
        loop {
            let active = self.active.as_mut()?;
            let delta = match active.events.recv().await {
                Some(DriverEvent::PromptProgress(_)) => continue,
                Some(DriverEvent::WorkflowPublications(batch)) => {
                    self.publications.extend(batch);
                    continue;
                }
                Some(DriverEvent::Token(token)) => active.gate.push_visible(&token),
                Some(DriverEvent::Finished(result)) => {
                    let last = self.active.take()?.gate.finish_visible(&result);
                    if last.is_ok() {
                        self.finished = Some(result);
                    }
                    last
                }
                Some(DriverEvent::Error(error)) => Err(error.into()),
                None => Err(anyhow::anyhow!(
                    "chat stream closed before completion, check the model worker and consumer speed"
                )),
            };
            if delta.is_err() {
                self.active = None;
            }
            if delta
                .as_ref()
                .is_ok_and(|d| d.content.is_empty() && d.reasoning.is_empty())
            {
                continue;
            }
            return Some(delta);
        }
    }
    /// Available after the terminal event, including token IDs, timings and tool calls.
    pub fn result(&self) -> Option<&GenerateResult> {
        self.finished.as_ref()
    }
    /// Clone before dropping a named stream to inspect the worker's outcome.
    /// Only [Self::result] proves that the final result was delivered.
    pub fn receipt(&self) -> Option<&TurnReceipt> {
        self.receipt.as_ref()
    }
    pub fn publications(&self) -> &[serde_json::Value] {
        &self.publications
    }
}
