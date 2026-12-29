//! Conversation ownership and lease-safe admission across worker instances.
mod branch;
pub use branch::{Branch, NamedVersion};

use crate::{
    Runtime,
    lease::{ModelSessionPlacement, SessionLeaseGuard},
    prompt::CompletionGeneration,
    registry::{ModelHandle, ModelRegistry, RegistryError},
    session::{SessionCloseError, SessionRegistry, SessionRegistryError, SessionRetirement},
};
#[derive(Debug, thiserror::Error)]
pub enum ConversationError {
    #[error(transparent)]
    Input(#[from] crate::prompt::InputError),
    #[error(transparent)]
    Submission(#[from] crate::driver::GenerateSubmitError),

    #[error(transparent)]
    Registry(#[from] RegistryError),
    #[error(transparent)]
    Session(#[from] SessionRegistryError),
    #[error(transparent)]
    Package(#[from] nxrt_engine::PackageExecutionError),
    #[error("session creation failed: {0}")]
    Create(#[source] anyhow::Error),
    #[error("session fork failed: {0}")]
    Fork(#[source] anyhow::Error),
    #[error("cannot close session {0}: {1}")]
    Close(String, #[source] SessionCloseError),
    #[error("{0}")]
    Internal(String),
    #[error("{0}")]
    Conflict(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Unavailable(String),
    #[error("{0}")]
    Invalid(String),
}
use ConversationError as Error;
/// Register a conversation on a loaded model (empty name for the default).
/// Assign a trusted prefix partition once, at creation. A scoped session
/// requires a Native decoder.
pub async fn create_session(
    state: &Runtime,
    model: &str,
    scope: Option<nxrt_engine::PrefixCacheScope>,
) -> Result<String, Error> {
    let handle = state
        .registry
        .resolve(model)
        .map_err(Error::Registry)?
        .ok_or_else(|| {
            Error::NotFound(format!(
                "model {model:?} is not loaded. Load the model before creating a session"
            ))
        })?;
    let _model = handle.acquire_lease();
    let client_id = state
        .sessions
        .next_client_id()
        .map_err(|err| Error::Internal(format!("session id generation failed: {err}")))?;
    let registered = handle
        .engine
        .register_session(&state.sessions, client_id.clone(), None, scope)
        .await
        .map_err(|error| match error.downcast::<SessionRegistryError>() {
            Ok(error) => Error::Session(error),
            Err(error) => Error::Create(error),
        })?;
    close_evicted_session(&state.registry, registered.evicted).await?;

    Ok(client_id)
}
fn acquire(state: &Runtime, source_id: &str) -> Result<SessionLeaseGuard, Error> {
    let binding = state
        .sessions
        .get(source_id)
        .map_err(Error::Session)?
        .ok_or_else(|| Error::NotFound(format!("session {source_id} not found")))?;
    state
        .sessions
        .acquire(binding, source_id)
        .map_err(Error::Package)
}

pub(crate) fn lease_owner(
    state: &Runtime,
    source_id: &str,
) -> Result<(Arc<ModelHandle>, SessionLeaseGuard), Error> {
    let lease = acquire(state, source_id)?;
    let model = lease.model().as_str();
    let handle = state
        .registry
        .resolve(model)
        .map_err(Error::Registry)?
        .ok_or_else(|| {
            Error::Unavailable(format!(
                "session {source_id} belongs to unloaded model '{model}'"
            ))
        })?;
    ensure_session_belongs_to_model(&handle, lease.binding(), source_id)?;
    Ok((handle, lease))
}

/// Observe the current owner before waiting for input. This stamp retains
/// neither a lease nor the model state. It cannot recover an evicted session.
pub async fn session_version(
    state: &Runtime,
    id: &str,
) -> Result<nxrt_engine::SessionVersion, Error> {
    let (handle, lease) = lease_owner(state, id)?;
    handle.engine.session_version(&lease).await.map_err(|error| Error::Unavailable(
        format!("cannot observe session {id} on its current worker: {error:#}. Check worker health and session placement")
    ))
}

/// Fork a committed conversation on its owner without evicting another
/// session. Supply a version after an external wait or a position to branch
/// from the current owner. Cancellation before the worker's publication decision discards
/// the child. Losing a reply after that decision does not undo a fork.
/// The returned version belongs to the new child at publication.
pub async fn fork_session(
    state: &Runtime,
    source_id: &str,
    boundary: impl Into<crate::driver::SessionForkBoundary>,
) -> Result<(String, nxrt_engine::SessionVersion), Error> {
    let (handle, lease) = lease_owner(state, source_id)?;
    let child_id = state.sessions.next_client_id().map_err(|error| {
        Error::Internal(format!("forked session id generation failed: {error}"))
    })?;
    let publication = handle
        .engine
        .fork_session(state.sessions.clone(), lease, boundary, child_id.clone())
        .await
        .map_err(|error| match error.downcast::<SessionRegistryError>() {
            Ok(refusal) => Error::Session(refusal),
            Err(error) if error.is::<tokio::sync::oneshot::error::RecvError>() => {
                Error::Unavailable(format!("{error:#}"))
            }
            Err(error) if error.is::<nxrt_engine::SessionVersionConflict>() => {
                Error::Conflict(error.to_string())
            }
            Err(error) => Error::Fork(error),
        })?;
    Ok((child_id, publication.version().clone()))
}
/// Acquire an exclusive lease before removing the registry entry. Keep
/// the lease until the owner confirms closure, preventing premature reuse.
pub async fn delete_session(state: &Runtime, client_id: &str) -> Result<(), Error> {
    let lease = state
        .sessions
        .take_for_close(client_id)
        .map_err(|error| Error::Close(client_id.to_owned(), error))?;
    close_leased_session(&state.registry, lease).await?;

    Ok(())
}
/// Only standalone prompts may specify a prefix partition at submission.
/// Choose the missing-name policy before looking up a conversation.
#[derive(Clone, Copy)]
pub enum ChatTarget<'a> {
    Standalone(Option<nxrt_engine::PrefixCacheScope>),
    /// Require a registered name. No implicit creation after eviction.
    Existing(&'a str),
    /// Reject a superseded or replaced owner before model execution.
    AtVersion(&'a str, &'a nxrt_engine::SessionVersion),
    /// Allow a first turn to create an unscoped conversation after admission.
    OpenOrResume(&'a str),
}

impl<'a> ChatTarget<'a> {
    /// For transports that accept an optional client-chosen conversation ID.
    pub fn open_or_resume(id: Option<&'a str>) -> Self {
        id.map_or(Self::Standalone(None), Self::OpenOrResume)
    }
}

/// A prompt admitted with zero carry may only start a fresh conversation.
/// A prompt charged for history must retain that exact lease until dispatch.
enum SessionAdmission<'a> {
    Standalone,
    Fresh(&'a str),
    Bound(SessionLeaseGuard),
}

impl<'a> SessionAdmission<'a> {
    fn begin(
        handle: &ModelHandle,
        sessions: &SessionRegistry,
        target: ChatTarget<'a>,
    ) -> Result<Self, Error> {
        let client_id = match target {
            ChatTarget::Standalone(_) => return Ok(Self::Standalone),
            ChatTarget::Existing(id)
            | ChatTarget::AtVersion(id, _)
            | ChatTarget::OpenOrResume(id) => id,
        };
        let Some(binding) = sessions.get(client_id)? else {
            return match target {
                ChatTarget::OpenOrResume(_) => Ok(Self::Fresh(client_id)),
                _ => Err(Error::NotFound(format!(
                    "session {client_id} is no longer registered. Restore a checkpoint or create a session and resend the full history"
                ))),
            };
        };
        ensure_session_belongs_to_model(handle, &binding, client_id)?;
        Ok(Self::Bound(sessions.acquire(binding, client_id)?))
    }

    async fn carry(&self, handle: &ModelHandle) -> Result<nxrt_engine::SessionPrefillCarry, Error> {
        let Self::Bound(lease) = self else {
            return Ok(nxrt_engine::SessionPrefillCarry::default());
        };
        handle
            .engine
            .session_prefill_carry(lease.placement())
            .await
            .map_err(|err| Error::Internal(format!("session prefill carry failed: {err}")))
    }

    async fn finish(
        self,
        state: &Runtime,
        handle: &ModelHandle,
        worker: Option<crate::worker::WorkerId>,
    ) -> Result<Option<SessionLeaseGuard>, Error> {
        match self {
            Self::Standalone => Ok(None),
            Self::Bound(lease) => {
                ensure_slot_matches(worker, lease.placement().worker)?;
                Ok(Some(lease))
            }
            Self::Fresh(id) => open_fresh_session(state, handle, id, worker)
                .await
                .map(Some),
        }
    }
}

/// Refuse a session id that names a conversation inside a *different* model.
///
/// A binding is a model plus a placement, and a placement means nothing outside
/// the engine that issued it: every engine numbers its sessions from its own
/// counter, so model B's engine almost certainly has a session with model A's
/// session's id, holding an unrelated conversation. Continuing A's session on B
/// would therefore not fail — it would silently generate into whatever B had
/// there, and write the result back over it.
///
/// The refusal is a 409 because the request is well formed and the session is
/// real; what conflicts is the pairing. Sending the same request to the model
/// the session belongs to succeeds.
fn ensure_session_belongs_to_model(
    handle: &ModelHandle,
    binding: &ModelSessionPlacement,
    client_id: &str,
) -> Result<(), Error> {
    handle
        .engine
        .validate_session_binding(binding)
        .map_err(|error| Error::Conflict(format!("session {client_id}: {error:#}")))
}

/// The session id a completion should be accounted and submitted under.
///
/// A fill-in-the-middle completion is not a turn in a conversation: the FIM
/// submit path takes no session at all. Opening one for it would claim an LRU
/// slot — closing another client's live conversation once the registry is full —
/// for a request that never touches it, and would charge that conversation's
/// tokens to a prefill FIM does not perform.
pub fn conversational_session_id<'a>(
    generation: &CompletionGeneration,
    client_session_id: Option<&'a str>,
) -> Option<&'a str> {
    match generation {
        CompletionGeneration::Plain(_) => client_session_id,
        CompletionGeneration::Fim { .. } => None,
    }
}

fn ensure_slot_matches(
    selected: Option<crate::worker::WorkerId>,
    owner: crate::worker::WorkerId,
) -> Result<(), Error> {
    if selected.is_some_and(|worker| worker != owner) {
        return Err(Error::Invalid(format!(
            "id_slot={} conflicts with session owner slot {}; retain its slot or start a new session",
            selected.unwrap().index(),
            owner.index()
        )));
    }
    Ok(())
}

async fn open_fresh_session(
    state: &Runtime,
    handle: &ModelHandle,
    client_id: &str,
    worker: Option<crate::worker::WorkerId>,
) -> Result<SessionLeaseGuard, Error> {
    let sessions = &state.sessions;
    let opened = handle
        .engine
        .open_session(worker, None)
        .await
        .map_err(Error::Create)?;
    let binding = handle.engine.binding(opened);
    // Nothing else can name a session this request has not published yet, so
    // this cannot conflict — and taking it here means the session is leased
    // from the moment it exists, whichever way the claim below resolves.
    let lease = sessions
        .acquire_unpublished(binding.clone(), client_id)
        .map_err(Error::Package)?;
    // Insert checks the name before eviction under the registry lock.
    // Even an idle winner can now have history absent from our budget.
    match sessions.insert(client_id.to_owned(), binding) {
        Ok(evicted) => {
            close_evicted_session(&state.registry, evicted).await?;
            Ok(lease)
        }
        Err(error) => {
            close_leased_session(&state.registry, SessionRetirement(lease)).await?;
            match error {
                SessionRegistryError::AlreadyBound => Err(Error::Conflict(format!(
                    "session {client_id} was created during admission. Check its history before retrying the turn"
                ))),
                other => Err(Error::Session(other)),
            }
        }
    }
}

/// Close a session the registry let go of, on the model that owns it, under the
/// lease it was handed back holding.
///
/// The engine is resolved from the guard rather than passed in. That is the
/// whole point of the guard carrying a model: the registry spans every loaded
/// model, so the conversation an eviction hands back is routinely *not* the one
/// the evicting request is working on. Closing it on the caller's engine would
/// have destroyed whatever conversation happened to share its placement there —
/// and two engines sharing a placement is the normal case, since every engine
/// numbers its sessions from its own counter.
///
/// The guard is consumed here, so the lease is released exactly when the engine
/// has answered — never earlier, which would let a turn start on a session that
/// is being closed, and never later, which would strand the id.
async fn close_leased_session(
    registry: &ModelRegistry,
    lease: SessionRetirement,
) -> Result<(), Error> {
    let model = lease.model().as_str().to_string();
    let Some(handle) = registry.resolve(&model).map_err(Error::Registry)? else {
        // The model was unloaded while this conversation was bound to it. Its
        // engine — and therefore the session — is already gone, so there is
        // nothing left to close; dropping the guard frees the lease.
        tracing::warn!(
            model = %model,
            "session's model is no longer loaded; its engine session went with it",
        );
        return Ok(());
    };
    if lease.placement().instance() != handle.engine.workers.model_instance() {
        // No current engine can interpret a retired pool's local ids. An old
        // in-flight handle retains its own state until that owner is released.
        tracing::debug!(model=%model,"retired session removed without touching the current model instance");
        return Ok(());
    }
    handle.engine.close_session(lease).await.map_err(|err| {
        err.chain()
            .find_map(|source| source.downcast_ref::<crate::worker::WorkerUnavailable>())
            .map_or_else(
                || Error::Internal(format!("session close failed: {err}")),
                |unavailable| Error::Unavailable(unavailable.to_string()),
            )
    })
}

/// Close an evicted binding, if the registry handed one back.
async fn close_evicted_session(
    registry: &ModelRegistry,
    evicted: Option<SessionRetirement>,
) -> Result<(), Error> {
    match evicted {
        Some(evicted) => close_leased_session(registry, evicted).await,
        None => Ok(()),
    }
}

use crate::{
    completion_control::Registration,
    driver::{DriverGeneration, GenerationDelivery},
    prompt::{self, ChannelGate, ChatProjection, PreparedChatInput},
    types::{ChatCompletionRequest, ChatMessageContent, ChatMessageContentPart},
};

/// An enqueued turn. Keep the registration alive through the final event.
/// Await the driver's admission before exposing a successful streaming response.
pub struct SubmittedChat {
    pub generation: DriverGeneration,
    pub projection: ChatProjection,
    pub initial_gate: ChannelGate,
    pub registration: Registration,
    pub usage: ChatPromptUsage,
    /// Present for named chats. Pair with this submission’s Finished event.
    pub receipt: Option<crate::driver::TurnReceipt>,
}

/// Ordinary Chat usage is known before dispatch. The explicit audio and
/// projected media workers supply their physical count only from the completed
/// stateless turn.
#[derive(Clone, Copy)]
pub enum ChatPromptUsage {
    Prepared { attended: usize, prefilled: usize },
    StatelessMedia,
}

impl ChatPromptUsage {
    pub fn prepared(self) -> Option<(usize, usize)> {
        match self {
            Self::Prepared {
                attended,
                prefilled,
            } => Some((attended, prefilled)),
            Self::StatelessMedia => None,
        }
    }

    pub fn completed(self, result: &nxrt_engine::GenerateResult) -> anyhow::Result<(usize, usize)> {
        use anyhow::Context as _;

        if let Some(counts) = self.prepared() {
            return Ok(counts);
        }
        let timings = result.timings.as_ref().context(
            "completed stateless media turn did not report its physical prompt count; inspect the Native media worker"
        )?;
        anyhow::ensure!(
            timings.cached_prompt_tokens == 0 && result.retained_cache_tokens == 0,
            "stateless media turn unexpectedly published cached positions; inspect the Native media worker"
        );
        Ok((timings.prompt_tokens, timings.prompt_tokens))
    }
}

/// Apply the model's prompt and media contracts, admit the context and
/// enqueue one chat turn. The id must be unique among live completions.
/// A rejected prompt never creates a conversation or evicts a live one.
/// Only the trusted host can provide a standalone prefix scope. Leave
/// it unset for named sessions and untrusted wire requests.
pub async fn submit_chat(
    runtime: &Runtime,
    handle: &ModelHandle,
    request: &ChatCompletionRequest,
    target: ChatTarget<'_>,
    id: &str,
    delivery: GenerationDelivery,
) -> Result<SubmittedChat, ConversationError> {
    let named = !matches!(target, ChatTarget::Standalone(_));
    let prefix_scope = match target {
        ChatTarget::Standalone(scope) => scope,
        _ => None,
    };
    let config = &runtime.config;
    prompt::validate_request(request, config)?;
    prompt::validate_extensions(request)?;
    prompt::validate_slot_selection(request, handle)?;
    let worker = prompt::selected_slot(request)?;
    let budget = request.output_budget(config.max_output_tokens);
    let audio_model = handle
        .prepared_model
        .as_ref()
        .filter(|model| model.has_windowed_audio_worker() && !request.input_audio().is_empty());
    if audio_model.is_some()
        && (request.stream || delivery != GenerationDelivery::Buffered || named || worker.is_some())
    {
        return Err(InputError::invalid_request(
            "single-window CPU audio chat is buffered and stateless; set stream=false and omit session and slot selection"
        ).into());
    }
    let media_model = handle.prepared_model.as_ref().and_then(|model| {
        model
            .projected_media_capabilities()
            .map(|capabilities| (model, capabilities))
    });
    if !media_model.is_some_and(|(_, capabilities)| capabilities.video)
        && let Some((message, index)) =
            request
                .messages
                .iter()
                .enumerate()
                .find_map(|(message, item)| {
                    let ChatMessageContent::Parts(parts) = item.content.as_ref()? else {
                        return None;
                    };
                    parts
                        .iter()
                        .position(|part| matches!(part, ChatMessageContentPart::VideoUrl { .. }))
                        .map(|part| (message, part))
                })
    {
        return Err(InputError::invalid_request(format!(
            "What: message {message} content part {index} (input_video/video_url) was rejected. \
             Why: the loaded model has no video projection. \
             How: remove the video, use text or image_url with an image-capable model, or load a video-capable --mmproj."
        )).into());
    }
    let media_model = media_model.map(|(model, _)| model);
    if media_model.is_some()
        && (request.stream || delivery != GenerationDelivery::Buffered || named || worker.is_some())
    {
        return Err(InputError::invalid_request(
            "projected image/video chat is buffered and stateless; set stream=false and omit session and slot selection"
        ).into());
    }
    let stateless_media = audio_model.is_some() || media_model.is_some();
    let PreparedChatInput {
        prepared,
        pipeline_input,
    } = if let Some(model) = audio_model {
        prompt::prepare_windowed_audio_chat_input(request, handle, config, model, budget)?
    } else if let Some(model) = media_model {
        prompt::prepare_projected_media_chat_input(request, handle, config, model, budget).await?
    } else {
        prompt::prepare_chat_input(
            request,
            handle,
            config,
            named,
            budget,
            prompt::reserved_output_tokens(request, config.max_output_tokens),
        )
        .await?
    };
    if pipeline_input.is_some() && prefix_scope.is_some() {
        return Err(Error::Invalid(
            "standalone prefix scopes require text chat. Remove prefix_scope to submit media"
                .into(),
        ));
    }
    // The lease covers the carry read and the subsequent submission. Opening a
    // fresh session is delayed until every fallible input check has succeeded.
    let admission = SessionAdmission::begin(handle, &runtime.sessions, target)?;
    let carry = admission.carry(handle).await?;
    let count = |history: usize| {
        history.checked_add(prepared.prompt_tokens)
        .ok_or_else(|| Error::Invalid("prompt plus carried session tokens overflowed, shorten the input or start a fresh session".into()))
    };
    let (usage, budget) = if stateless_media {
        (ChatPromptUsage::StatelessMedia, budget)
    } else {
        let attended = count(carry.attended)?;
        let prefilled = count(carry.reprefilled)?;
        (
            ChatPromptUsage::Prepared {
                attended,
                prefilled,
            },
            prompt::admit_output_budget(request, attended, budget, handle.model_max_context)?,
        )
    };
    let projection = ChatProjection::new(handle, &prepared, request, config.output_buffer_bytes)?;
    let initial_gate = projection
        .start()
        .map_err(|e| Error::Invalid(format!("response prefix is invalid: {e:#}")))?;
    let registration = runtime.completion_controls.register_request(
        id,
        handle,
        request,
        &prepared.request.options,
    )?;
    let mut generation_request = prepared.request;
    generation_request.options.max_new_tokens = budget;
    generation_request.options.max_context = handle.model_max_context;
    let policy = crate::tool_protocol::request_policy(request, handle.tool_protocol.as_ref())
        .map_err(|e| Error::Invalid(format!("admit declared tool call policy: {e}")))?;
    let session = admission.finish(runtime, handle, worker).await?;
    let (generation, receipt) = match session {
        Some(lease) => {
            // Chat renders a complete decoder prompt, including after an edit.
            // Workflow inputs retain the package's declared semantics.
            generation_request.options.session_prompt_mode = nxrt_engine::SessionPromptMode::Full;
            let expected = match target {
                ChatTarget::AtVersion(_, base) => Some(base.clone()),
                _ => None,
            };
            let (generation, receipt) = handle
                .engine
                .observe_generation(
                    lease,
                    expected,
                    generation_request,
                    policy,
                    pipeline_input,
                    delivery,
                )
                .await?;
            (generation, Some(receipt))
        }
        None => {
            let generation = match prefix_scope {
                Some(scope) => {
                    handle
                        .engine
                        .submit_in_scope(scope, generation_request, policy, delivery, worker)
                        .await?
                }
                None => {
                    handle
                        .engine
                        .submit_generation(
                            None,
                            generation_request,
                            policy,
                            pipeline_input,
                            delivery,
                            worker,
                        )
                        .await?
                }
            };
            (generation, None)
        }
    };
    Ok(SubmittedChat {
        generation,
        projection,
        initial_gate,
        registration,
        usage,
        receipt,
    })
}

use crate::{
    prompt::{InputError, PreparedCompletion, admit_output_budget},
    types::CompletionRequest,
};
use std::sync::Arc;

/// An admitted raw completion. Keep its resolved model and sampling controls
/// with it so a hot reload cannot change the tokenizer or execution owner.
pub struct CompletionPlan {
    model: Arc<ModelHandle>,
    sampling: Arc<ChatCompletionRequest>,
    prepared: PreparedCompletion,
}
pub struct SubmittedCompletion {
    pub generation: DriverGeneration,
    pub registration: Registration,
    pub prompt_tokens: usize,
    pub prefilled_tokens: usize,
}
impl CompletionPlan {
    pub fn prepare(
        runtime: &Runtime,
        model: &Arc<ModelHandle>,
        request: &CompletionRequest,
    ) -> Result<Self, InputError> {
        prompt::validate_request(&request.sampling, &runtime.config)?;
        prompt::validate_extensions(&request.sampling)?;
        let mut prepared = prompt::prepare_completion(request, model, &runtime.config)?;
        let prompt_tokens = prepared.prompt_tokens;
        admit_completion_output(
            &mut prepared,
            &request.sampling,
            prompt_tokens,
            &runtime.config,
            model.model_max_context,
        )?;
        let options = prepared.generation.options_mut();
        if options.constraint.is_some() || options.reasoning_budget.is_some() {
            prompt::validate_request_processors(
                options,
                &model.tokenizer,
                prompt::ProcessorValidation::DriverOwnedBeforeSse,
            )
            .map_err(|e| {
                InputError::invalid_request(format!("invalid completion constraint: {e:#}"))
            })?;
        }
        Ok(Self {
            model: Arc::clone(model),
            sampling: Arc::clone(&request.sampling),
            prepared,
        })
    }
    /// Each member of one prompt batch inherits the first selection, even if
    /// a concurrent admin request changes the active adapter.
    pub fn prepare_sibling(
        &self,
        runtime: &Runtime,
        request: &CompletionRequest,
    ) -> Result<Self, InputError> {
        if !Arc::ptr_eq(&self.sampling, &request.sampling) {
            return Err(InputError::invalid_request(
                "batch prompts must share the first prompt's sampling controls; submit separate batches for independent controls",
            ));
        }
        let mut plan = Self::prepare(runtime, &self.model, request)?;
        let options = match &self.prepared.generation {
            CompletionGeneration::Plain(req) => &req.options,
            CompletionGeneration::Fim { options, .. } => options,
        };
        plan.prepared.generation.options_mut().adapter_selection =
            options.adapter_selection.clone();
        Ok(plan)
    }
    pub async fn submit(
        self,
        runtime: &Runtime,
        id: &str,
        client_session_id: Option<&str>,
    ) -> Result<SubmittedCompletion, Error> {
        let Self {
            model,
            sampling,
            mut prepared,
        } = self;
        let conversational = conversational_session_id(&prepared.generation, client_session_id);
        if client_session_id.is_some() && conversational.is_none() {
            return Err(Error::Invalid(
                "FIM completions are stateless; remove the session id".into(),
            ));
        }
        let admission = SessionAdmission::begin(
            &model,
            &runtime.sessions,
            ChatTarget::open_or_resume(conversational),
        )?;
        let carried = admission.carry(&model).await?;
        let count = |n: usize| {
            n.checked_add(prepared.prompt_tokens)
            .ok_or_else(||Error::Invalid("prompt plus session length overflowed; shorten the prompt or begin a new session".into()))
        };
        let prompt_tokens = count(carried.attended)?;
        let prefilled_tokens = count(carried.reprefilled)?;
        admit_completion_output(
            &mut prepared,
            &sampling,
            prompt_tokens,
            &runtime.config,
            model.model_max_context,
        )?;
        let registration = runtime.completion_controls.register_request(
            id,
            &model,
            &sampling,
            prepared.generation.options_mut(),
        )?;
        let worker = prompt::selected_slot(&sampling)?;
        let session = admission.finish(runtime, &model, worker).await?;
        let generation = submit_completion(
            &model,
            prepared.generation,
            session,
            GenerationDelivery::from_stream(sampling.stream),
            worker,
        )
        .await?;
        Ok(SubmittedCompletion {
            generation,
            registration,
            prompt_tokens,
            prefilled_tokens,
        })
    }
}
fn admit_completion_output(
    prepared: &mut PreparedCompletion,
    request: &ChatCompletionRequest,
    prompt_tokens: usize,
    config: &crate::RuntimeConfig,
    max_context: Option<usize>,
) -> Result<(), InputError> {
    prepared.generation.options_mut().max_constraint_bytes = config.output_buffer_bytes;
    prepared.generation.options_mut().max_new_tokens = admit_output_budget(
        request,
        prompt_tokens,
        request.output_budget(config.max_output_tokens),
        max_context,
    )?;
    Ok(())
}
async fn submit_completion(
    handle: &ModelHandle,
    generation: CompletionGeneration,
    session: Option<SessionLeaseGuard>,
    delivery_mode: crate::driver::GenerationDelivery,
    selected_worker: Option<crate::worker::WorkerId>,
) -> Result<DriverGeneration, Error> {
    match generation {
        CompletionGeneration::Plain(request) => handle
            .engine
            .generate_on(
                session,
                request,
                nxrt_engine::ToolCallPolicy::Disabled,
                None,
                delivery_mode,
                selected_worker,
            )
            .await
            .map_err(Error::Submission),
        CompletionGeneration::Fim { tokens, options } => {
            let fim_config = handle
                .fim_config
                .clone()
                .ok_or_else(|| Error::Invalid("FIM is not supported by this model".into()))?;
            handle
                .engine
                .generate_fim_on(tokens, fim_config, options, delivery_mode, selected_worker)
                .await
                .map_err(Error::Submission)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn session_admission_rejects_a_late_binding_even_after_the_winner_finishes()
    -> anyhow::Result<()> {
        let runtime = Runtime::builder()
            .model(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../tests/fixtures/tiny-llm"),
            )
            .config(crate::RuntimeConfig {
                max_sessions: 1,
                engine_config: crate::EngineConfig {
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            })
            .parallel(1)
            .build()
            .await?;
        let model = runtime.registry.resolve("")?.unwrap();
        let name = "first-turn";
        let begin =
            || SessionAdmission::begin(&model, &runtime.sessions, ChatTarget::OpenOrResume(name));
        // Both see an empty name. Pause one turn between accounting and publication.
        let late = begin()?;
        assert_eq!(late.carry(&model).await?.attended, 0);
        let first = begin()?.finish(&runtime, &model, None).await?.unwrap();
        let binding = first.binding().clone();
        let base = model.engine.session_version(&first).await?;
        drop(first);
        runtime
            .chat(vec![crate::ChatMessage::user("tok1 tok2")])
            .session(name)
            .max_tokens(2)
            .generate()
            .await?;
        let version = || async {
            let lease = begin()?.finish(&runtime, &model, None).await?.unwrap();
            model.engine.session_version(&lease).await
        };
        let before = version().await?;
        assert_ne!(before, base);
        let result = late.finish(&runtime, &model, None).await;
        assert!(
            matches!(result, Err(Error::Conflict(ref reason)) if reason.contains(name) && reason.contains("retrying"))
        );
        assert_eq!(model.engine.worker_statuses()[0].worker.live_sessions, 1);
        assert_eq!(runtime.sessions.inspect_placement(name)?, Some(binding));
        assert_eq!(version().await?, before);
        delete_session(&runtime, name).await?;
        runtime.shutdown().await
    }
}
