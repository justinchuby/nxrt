//! Model-token constraints over the shared declared response projection.
use crate::byte_grammar::{
    GrammarByteBudgetExceeded, GrammarByteCursor, GrammarCandidate, GrammarTokenVocabulary,
};
use crate::byte_stream::{ByteStreamBufferExceeded, ByteStreamContract, ByteStreamState};
use crate::json_prefix::{InvalidJsonEscape, JsonPrefix};
use crate::logits::{
    Constraint, ConstraintPrefixError, ProcessorContext, TokenCandidateSource, TokenId,
};
use crate::response_template::{
    IncompleteResponseUtf8, MissingResponseField, NonMonotonicProjection, ResponseBufferExceeded,
    projection_extension,
};
use crate::text_projection::{ProjectionKind, TextProjection, TextView};
use crate::tokenization::{NonMonotonicText, TokenTextDecoder};
use anyhow::{Context, ensure};
use nxrt_model_io::Tokenizer;
use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

#[derive(Debug, thiserror::Error)]
#[error(
    "response content candidate evaluation failed and state recovery also failed: {recovery:#}"
)]
struct ResponseConstraintRecovery {
    #[source]
    operation: anyhow::Error,
    recovery: anyhow::Error,
}

/// Implementation search limits are distinct from the final output language.
/// The optional workspace override is the existing decoded-text resource policy;
/// no new public request cap or unbounded search mode is introduced.
#[derive(Clone, Copy, Debug)]
enum FrontierResource {
    States,
    Transitions,
    RetainedBytes,
    ByteWork,
}
impl std::fmt::Display for FrontierResource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::States => "states",
            Self::Transitions => "transitions",
            Self::RetainedBytes => "retained bytes",
            Self::ByteWork => "byte-work units",
        })
    }
}
#[derive(Debug, thiserror::Error)]
#[error(
    "{stage} continuation search needs {requested} {resource} with an allowance of {limit} {resource}; increase GenerateOptions::max_decoder_workspace_bytes with matching Host/process headroom and retry the same grammar; no language rejection was established"
)]
pub(crate) struct FrontierResourceExceeded {
    stage: &'static str,
    resource: FrontierResource,
    requested: usize,
    limit: usize,
}
#[derive(Clone, Copy)]
struct FrontierLimits {
    states: usize,
    transitions: usize,
    retained_bytes: usize,
    byte_work: usize,
}
impl FrontierLimits {
    fn new(output_bytes: usize, workspace: Option<usize>) -> anyhow::Result<Self> {
        // Preserve the historical finite default. An explicit decoder workspace
        // changes resource allowance, never the accepted grammar or output cap.
        let default_bytes = output_bytes.saturating_mul(4).clamp(4096, 16 * 1024 * 1024);
        let retained_bytes = workspace.unwrap_or(default_bytes);
        ensure!(
            retained_bytes > 0,
            "max_decoder_workspace_bytes must be positive for decoded continuation search; omit it for the finite default or supply a nonzero workspace allowance"
        );
        // Work/state ceilings scale together with explicit retained workspace.
        // Below-default workspaces keep the old ceilings and are refused by the
        // earlier byte limit, rather than changing a language decision.
        let scale = retained_bytes.div_ceil(default_bytes).max(1);
        let scaled = |base: usize| {
            base.checked_mul(scale)
            .ok_or(fancy_regex::budget::BudgetError::SizeOverflow)
            .context("decoded continuation workspace implies an unrepresentable finite search allowance; reduce max_decoder_workspace_bytes")
        };
        Ok(Self {
            states: scaled(4096)?,
            transitions: scaled(262144)?,
            retained_bytes,
            byte_work: scaled(256 * 1024 * 1024)?,
        })
    }
    fn require(
        &self,
        resource: FrontierResource,
        requested: usize,
        stage: &'static str,
    ) -> anyhow::Result<()> {
        let limit = match resource {
            FrontierResource::States => self.states,
            FrontierResource::Transitions => self.transitions,
            FrontierResource::RetainedBytes => self.retained_bytes,
            FrontierResource::ByteWork => self.byte_work,
        };
        if requested > limit {
            return Err(FrontierResourceExceeded {
                stage,
                resource,
                requested,
                limit,
            }
            .into());
        }
        Ok(())
    }
}

// Only the arena owns each retained mutable payload. Predecessor indices
// reconstruct a real token witness without cloning full histories per state.
struct ContextualProductRow {
    remaining: usize,
    output: Vec<u8>,
    stream: ByteStreamState,
    predecessor: Option<(usize, TokenId)>,
    _payload: crate::ProcessorExternalAdmission,
}
struct ContextualEffectRow {
    terminal: bool,
    output: Vec<u8>,
    stream: ByteStreamState,
    allowed: bool,
    _payload: crate::ProcessorExternalAdmission,
}

impl crate::contextual_search::RetainedRow for ContextualProductRow {
    fn retained_payload_bytes(&self) -> u64 {
        self._payload.bytes()
    }
}
impl crate::contextual_search::RetainedRow for ContextualEffectRow {
    fn retained_payload_bytes(&self) -> u64 {
        self._payload.bytes()
    }
}

struct ContextualSearch<'a> {
    scope: &'a crate::ProcessorAllocationScope,
    budget: &'a Arc<fancy_regex::budget::ExecutionBudget>,
}

enum Codec {
    Bytes(Arc<ByteStreamContract>),
    Canonical(Box<Tokenizer>),
    Contextual(Arc<crate::publication_decoder::PreparedPublicationDecoder>),
}

/// The Box is actual mutable descriptor backing, separately admitted from its
/// immutable TokenIds/Utf8Text payload owners. Field order drops backing before
/// its permit. Arc headers and the pre-existing preservation seed are not a
/// claim of complete metadata/RSS governance.
struct OwnedCanonicalDecoder {
    decoder: Box<TokenTextDecoder>,
    _descriptor: crate::ProcessorExternalAdmission,
}
impl OwnedCanonicalDecoder {
    fn layout() -> std::alloc::Layout {
        std::alloc::Layout::new::<TokenTextDecoder>()
    }
    fn require_scope(&self, scope: &crate::ProcessorAllocationScope) -> anyhow::Result<()> {
        ensure!(
            self.decoder.allocation_scope()?.same_scope(scope),
            "canonical response decoder descriptor belongs to another request allocation scope; reset its history before preparing this request"
        );
        Ok(())
    }
    fn construct(
        scope: &crate::ProcessorAllocationScope,
        build: impl FnOnce() -> anyhow::Result<TokenTextDecoder>,
    ) -> anyhow::Result<Self> {
        // SAFETY: allocate_with supplies the concrete, nonzero descriptor layout;
        // this allocator returns unique global storage compatible with Box drop.
        let allocate = |layout| unsafe { std::alloc::alloc(layout) };
        unsafe { Self::allocate_with(scope, build, allocate) }
    }
    /// # Safety
    /// `allocate` returns null or unique global-allocator storage for exactly the
    /// supplied nonzero Layout, including its alignment and Box deallocation.
    unsafe fn allocate_with(
        scope: &crate::ProcessorAllocationScope,
        build: impl FnOnce() -> anyhow::Result<TokenTextDecoder>,
        allocate: impl FnOnce(std::alloc::Layout) -> *mut u8,
    ) -> anyhow::Result<Self> {
        let layout = Self::layout();
        ensure!(
            layout.size() > 0,
            "canonical decoder descriptor unexpectedly has zero layout; repair its allocation owner"
        );
        let bytes = u64::try_from(layout.size())?;
        let descriptor = scope.reserve_external(bytes, crate::ProcessorAllocationRole::Scratch)
            .context("admit the actual canonical response decoder descriptor before allocation; release retained snapshots or increase Host headroom")?;
        let state = build()?;
        let pointer = allocate(layout).cast::<TokenTextDecoder>();
        if pointer.is_null() {
            return Err(nxrt_memory_api::MemoryError::AllocationFailed {
                tier: "host", requested: bytes,
                reason: "global allocator refused the canonical response decoder descriptor; release retained snapshots or increase Host/process headroom".into(),
            }.into());
        }
        // SAFETY: the allocator contract provides uniquely owned aligned storage
        // of the exact global layout. Initialize once, then transfer its sole
        // ownership to Box, which drops the state and deallocates before permit.
        let decoder = unsafe {
            pointer.write(state);
            Box::from_raw(pointer)
        };
        Ok(Self {
            decoder,
            _descriptor: descriptor,
        })
    }
    fn try_clone(&self, scope: &crate::ProcessorAllocationScope) -> anyhow::Result<Self> {
        // Never charge the old authority before rejecting a foreign caller.
        self.require_scope(scope)?;
        Self::construct(scope, || self.decoder.try_clone())
    }
}

struct CanonicalDecoderSlot {
    preserved: Arc<std::collections::BTreeSet<u32>>,
    live: Option<OwnedCanonicalDecoder>,
}
impl CanonicalDecoderSlot {
    fn unbound(preserved: &std::collections::BTreeSet<u32>) -> Self {
        // Same preservation metadata seed as before; no Box or descriptor grant
        // is created until a real request execution supplies its actual scope.
        Self {
            preserved: Arc::new(preserved.clone()),
            live: None,
        }
    }
    fn bind(
        &mut self,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<&mut TokenTextDecoder> {
        if let Some(live) = &self.live {
            live.require_scope(scope)?;
        }
        if self.live.is_none() {
            let preserved = self.preserved.clone();
            let live = OwnedCanonicalDecoder::construct(scope, || {
                Ok(TokenTextDecoder::from_preserved_owner(preserved, scope))
            })?;
            self.live = Some(live);
        }
        let live = self.live.as_mut().context("canonical descriptor allocation did not install its owned state; retry this request with a fresh grammar")?;
        live.decoder.bind_allocation_scope(scope)?;
        Ok(live.decoder.as_mut())
    }
    fn try_clone(&self, scope: &crate::ProcessorAllocationScope) -> anyhow::Result<Self> {
        let live = self
            .live
            .as_ref()
            .map(|live| live.try_clone(scope))
            .transpose()?;
        Ok(Self {
            preserved: self.preserved.clone(),
            live,
        })
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "keep funded contextual state inline instead of adding an unaccounted Box allocation or another owner"
)]
enum DecoderState {
    Bytes(ByteStreamState),
    Canonical(CanonicalDecoderSlot),
    Contextual(crate::contextual_decoder::ContextualTextState),
}

impl Codec {
    fn new_state(
        &self,
        preserved: &std::collections::BTreeSet<u32>,
    ) -> anyhow::Result<DecoderState> {
        Ok(match self {
            Self::Bytes(contract) => DecoderState::Bytes(contract.new_state()),
            Self::Canonical(_) => DecoderState::Canonical(CanonicalDecoderSlot::unbound(preserved)),
            Self::Contextual(prepared) => DecoderState::Contextual(prepared.contextual_state()?),
        })
    }
}

impl DecoderState {
    fn try_clone(&self, scope: &crate::ProcessorAllocationScope) -> anyhow::Result<Self> {
        match self {
            Self::Bytes(state) => Ok(Self::Bytes(state.clone())),
            Self::Canonical(state) => state.try_clone(scope).map(Self::Canonical),
            Self::Contextual(state) => state.try_clone().map(Self::Contextual),
        }
    }

    fn is_identity(&self) -> bool {
        matches!(self, Self::Bytes(state) if state.is_identity())
    }
}

#[derive(Clone, Copy)]
enum Normalization {
    ProtocolOnly,
    CanonicalXml,
    Json,
    Literal,
}
impl Normalization {
    fn parse(self, text: &str) -> anyhow::Result<LogicalPrefix> {
        match self {
            Self::CanonicalXml => Ok(LogicalPrefix::CanonicalXml(text.to_owned())),
            Self::Json => JsonPrefix::parse(text).map(LogicalPrefix::Json),
            Self::Literal | Self::ProtocolOnly => Ok(LogicalPrefix::Literal(text.to_owned())),
        }
    }
}
enum LogicalPrefix {
    CanonicalXml(String),
    Json(JsonPrefix),
    Literal(String),
}
impl LogicalPrefix {
    fn canonical(&self) -> &str {
        match self {
            Self::CanonicalXml(_) => "",
            Self::Json(prefix) => &prefix.canonical,
            Self::Literal(text) => text,
        }
    }
    fn has_pending_escape(&self) -> bool {
        matches!(self, Self::Json(prefix) if prefix.has_pending_escape())
    }
    fn pending_piece_syntax_viable(&self, piece: &[u8]) -> bool {
        match self {
            Self::Json(prefix) => prefix.pending_piece_syntax_viable(piece),
            Self::CanonicalXml(_) | Self::Literal(_) => true,
        }
    }
    fn preview(
        &self,
        cursor: &mut GrammarByteCursor,
        committed: &str,
        pending: &[u8],
    ) -> anyhow::Result<GrammarCandidate> {
        match self {
            Self::CanonicalXml(text) => {
                let Some(projected) = nxrt_metadata::tool_protocol::canonical_xml_prefix(text)
                else {
                    return Ok(GrammarCandidate::Rejected { byte_offset: 0 });
                };
                if !pending.is_empty() && !projected.permits_pending_utf8 {
                    return Ok(GrammarCandidate::Rejected { byte_offset: 0 });
                }
                for prefix in projected.alternatives {
                    let mut bytes = prefix.into_bytes();
                    bytes.extend_from_slice(pending);
                    if let GrammarCandidate::Viable { complete } = cursor.preview_root(&bytes)? {
                        return Ok(GrammarCandidate::Viable {
                            complete: complete && projected.complete && pending.is_empty(),
                        });
                    }
                }
                Ok(GrammarCandidate::Rejected { byte_offset: 0 })
            }
            Self::Json(prefix) => prefix.preview(cursor, committed, pending),
            Self::Literal(text) => {
                if let Some(suffix) = text.strip_prefix(committed) {
                    let mut bytes = suffix.as_bytes().to_vec();
                    bytes.extend_from_slice(pending);
                    cursor.preview(&bytes)
                } else {
                    let mut bytes = text.as_bytes().to_vec();
                    bytes.extend_from_slice(pending);
                    cursor.preview_root(&bytes)
                }
            }
        }
    }
}

/// Logical history is independent of retained funded capacity. Empty history
/// has no allocator until the caller supplies its real request scope.
#[derive(Default)]
struct ContentTokenHistory {
    storage: Option<crate::ProcessorArray<TokenId>>,
    length: usize,
}
impl ContentTokenHistory {
    fn capacity(&self) -> usize {
        self.storage.as_ref().map_or(0, |storage| storage.len())
    }
    fn clear(&mut self) {
        self.length = 0;
    }
    fn ensure_append(&self) -> anyhow::Result<()> {
        ensure!(
            self.length < self.capacity(),
            "response content history has no admitted capacity for token {}; prepare this context before advancing its decoder",
            self.length
        );
        Ok(())
    }
    fn push(&mut self, token: TokenId) -> anyhow::Result<()> {
        self.ensure_append()?;
        self.storage
            .as_mut()
            .context("response content history owner disappeared; prepare this request again")?
            .as_mut_slice()[self.length] = token;
        self.length += 1;
        Ok(())
    }
    fn install(
        &mut self,
        replacement: Option<crate::processor_memory::PendingProcessorArray<TokenId>>,
    ) -> anyhow::Result<()> {
        if let Some(mut replacement) = replacement {
            // An earlier current-mask consumption may already have installed
            // equal or larger capacity. Keep that live owner rather than
            // publishing a stale smaller candidate during completion.
            if replacement.len() <= self.capacity() {
                return Ok(());
            }
            ensure!(
                self.length <= replacement.len(),
                "response content history grew beyond its prepared capacity; prepare this exact context again"
            );
            replacement.as_mut_slice()[..self.length].copy_from_slice(self);
            self.storage = Some(replacement.publish());
        }
        Ok(())
    }
}
impl std::ops::Deref for ContentTokenHistory {
    type Target = [TokenId];
    fn deref(&self) -> &Self::Target {
        self.storage
            .as_ref()
            .map_or(&[], |storage| &storage.as_slice()[..self.length])
    }
}

/// Nested lazy recognizers retain this uncommitted capacity in the outer
/// preparation. It is installed only after that outer proof is consumed.
pub(crate) struct PreparedContentCapacity {
    identity: Arc<crate::constraint_workspace::ConstraintOwnerIdentity>,
    replacement: Option<crate::processor_memory::PendingProcessorArray<TokenId>>,
}

#[derive(Default)]
struct ContextualWitness {
    tokens: Option<crate::ProcessorArray<TokenId>>,
}
impl std::ops::Deref for ContextualWitness {
    type Target = [TokenId];
    fn deref(&self) -> &[TokenId] {
        self.tokens.as_ref().map_or(&[], |tokens| tokens.as_slice())
    }
}
impl ContextualWitness {
    fn set(
        &mut self,
        tokens: &[TokenId],
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        // Publish a fresh real caller-owned numeric array; a hint from another
        // request may be read but its authority is never used for this growth.
        let mut next =
            scope.allocate::<TokenId>(tokens.len(), crate::ProcessorAllocationRole::History)?;
        next.as_mut_slice().copy_from_slice(tokens);
        self.tokens = Some(next);
        Ok(())
    }
}

struct State {
    projection: TextProjection,
    decoder: DecoderState,
    json: GrammarByteCursor,
    history: ContentTokenHistory,
    raw: String,
    normalized: LogicalPrefix,
    ended: bool,
    // A search ordering hint only: every reuse is fully decoded and checked
    // against this candidate, its real remaining budget and the grammar.
    contextual_witness: ContextualWitness,
}

/// Token endings, preserved specials and the prepared decoded vocabulary are
/// one resolved set of facts. Raw grammar cannot also carry decoded transforms.
pub(crate) enum ConstraintTokens {
    Raw(ByteStreamContract),
    Decoded {
        preparation: Option<Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
        max_tokens: usize,
        search_workspace: Option<usize>,
        vocabulary: Option<crate::pipeline::token_policy::SelectionVocabulary>,
        endings: Vec<TokenId>,
        render_stop: bool,
        preserved: std::collections::BTreeSet<u32>,
    },
}
impl ConstraintTokens {
    pub(crate) fn decoded(
        endings: Vec<TokenId>,
        preserved: &std::collections::BTreeSet<u32>,
        preparation: Option<Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
        max_tokens: usize,
    ) -> Self {
        Self::Decoded {
            preparation,
            max_tokens,
            search_workspace: None,
            vocabulary: None,
            endings,
            render_stop: true,
            preserved: preserved.clone(),
        }
    }
    pub(crate) fn with_stop_visibility(mut self, visible: bool) -> anyhow::Result<Self> {
        let Self::Decoded { render_stop, .. } = &mut self else {
            anyhow::bail!("raw token grammars define their own terminal events")
        };
        *render_stop = visible;
        Ok(self)
    }
    pub(crate) fn with_sampling_vocabulary(
        mut self,
        authority: crate::pipeline::token_policy::SelectionVocabulary,
    ) -> anyhow::Result<Self> {
        let Self::Decoded { vocabulary, .. } = &mut self else {
            anyhow::bail!(
                "raw constraint vocabulary is owned by its resolved byte catalogue; do not attach a separate decoded domain"
            );
        };
        *vocabulary = Some(authority);
        Ok(self)
    }
    pub(crate) fn with_search_workspace(
        mut self,
        workspace: Option<usize>,
    ) -> anyhow::Result<Self> {
        let Self::Decoded {
            search_workspace, ..
        } = &mut self
        else {
            anyhow::bail!(
                "raw token grammars cannot attach a decoded continuation workspace; prepare the declared decoded-token product instead"
            );
        };
        *search_workspace = workspace;
        Ok(self)
    }
}

pub(crate) struct ContentConstraint {
    identity: Arc<crate::constraint_workspace::ConstraintOwnerIdentity>,
    normalization: Normalization,
    projection_kind: ProjectionKind,
    prefix: String,
    max_bytes: usize,
    max_tokens: Option<usize>,
    frontier_limits: FrontierLimits,
    endings: HashSet<TokenId>,
    render_stop: bool,
    vocabulary: HashSet<TokenId>,
    codec: Codec,
    plain_vocabulary: Option<GrammarTokenVocabulary>,
    preserved: std::collections::BTreeSet<u32>,
    state: Mutex<State>,
}

mod completion;
mod contextual;
mod literal;
impl ContentConstraint {
    pub(crate) fn json_schema(
        tokenizer: &Tokenizer,
        schema: &serde_json::Value,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        Self::new(
            tokenizer,
            GrammarByteCursor::json_schema(schema, max_bytes)?,
            Normalization::Json,
            projection_kind,
            prefix,
            max_bytes,
            tokens,
        )
    }
    /// Free final text still has canonical framing and real argument schemas.
    /// Preview validates those semantics without cloning all visible text into
    /// a second grammar string for every sampled vocabulary candidate.
    pub(crate) fn channel_protocol(
        tokenizer: &Tokenizer,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        Self::new(
            tokenizer,
            GrammarByteCursor::regex("(?s:.*)", max_bytes)?,
            Normalization::ProtocolOnly,
            projection_kind,
            prefix,
            max_bytes,
            tokens,
        )
    }

    pub(crate) fn raw_json_schema(
        tokenizer: &Tokenizer,
        schema: &serde_json::Value,
        max_bytes: usize,
        contract: ByteStreamContract,
    ) -> anyhow::Result<Self> {
        Self::new(
            tokenizer,
            GrammarByteCursor::json_schema(schema, max_bytes)?,
            Normalization::Json,
            ProjectionKind::Plain,
            "",
            max_bytes,
            ConstraintTokens::Raw(contract.into_raw()),
        )
    }

    pub(crate) fn text(
        tokenizer: &Tokenizer,
        grammar: &crate::config::TextGrammar,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        let cursor = match grammar {
            crate::config::TextGrammar::Regex(pattern) => {
                GrammarByteCursor::regex(pattern, max_bytes)?
            }
            crate::config::TextGrammar::Lark(source) => GrammarByteCursor::lark(source, max_bytes)?,
        };
        Self::new(
            tokenizer,
            cursor,
            Normalization::Literal,
            projection_kind,
            prefix,
            max_bytes,
            tokens,
        )
    }
    /// Consume a branch view from the actual Engine-prepared grammar catalog.
    /// This path never recompiles source or creates a second parser factory.
    pub(crate) fn prepared_catalog(
        tokenizer: &Tokenizer,
        cursor: GrammarByteCursor,
        spelling: crate::config::GrammarSpelling,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        let normalization = match spelling {
            crate::config::GrammarSpelling::Literal => Normalization::Literal,
            crate::config::GrammarSpelling::CanonicalXml => Normalization::CanonicalXml,
        };
        Self::new(
            tokenizer,
            cursor,
            normalization,
            projection_kind,
            prefix,
            max_bytes,
            tokens,
        )
    }

    fn new(
        tokenizer: &Tokenizer,
        mut json: GrammarByteCursor,
        normalization: Normalization,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        let render_stop = !matches!(
            &tokens,
            ConstraintTokens::Decoded {
                render_stop: false,
                ..
            }
        );
        let (raw, decoded, max_tokens, search_workspace, authority, endings, preserved) =
            match tokens {
                ConstraintTokens::Raw(contract) => {
                    let authority = contract.sampled_vocabulary.map_or_else(
                        || {
                            crate::pipeline::token_policy::SelectionVocabulary::for_tokenizer(
                                tokenizer,
                            )
                        },
                        Ok,
                    )?;
                    (
                        Some(contract),
                        None,
                        None,
                        None,
                        Some(authority),
                        Vec::new(),
                        Default::default(),
                    )
                }
                ConstraintTokens::Decoded {
                    preparation,
                    max_tokens,
                    search_workspace,
                    vocabulary,
                    endings,
                    preserved,
                    ..
                } => (
                    None,
                    preparation,
                    Some(max_tokens),
                    search_workspace,
                    vocabulary,
                    endings,
                    preserved,
                ),
            };
        let authority = authority.map_or_else(
            || crate::pipeline::token_policy::SelectionVocabulary::for_tokenizer(tokenizer),
            Ok,
        )?;
        authority.validate_tokenizer(tokenizer)?;
        let output_width = authority.preparation_width();
        let vocabulary = tokenizer
            .token_id_inventory()
            .ids()
            .iter()
            .copied()
            .filter(|id| (*id as usize) < output_width)
            .collect::<HashSet<_>>();
        let codec = if let Some(plan) = decoded.as_ref().and_then(|prepared| prepared.contextual())
        {
            ensure!(
                max_tokens.is_some_and(|n| n > 0 && n <= plan.limits().generation_tokens),
                "contextual grammar needs the same finite generation token budget as its publication plan; prepare the actual request before constraining it"
            );
            Codec::Contextual(
                decoded
                    .as_ref()
                    .context("contextual plan lost its preparation authority")?
                    .clone(),
            )
        } else {
            let contract = match raw {
                Some(contract) => Some(Arc::new(contract)),
                None => match decoded.as_ref().and_then(|prepared| prepared.contract()) {
                    Some(contract) => Some(contract.clone()),
                    None => ByteStreamContract::resolve_output_shared(tokenizer, &preserved)?,
                },
            };
            match contract {
                Some(contract) => Codec::Bytes(contract),
                None => Codec::Canonical(Box::new(tokenizer.clone())),
            }
        };
        let mut projection = projection_kind.create(prefix, max_bytes)?;
        let raw = projection.content(false)?;
        let normalized = (|| -> anyhow::Result<LogicalPrefix> {
            let normalized = normalization.parse(&raw)?;
            if let GrammarCandidate::Rejected { byte_offset } = normalized.preview(&mut json, "", b"")? {
                anyhow::bail!("content constraint prefix is rejected by its grammar at logical byte {byte_offset}; provide a grammar-valid partial content value or adjust the grammar");
            }
            json.commit(normalized.canonical().as_bytes())
                .context("commit normalized assistant prefill to the JSON recognizer")?;
            Ok(normalized)
        })().map_err(|source| ConstraintPrefixError { source })?;
        let plain_vocabulary = match (&projection_kind, &codec) {
            (ProjectionKind::Plain, Codec::Bytes(contract))
                if !matches!(normalization, Normalization::CanonicalXml)
                    && !contract.has_literal_replace() =>
            {
                Some(GrammarTokenVocabulary::new(
                    &contract.pieces.dense_bytes(output_width)?,
                )?)
            }
            _ => None,
        };
        let decoder = codec.new_state(&preserved)?;
        Ok(Self {
            identity: Arc::new(crate::constraint_workspace::ConstraintOwnerIdentity),
            normalization,
            projection_kind,
            prefix: prefix.into(),
            max_bytes,
            max_tokens,
            frontier_limits: FrontierLimits::new(max_bytes, search_workspace)?,
            render_stop,
            endings: endings
                .into_iter()
                .filter(|id| (*id as usize) < output_width)
                .collect(),
            vocabulary,
            codec,
            plain_vocabulary,
            preserved: preserved.clone(),
            state: Mutex::new(State {
                projection,
                decoder,
                json,
                history: ContentTokenHistory::default(),
                raw,
                normalized,
                ended: false,
                contextual_witness: ContextualWitness::default(),
            }),
        })
    }

    pub(crate) fn prepare_capacity(
        &self,
        required: usize,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<PreparedContentCapacity> {
        let state = self.state.lock().map_err(|_| {
            anyhow::anyhow!("response content history state is poisoned; rebuild this constraint")
        })?;
        let physical_limit = if let Codec::Contextual(prepared) = &self.codec {
            let plan = prepared
                .contextual()
                .context("contextual history preparation lost its plan")?;
            plan.require_history_capacity(required)?;
            plan.limits().history_tokens
        } else {
            usize::MAX
        };
        let replacement = if required > state.history.capacity() {
            let capacity = required
                .checked_next_power_of_two()
                .unwrap_or(required)
                .min(physical_limit);
            Some(crate::processor_memory::PendingProcessorArray::new(scope.allocate(capacity, crate::ProcessorAllocationRole::History).context("admit response content committed token history before decoder/parser mutation; release Host headroom or shorten generation")?))
        } else {
            None
        };
        Ok(PreparedContentCapacity {
            identity: self.identity.clone(),
            replacement,
        })
    }
    pub(crate) fn install_capacity(&self, prepared: PreparedContentCapacity) -> anyhow::Result<()> {
        ensure!(
            Arc::ptr_eq(&self.identity, &prepared.identity),
            "prepared content capacity belongs to another grammar; prepare the matching lazy recognizer before consuming its history"
        );
        let mut state = self.state.lock().map_err(|_| {
            anyhow::anyhow!("response content history state is poisoned; rebuild this constraint")
        })?;
        state.history.install(prepared.replacement)
    }

    fn reset(&self, state: &mut State) -> anyhow::Result<()> {
        state.projection = self.projection_kind.create(&self.prefix, self.max_bytes)?;
        match &mut state.decoder {
            // Same capacity-retaining principle as ContentTokenHistory::clear:
            // replay must retain this live entity, not replace its funded IDs.
            DecoderState::Contextual(decoder) => decoder.reset(),
            _ => state.decoder = self.codec.new_state(&self.preserved)?,
        }
        state.history.clear();
        state.raw = state.projection.content(false)?;
        state.normalized = self.normalization.parse(&state.raw)?;
        state.json.reset()?;
        state.json.commit(state.normalized.canonical().as_bytes())?;
        state.ended = false;
        Ok(())
    }

    /// Restart a raw lazy JSON value at a captured byte offset, which can fall
    /// inside a model token or an unfinished UTF-8 scalar. The caller has
    /// already proved an identity byte decoder and serializes activation.
    pub(crate) fn seed_raw_bytes(&self, bytes: &[u8]) -> anyhow::Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("lazy JSON state is poisoned; restart this completion"))?;
        self.reset(&mut state)?;
        let result = (|| {
            ensure!(
                state.decoder.is_identity()
                    && matches!(self.projection_kind, ProjectionKind::Plain),
                "lazy JSON raw replay requires a plain identity byte decoder; use a supported raw tokenizer contract"
            );
            let State {
                projection,
                json,
                raw,
                normalized,
                ..
            } = &mut *state;
            ensure!(
                Self::admit_preview(projection.with_preview(bytes, false, |view| {
                    Self::inspect_grammar(
                        view,
                        json,
                        raw,
                        normalized.canonical(),
                        false,
                        self.normalization,
                    )
                }))?,
                "lazy JSON trigger replay is not a viable JSON Schema prefix; include the captured trigger and its suffix in the schema value"
            );
            self.advance_bytes(&mut state, bytes, false)
        })();
        match result {
            Err(operation) => {
                if let Err(recovery) = self.reset(&mut state) {
                    return Err(ResponseConstraintRecovery {
                        operation,
                        recovery,
                    }
                    .into());
                }
                Err(operation)
            }
            result => result,
        }
    }

    fn inspect_grammar(
        view: TextView<'_>,
        json: &mut GrammarByteCursor,
        base_raw: &str,
        base_canonical: &str,
        terminal: bool,
        normalization: Normalization,
    ) -> anyhow::Result<bool> {
        if matches!(normalization, Normalization::ProtocolOnly) {
            // TextView was created through the canonical parser preview, which
            // already checked channel order and every active argument root.
            return Ok(true);
        }
        let published = view.content(terminal);
        if projection_extension(&published, base_raw, terminal, "content")?.is_none() {
            return Ok(true);
        }
        let grammar = if terminal {
            published.clone()
        } else {
            view.grammar_content()
        };
        let normalized = normalization.parse(&grammar)?;
        let pending = view.pending_bytes()?;
        let status = normalized.preview(json, base_canonical, pending)?;
        if let GrammarCandidate::Viable { complete } = status
            && (!terminal || complete)
        {
            return Ok(true);
        }
        // End trimming can hide whitespace only after a complete value. An
        // incomplete JSON string must validate its provisional trailing data.
        if pending.is_empty() || view.pending_can_be_trimmed() {
            let trimmed = normalization.parse(&published)?;
            let status = trimmed.preview(json, base_canonical, b"")?;
            return Ok(matches!(
                status,
                GrammarCandidate::Viable { complete: true }
            ));
        }
        Ok(false)
    }

    fn inspect(
        &self,
        state: &mut State,
        id: TokenId,
        scope: &crate::ProcessorAllocationScope,
        budget: Option<&Arc<fancy_regex::budget::ExecutionBudget>>,
    ) -> anyhow::Result<bool> {
        if !self.vocabulary.contains(&id) || state.ended {
            return Ok(false);
        }
        if !self.render_stop && self.endings.contains(&id) {
            return self.finish_state(state, scope);
        }
        if let Codec::Contextual(prepared) = &self.codec {
            return self.contextual_can_continue(
                state,
                id,
                prepared,
                scope,
                budget.context(
                    "contextual candidate preview is missing its actual mask work authority",
                )?,
            );
        }
        let terminal = self.endings.contains(&id);
        let mut fork = state.decoder.try_clone(scope)?;
        let bytes = self.decode(&mut fork, id, terminal, true, scope)?;
        let retained = match &fork {
            DecoderState::Bytes(decoder) => decoder.retained_bytes(),
            _ => 0,
        };
        if state
            .projection
            .retained_bytes()
            .checked_add(bytes.len())
            .and_then(|size| size.checked_add(retained))
            .is_none_or(|size| size > self.max_bytes)
        {
            return Err(ResponseBufferExceeded {
                limit: self.max_bytes,
            }
            .into());
        }
        if !terminal
            && let DecoderState::Bytes(decoder) = &fork
            && decoder.has_literal_replace()
            && decoder.retained_bytes() > 0
        {
            return self.literal_can_continue(state, bytes, decoder.clone());
        }
        let suffix = match &fork {
            DecoderState::Bytes(decoder) if !terminal => {
                Some((decoder.provisional_tail(self.max_bytes)?, decoder.clone()))
            }
            _ => None,
        };
        let State {
            projection,
            json,
            raw,
            normalized,
            ..
        } = state;
        if let Some((tail, decoder)) = suffix
            && !tail.is_empty()
        {
            let mut provisional = bytes.clone();
            provisional.extend(tail);
            if Self::admit_preview(projection.with_preview(&provisional, false, |view| {
                Self::inspect_grammar(
                    view,
                    json,
                    raw,
                    normalized.canonical(),
                    false,
                    self.normalization,
                )
            }))? {
                return Ok(true);
            }
            return self.suffix_can_end(state, bytes, decoder);
        }
        projection.with_preview(&bytes, terminal, |view| {
            Self::inspect_grammar(
                view,
                json,
                raw,
                normalized.canonical(),
                terminal,
                self.normalization,
            )
        })
    }
}

impl Constraint for ContentConstraint {
    fn prepare(
        &self,
        context: &ProcessorContext,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<crate::PreparedConstraint> {
        // Candidate previews never append committed history. Synchronizing an
        // ordinary mask needs exactly the supplied token count.
        let capacity = self.prepare_capacity(context.generated_tokens.len(), scope)?;
        Ok(crate::PreparedConstraint::with_history(
            context,
            scope,
            self.identity.clone(),
            capacity.replacement,
        ))
    }
    fn prepare_advance(
        &self,
        context: &ProcessorContext,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<crate::PreparedConstraint> {
        let required = context
            .generated_tokens
            .len()
            .checked_add(1)
            .context("response content quantum history length overflows; shorten generation")?;
        let capacity = self.prepare_capacity(required, scope)?;
        Ok(crate::PreparedConstraint::with_history(
            context,
            scope,
            self.identity.clone(),
            capacity.replacement,
        )
        .for_successor(context))
    }

    fn allowed_next_tokens(
        &self,
        context: &ProcessorContext,
        candidates: TokenCandidateSource<'_>,
        allowed: &mut [bool],
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        candidates.validate_mask(allowed)?;
        let scope = prepared.allocation_scope().clone();
        // One actual mask operation, including history synchronization and all
        // distinct semantic candidate searches, consumes one work authority.
        // A vocabulary cannot multiply the total ceiling by creating a fresh
        // budget for each rejected candidate.
        let budget = match &self.codec {
            Codec::Contextual(preparation) => Some(
                preparation
                    .contextual()
                    .context("contextual mask lost its compiled plan")?
                    .operation_budget(crate::decoded_text_control::probe()),
            ),
            _ => None,
        };
        let replacement = prepared.take_history(context, &self.identity)?;
        let mut state = self.state.lock().map_err(|_|anyhow::anyhow!(
            "response content constraint state is poisoned; restart this generation with a fresh constraint"))?;
        state.history.install(replacement)?;
        if !context.generated_tokens.starts_with(&state.history) {
            self.reset(&mut state)?;
        }
        let result = (|| {
            for &id in &context.generated_tokens[state.history.len()..] {
                ensure!(
                    self.token_allowed(&mut state, id, &scope, budget.as_ref())?,
                    "response content history token {id} at generated offset {} is rejected; supply history admitted by the same tokenizer, template and grammar",
                    state.history.len()
                );
                self.advance(&mut state, id, &scope)?;
            }
            if state.ended {
                allowed.fill(false);
                return Ok(());
            }
            if candidates.is_empty() {
                return Ok(());
            }
            if let (Some(vocabulary), Codec::Bytes(contract)) =
                (&self.plain_vocabulary, &self.codec)
                && state.decoder.is_identity()
                && !state.normalized.has_pending_escape()
                // A removed whitespace suffix closes the raw JSON lexeme.
                // Extending its canonical bytes directly could admit `1 e2`.
                && !(matches!(self.normalization, Normalization::Json)
                    && state.raw.ends_with([' ', '\t', '\r', '\n'])
                    && !state.normalized.canonical().ends_with([' ', '\t', '\r', '\n']))
            {
                let mask = {
                    let current = &mut *state;
                    let pending = current.projection.plain_pending()?.context(
                        "compiled plain JSON vocabulary requires a plain text projection",
                    )?;
                    current.json.vocabulary_mask(vocabulary, pending)?
                };
                for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
                    *target = {
                        let id = candidate.token_id;
                        let piece = contract.pieces.get(id as usize);
                        // The trie walks literal model bytes. Escapes and DEL
                        // can change JSON recognizer spelling, so preview those
                        // through the canonical normalization/projection path.
                        if !self.endings.contains(&id)
                            && let Some(piece) = piece.filter(|piece| {
                                !piece.is_empty()
                                    && !piece.iter().any(|&byte| matches!(byte, b'\\' | 0x7f))
                                    && !(matches!(self.normalization, Normalization::Json)
                                        && piece.last().is_some_and(|byte| {
                                            matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
                                        }))
                            })
                            && !(state.normalized.canonical().is_empty()
                                && piece.first().is_some_and(u8::is_ascii_whitespace))
                        {
                            (id as usize) < mask.len()
                                && mask.get(id as usize)
                                && state.projection.can_append_plain(piece.len())
                        } else {
                            self.token_allowed(&mut state, id, &scope, budget.as_ref())?
                        }
                    };
                }
                return Ok(());
            }
            if let Codec::Contextual(preparation) = &self.codec
                && let Some(contract) = preparation.contract()
            {
                return self.contextual_product_mask(
                    &mut state,
                    preparation,
                    contract,
                    candidates,
                    allowed,
                    ContextualSearch {
                        scope: &scope,
                        budget: budget
                            .as_ref()
                            .context("contextual mask has no actual work authority")?,
                    },
                );
            }
            for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
                if self.plain_vocabulary.is_some()
                    && (self.render_stop || !self.endings.contains(&candidate.token_id))
                    && state.normalized.has_pending_escape()
                    && state.decoder.is_identity()
                    && let Codec::Bytes(contract) = &self.codec
                    && !contract
                        .pieces
                        .get(candidate.token_id as usize)
                        .is_some_and(|piece| state.normalized.pending_piece_syntax_viable(piece))
                {
                    *target = false;
                    continue;
                }
                *target =
                    self.token_allowed(&mut state, candidate.token_id, &scope, budget.as_ref())?;
            }
            Ok(())
        })();
        match result {
            Err(operation) => {
                if let Err(recovery) = self.reset(&mut state) {
                    return Err(ResponseConstraintRecovery {
                        operation,
                        recovery,
                    }
                    .into());
                }
                Err(operation)
            }
            result => result,
        }
    }
    fn name(&self) -> &str {
        match self.normalization {
            Normalization::ProtocolOnly => "channel_protocol_constraint",
            Normalization::Json => "json_constraint",
            Normalization::Literal => "response_grammar_constraint",
            Normalization::CanonicalXml => "xml_tool_constraint",
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod canonical_xml_tests;
