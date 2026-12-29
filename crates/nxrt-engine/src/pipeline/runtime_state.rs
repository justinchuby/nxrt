//! Named owners for the three kinds of state a workflow runtime holds.
//!
//! The session-concurrency design classifies everything
//! reachable from a session handle into exactly one of three kinds, and states
//! that the classification *is* the design. Until now the classification lived
//! only in that document: [`super::WorkflowRuntime`] held the compiled plan, the
//! backend handles, the caches derived from them and the per-pass counters as
//! one flat field list, so which category a field belonged to was a fact about
//! the comment above it rather than about its type.
//!
//! This module gives each category an owner:
//!
//! | Category | Owner | Rule |
//! |---|---|---|
//! | Immutable plan | [`WorkflowPlan`] | frozen at load, shareable behind `Arc` — and `Send + Sync` because it is frozen, not because a lock guards it |
//! | Backend handles | [`WorkerBackend`] | sessions and Native components, owned by exactly one thread |
//! | Worker storage under single-worker access | [`WorkerRuntimeState`] | bindings, allocators, device values, caches, counters and session cells the owning worker mutates |
//! | Per-execution | [`WorkflowPass`] | created when a pass starts, destroyed when it ends |
//!
//! Nothing here changes what the runtime does. At `W = 1` there is still one
//! worker and one thread; what changes is that a second worker can no longer be
//! added by accident, because the state it would have to own now has a name and
//! is structurally `!Send`.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::marker::PhantomData;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use crate::pipeline::WorkflowModels;
use nxrt_metadata::decoder_workflow::IterationPolicy;
use nxrt_metadata::{PreprocessingSpec, WorkflowSpec, lowering::CompiledWorkflow};

use crate::{EngineDecodeBackend, MemoryStrategyPlan};

use super::WorkflowOutputPublication;
use super::speculative::EmbeddingTable;
use super::turn_transaction::CommittedOutputState;
use super::workflow::{WorkflowPerformanceCounters, WorkflowRunTelemetry};
use super::{WorkflowRuntime, adapters};

/// Makes the struct that holds it structurally `!Send` and `!Sync`.
///
/// The ownership rule is that backend handles are "owned by exactly one worker, never
/// referenced from another thread". A rule like that is worth what the compiler
/// will enforce of it, and today most of these types are *incidentally* thread
/// bound: `RefCell` is `!Sync`, `Rc` is neither. Incidental is not a contract —
/// replacing one `Rc` with an `Arc` during an unrelated refactor would silently
/// hand a future `W > 1` the right to move component handles between threads.
///
/// This marker states it instead, and costs nothing at runtime. It is a
/// `PhantomData`, not an `unsafe impl`: it *removes* an auto trait rather than
/// asserting one, so it cannot be wrong.
pub(crate) type ThreadBound = PhantomData<*const ()>;

/// Fails to compile if `$type` implements every trait listed.
///
/// The `!Send`/`!Sync` half of that rule cannot be written as an ordinary assertion,
/// because there is no `T: !Send` bound to test. Two blanket impls that overlap
/// exactly when the type does implement the traits turn it into an inference
/// ambiguity, which *is* a compile error. Nothing is evaluated at run time; the
/// `const` exists so the check is part of `cargo check`.
macro_rules! assert_not_impl_all {
    ($type:ty: $($trait:path),+ $(,)?) => {
        const _: fn() = || {
            trait AmbiguousIfImpl<A> {
                fn assertion() {}
            }
            impl<T: ?Sized> AmbiguousIfImpl<()> for T {}
            impl<T: ?Sized $(+ $trait)+> AmbiguousIfImpl<u8> for T {}
            // Ambiguous — and therefore a compile error — exactly when `$type`
            // implements all of the listed traits.
            let _ = <$type as AmbiguousIfImpl<_>>::assertion;
        };
    };
}

/// Fails to compile unless `$type` implements every trait listed.
macro_rules! assert_impl_all {
    ($type:ty: $($trait:path),+ $(,)?) => {
        const _: fn() = || {
            fn assert<T: ?Sized $(+ $trait)+>() {}
            assert::<$type>();
        };
    };
}

// The assertions in this module reach the macros by path; the re-export is what
// lets the rest of the crate's test modules state the same contracts.
#[cfg(test)]
pub(crate) use {assert_impl_all, assert_not_impl_all};

/// What identifies one cached embedding table: the component and initializer it
/// was read from, the residency it was made resident in, and the bit pattern of
/// the declared normalizer applied to its rows. Bits rather than the float
/// itself because a key has to be hashable and total.
pub(crate) type EmbeddingTableKey = (String, String, i32, Option<u32>);

/// The immutable half of a loaded package.
///
/// The declared workflow, its compiled graph, the properties derived from that
/// graph once at load, the memory strategy plan and the resolved backend. None
/// of it is mutated after construction, which is why it is shareable behind an
/// `Arc` rather than copied per worker: cloning a plan per worker would
/// multiply host memory by the worker count for data that cannot change.
///
/// It is `Sync` because it is frozen. The static assertion below is the part
/// that keeps it true — a mutable cell added here would fail the build rather
/// than quietly making the plan unshareable.
pub(crate) struct WorkflowPlan {
    #[cfg(feature = "workflow-test-support")]
    pub(crate) provider_test_observer: Option<crate::test_support::WorkflowProviderTestObserver>,
    /// Directory the package was loaded from.
    pub(crate) package_root: PathBuf,
    /// The workflow this runtime executes.
    pub(crate) workflow: WorkflowSpec,
    /// The lowered graph, typed contracts and resolved bindings.
    pub(crate) compiled_workflow: CompiledWorkflow,
    /// Load-time precomputed loop, state-writer, and component fast-path index.
    pub(crate) fast_index: super::workflow::WorkflowFastIndex,
    /// Outputs this workflow fills one request row at a time, derived once from
    /// the compiled graph so every emit into one output agrees.
    pub(crate) row_wise_outputs: HashSet<String>,
    pub(crate) movable_emit_values: HashSet<String>,
    pub(crate) memory_strategy_plan: MemoryStrategyPlan,
    pub(crate) audio_decode_limits: nxrt_preprocess::audio::AudioDecodeLimits,
    pub(crate) audio_memory: Option<crate::memory_authority::EngineMemoryAccounting>,
    pub(crate) decode_backend: EngineDecodeBackend,
    /// Canonical construction-time decision reused by every execution entry.
    pub(crate) execution_admission: super::WorkflowExecutionAdmission,
    pub(crate) adapter_service: Option<super::adapters::WorkflowAdapterService>,
    pub(crate) preprocessing: Option<PreprocessingSpec>,
    /// The package's speculative compatibility contract, when it declares one.
    /// The chained proposal driver in [`super::speculative`] reads every field
    /// it needs from here, so proposal execution is metadata-driven rather than
    /// keyed on a model name.
    pub(crate) speculative: Option<nxrt_metadata::SpeculativeContract>,
    /// In immutable rollback_state order. Only the dense fallback populates this.
    pub(super) dense_prefix_axes: std::sync::OnceLock<anyhow::Result<Vec<usize>>>,
    /// The direct target token input, resolved only for dense suffix execution.
    pub(super) chained_prompt: std::sync::OnceLock<anyhow::Result<String>>,
}

// "Shared by every worker behind `Arc`, never mutated after load. These
// are `Sync` because they are frozen, not because a lock guards them."
assert_impl_all!(WorkflowPlan: Send, Sync);

/// The backend handles one worker owns.
///
pub(crate) struct WorkerBackend {
    /// Component sessions and the package directory they were loaded from.
    pub(crate) models: WorkflowModels,
    pub(crate) managed: Option<Box<RefCell<crate::managed::ManagedBackend>>>,
    /// Fused multi-component subgraphs, each owning its own `Arc<Session>`.
    /// Native (pure-Rust) component sessions, present only when the engine was
    /// built for `EngineDecodeBackend::Native`. The universal interpreter drives
    /// these through the same seam it uses for ORT sessions.
    pub(crate) native_components: Option<Rc<RefCell<super::native_component::NativeComponentSet>>>,
    pub(crate) thread_bound: ThreadBound,
}

// Backend handles never cross a thread boundary, and are not shared.
assert_not_impl_all!(WorkerBackend: Send);
assert_not_impl_all!(WorkerBackend: Sync);

impl WorkerBackend {
    pub(crate) fn new(
        models: WorkflowModels,
        native_components: Option<RefCell<super::native_component::NativeComponentSet>>,
    ) -> Self {
        Self {
            models,
            managed: None,
            native_components: native_components.map(Rc::new),
            thread_bound: PhantomData,
        }
    }
}

/// Counters and diagnostics accumulated over a worker's life.
///
/// They were previously loose `Cell`/`RefCell` fields on the runtime, which made
/// "who may read these" a question about the whole runtime rather than about the
/// worker that owns them. Grouping them says it once.
#[derive(Default)]
pub(crate) struct WorkerCounters {
    /// Device→host materializations this worker performed.
    ///
    /// A proposal chain's whole point is that its per-token work stays on the
    /// device that produced it, and "stays on the device" is not something a
    /// throughput number diagnoses: a reintroduced copy shows up as a slower
    /// run months later, attributed to anything but the line that caused it.
    /// Counting the transfers makes it a property a test can hold.
    pub(crate) host_staging_count: Cell<u64>,
    /// Bytes this worker read back out of device memory deliberately.
    ///
    /// The counter above says *how many times* a whole tensor came down; this
    /// one says how much came down on the one path that is allowed to bring
    /// anything down at all — the token id a device argmax produces. Four bytes
    /// per row is the budget, and stating it as a number is what stops "only
    /// the token ids" from quietly becoming "the token ids and one small
    /// tensor".
    pub(crate) device_readback_bytes: Cell<u64>,
    /// How many times an embedding table was read out of an artifact.
    pub(crate) embedding_table_loads: Cell<u64>,
    /// Nodes this worker executed through a declared contract, by contract id.
    ///
    /// Selection of an algorithmic executor is supposed to come from what the
    /// workflow *authors*, and a claim like that is worth nothing unless
    /// something counts it. A test can assert that a package whose body names
    /// one contract routed its nodes there and nowhere else, which is a
    /// statement about the interpreter's dispatch rather than about which
    /// function a caller happened to call.
    pub(crate) contract_executions: RefCell<BTreeMap<String, u64>>,
    /// Timings folded in when a pass ends.
    pub(crate) workflow_performance: RefCell<WorkflowPerformanceCounters>,
}

/// Cache key for immutable worker-shared scalar broadcast literals.
pub(crate) type ScalarLiteralKey = (nxrt_model_io::DataType, Vec<u8>, Vec<i64>);

/// Worker-local map of shared immutable scalar broadcast literals.
pub(crate) type ScalarLiteralCache = HashMap<ScalarLiteralKey, Arc<nxrt_model_io::Value>>;

/// Everything one worker mutates while it executes a plan (worker-owned
/// storage under single-worker access discipline).
///
/// Every field here was a field of [`super::WorkflowRuntime`]. Gathering them
/// buys three things the flat list could not:
///
/// 1. The `Rc`/`RefCell`/`Cell` interior mutability is stated as *worker* state
///    rather than as an implementation detail of whichever field declared it.
/// 2. `ThreadBound` makes the whole group structurally `!Send` and `!Sync`, so
///    the compiler refuses to let a future pool hand it to a second thread.
pub(crate) struct WorkerRuntimeState {
    /// Immutable large broadcast scalar literals (e.g. fixed-capacity zero KV
    /// seeds) shared across identical `(dtype, element_bytes, shape)` inputs
    /// for this worker's lifetime so every invocation re-aliases them in O(1)
    /// instead of allocating and zero-filling multi-megabyte buffers per step.
    pub(crate) cached_scalar_literals: RefCell<ScalarLiteralCache>,
    /// Embedding tables read out of a component's artifact, cached for the
    /// worker's life.
    ///
    /// Re-reading a `[vocab, hidden]` initializer off disk once per proposal is
    /// pure waste — the file cannot change under a loaded package — and at real
    /// vocabularies it is the dominant cost of starting a proposal. The
    /// residency is part of the key because a device mirror and the host copy
    /// it was uploaded from are different tensors answering the same question,
    /// and the mirror must be uploaded once, not once per draft token. The
    /// declared normalizer joins them for the same reason: it changes what the
    /// cached rows are, not merely where they live.
    pub(crate) embedding_tables: RefCell<HashMap<EmbeddingTableKey, Rc<EmbeddingTable>>>,
    /// Immutable non-embedding initializers borrowed across components by a
    /// declared speculative contract.
    ///
    /// DFlash passes the target LM head into the proposer as a read-only input.
    /// Loading that matrix once per proposal would turn a metadata lookup into
    /// the dominant draft cost, while copying it into the proposer artifact
    /// would violate the declared shared-weight relationship.
    pub(crate) shared_initializers: RefCell<HashMap<(String, String), Rc<nxrt_model_io::Value>>>,
    /// Session-scoped workflow cells, keyed by `(session id, cell)`.
    ///
    /// Per-session state living on the owning worker: worker-owned storage under
    /// single-worker access discipline, which is exactly what a conversation
    /// cell is.
    pub(crate) session_state:
        RefCell<super::session_tables::SessionTable<(String, String), super::WorkflowStateValue>>,
    /// Durable effect cursors. Their payloads remain in the workflow's SSA
    /// working set; only this transaction-addressable progression is committed.
    pub(crate) session_effects: RefCell<super::session_tables::SessionTable<(String, String), u64>>,
    /// Durable output heads, cursors, lineage and closure facts. Output values
    /// stay pass-local until the enclosing transaction commits.
    pub(crate) session_outputs: RefCell<
        super::session_tables::SessionTable<
            (String, String, super::OutputStreamId),
            CommittedOutputState,
        >,
    >,
    /// Keeps deferred publication owners bound to this exact worker, including
    /// across runtime moves and after its allocation would otherwise be reused.
    pub(crate) publication_origin: Rc<()>,
    /// Ordered transport-neutral publications from the last committed pass.
    /// This worker is thread-bound, so the execution plan can take the journal
    /// immediately without a second synchronization protocol.
    pub(crate) last_output_publications: Rc<RefCell<Vec<WorkflowOutputPublication>>>,
    /// Committed candidate-tree execution evidence. Failed/aborted turns never
    /// replace this journal.
    pub(crate) last_candidate_tree_block_traces:
        RefCell<Vec<super::speculative::CandidateTreeBlockTrace>>,
    /// DFlash execution evidence is staged with the turn and becomes visible
    /// only after the same semantic commit as state and output.
    pub(crate) last_dflash_block_traces: RefCell<Vec<super::speculative::DFlashBlockTrace>>,
    /// Sessions with a pass in flight, for leases declared `policy: exclusive`.
    ///
    /// Two turns of one conversation that both read the history before either
    /// writes it produce a last-write-wins conversation: the first turn's
    /// prompt and generation vanish. The declaration says the lease is
    /// exclusive, so this is what makes that true rather than assumed — a
    /// second concurrent turn is refused with a name, not silently lost.
    ///
    /// This is the *inner* session lease: it covers one worker's own passes.
    /// The routing-layer lease that covers the decode-core path too is Phase 2
    /// and is not in this state.
    pub(crate) session_leases: RefCell<HashSet<String>>,
    /// Monotonic committed-turn versions. A reusable execution plan records
    /// this before binding a continuation and must be rebuilt if another turn
    /// commits first.
    pub(crate) session_turn_versions: RefCell<HashMap<String, super::SessionTurnVersion>>,
    /// Actual owning Engine Host authority, shared with hosted worker clones.
    pub(crate) session_allocation_scope: crate::ProcessorAllocationScope,
    /// Sibling interpreters over this package's loop re-authored for another
    /// iteration policy, built on first use and keyed by the policy.
    ///
    /// A continuous batch and a speculative block are *different iteration
    /// algorithms over the same declared generation*, and which one runs is
    /// answered by the contract the loop body's node names. The bodies that
    /// name them are authored by
    /// [`nxrt_metadata::decoder_workflow::iteration_variant`] from this
    /// package's own declaration — the same module that authored the
    /// single-token body — so the three cannot become three different
    /// statements of one loop.
    ///
    /// A variant's body invokes binding components only: the executor
    /// registered for its contract owns the session, the cache and the
    /// sampling. So a variant interpreter holds no models, no allocators and no
    /// governor, and building one costs a workflow compile rather than a load.
    pub(crate) iteration_runtimes: RefCell<BTreeMap<IterationPolicy, Rc<WorkflowRuntime>>>,
    /// Independent mutable execution owners for package-authored named programs.
    /// All entries share only immutable declaration/graph/weight backing.
    pub(crate) hosted_program_sources: RefCell<Option<super::NativeProgramSources>>,
    pub(crate) named_programs: RefCell<BTreeMap<String, Rc<WorkflowRuntime>>>,
    pub(crate) adapter_cache: RefCell<adapters::AdapterCache>,
    pub(crate) active_adapter_context: RefCell<Option<adapters::AdapterRunContext>>,
    pub(crate) counters: WorkerCounters,
    turn_transaction_ids: Cell<u64>,
    pub(crate) thread_bound: ThreadBound,
}

// Worker state is owned by one thread. `Rc` already makes this true
// today; the assertion is what keeps it true after the next refactor.
assert_not_impl_all!(WorkerRuntimeState: Send);
assert_not_impl_all!(WorkerRuntimeState: Sync);

impl WorkerRuntimeState {
    pub(crate) fn new(session_allocation_scope: crate::ProcessorAllocationScope) -> Self {
        Self {
            cached_scalar_literals: RefCell::new(HashMap::new()),
            embedding_tables: RefCell::new(HashMap::new()),
            shared_initializers: RefCell::new(HashMap::new()),
            session_state: RefCell::new(super::session_tables::SessionTable::default()),
            session_effects: RefCell::new(super::session_tables::SessionTable::default()),
            session_outputs: RefCell::new(super::session_tables::SessionTable::default()),
            publication_origin: Rc::new(()),
            last_output_publications: Rc::new(RefCell::new(Vec::new())),
            last_candidate_tree_block_traces: RefCell::new(Vec::new()),
            last_dflash_block_traces: RefCell::new(Vec::new()),
            session_leases: RefCell::new(HashSet::new()),
            session_turn_versions: RefCell::new(HashMap::new()),
            session_allocation_scope,
            hosted_program_sources: RefCell::new(None),
            named_programs: RefCell::new(BTreeMap::new()),
            iteration_runtimes: RefCell::new(BTreeMap::new()),
            adapter_cache: RefCell::new(adapters::AdapterCache::default()),
            active_adapter_context: RefCell::new(None),
            counters: WorkerCounters::default(),
            turn_transaction_ids: Cell::new(0),
            thread_bound: PhantomData,
        }
    }
}

impl WorkerRuntimeState {
    pub(crate) fn begin_pass(&self, max_iterations_only: bool) -> WorkflowPass {
        WorkflowPass {
            telemetry: WorkflowRunTelemetry::started(max_iterations_only),
        }
    }

    /// Mint a transaction identity before an admitted turn can mutate state.
    pub(crate) fn next_turn_transaction_id(&self) -> super::turn_transaction::TurnTransactionId {
        let next = self.turn_transaction_ids.get().saturating_add(1);
        self.turn_transaction_ids.set(next);
        super::turn_transaction::TurnTransactionId(next)
    }
}

pub(crate) struct WorkflowPass {
    pub(crate) telemetry: WorkflowRunTelemetry,
}
