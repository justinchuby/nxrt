//! Host an authored workflow with explicitly supplied graph executors.
//! The existing interpreter owns control flow, tensor carries and publication.
use super::*;
mod attempt;
pub use attempt::{ProvisionalTensor, WorkflowAttempt};
mod package;
mod placement;
use crate::pipeline::{
    self, ManagedPlan, PipelineGenerateRequest, PipelineOutputs, WorkflowNodeHost,
    WorkflowNodeRequest, WorkflowRuntime,
};
use nxrt_metadata::{
    ComponentImplementation, PipelineSpec, StateManagement, WorkflowInputSource,
    WorkflowPublicationMode, WorkflowStep,
};
use nxrt_session::{
    InferenceSession,
    state::{HostTransferFootprint, KvImport, KvTransfer, SlotFrame, StateMigration},
};
pub use package::{
    ManagedEngineBindings, ManagedEntrypoint, ManagedLoadOptions, ManagedPreparation,
    ManagedWorkerFactory, PreparedWorkflowPackage,
};
pub use placement::WorkflowPlacement;
use sha2::{Digest, Sha256};
use std::{cell::OnceCell, collections::BTreeSet, ops::Deref};

// Each private worker owns exactly one session. This key never crosses
// workers and the caller cannot substitute a different session ID.
const SESSION: &str = "managed";

/// Select committed opaque state for a live storage query. Group names and
/// slot names belong to separate namespaces. Tensor carries, retained outputs
/// and provider replicas are outside all three scopes.
#[derive(Clone, Copy, Debug)]
pub enum SlotScope<S> {
    /// A single logical slot.
    Slot(S),
    /// All slots in this declared group, resolved in each selected workflow.
    Group(S),
    /// All declared opaque slots, deduplicating backing across groups.
    All,
}

impl<S: AsRef<str>> SlotScope<S> {
    /// Borrow the scope while inspecting an owned request on its worker.
    pub fn as_borrowed(&self) -> SlotScope<&str> {
        match self {
            Self::Slot(name) => SlotScope::Slot(name.as_ref()),
            Self::Group(name) => SlotScope::Group(name.as_ref()),
            Self::All => SlotScope::All,
        }
    }
}

/// One saved turn on a generation engine. A version pin and an explicit
/// workflow checkpoint are both inspected on their original worker only.
#[derive(Clone, Copy)]
pub enum WorkflowSlotPin<'a> {
    /// Captured with [crate::Engine::checkpoint_session_at_version].
    Session(&'a crate::SessionCheckpoint),
    /// Captured with [crate::Engine::checkpoint_workflow_session].
    Workflow(&'a crate::WorkflowSessionCheckpoint),
}

type SlotFrameRef<'a> = (&'a WorkflowRuntime, &'a StateSlots);

impl SlotScope<&str> {
    pub(crate) fn retention<'a>(
        self,
        live: impl IntoIterator<Item = Result<SlotFrameRef<'a>>>,
        saved: impl IntoIterator<Item = Result<SlotFrameRef<'a>>>,
    ) -> Result<nxrt_session::state::StateStorageRetention> {
        let mut values = Vec::new();
        self.collect(live, &mut values, std::convert::identity)?;
        let split = values.len();
        self.collect(saved, &mut values, std::convert::identity)?;
        ensure!(
            !values.is_empty(),
            "no slots selected for {self:?}, supply a committed branch or a saved turn"
        );
        let (live, saved) = values.split_at(split);
        nxrt_session::state::StateStorageUsage::measure_retention(
            live.iter().copied(),
            saved.iter().copied(),
        )
        .with_context(|| format!("measuring backing for {self:?}"))
    }

    fn collect<'a, T>(
        self,
        frames: impl IntoIterator<Item = Result<SlotFrameRef<'a>>>,
        values: &mut Vec<T>,
        tag: impl Fn(&'a StateValue) -> T,
    ) -> Result<()> {
        for frame in frames {
            let (runtime, slots) = frame?;
            let mut collect = |binding: &nxrt_metadata::OpaqueStateBinding| -> Result<()> {
                values
                    .try_reserve(binding.slots.len())
                    .context("cannot inspect this many state slots, select fewer branches")?;
                for id in binding.slots.keys() {
                    values.push(tag(slots.get(id)?));
                }
                Ok(())
            };
            match self {
                Self::Slot(name) => values.push(tag(slots.get(name)?)),
                Self::Group(name) => {
                    let groups = runtime.resolved_state_plan().opaque_slots().groups();
                    let group = groups.get(name).with_context(|| {
                        format!(
                            "unknown opaque group {name:?}, choose a name from workflow.slot_groups"
                        )
                    })?;
                    collect(&group.binding)?;
                }
                Self::All => {
                    for group in runtime
                        .resolved_state_plan()
                        .opaque_slots()
                        .groups()
                        .values()
                    {
                        collect(&group.binding)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// One immutable interpreter plan, with reusable component sessions.
pub struct ManagedWorkflow {
    plan: ManagedPlan,
    graphs: ManagedComponents,
    tensors: BTreeMap<String, InferenceSession>,
    allocator: HostTensorAllocator,
    // Drop component executors before releasing their placement reservations.
    placements: Vec<Box<dyn crate::native_decode::HostPlacementRun>>,
}

/// Exclusive ownership makes publication of the tensor and opaque participants
/// unobservable until the complete turn returns. Drop to release the worker.
pub struct ManagedWorkflowState {
    allocator: HostTensorAllocator,
    policy: Arc<BundlePolicy>,
    slots: Arc<StateSlots>,
    runtime: WorkflowRuntime,
    // Only an explicit candidate records its immediate parent's fork point.
    // The interpreter stamp pins an identity, never a worker or its state.
    parent: Option<pipeline::SessionTurnVersion>,
    // Stable across commits that replace the worker, fresh on handoff or
    // fork. Only a run retaining checkpoints needs a lineage allocation.
    lineage: OnceCell<Arc<()>>,
}

/// A refused transfer still owns the original worker or checkpoint and
/// its grants. Use [Self::into_parts] to recover it on the owning thread.
/// Use [Self::into_error] only when discarding it is intentional.
#[derive(thiserror::Error)]
#[error("workflow move refused ({cause})")]
pub struct WorkflowMoveError<T> {
    #[source]
    cause: anyhow::Error,
    // Keep the return type small. Only refusals allocate this box.
    original: Box<T>,
}

impl<T> std::fmt::Debug for WorkflowMoveError<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkflowMoveError")
            .field("cause", &self.cause)
            .finish_non_exhaustive()
    }
}

impl<T> WorkflowMoveError<T> {
    fn new(original: T, cause: anyhow::Error) -> Self {
        Self {
            cause,
            original: Box::new(original),
        }
    }

    /// Recover the unchanged input and the full reason for refusal.
    pub fn into_parts(self) -> (T, anyhow::Error) {
        (*self.original, self.cause)
    }

    /// Drop the original and propagate just the diagnostic.
    pub fn into_error(self) -> anyhow::Error {
        self.cause
    }
}

/// An immutable in-process cut of tensor carries, cursors and opaque slots.
/// Owns the saved worker's storage grants until dropped or promoted.
pub struct WorkflowCheckpoint {
    lineage: Arc<()>,
    saved: ManagedWorkflowState,
}

impl WorkflowCheckpoint {
    pub fn turn(&self) -> u64 {
        self.saved.turn()
    }

    /// Consume this cut to continue independently on the original program.
    /// Reuse the saved worker and its grants without copying or replaying.
    /// The new branch cannot promote to the original parent or replay the
    /// original lineage. To keep the cut, use [ManagedWorkflow::plan_checkpoint_fork].
    pub fn into_independent_state(self) -> ManagedWorkflowState {
        // Both constructors already isolate the worker incarnation. The
        // replay lineage lives on the checkpoint, outside the saved worker.
        ManagedWorkflowState {
            parent: None,
            lineage: OnceCell::new(),
            ..self.saved
        }
    }
}

#[derive(Clone, Copy)]
enum Transfer {
    Handoff,
    Migrate(u64),
    Resume(u64),
}

/// A checked transfer of one committed workflow boundary. A live writer
/// lends exclusive access for `install`. A checkpoint lends read-only
/// access for `fork`. Planning never creates another worker.
#[must_use = "install the move, fork a checkpoint or drop the plan"]
pub struct WorkflowHandoff<'a, Source = &'a mut ManagedWorkflowState> {
    target: &'a ManagedWorkflow,
    state: Source,
    transfer: Transfer,
    slot_plan: SlotTransfer<'a>,
}

#[derive(Default)]
struct SlotTransfer<'a> {
    host_copy_bytes: u64,
    migrations: BTreeMap<&'a str, StateMigration<'a>>,
}

impl SlotTransfer<'_> {
    fn host_footprint(&self) -> Result<HostTransferFootprint> {
        Self::total_footprint(
            self.host_copy_bytes,
            self.migrations.iter().map(|(id, migration)| {
                let cost = migration
                    .host_footprint()
                    .with_context(|| format!("cannot price destination slot {id:?}"))?;
                Ok((u64::try_from(migration.payload_bytes())?, cost))
            }),
        )
    }

    // Bind each component of the same forecast we check in aggregate.
    // Earlier slots can change the receiver's costs during serial staging.
    fn bind_host_footprint(&mut self) -> Result<HostTransferFootprint> {
        Self::total_footprint(
            self.host_copy_bytes,
            self.migrations.iter_mut().map(|(id, migration)| {
                let cost = migration
                    .bind_host_footprint()
                    .with_context(|| format!("cannot price destination slot {id:?}"))?;
                Ok((u64::try_from(migration.payload_bytes())?, cost))
            }),
        )
    }

    // Replace logical slot bytes with receiving costs. The remainder is
    // tensor carries and retained outputs, copied once across scopes.
    fn total_footprint(
        mut tensors: u64,
        costs: impl Iterator<Item = Result<(u64, HostTransferFootprint)>>,
    ) -> Result<HostTransferFootprint> {
        let mut total = HostTransferFootprint::default();
        for cost in costs {
            let (bytes, host) = cost?;
            tensors = tensors
                .checked_sub(bytes)
                .context("slot payload exceeds the planned transfer, replan the workflow")?;
            total.include_serial(host)?;
        }
        total.retained_bytes = total
            .retained_bytes
            .checked_add(tensors)
            .context("destination state exceeds u64, reduce slot capacities or tensor carries")?;
        Ok(total)
    }

    fn group_transfer(
        &self,
        slots: &StateSlots,
        group: &nxrt_metadata::OpaqueStateBinding,
        mut inspect: impl FnMut(&str, &StateMigration<'_>) -> Result<()>,
    ) -> Result<SlotGroupTransfer> {
        let mut report = SlotGroupTransfer::default();
        for id in group.slots.keys() {
            let (total, bytes) = match self.migrations.get(id.as_str()) {
                Some(plan) => {
                    inspect(id, plan)?;
                    report.migrated_slots += 1;
                    report.kv_staging_bytes = report.kv_staging_bytes.max(plan.kv_staging_bytes());
                    (&mut report.host_copy_bytes, plan.payload_bytes())
                }
                None => {
                    report.shared_slots += 1;
                    (&mut report.shared_bytes, slots.get(id)?.export_bytes()?)
                }
            };
            *total = total.checked_add(u64::try_from(bytes)?).with_context(|| {
                format!("opaque payload exceeds u64 at slot {id:?}, inspect individual slots")
            })?;
        }
        Ok(report)
    }

    fn group_estimates<'a>(
        &'a self,
        runtime: &'a WorkflowRuntime,
        slots: &'a StateSlots,
    ) -> impl Iterator<Item = Result<(&'a str, SlotGroupEstimate)>> {
        runtime
            .resolved_state_plan()
            .opaque_slots()
            .groups()
            .iter()
            .map(|(name, group)| {
                let mut cost = SlotGroupEstimate::default();
                cost.transfer = self.group_transfer(slots, &group.binding, |id, plan| {
                    match plan.kv_transfer() {
                        None => cost.bundle_copies += 1,
                        Some(KvTransfer::BorrowRows) => cost.kv_row_loans += 1,
                        Some(KvTransfer::Import(KvImport::Pair)) => cost.kv_pairs += 1,
                        Some(KvTransfer::Import(KvImport::Direct)) => cost.kv_direct += 1,
                        Some(KvTransfer::Import(KvImport::Blocks(_))) => cost.kv_blocks += 1,
                    }
                    let host = plan.host_footprint().with_context(|| {
                        format!("cannot price destination slot {id:?} in group {name:?}")
                    })?;
                    cost.host.include_serial(host)?;
                    Ok(())
                })?;
                Ok((name.as_str(), cost))
            })
    }

    fn append_cost<'a>(
        &self,
        slots: &'a StateSlots,
        id: &str,
        rows: NonZeroUsize,
        batch: &mut nxrt_session::state::KvAppendBatch<'a>,
    ) -> Result<nxrt_session::state::KvAppendFootprint> {
        match self.migrations.get(id) {
            Some(plan) => plan.kv_append_footprint(rows),
            None => batch.estimate(slots.get(id)?, rows),
        }
        .with_context(|| format!("cannot price {rows} appended rows for slot {id:?}"))
    }

    fn quote(
        &self,
        slots: &StateSlots,
        workload: SwitchWorkload<'_>,
        estimate: SwitchEstimate,
        cost: HostTransferFootprint,
    ) -> Result<(SwitchQuote, QuotedAppends)> {
        // Revisit aliases in stable slot order, regardless of caller order.
        let mut appends = BTreeMap::new();
        for &(id, rows) in workload.kv_appends {
            let entry = QuotedAppend {
                rows,
                cost: Default::default(),
            };
            ensure!(
                appends.insert(Box::<str>::from(id), entry).is_none(),
                "duplicate KV append slot {id:?}, supply one block per slot"
            );
        }
        let mut batch = nxrt_session::state::KvAppendBatch::default();
        let mut write_bytes = 0u64;
        for (id, append) in &mut appends {
            append.cost = self.append_cost(slots, id, append.rows, &mut batch)?;
            write_bytes = write_bytes
                .checked_add(append.cost.private_bytes)
                .context("KV writes exceed u64 bytes, reduce the proposed workload")?;
        }
        let quote = workload.budget.quote(
            estimate,
            nxrt_scheduler::residency::SwitchStorage {
                copy_bytes: self.host_copy_bytes,
                retained_bytes: cost.retained_bytes,
                staging_bytes: cost.scratch_bytes,
                write_bytes,
            },
        );
        Ok((quote, appends))
    }

    fn bind_quote(&self, quote: SwitchQuote, appends: QuotedAppends) -> QuotedTransfer {
        QuotedTransfer {
            quote,
            appends,
            routes: self
                .migrations
                .iter()
                .map(|(&id, plan)| (id.into(), plan.kv_transfer()))
                .collect(),
        }
    }

    // plan_slots has already bounded logical copies by quote.copy_bytes.
    fn check_quote(&mut self, offer: QuotedTransfer, slots: &StateSlots) -> Result<()> {
        let quote = offer.quote;
        let cost = self.bind_host_footprint()?;
        ensure!(
            cost.retained_bytes <= quote.retained_bytes,
            "destination storage exceeds the quoted {} bytes, replan the workflow move",
            quote.retained_bytes
        );
        ensure!(
            cost.scratch_bytes <= quote.staging_bytes,
            "KV staging exceeds the quoted {} bytes, replan the workflow move",
            quote.staging_bytes
        );
        // A pair can cost exactly as much as a single block. Even group
        // counts cannot detect two slots exchanging routes. Match by name
        // before staging any slot, including a zero-byte migration.
        ensure!(
            offer.routes.len() == self.migrations.len(),
            "workflow migration set changed, replan the workflow move"
        );
        // Both sides follow the slot map's stable key order.
        for ((id, expected), (&name, plan)) in offer.routes.into_iter().zip(&self.migrations) {
            ensure!(
                id.as_ref() == name,
                "expected migration for slot {id:?}, found {name:?}, replan the workflow move"
            );
            let actual = plan.kv_transfer();
            ensure!(
                actual == expected,
                "transfer route changed for slot {id:?} from {expected:?} to {actual:?}, replan the workflow move"
            );
        }
        // Siblings can advance without changing the selected version.
        // Check the exact tail and bank pins again before staging anything.
        let mut batch = nxrt_session::state::KvAppendBatch::default();
        for (id, append) in offer.appends {
            let actual = self.append_cost(slots, &id, append.rows, &mut batch)?;
            ensure!(
                actual.private_bytes <= append.cost.private_bytes
                    && actual.cow_bytes <= append.cost.cow_bytes,
                "KV append for slot {id:?} now needs {} private bytes and {} copied bytes, quoted {} and {} respectively, replan the workflow move",
                actual.private_bytes,
                actual.cow_bytes,
                append.cost.private_bytes,
                append.cost.cow_bytes
            );
        }
        Ok(())
    }

    fn kv_staging_bytes(&self) -> usize {
        self.migrations
            .values()
            .map(|plan| plan.kv_staging_bytes())
            .max()
            .unwrap_or(0)
    }

    fn stage(
        mut self,
        target: &ManagedWorkflow,
        source: &Arc<StateSlots>,
    ) -> Result<Arc<StateSlots>> {
        Ok(if self.migrations.is_empty() {
            source.clone()
        } else {
            let mut values = Vec::with_capacity(target.graphs.slots.len());
            for id in target.graphs.slots.keys() {
                let value = match self.migrations.remove(id.as_str()) {
                    Some(plan) => plan.stage(&target.allocator).with_context(|| {
                        format!("migrating slot {id:?} into the destination owner")
                    })?,
                    None => source.get(id)?.clone(),
                };
                values.push((id.as_str(), value));
            }
            Arc::new(StateSlots::new(&values)?)
        })
    }
}

impl<Source: Deref<Target = ManagedWorkflowState>> WorkflowHandoff<'_, Source> {
    /// Logical Host payload for cross-scope carries, resumed outputs and migrated slots.
    /// Excludes staging, descriptors, allocator overhead and store packing.
    pub fn host_copy_bytes(&self) -> u64 {
        self.slot_plan.host_copy_bytes
    }

    /// Forecast the complete receiving cut and peak transfer scratch.
    /// Shared slots retain their existing grants. Every changing store must
    /// supply a bound. Explicit installation does not require a forecast.
    pub fn host_footprint(&self) -> Result<HostTransferFootprint> {
        self.slot_plan.host_footprint()
    }

    /// Bound additional Host payload during installation. Include destination
    /// storage and peak transfer scratch. This does not reserve memory.
    pub fn with_host_peak_limit(mut self, bytes: u64) -> Result<Self> {
        let cost = self.slot_plan.bind_host_footprint()?;
        ensure!(
            cost.peak_bytes() <= u128::from(bytes),
            "workflow transfer needs {} peak Host bytes, limit {bytes}, share owners or choose a smaller destination",
            cost.peak_bytes()
        );
        Ok(self)
    }

    /// Peak provisional Host KV tensor payload. Slots stage serially, so
    /// only the largest pair is live. Excludes retained results, allocator
    /// overhead and private store workspace such as multi-head gather rows.
    pub fn kv_staging_bytes(&self) -> usize {
        self.slot_plan.kv_staging_bytes()
    }

    /// Opaque slots changing owners, including empty histories.
    pub fn migrated_slots(&self) -> impl Iterator<Item = (&str, usize)> {
        self.slot_plan
            .migrations
            .iter()
            .map(|(&id, plan)| (id, plan.payload_bytes()))
    }

    /// Inspect opaque payloads by committed source group, even when the
    /// destination regroups slots. No page exports or destination allocations.
    /// Subtract the groups' copy bytes from [Self::host_copy_bytes] to obtain
    /// the cost of tensor carries and retained outputs.
    pub fn slot_group_transfers(&self) -> impl Iterator<Item = Result<(&str, SlotGroupTransfer)>> {
        self.state
            .runtime
            .resolved_state_plan()
            .opaque_slots()
            .groups()
            .iter()
            .map(|(name, group)| {
                let report =
                    self.slot_plan
                        .group_transfer(&self.state.slots, &group.binding, |_, _| Ok(()))?;
                Ok((name.as_str(), report))
            })
    }

    /// Price each source group and inspect its negotiated transfer paths.
    /// Custom destinations must offer an import footprint. For logical
    /// payloads alone use [Self::slot_group_transfers].
    pub fn slot_group_estimates(&self) -> impl Iterator<Item = Result<(&str, SlotGroupEstimate)>> {
        self.slot_plan
            .group_estimates(&self.state.runtime, &self.state.slots)
    }

    // Only the exclusive plan may install into the borrowed writer. The
    // checkpoint plan can return a worker with fresh authority only.
    fn stage(self) -> Result<(Source, ManagedWorkflowState)> {
        let plan = &self.target.plan;
        let runtime = match self.transfer {
            Transfer::Resume(_) => plan.fork(&self.state.runtime, SESSION)?,
            Transfer::Handoff | Transfer::Migrate(_) => {
                plan.worker_with_carries(&self.state.runtime, SESSION)?
            }
        };
        let slots = self.slot_plan.stage(self.target, &self.state.slots)?;
        let next = ManagedWorkflowState {
            allocator: self.target.allocator.clone(),
            policy: self.target.graphs.policy.clone(),
            slots,
            runtime,
            parent: None,
            lineage: OnceCell::new(),
        };
        Ok((self.state, next))
    }
}

impl WorkflowHandoff<'_> {
    /// Stage all tensor carries and owner changes before transferring authority.
    /// A failed allocation or copy leaves the original state usable.
    pub fn install(self) -> Result<()> {
        let (source, next) = self.stage()?;
        *source = next;
        Ok(())
    }
}

impl WorkflowHandoff<'_, &ManagedWorkflowState> {
    /// Start an independent worker. The saved turn remains reusable and
    /// no parent promotion or replay rights pass to this worker.
    pub fn fork(self) -> Result<ManagedWorkflowState> {
        Ok(self.stage()?.1)
    }
}

impl ManagedWorkflowState {
    // A private worker has its own fresh incarnation, even at the same turn.
    // Preserve our right to compete one level up, never the child's right.
    fn replace_committed(&mut self, mut next: Self) -> Self {
        next.parent = self.parent.take();
        next.lineage = std::mem::take(&mut self.lineage);
        std::mem::replace(self, next)
    }

    /// Surrender this worker as an exact in-process checkpoint. No tensor
    /// carries or slots are copied. A candidate retains its own parent edge,
    /// but its outstanding children cannot target the worker's next owner.
    /// On refusal [WorkflowMoveError::into_parts] returns this same writer.
    pub fn into_checkpoint(mut self) -> Result<WorkflowCheckpoint, WorkflowMoveError<Self>> {
        if let Err(cause) = self
            .policy
            .require_branch()
            .and_then(|()| self.runtime.renew_session_incarnation(SESSION))
        {
            return Err(WorkflowMoveError::new(self, cause));
        }
        Ok(WorkflowCheckpoint {
            lineage: self.lineage.take().unwrap_or_else(|| Arc::new(())),
            saved: self,
        })
    }

    /// Measure selected opaque slots across committed branches. Every supplied
    /// reference counts, even when two branches still share one frame.
    pub fn slot_storage(
        branches: &[&Self],
        scope: SlotScope<&str>,
    ) -> Result<nxrt_session::state::StateStorageUsage> {
        Ok(Self::slot_retention(branches, &[], scope)?.live)
    }

    /// Count saved slot backing alongside live branches, including after
    /// the original writer closes. Each supplied reference counts once.
    pub fn slot_retention(
        branches: &[&Self],
        saved: &[&WorkflowCheckpoint],
        scope: SlotScope<&str>,
    ) -> Result<nxrt_session::state::StateStorageRetention> {
        scope.retention(
            branches.iter().map(|branch| Ok(branch.frame())),
            saved.iter().map(|cut| Ok(cut.saved.frame())),
        )
    }

    fn frame(&self) -> SlotFrameRef<'_> {
        (&self.runtime, self.slots.as_ref())
    }

    /// Logical payload bytes of one Host export of this committed slot.
    /// Querying a paged history never reads its pages.
    pub fn export_bytes(&self, slot: &str) -> Result<usize> {
        Ok(self.slots.get(slot)?.export_bytes()?)
    }

    /// Export independent Host copies of one committed KV pair. No writable alias
    /// or branch authority escapes from the workflow.
    pub fn export_kv(&self, slot: &str) -> Result<[Tensor; 2]> {
        Ok(self.slots.get(slot)?.export_in(&self.allocator)?)
    }

    /// Copy a committed bundle in schema order through the workflow allocator.
    pub fn export_fields(&self, slot: &str) -> Result<Vec<(String, Tensor)>> {
        Ok(self.slots.get(slot)?.export_fields_in(&self.allocator)?)
    }

    /// Counts committed turns of the current workflow, including read-only turns.
    /// Handoff and migration start at turn zero. Package resume preserves the turn.
    pub fn turn(&self) -> u64 {
        self.runtime.session_turn_version(SESSION)
    }
}

/// An inspected program may have no opaque participant. Keep its worker
/// private without fabricating slots or exposing unsupported state APIs.
pub(crate) struct ProgramState(ProgramStorage);
enum ProgramStorage {
    Slots(ManagedWorkflowState),
    Tensors {
        policy: Arc<BundlePolicy>,
        runtime: WorkflowRuntime,
    },
}

#[derive(Clone, Copy)]
enum Delivery {
    Direct,
    CommittedJournal,
}

#[derive(Clone, Copy)]
enum Driver<T = crate::NativeStateFilePolicy> {
    Explicit,
    /// A validated driver supplies the entire logical interface, including
    /// any tensor carries. It cannot install generation policy bindings.
    Inspected,
    Engine(T, Delivery),
}

// Resolve file permission before opening any component. Only the opt-in
// path inspects immutable contents, before ownership passes to providers.
#[derive(Clone)]
struct Declaration {
    workflow: nxrt_metadata::WorkflowSpec,
    compiled: nxrt_metadata::lowering::CompiledWorkflow,
    policy: BundlePolicy,
    checkpoint: Option<Sha256>,
}

fn tensor_request(inputs: pipeline::PipelineTensors) -> PipelineGenerateRequest {
    let mut request = PipelineGenerateRequest::new(crate::GenerateRequest::new(
        crate::GeneratePrompt::TokenIds(Vec::new()),
    ));
    request.inputs = inputs;
    request
}

mod host;
pub use host::HostWorkflow;

impl ManagedWorkflow {
    /// Each managed entry owns its tensor sessions, even when entries
    /// share weights. Opaque invocations retain their state policy.
    pub(crate) fn stream_phase_activations(&mut self) {
        for session in self.tensors.values_mut() {
            pipeline::stream_cpu_activations(session);
        }
    }

    /// Bind every invoked graph. Tensor-only sessions must be free of hidden
    /// semantic state. Explicit tensor carries stay with the interpreter.
    pub fn bind(
        view: WorkflowView<'_>,
        sessions: BTreeMap<String, InvocationSession>,
        tensors: BTreeMap<String, InferenceSession>,
        allocator: HostTensorAllocator,
        scope: crate::ProcessorAllocationScope,
    ) -> Result<Self> {
        let plan = Self::prepare(view, Driver::Explicit)?;
        ensure!(
            !plan
                .compiled
                .state_plan()
                .opaque_slots()
                .groups()
                .is_empty(),
            "declare slot_groups before binding managed components"
        );
        for (id, input) in &plan.workflow.inputs {
            ensure!(
                !matches!(input.source, WorkflowInputSource::Artifact { .. }),
                "input {id} needs an artifact, supply a bound value or use a package loader"
            );
        }
        Self::finish(plan, sessions, tensors, allocator, scope, None)
    }

    fn prepare(view: WorkflowView<'_>, driver: Driver) -> Result<Declaration> {
        let mut spec = PipelineSpec {
            workflow: view.resolved_program(),
            additional_workflows: Default::default(),
        };
        spec.workflow
            .expand_state_groups()
            .map_err(anyhow::Error::msg)?;
        nxrt_metadata::validate_pipeline_spec(&spec)?;
        let w = spec.workflow;
        let policies = pipeline::token_policy::declared_policies(&w)?;
        for (id, component) in &w.components {
            if matches!(component.implementation, ComponentImplementation::Binding) {
                ensure!(
                    policies.contains(id),
                    "component {id} requires an unsupported binding, supply a graph or a registered token policy"
                );
                ensure!(
                    matches!(driver, Driver::Engine(..)),
                    "component {id} delegates token selection, use Engine::from_workflow_package and generate"
                );
            }
        }
        for step in pipeline::generation::walk_steps(&w.steps) {
            let WorkflowStep::Invoke { component, .. } = step else {
                continue;
            };
            let declaration = &w.components[component];
            ensure!(
                matches!(
                    declaration.implementation,
                    ComponentImplementation::Graph
                        | ComponentImplementation::Onnx { .. }
                        | ComponentImplementation::Binding
                ) && !declaration.application_overridable
                    && declaration.effects.is_empty()
                    && declaration.cache_affects_state.is_empty()
                    && declaration.row_scope.is_none(),
                "component {component} requires a fixed graph or declared token policy without hidden state, overrides or effects"
            );
        }
        ensure!(
            w.effects.is_empty()
                && (w.publication_mode == WorkflowPublicationMode::CommitOnly
                    || matches!(driver, Driver::Engine(_, Delivery::CommittedJournal))),
            "managed workflows require no external effects and commit_only unless a committed journal is requested"
        );
        for (id, input) in &w.inputs {
            ensure!(
                !matches!(
                    input.role,
                    nxrt_metadata::SemanticInputRole::Runtime {
                        role: nxrt_metadata::RuntimeInputRole::RowSelection,
                        ..
                    }
                ),
                "input {id} selects rows but managed slots currently advance as whole values"
            );
        }
        for (id, cell) in &w.state {
            ensure!(
                cell.management != StateManagement::External,
                "tensor cell {id} needs an external storage participant, supply an SSA workflow carry"
            );
        }
        let compiled =
            nxrt_metadata::lowering::compile_workflow(w.view()).map_err(anyhow::Error::msg)?;
        let mut policy = BundlePolicy::resolve(&compiled)?;
        if let Some((id, _)) = w
            .state
            .iter()
            .find(|(_, cell)| cell.management != StateManagement::Workflow)
        {
            policy
                .private_group
                .get_or_insert_with(|| format!("state cell {id}"));
        }
        let portable = match driver {
            Driver::Engine(crate::NativeStateFilePolicy::Disabled, _) => false,
            Driver::Engine(crate::NativeStateFilePolicy::Required, _) => {
                policy
                    .require_portable()
                    .context("managed state files required by deployment")?;
                true
            }
            Driver::Engine(crate::NativeStateFilePolicy::WhenSupported, _)
            | Driver::Explicit
            | Driver::Inspected => {
                policy.private_group.is_none() && policy.blocked_branch.is_none()
            }
        };
        let checkpoint = if portable {
            let mut hash = Sha256::new();
            crate::state_identity::canonical(&mut hash, &serde_json::to_value(&w)?)?;
            Some(hash)
        } else {
            None
        };
        Ok(Declaration {
            workflow: w,
            compiled,
            policy,
            checkpoint,
        })
    }

    fn finish(
        declaration: Declaration,
        mut sessions: BTreeMap<String, InvocationSession>,
        tensors: BTreeMap<String, InferenceSession>,
        allocator: HostTensorAllocator,
        scope: crate::ProcessorAllocationScope,
        assets: Option<Arc<nxrt_model_io::PipelineAssets>>,
    ) -> Result<Self> {
        let Declaration {
            workflow: w,
            compiled,
            mut policy,
            checkpoint,
        } = declaration;
        policy.checkpoint = checkpoint.map(|h| {
            let identity = h.finalize().into();
            if assets.is_some() {
                CheckpointIdentity::Package(identity)
            } else {
                CheckpointIdentity::Program(identity)
            }
        });
        for session in sessions.values_mut() {
            session.set_state_allocator(allocator.clone());
        }
        let graphs = ManagedComponents::bind_plan(w.view(), &compiled, policy, sessions)?;
        let mut signatures = BTreeMap::new();
        for (id, bound) in &graphs.components {
            let names =
                |ports: &[nxrt_session::state::InvocationPort],
                 contracts: &BTreeMap<String, nxrt_metadata::TensorContract>| {
                    tensor_ports(
                        id,
                        contracts,
                        ports.iter().filter_map(|port| match &port.kind {
                            InvocationType::Tensor { dtype, shape } => {
                                Some((port.name.as_str(), *dtype, shape.as_deref()))
                            }
                            InvocationType::State { .. } | InvocationType::Collection(_) => None,
                        }),
                    )
                };
            let ports = &w.components[id].ports;
            signatures.insert(
                id,
                (
                    names(bound.session().inputs(), &ports.inputs)?,
                    names(bound.session().outputs(), &ports.outputs)?,
                ),
            );
        }
        for (id, session) in &tensors {
            ensure!(
                !signatures.contains_key(id),
                "component {id} has both a tensor and an opaque executor"
            );
            let mut stateful = false;
            session
                .visit_initial_node_execution_states(|_, _| {
                    stateful = true;
                    Ok(())
                })
                .with_context(|| {
                    format!("inspect tensor executor {id} before managed execution")
                })?;
            ensure!(
                !stateful,
                "tensor component {id} has private node state, use explicit state inputs"
            );
            let names =
                |ports: &[nxrt_session::IoMeta],
                 contracts: &BTreeMap<String, nxrt_metadata::TensorContract>| {
                    tensor_ports(
                        id,
                        contracts,
                        ports.iter().map(|port| {
                            (port.name.as_str(), port.dtype, Some(port.shape.as_slice()))
                        }),
                    )
                };
            let ports = &w
                .components
                .get(id)
                .with_context(|| {
                    format!("undeclared tensor component {id}, bind only invoked graphs")
                })?
                .ports;
            signatures.insert(
                id,
                (
                    names(session.inputs(), &ports.inputs)?,
                    names(session.outputs(), &ports.outputs)?,
                ),
            );
        }
        let mut used = BTreeSet::new();
        for step in pipeline::generation::walk_steps(&w.steps) {
            let WorkflowStep::Invoke {
                component,
                inputs,
                outputs,
                ..
            } = step
            else {
                continue;
            };
            let declaration = &w.components[component];
            if matches!(declaration.implementation, ComponentImplementation::Binding) {
                continue;
            }
            let (expected, available) = signatures
                .get(component)
                .with_context(|| format!("missing executor for invoked component {component}"))?;
            ensure!(
                inputs.keys().eq(expected.iter()),
                "component {component} expects tensor inputs {expected:?}, workflow binds {:?}",
                inputs.keys()
            );
            for name in outputs.keys() {
                ensure!(
                    available.contains(name),
                    "component {component} has no tensor output {name:?}, choose from {available:?}"
                );
            }
            used.insert(component);
        }
        for id in signatures.keys() {
            ensure!(
                used.contains(id),
                "executor {id} is never invoked by the selected workflow"
            );
        }
        drop(signatures);
        Ok(Self {
            plan: ManagedPlan::new(w, compiled, scope, assets),
            graphs,
            tensors,
            allocator,
            placements: Vec::new(),
        })
    }

    /// Relinquish eligible fixed pools at an idle boundary. Compiled
    /// programs, placement and all workflow states stay intact. Only a
    /// component selected by a later turn reacquires its pool.
    pub fn park_fixed_feedback(
        &mut self,
    ) -> BTreeMap<String, nxrt_ep_api::state_region::FeedbackStorage> {
        self.graphs.park_fixed_feedback()
    }

    /// Create a zero-length value for a required KV slot at the requested batch.
    /// All other dimensions must follow from the consumers. Pass the result to
    /// [Self::start] alongside any other required initial values.
    pub fn empty_kv(&self, slot: &str, batch: NonZeroUsize) -> Result<StateValue> {
        let input = self.required_input(slot)?;
        let mut requirements = input.kv_requirements().with_context(|| {
            format!("slot {slot:?} must be a KVCache to initialize with empty_kv")
        })?;
        if let Some(expected) = requirements.batch {
            ensure!(
                batch.get() == expected,
                "slot {slot:?} requires batch {expected}, got {batch}. Supply the declared batch size"
            );
        }
        requirements.batch = Some(batch.get());
        let history = requirements.empty_history().with_context(|| format!(
            "cannot initialize slot {slot:?} at batch {batch} from {requirements:?}. Supply a compatible K/V pair via initial_kv"
        ))?;
        input.empty_with(history).with_context(|| format!(
            "cannot create empty KV for slot {slot:?} at batch {batch}. Check the configured KV owner"
        ))
    }

    /// Import a caller-provided history under the shared requirements of
    /// all graphs using this slot. No execution or publication occurs.
    pub fn initial_kv(&self, slot: &str, pair: [Tensor; 2]) -> Result<StateValue> {
        self.required_input(slot)?
            .initial(slot, pair)
            .with_context(|| format!("import initial KV for slot {slot:?}"))
    }

    /// Supply one complete initial value checked against all slot consumers.
    pub fn initial_fields(&self, slot: &str, fields: Vec<(&str, Tensor)>) -> Result<StateValue> {
        self.required_input(slot)?
            .initial_fields(fields)
            .with_context(|| format!("import initial fields for slot {slot:?}"))
    }

    fn required_input(&self, slot: &str) -> Result<&SharedStateInput> {
        let (init, shared) = self.graphs.slots.get(slot).with_context(|| {
            format!("unknown state slot {slot:?}, choose a declared required slot")
        })?;
        ensure!(
            *init == SlotInitializer::Required,
            "slot {slot:?} starts automatically, omit the supplied value"
        );
        Ok(shared)
    }

    pub(crate) fn start_program(&self) -> Result<ProgramState> {
        Ok(ProgramState(if self.graphs.slots.is_empty() {
            ProgramStorage::Tensors {
                policy: self.graphs.policy.clone(),
                runtime: self.plan.worker(),
            }
        } else {
            ProgramStorage::Slots(self.start(&[])?)
        }))
    }

    pub(crate) fn check_program(&self, state: &ProgramState) -> Result<()> {
        let policy = match &state.0 {
            ProgramStorage::Slots(state) => &state.policy,
            ProgramStorage::Tensors { policy, .. } => policy,
        };
        ensure!(
            Arc::ptr_eq(&self.graphs.policy, policy),
            "foreign program state, start with this managed workflow"
        );
        Ok(())
    }

    pub(crate) fn run_program(
        &mut self,
        state: &mut ProgramState,
        inputs: pipeline::PipelineTensors,
    ) -> Result<PipelineOutputs> {
        self.check_program(state)?;
        match &mut state.0 {
            ProgramStorage::Slots(state) => self.run_tensors(state, inputs),
            ProgramStorage::Tensors { runtime, .. } => {
                let mut host = Host {
                    frame: TurnFrame::TensorOnly,
                    tensors: &mut self.tensors,
                    allocator: &self.allocator,
                    committed: Publication::Session(None),
                };
                runtime.execute_managed(tensor_request(inputs), &mut host)
            }
        }
    }

    pub(crate) fn assets(&self) -> &nxrt_model_io::PipelineAssets {
        self.plan.assets()
    }
    /// Bind committed snapshots only to required read-only ports. Mutable
    /// continuations still require the normal handoff or fork authorization.
    pub(crate) fn start_program_with_readers(
        &self,
        source: &ProgramState,
        group: &str,
    ) -> Result<ProgramState> {
        let ProgramState(ProgramStorage::Slots(source)) = source else {
            anyhow::bail!("shared readers need opaque state, bind tensor inputs explicitly")
        };
        let groups = &self.assets().directory.spec.workflow.slot_groups;
        let group = groups.get(group).context("missing shared reader group")?;
        let mut values = Vec::new();
        for (name, slot) in &group.binding.slots {
            ensure!(
                slot.bindings.values().all(|b| b.successor.is_none()),
                "shared slot {name} must be read-only"
            );
            values.push((name.as_str(), source.slots.get(name)?.clone()));
        }
        Ok(ProgramState(ProgramStorage::Slots(self.start(&values)?)))
    }

    pub fn start(&self, initial: &[(&str, StateValue)]) -> Result<ManagedWorkflowState> {
        Ok(ManagedWorkflowState {
            allocator: self.allocator.clone(),
            policy: self.graphs.policy.clone(),
            slots: Arc::new(self.graphs.initial_slots(initial, &self.allocator)?),
            runtime: self.plan.worker(),
            parent: None,
            lineage: OnceCell::new(),
        })
    }

    /// Continue a complete committed bundle under a new workflow. The
    /// caller vouches for the meaning of matching cell and slot names,
    /// including weights and coordinate conventions. Share opaque owners
    /// explicitly. Inspect Host copy cost before installing the handoff.
    ///
    /// Turn numbers, output cursors and advisory caches are run-local.
    /// To retain another writer, fork first and hand off the child.
    /// To commit the move with the first successful consumer turn, use
    /// [WorkflowAttempt::advance_handoff] or [WorkflowAttempt::advance_migrated].
    pub fn plan_handoff<'a>(
        &'a self,
        state: &'a mut ManagedWorkflowState,
    ) -> Result<WorkflowHandoff<'a>> {
        self.plan_transfer(state, Transfer::Handoff)
    }

    /// Like [Self::plan_handoff], but allow exact Host migration of foreign
    /// owners. Bound the total logical copy payload before any export or
    /// import. The caller still vouches for matching model semantics.
    pub fn plan_migration<'a>(
        &'a self,
        state: &'a mut ManagedWorkflowState,
        max_host_bytes: u64,
    ) -> Result<WorkflowHandoff<'a>> {
        self.plan_transfer(state, Transfer::Migrate(max_host_bytes))
    }

    /// Move one committed run to another loading of the same package program.
    /// Preserve its turn, output cursors and semantic cells, even for slots
    /// initialized automatically at startup. Share owners or budget the exact
    /// migration. Installation creates a fresh lineage and consumes the old
    /// execution right. Fork first to keep a second writer. To require a
    /// successful destination turn, use [WorkflowAttempt::advance_resumed].
    ///
    /// Both programs must permit portable checkpoints. The caller authorizes
    /// the transfer within one deployment and isolation domain. Matching
    /// package contents alone cannot establish that authorization.
    pub fn plan_resume<'a>(
        &'a self,
        state: &'a mut ManagedWorkflowState,
        max_host_bytes: u64,
    ) -> Result<WorkflowHandoff<'a>> {
        self.plan_transfer(state, Transfer::Resume(max_host_bytes))
    }

    /// Start an independent branch from a saved turn, even after the
    /// original writer has closed. Inspect costs before calling `fork`.
    /// A local branch shares payloads. Another load must satisfy the
    /// package identity, authorization and copy budget of [Self::plan_resume].
    /// To compete for the original parent, use [Self::fork_for_replay].
    pub fn plan_checkpoint_fork<'a>(
        &'a self,
        checkpoint: &'a WorkflowCheckpoint,
        max_host_bytes: u64,
    ) -> Result<WorkflowHandoff<'a, &'a ManagedWorkflowState>> {
        let source = &checkpoint.saved;
        if Arc::ptr_eq(&self.graphs.policy, &source.policy) {
            return self.plan_local_fork(source);
        }
        self.plan_transfer(source, Transfer::Resume(max_host_bytes))
    }

    fn plan_transfer<'a, Source: Deref<Target = ManagedWorkflowState>>(
        &'a self,
        state: Source,
        transfer: Transfer,
    ) -> Result<WorkflowHandoff<'a, Source>> {
        let target = &self.graphs;
        ensure!(
            !Arc::ptr_eq(&target.policy, &state.policy),
            "slots already belong to this workflow, continue the current run or fork it"
        );
        if target.policy.blocked_branch.is_none() {
            state.policy.require_branch().context(
                "handoff would grant branch access, use a destination that also denies branching",
            )?;
        }
        if matches!(transfer, Transfer::Resume(_)) {
            let (Some(CheckpointIdentity::Package(from)), Some(CheckpointIdentity::Package(to))) =
                (&state.policy.checkpoint, &target.policy.checkpoint)
            else {
                anyhow::bail!(
                    "resume requires two checkpoint-enabled package programs, open both packages with branch access and pkg.nxrt.state.slots@1 or use explicit handoff"
                );
            };
            ensure!(
                from == to,
                "package identity differs, resume the same workflow with its original graphs, weights and input assets"
            );
        }
        let slot_plan = self.plan_slots(&state.runtime, SESSION, &state.slots, transfer)?;
        Ok(WorkflowHandoff {
            target: self,
            state,
            transfer,
            slot_plan,
        })
    }

    // Both entry points check the authority for this transfer before
    // pricing the complete committed cut. No destination payloads yet.
    fn plan_slots<'a>(
        &'a self,
        runtime: &WorkflowRuntime,
        session: &str,
        slots: &StateSlots,
        transfer: Transfer,
    ) -> Result<SlotTransfer<'a>> {
        let target = &self.graphs;
        let resume = matches!(transfer, Transfer::Resume(_));
        let host_copy_bytes = if resume {
            self.plan.resume_copy_bytes(runtime, session)?
        } else {
            self.plan.check_carries(runtime, session)?
        };
        let source = runtime.resolved_state_plan().opaque_slots();
        for group in source.groups().values() {
            for id in group.binding.slots.keys() {
                ensure!(
                    target.slots.contains_key(id),
                    "handoff would drop slot {id:?}, declare all source slots in the destination"
                );
            }
        }
        self.plan_slot_payloads(slots, transfer, host_copy_bytes)
    }

    fn plan_slot_payloads(
        &self,
        slots: &StateSlots,
        transfer: Transfer,
        mut host_copy_bytes: u64,
    ) -> Result<SlotTransfer<'_>> {
        let migration_budget = match transfer {
            Transfer::Handoff => None,
            Transfer::Migrate(limit) | Transfer::Resume(limit) => Some(limit),
        };
        let resume = matches!(transfer, Transfer::Resume(_));
        let mut migrations = BTreeMap::new();
        for (id, (init, input)) in &self.graphs.slots {
            ensure!(
                resume || *init == SlotInitializer::Required,
                "destination slot {id:?} starts automatically, declare a required initializer for handoff"
            );
            let value = slots.get(id).with_context(|| {
                format!("missing source slot {id:?}, use matching slot names for handoff")
            })?;
            if migration_budget.is_some() {
                if let Some(plan) = input.plan_migration(value)
                    .with_context(|| format!("cannot migrate slot {id:?}, check the destination contract and lossless storage support"))?
                {
                    host_copy_bytes = host_copy_bytes.checked_add(u64::try_from(plan.payload_bytes())?)
                        .context("migration payload exceeds u64, share owners or reduce state size")?;
                    migrations.insert(id.as_str(), plan);
                }
            } else {
                input.validate(value).with_context(|| {
                    format!(
                        "cannot hand off slot {id:?}, check shared owners and destination contracts"
                    )
                })?;
            }
        }
        if let Some(limit) = migration_budget {
            ensure!(
                host_copy_bytes <= limit,
                "migration requires {host_copy_bytes} Host payload bytes, budget is {limit}, share owners or raise the limit"
            );
        }
        Ok(SlotTransfer {
            host_copy_bytes,
            migrations,
        })
    }

    pub(crate) fn check(&self, state: &ManagedWorkflowState) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.graphs.policy, &state.policy),
            "foreign workflow state, start with this managed workflow"
        );
        Ok(())
    }

    /// Share immutable opaque values and capture the interpreter's committed
    /// semantic cells and output cursors under their existing allocation scope.
    pub fn fork(&self, source: &ManagedWorkflowState) -> Result<ManagedWorkflowState> {
        self.check(source)?;
        self.plan_local_fork(source)?.fork()
    }

    // Identical binding proves the same allocation scope and every slot
    // owner. No portable identity, per-slot scan or payload copy is needed.
    fn plan_local_fork<'a>(
        &'a self,
        source: &'a ManagedWorkflowState,
    ) -> Result<WorkflowHandoff<'a, &'a ManagedWorkflowState>> {
        source.policy.require_branch()?;
        Ok(WorkflowHandoff {
            target: self,
            state: source,
            transfer: Transfer::Resume(0),
            slot_plan: SlotTransfer::default(),
        })
    }

    /// Retain a committed turn for replay or, on a direct candidate,
    /// [Self::promote_checkpoint]. The original worker can keep advancing.
    /// This has the same authorization and storage requirements as [Self::fork].
    pub fn checkpoint(&self, state: &ManagedWorkflowState) -> Result<WorkflowCheckpoint> {
        let mut saved = self.fork(state)?;
        // Unlike an independent fork, this pin represents a selected
        // turn of the original branch. The edge never enters a file.
        saved.parent = state.parent.clone();
        Ok(WorkflowCheckpoint {
            lineage: state.lineage.get_or_init(|| Arc::new(())).clone(),
            saved,
        })
    }

    fn slot_file(
        &self,
        source: pipeline::SlotFileSource,
        limits: crate::WorkflowStateFileLimits,
    ) -> Result<pipeline::SlotFile<'_>> {
        self.graphs.policy.require_portable()?;
        let identity = self.graphs.policy.checkpoint.as_ref().context(
            "checkpoint identity disabled, reopen with native_state_files=Required and checkpoint permission",
        )?;
        Ok(pipeline::SlotFile {
            slots: &self.graphs.slots,
            allocator: &self.allocator,
            source,
            program: match identity {
                CheckpointIdentity::Program(id) | CheckpointIdentity::Package(id) => *id,
            },
            limits,
        })
    }

    /// Stream one immutable committed cut. Discard partial output on error.
    /// Supply the same trusted deployment digest on both ends. Packages
    /// also bind their loaded graphs, weights, input assets and tokenizers.
    /// For programmatic sessions the host digest must cover the graphs,
    /// weights and adapters. Never take the digest from the checkpoint.
    /// The checksum detects damage. Authenticate storage separately.
    pub fn write_checkpoint(
        &self,
        checkpoint: &WorkflowCheckpoint,
        artifacts: [u8; 32],
        writer: &mut impl std::io::Write,
        limits: crate::WorkflowStateFileLimits,
    ) -> Result<u64> {
        self.check(&checkpoint.saved)?;
        checkpoint
            .saved
            .runtime
            .write_slot_file(
                SESSION,
                Some(&checkpoint.saved.slots),
                0,
                self.slot_file(pipeline::SlotFileSource::Explicit(artifacts), limits)?,
                |_| Ok(writer),
            )
            .map(|(summary, _)| summary.bytes)
    }

    /// Stage [Self::write_checkpoint] beside the destination and replace it
    /// atomically after syncing the file. The host owns directory durability.
    pub fn save_checkpoint(
        &self,
        checkpoint: &WorkflowCheckpoint,
        artifacts: [u8; 32],
        path: &std::path::Path,
        limits: crate::WorkflowStateFileLimits,
    ) -> Result<u64> {
        let parent = path
            .parent()
            .context("choose a checkpoint file in a writable directory")?;
        let mut stage = tempfile::NamedTempFile::new_in(parent).with_context(|| {
            format!(
                "stage checkpoint beside {}, check directory permissions",
                path.display()
            )
        })?;
        let bytes = self.write_checkpoint(checkpoint, artifacts, &mut stage, limits)?;
        stage
            .as_file()
            .sync_all()
            .context("sync staged checkpoint, check available disk space")?;
        stage.persist(path).with_context(|| {
            format!(
                "publish checkpoint at {}, check replacement permissions",
                path.display()
            )
        })?;
        Ok(bytes)
    }

    /// Read the bounded inventory only. Rewind before [Self::read_checkpoint].
    /// The payload and checksum remain unread. No slots are allocated.
    pub fn estimate_checkpoint_restore(
        &self,
        artifacts: [u8; 32],
        reader: &mut impl std::io::Read,
        limits: crate::WorkflowStateFileLimits,
    ) -> Result<SlotRestoreEstimate> {
        self.plan.worker().estimate_slot_file(
            self.slot_file(pipeline::SlotFileSource::Explicit(artifacts), limits)?,
            reader,
        )
    }

    /// Start an independent run from a complete authenticated file. Use
    /// the deployment digest described in [Self::write_checkpoint]. Owners,
    /// storage and lineage come from this workflow and are never serialized.
    pub fn read_checkpoint(
        &self,
        artifacts: [u8; 32],
        reader: &mut impl std::io::Read,
        limits: crate::WorkflowStateFileLimits,
    ) -> Result<ManagedWorkflowState> {
        let runtime = self.plan.worker();
        let slots = runtime.read_slot_file(
            SESSION,
            self.slot_file(pipeline::SlotFileSource::Explicit(artifacts), limits)?,
            reader,
        )?;
        Ok(ManagedWorkflowState {
            allocator: self.allocator.clone(),
            policy: self.graphs.policy.clone(),
            slots: Arc::new(slots),
            runtime,
            parent: None,
            lineage: OnceCell::new(),
        })
    }

    /// Recompute from an earlier cut of this run. Only [Self::promote] can
    /// replace the parent, and only if it still matches the current turn.
    pub fn fork_for_replay(
        &self,
        parent: &ManagedWorkflowState,
        checkpoint: &WorkflowCheckpoint,
    ) -> Result<ManagedWorkflowState> {
        self.check(parent)?;
        ensure!(
            parent
                .lineage
                .get()
                .is_some_and(|id| Arc::ptr_eq(id, &checkpoint.lineage)),
            "foreign workflow checkpoint from turn {}, use a checkpoint of this run taken after the last handoff",
            checkpoint.turn()
        );
        self.candidate(parent, &checkpoint.saved)
    }

    /// Fork a candidate that can later replace this exact committed parent.
    /// Independent forks and handoffs carry no promotion rights.
    pub fn fork_for_promotion(
        &self,
        parent: &ManagedWorkflowState,
    ) -> Result<ManagedWorkflowState> {
        self.candidate(parent, parent)
    }

    fn candidate(
        &self,
        parent: &ManagedWorkflowState,
        source: &ManagedWorkflowState,
    ) -> Result<ManagedWorkflowState> {
        let mut child = self.fork(source)?;
        child.parent = Some(parent.runtime.bind_session_turn_version(SESSION)?);
        Ok(child)
    }

    /// Publish a direct candidate's complete committed turn, keeping it
    /// independently runnable. Finish any partial selection on the child
    /// first. The caller coordinates external effects and output delivery.
    /// A stale parent or staging error leaves both states unchanged.
    pub fn promote(
        &self,
        parent: &mut ManagedWorkflowState,
        child: &ManagedWorkflowState,
    ) -> Result<()> {
        self.check_promotion_path(parent, &[], child)?;
        let next = self.fork(child)?;
        parent.replace_committed(next);
        Ok(())
    }

    /// Select an exact committed turn of a direct candidate. A refusal
    /// preserves the parent and returns the checkpoint in [WorkflowMoveError].
    /// The original parent stamp still applies on retry.
    /// Use [Self::checkpoint] to keep exploring, or
    /// [ManagedWorkflowState::into_checkpoint] to move an existing worker.
    /// Publication does not fork, execute a graph or transfer slot payloads.
    pub fn promote_checkpoint(
        &self,
        parent: &mut ManagedWorkflowState,
        selected: WorkflowCheckpoint,
    ) -> Result<(), WorkflowMoveError<WorkflowCheckpoint>> {
        self.promote_checkpoint_path(parent, &[], selected)
    }

    /// Select a nested candidate in one publication. Supply every live
    /// intermediate from the destination's child to the saved turn's parent.
    /// An empty slice selects a direct child as in [Self::promote_checkpoint].
    /// Each direct parent must still match its child's fork point.
    ///
    /// Only the destination changes. Intermediates remain runnable and no
    /// worker is staged. A refusal returns the checkpoint with its original
    /// rights. Deliver outputs only after this call succeeds.
    pub fn promote_checkpoint_path(
        &self,
        destination: &mut ManagedWorkflowState,
        intermediates: &[&ManagedWorkflowState],
        selected: WorkflowCheckpoint,
    ) -> Result<(), WorkflowMoveError<WorkflowCheckpoint>> {
        if let Err(cause) = self.check_promotion_path(destination, intermediates, &selected.saved) {
            return Err(WorkflowMoveError::new(selected, cause));
        }
        destination.replace_committed(selected.saved);
        Ok(())
    }

    fn check_promotion_path(
        &self,
        destination: &ManagedWorkflowState,
        intermediates: &[&ManagedWorkflowState],
        selected: &ManagedWorkflowState,
    ) -> Result<()> {
        let mut parent = destination;
        self.check(parent)?;
        for (index, child) in intermediates.iter().copied().chain([selected]).enumerate() {
            self.check(child)?;
            let point = child.parent.as_ref().with_context(|| format!(
                "workflow state has no parent at edge {}, use fork_for_promotion on the intended parent",
                index + 1
            ))?;
            ensure!(
                parent.runtime.session_version_matches(SESSION, point),
                "stale or unrelated workflow parent at edge {}, supply every direct parent in order or fork a fresh candidate",
                index + 1
            );
            parent = child;
        }
        Ok(())
    }

    /// Run a tensor workflow without constructing a generation prompt.
    pub fn run_tensors(
        &mut self,
        state: &mut ManagedWorkflowState,
        inputs: pipeline::PipelineTensors,
    ) -> Result<PipelineOutputs> {
        self.run(state, tensor_request(inputs))
    }

    /// Execute one complete workflow turn. The state object selects the
    /// session. Cancellation uses the request's ordinary generation control.
    pub fn run(
        &mut self,
        state: &mut ManagedWorkflowState,
        request: PipelineGenerateRequest,
    ) -> Result<PipelineOutputs> {
        self.check(state)?;
        ensure!(
            request.session_id.is_none(),
            "a managed workflow state already owns its session, omit session_id"
        );
        let mut host = Host {
            frame: TurnFrame::Active(SlotFrame::new(
                &mut self.graphs.components,
                state.slots.clone(),
            )),
            tensors: &mut self.tensors,
            allocator: &self.allocator,
            committed: Publication::Direct(&mut state.slots),
        };
        state
            .runtime
            .execute_managed(request.with_session_id(SESSION), &mut host)
    }
}

// Only compare facts known on both sides. The interpreter still checks
// symbolic bindings and recurrence geometry on each actual invocation.
fn tensor_ports<'a>(
    component: &str,
    contracts: &BTreeMap<String, nxrt_metadata::TensorContract>,
    ports: impl Iterator<Item = (&'a str, nxrt_ir::DataType, Option<&'a [nxrt_ir::Dim]>)>,
) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for (name, dtype, shape) in ports {
        names.insert(name.to_owned());
        let Some(contract) = contracts.get(name) else {
            continue;
        };
        let expected = pipeline::workflow_value_dtype(name, &contract.dtype)?;
        ensure!(
            dtype == expected,
            "component {component} port {name} declares {expected:?}, graph uses {dtype:?}, correct the tensor contract"
        );
        let Some(shape) = shape else { continue };
        ensure!(
            contract.shape.len() == shape.len(),
            "component {component} port {name} declares rank {}, graph uses rank {}, correct the tensor contract",
            contract.shape.len(),
            shape.len()
        );
        for (axis, (declared, actual)) in contract.shape.iter().zip(shape).enumerate() {
            if let (nxrt_metadata::TensorDimension::Fixed(n), Some(dim)) =
                (declared, actual.as_static())
            {
                ensure!(
                    usize::try_from(*n) == Ok(dim),
                    "component {component} port {name} axis {axis} declares {n}, graph uses {dim}, correct the tensor contract"
                );
            }
        }
    }
    for name in contracts.keys() {
        ensure!(
            names.contains(name),
            "component {component} declares tensor port {name} missing from its graph, choose from {names:?}"
        );
    }
    Ok(names)
}

enum Publication<'a> {
    Direct(&'a mut Arc<StateSlots>),
    Session(Option<std::collections::hash_map::Entry<'a, String, Arc<StateSlots>>>),
}

/// Session storage for the ordinary interpreter. The host borrows a reserved
/// entry for one turn. Only commit installs a new head, including on first use.
pub(crate) struct ManagedBackend {
    peer_domain: Arc<()>,
    program: ManagedWorkflow,
    histories: std::collections::HashMap<String, Arc<StateSlots>>,
}

/// Pin only the committed frame, including the absence of a first turn.
/// The policy identity prevents installing a frame under different owners.
#[derive(Clone)]
pub(crate) struct ManagedFork {
    policy: Arc<BundlePolicy>,
    head: Option<Arc<StateSlots>>,
}

impl ManagedBackend {
    pub(crate) fn session_file(
        &self,
        limits: crate::WorkflowStateFileLimits,
    ) -> Result<pipeline::SlotFile<'_>> {
        self.program
            .slot_file(pipeline::SlotFileSource::Generation, limits)
    }

    pub(crate) fn peer_domain(&self) -> &Arc<()> {
        &self.peer_domain
    }

    // A new factory may bind the very same owner for a subset of slots.
    // Plan every slot before staging, including zero-byte foreign histories.
    fn plan_pinned_slots(&self, frame: &StateSlots, pinned_bytes: u64) -> Result<SlotTransfer<'_>> {
        let plan = self
            .program
            .plan_slot_payloads(frame, Transfer::Resume(pinned_bytes), 0)?;
        // Account for the complete pinned frame even when only part of it
        // needs new backing. Owner identity was checked by plan_migration.
        let mut accounted = plan.host_copy_bytes;
        for id in self.program.graphs.slots.keys() {
            if !plan.migrations.contains_key(id.as_str()) {
                accounted = accounted
                    .checked_add(u64::try_from(frame.get(id)?.export_bytes()?)?)
                    .context("shared slot inventory exceeds u64, reduce pinned history")?;
            }
        }
        ensure!(
            accounted == pinned_bytes,
            "shared and migrated slots account for {accounted} of {pinned_bytes} pinned bytes, restore the complete matching workflow"
        );
        Ok(plan)
    }

    pub(crate) fn estimate_pinned_slots(
        &self,
        runtime: &WorkflowRuntime,
        frame: &StateSlots,
        pinned_bytes: u64,
        limits: crate::WorkflowStateFileLimits,
    ) -> Result<SlotRestoreEstimate> {
        let plan = self.plan_pinned_slots(frame, pinned_bytes)?;
        let mut groups = BTreeMap::new();
        for entry in plan.group_estimates(runtime, frame) {
            let (name, group) = entry?;
            groups.insert(
                name.to_owned(),
                SlotRestoreGroup {
                    shared_slots: group.transfer.shared_slots,
                    shared_bytes: group.transfer.shared_bytes,
                    imported_slots: group.transfer.migrated_slots,
                    import_bytes: group.transfer.host_copy_bytes,
                    host: group.host,
                },
            );
        }
        SlotRestoreEstimate::new(limits, groups)
    }

    pub(crate) fn rebind_pinned_slots(
        &self,
        frame: &Arc<StateSlots>,
        pinned_bytes: u64,
        limits: crate::WorkflowStateFileLimits,
    ) -> Result<Arc<StateSlots>> {
        let mut plan = self.plan_pinned_slots(frame, pinned_bytes)?;
        if limits.max_restore_slot_host_bytes.is_some() {
            limits.check_slot_restore(plan.bind_host_footprint()?)?;
        }
        plan.stage(&self.program, frame)
    }

    pub(crate) fn pinned_slots<'a>(&self, pin: &'a ManagedFork) -> Result<&'a StateSlots> {
        ensure!(
            Arc::ptr_eq(&self.program.graphs.policy, &pin.policy),
            "foreign managed slots, inspect the checkpoint on its original worker"
        );
        pin.head.as_deref().context(
            "checkpoint has no committed slots, capture a checkpoint after the first workflow turn",
        )
    }

    /// Absence is the lazy initial state, including after a reset. An
    /// initialized frame can also have zero logical tokens or zero KV rows.
    pub(crate) fn committed_slots(&self, session: &str) -> Option<&Arc<StateSlots>> {
        self.histories.get(session)
    }

    /// Mount private slots alongside private interpreter tables under an
    /// exclusive Engine borrow. No component session or backing is cloned.
    pub(crate) fn swap_histories(&mut self, other: &mut HashMap<String, Arc<StateSlots>>) {
        std::mem::swap(&mut self.histories, other);
    }

    pub(crate) fn quote_handoff(
        &self,
        source: &Self,
        runtime: &WorkflowRuntime,
        session: &str,
        workload: SwitchWorkload<'_>,
        estimate: SwitchEstimate,
    ) -> Result<SessionEstimate> {
        let Some(slots) = source.committed_slots(session) else {
            ensure!(
                workload.kv_appends.is_empty(),
                "no committed slots for a KV append forecast, run a turn or budget initial execution explicitly"
            );
            return Ok(SessionEstimate {
                transfer: QuotedTransfer {
                    quote: workload.budget.quote(estimate, Default::default()),
                    appends: BTreeMap::new(),
                    routes: Vec::new(),
                },
                groups: Vec::new(),
            });
        };
        let plan = self
            .program
            .plan_slots(runtime, session, slots, Transfer::Resume(u64::MAX))?;
        // Sample each store exactly once. A second query could observe a
        // changed offer and disagree with the figures shown to the caller.
        let mut groups =
            Vec::with_capacity(runtime.resolved_state_plan().opaque_slots().groups().len());
        let mut priced = 0;
        let cost = SlotTransfer::total_footprint(
            plan.host_copy_bytes,
            plan.group_estimates(runtime, slots).map(|entry| {
                let (name, group) = entry?;
                priced += group.transfer.migrated_slots;
                groups.push((name.to_owned(), group));
                Ok((group.transfer.host_copy_bytes, group.host))
            }),
        )?;
        ensure!(
            priced == plan.migrations.len(),
            "source groups cover {priced} of {} migrations, check the package slot contracts",
            plan.migrations.len()
        );
        let (quote, appends) = plan.quote(slots, workload, estimate, cost)?;
        Ok(SessionEstimate {
            transfer: plan.bind_quote(quote, appends),
            groups,
        })
    }

    pub(crate) fn stage_handoff(
        &self,
        source: &Self,
        runtime: &WorkflowRuntime,
        session: &str,
        limit: HandoffLimit,
    ) -> Result<(Option<Arc<StateSlots>>, ManagedSessionHandoff)> {
        let Some(slots) = source.committed_slots(session) else {
            // The package identity and both checkpoint policies were checked
            // before borrowing the backends. No owner or payload exists yet.
            return Ok((
                None,
                ManagedSessionHandoff {
                    host_copy_bytes: 0,
                    kv_staging_bytes: 0,
                    migrated_slots: 0,
                    shared_slots: 0,
                },
            ));
        };
        let max_host_bytes = match &limit {
            HandoffLimit::Logical(bytes) => *bytes,
            HandoffLimit::Quoted(offer) => offer.quote.copy_bytes,
        };
        let mut plan =
            self.program
                .plan_slots(runtime, session, slots, Transfer::Resume(max_host_bytes))?;
        if let HandoffLimit::Quoted(offer) = limit {
            plan.check_quote(offer, slots)?;
        }
        let migrated_slots = plan.migrations.len();
        let report = ManagedSessionHandoff {
            host_copy_bytes: plan.host_copy_bytes,
            kv_staging_bytes: plan.kv_staging_bytes(),
            migrated_slots,
            shared_slots: self.program.graphs.slots.len() - migrated_slots,
        };
        Ok((Some(plan.stage(&self.program, slots)?), report))
    }

    /// An empty checkpoint is an exact cut before the first turn. Selecting
    /// a live child must never discard committed slots in its parent.
    pub(crate) fn prepare_snapshot_replacement<'a>(
        &'a mut self,
        target: &str,
        fork: ManagedFork,
        selecting_child: bool,
    ) -> Result<impl FnOnce() + 'a> {
        ensure!(
            Arc::ptr_eq(&self.program.graphs.policy, &fork.policy),
            "foreign slot policy for {target:?}, restore within the original managed program"
        );
        ensure!(
            !selecting_child || fork.head.is_some() || !self.histories.contains_key(target),
            "missing committed slots for {target:?}, select a complete child"
        );
        self.prepare_restore(target, fork.head)
    }

    /// Reserve before installing the interpreter maps. Clearing a prior
    /// frame must also wait until publication and needs no extra capacity.
    pub(crate) fn prepare_restore<'a>(
        &'a mut self,
        target: &str,
        head: Option<Arc<StateSlots>>,
    ) -> Result<impl FnOnce() + 'a> {
        if head.is_some() {
            self.histories
                .try_reserve(1)
                .context("reserve restored slot history, release unused sessions and retry")?;
        }
        let entry = self.histories.entry(target.to_owned());
        Ok(move || match head {
            Some(slots) => {
                entry.insert_entry(slots);
            }
            None => {
                if let std::collections::hash_map::Entry::Occupied(occupied) = entry {
                    occupied.remove();
                }
            }
        })
    }

    pub(crate) fn capture_fork(&self, source: &str) -> Result<ManagedFork> {
        let policy = &self.program.graphs.policy;
        policy.require_branch()?;
        Ok(ManagedFork {
            policy: policy.clone(),
            head: self.histories.get(source).cloned(),
        })
    }

    /// Reserve the child before the interpreter commits its maps. Dropping
    /// this closure on any staging failure leaves no visible slot entry.
    pub(crate) fn prepare_fork<'a>(
        &'a mut self,
        child: &str,
        fork: ManagedFork,
    ) -> Result<impl FnOnce() + 'a> {
        ensure!(
            Arc::ptr_eq(&self.program.graphs.policy, &fork.policy),
            "foreign managed slot frame for {child:?}, fork within the original workflow"
        );
        self.histories
            .try_reserve(1)
            .context("reserve managed fork history, release unused sessions and retry")?;
        let std::collections::hash_map::Entry::Vacant(entry) =
            self.histories.entry(child.to_owned())
        else {
            anyhow::bail!(
                "workflow session {child:?} already owns opaque slots, choose an unused child session"
            );
        };
        Ok(move || {
            if let Some(head) = fork.head {
                entry.insert(head);
            }
        })
    }

    pub(crate) fn allocator(&self) -> HostTensorAllocator {
        self.program.allocator.clone()
    }

    pub(crate) fn has_opaque_slots(&self) -> bool {
        !self.program.graphs.slots.is_empty()
    }

    pub(crate) fn turn(&mut self, id: Option<&str>) -> Result<impl WorkflowNodeHost + '_> {
        // Tensor carries are committed by the interpreter. There is no
        // opaque participant to initialize, version or publish in this case.
        if !self.has_opaque_slots() {
            return Ok(Host {
                frame: TurnFrame::TensorOnly,
                tensors: &mut self.program.tensors,
                allocator: &self.program.allocator,
                committed: Publication::Session(None),
            });
        }
        let frame = match id.and_then(|id| self.histories.get(id)) {
            Some(head) => head.clone(),
            None => Arc::new(
                self.program
                    .graphs
                    .initial_slots(&[], &self.program.allocator)?,
            ),
        };
        let entry = if let Some(id) = id {
            self.histories
                .try_reserve(1)
                .context("reserve workflow session history")?;
            Some(self.histories.entry(id.to_owned()))
        } else {
            None
        };
        Ok(Host {
            frame: TurnFrame::Active(SlotFrame::new(&mut self.program.graphs.components, frame)),
            tensors: &mut self.program.tensors,
            allocator: &self.program.allocator,
            committed: Publication::Session(entry),
        })
    }

    pub(crate) fn forget(&mut self, id: &str) {
        self.histories.remove(id);
    }

    pub(crate) fn export_kv(&self, id: &str, slot: &str) -> Result<[Tensor; 2]> {
        let slots = self.histories.get(id).with_context(|| {
            format!("no committed history for session {id:?}, run a named turn first")
        })?;
        Ok(slots.get(slot)?.export_in(&self.program.allocator)?)
    }
}

// Consuming a failed step leaves no frame that could later be published.
enum TurnFrame<'a> {
    TensorOnly,
    Active(SlotFrame<'a>),
    Prepared(Arc<StateSlots>),
    Aborted,
}

impl<'a> TurnFrame<'a> {
    fn contains(&self, name: &str) -> bool {
        matches!(self, Self::Active(frame) if frame.contains(name))
    }

    fn take(&mut self) -> Result<SlotFrame<'a>> {
        match std::mem::replace(self, Self::Aborted) {
            Self::Active(frame) => Ok(frame),
            _ => anyhow::bail!("managed turn already finished or failed, start a new turn"),
        }
    }
}

struct Host<'a> {
    frame: TurnFrame<'a>,
    tensors: &'a mut BTreeMap<String, InferenceSession>,
    allocator: &'a HostTensorAllocator,
    committed: Publication<'a>,
}

impl WorkflowNodeHost for Host<'_> {
    fn hosted_contracts(&self) -> &'static [&'static str] {
        &[]
    }

    fn hosts_invocation(
        &self,
        component: &str,
        _: &BTreeMap<String, String>,
        _: &BTreeMap<String, String>,
    ) -> bool {
        self.frame.contains(component) || self.tensors.contains_key(component)
    }

    fn execute_contract_node(&mut self, request: WorkflowNodeRequest<'_>) -> Result<bool> {
        let component = request.component;
        let value = |port: &str, name: &str| {
            request.values.get(name).with_context(|| {
                format!("component {component} input {port} requires SSA value {name}")
            })
        };
        let mut outputs = if self.frame.contains(component) {
            let inputs = request
                .inputs
                .iter()
                .map(|(port, name)| {
                    Ok((
                        port.as_str(),
                        pipeline::value_to_native_tensor(
                            component,
                            port,
                            value(port, name)?,
                            self.allocator,
                        )?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let feeds = inputs
                .iter()
                .map(|(name, tensor)| (*name, tensor))
                .collect::<Vec<_>>();
            let (frame, outputs) = self
                .frame
                .take()?
                .apply(component, &feeds)
                .with_context(|| format!("invoke managed graph {component}"))?;
            self.frame = TurnFrame::Active(frame);
            outputs
        } else {
            let session = self
                .tensors
                .get_mut(component)
                .with_context(|| format!("missing graph {component}"))?;
            let inputs = request
                .inputs
                .iter()
                .map(|(port, name)| Ok((port.as_str(), value(port, name)?)))
                .collect::<Result<Vec<_>>>()?;
            let results = pipeline::run_managed_tensor(component, session, &inputs, self.allocator)
                .with_context(|| format!("invoke tensor graph {component}"))?;
            ensure!(
                results.len() == session.outputs().len(),
                "tensor component {component} returned the wrong output count"
            );
            session
                .outputs()
                .iter()
                .map(|p| p.name.clone())
                .zip(results.into_iter().map(SessionOutput::Tensor))
                .collect()
        };
        for (port, name) in request.outputs {
            let result = outputs
                .remove(port)
                .with_context(|| format!("component {component} did not produce {port}"))?;
            request.values.insert(
                name.clone(),
                pipeline::native_tensor_to_value(
                    component,
                    port,
                    result.into_tensor().with_context(|| {
                        format!("component {component} output {port} requires a tensor")
                    })?,
                )?,
            );
        }
        Ok(true)
    }

    fn before_turn_commit(&mut self, _: &pipeline::TurnTransaction) -> Result<()> {
        if matches!(self.frame, TurnFrame::TensorOnly) {
            return Ok(());
        }
        let slots = self
            .frame
            .take()?
            .finish()
            .context("read final managed state before publication")?;
        self.frame = TurnFrame::Prepared(slots);
        Ok(())
    }

    fn commit_participants(&mut self) {
        if matches!(self.frame, TurnFrame::TensorOnly) {
            return;
        }
        let TurnFrame::Prepared(ready) = &mut self.frame else {
            unreachable!("commit follows successful turn preparation");
        };
        match &mut self.committed {
            Publication::Direct(head) => std::mem::swap(*head, ready),
            Publication::Session(entry) => {
                if let Some(entry) = entry.take() {
                    entry.insert_entry(ready.clone());
                }
            }
        }
    }
}
