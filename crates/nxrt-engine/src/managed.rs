//! Direct invocation of a workflow's opaque graph components. The caller
//! selects the component and supplies tensor arguments. This API does not
//! interpret workflow steps or authorize package entrypoints. Use
//! [ManagedWorkflow] to run an authored program with these same bindings.
mod storage;
pub use nxrt_scheduler::residency::{SwitchBudget, SwitchEstimate, SwitchQuote};
pub use nxrt_session::state::StateStorageRetention;
pub use storage::ManagedKvStorage;
mod workflow;
use anyhow::{Context, Result, ensure};
use nxrt_metadata::{BranchAccess, SlotInitializer, WorkflowView};
use nxrt_session::{
    HostTensorAllocator, SessionOutput, Tensor,
    state::{
        BoundInvocation, ForkPoint, InvocationSession, InvocationType, PendingAppendChunk,
        SharedStateInput, SlotBinding, SlotTrajectory, StateHandle, StateInputs, StateSlots,
        StateValue, StateVersion, VersionPin, WriteCancellation,
    },
};
use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroUsize,
    sync::Arc,
};
pub(crate) use workflow::ProgramState;
pub use workflow::{
    HostWorkflow, ManagedEngineBindings, ManagedEntrypoint, ManagedLoadOptions, ManagedPreparation,
    ManagedWorkerFactory, ManagedWorkflow, ManagedWorkflowState, PreparedWorkflowPackage,
    ProvisionalTensor, SlotScope, WorkflowAttempt, WorkflowCheckpoint, WorkflowHandoff,
    WorkflowMoveError, WorkflowPlacement, WorkflowSlotPin,
};
pub(crate) use workflow::{ManagedBackend, ManagedFork};

/// Logical payloads for one source group of opaque slots. Each slot counts
/// once even if two values alias storage. No tensor carries or retained outputs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotGroupTransfer {
    pub shared_slots: usize,
    /// Logical export bytes kept under the same owner.
    pub shared_bytes: u64,
    /// Includes empty histories whose owner changes.
    pub migrated_slots: usize,
    /// Logical Host payload crossing owners.
    pub host_copy_bytes: u64,
    /// Largest provisional KV tensor payload in this group. Take the maximum
    /// across groups because the transfer stages one slot at a time.
    pub kv_staging_bytes: usize,
}

/// A forecast for one committed source group. Counts describe the selected
/// transfers, including empty values. Shared slots need no import.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotGroupEstimate {
    pub transfer: SlotGroupTransfer,
    /// New Host storage and maximum simultaneous scratch for this group.
    pub host: nxrt_session::state::HostTransferFootprint,
    pub bundle_copies: usize,
    /// A dense endpoint can supply or retain the pair without staging.
    pub kv_pairs: usize,
    pub kv_direct: usize,
    pub kv_blocks: usize,
    /// Borrowing source rows avoids a staging block but still copies them.
    pub kv_row_loans: usize,
}

/// Destination costs for one committed group. Bytes describe logical
/// state once per slot. The Host footprint includes physical capacity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotRestoreGroup {
    pub shared_slots: usize,
    pub shared_bytes: u64,
    pub imported_slots: usize,
    pub import_bytes: u64,
    pub host: nxrt_session::state::HostTransferFootprint,
}

/// Forecast only. Restore rechecks admission and payload integrity.
/// Empty before the first committed frame. Excludes ordinary tensors,
/// metadata, existing pins and I/O buffers, just like the restore limit.
#[derive(Debug)]
pub struct SlotRestoreEstimate {
    pub groups: BTreeMap<String, SlotRestoreGroup>,
    pub host: nxrt_session::state::HostTransferFootprint,
    pub max_host_bytes: Option<u64>,
}

impl SlotRestoreEstimate {
    pub(crate) fn new(
        limits: crate::WorkflowStateFileLimits,
        groups: BTreeMap<String, SlotRestoreGroup>,
    ) -> Result<Self> {
        let mut host = nxrt_session::state::HostTransferFootprint::default();
        for group in groups.values() {
            host.include_serial(group.host)?;
        }
        Ok(Self {
            groups,
            host,
            max_host_bytes: limits.max_restore_slot_host_bytes,
        })
    }

    /// Check the configured slot cap only. The allocator can still refuse.
    pub fn fits_limit(&self) -> bool {
        self.max_host_bytes
            .is_none_or(|max| self.host.peak_bytes() <= u128::from(max))
    }
}

/// Optional workload for placement. Each named slot appends one block to
/// a committed KV history. All results are priced as live together.
/// A plain SwitchBudget leaves all execution costs with the caller.
#[derive(Clone, Copy, Debug)]
pub struct SwitchWorkload<'a> {
    pub budget: SwitchBudget,
    /// One nonzero count per selected slot. Price only direct KV backing.
    /// Include scratch and all other writes in the execution estimate.
    pub kv_appends: &'a [(&'a str, NonZeroUsize)],
}

impl From<SwitchBudget> for SwitchWorkload<'_> {
    fn from(budget: SwitchBudget) -> Self {
        Self {
            budget,
            kv_appends: &[],
        }
    }
}

#[derive(Debug)]
struct QuotedAppend {
    rows: NonZeroUsize,
    cost: nxrt_session::state::KvAppendFootprint,
}

type QuotedAppends = BTreeMap<Box<str>, QuotedAppend>;

// Only comparison data survives. Never retain state pins,
// pool identities or access to the target through a generation offer.
#[derive(Debug)]
pub(crate) struct QuotedTransfer {
    pub quote: SwitchQuote,
    appends: QuotedAppends,
    routes: Vec<(Box<str>, Option<nxrt_session::state::KvTransfer>)>,
}

impl QuotedTransfer {
    pub(crate) fn kv_appends(
        &self,
    ) -> impl Iterator<Item = (&str, NonZeroUsize, nxrt_session::state::KvAppendFootprint)> {
        self.appends
            .iter()
            .map(|(id, a)| (id.as_ref(), a.rows, a.cost))
    }
}

#[derive(Debug)]
pub(crate) struct SessionEstimate {
    pub transfer: QuotedTransfer,
    pub groups: Vec<(String, SlotGroupEstimate)>,
}

pub(crate) enum HandoffLimit {
    Logical(u64),
    Quoted(QuotedTransfer),
}

/// A committed first turn at the destination. Always consume the output,
/// even if source retirement needs separate cleanup. Never replay this turn.
#[must_use]
#[derive(Debug)]
pub struct HandoffGeneration {
    pub output: crate::GenerateResult,
    pub handoff: ManagedSessionHandoff,
    /// The destination already owns the advanced session on either outcome.
    pub retirement: Result<()>,
}

/// Payload accounting for an installed in-process managed session handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ManagedSessionHandoff {
    /// Logical Host copies of committed tensors, retained outputs and slots.
    /// Excludes metadata, staging, allocation overhead and store workspace.
    pub host_copy_bytes: u64,
    /// Largest provisional KV tensor payload across serial slot migrations.
    pub kv_staging_bytes: usize,
    /// Opaque slots rebound to another owner, including empty histories.
    pub migrated_slots: usize,
    /// Opaque slots retained under the original owner.
    pub shared_slots: usize,
}

// Only package admission also fingerprints the actual executable assets.
// A caller-supplied graph needs an external deployment digest for recovery.
#[derive(Clone)]
enum CheckpointIdentity {
    Program([u8; 32]),
    Package([u8; 32]),
}

#[derive(Clone)]
struct BundlePolicy {
    checkpoint: Option<CheckpointIdentity>,
    blocked_branch: Option<String>,
    private_group: Option<String>,
}

impl BundlePolicy {
    fn resolve(compiled: &nxrt_metadata::lowering::CompiledWorkflow) -> Result<Self> {
        use nxrt_metadata::extensions::{
            ExtensionConsumerSupport, ExtensionSurface, SLOT_CHECKPOINT_V1, admit_exact,
        };
        let mut private_group = None;
        let mut blocked_branch = None;
        for (group, g) in compiled.state_plan().tensor_groups() {
            ensure!(
                g.extension.is_none() && g.checkpoint.is_none() && g.retention.is_none(),
                "tensor group {group} needs a retention, checkpoint or extension service"
            );
            private_group.get_or_insert_with(|| format!("tensor group {group}"));
            if g.recovery.branch_access == BranchAccess::Denied {
                blocked_branch.get_or_insert_with(|| format!("tensor group {group}"));
            }
        }

        for (group, g) in compiled.state_plan().opaque_slots().groups() {
            ensure!(
                g.extension.is_none() && g.retention.is_none(),
                "slot_groups.{group} requires an unavailable extension or retention service, supply a plain slot group"
            );
            if let Some(c) = &g.checkpoint {
                let scope = "managed workflow slots";
                let support = if c.adapter == SLOT_CHECKPOINT_V1.identity
                    && c.version == SLOT_CHECKPOINT_V1.version
                {
                    ExtensionConsumerSupport::Supported { scope }
                } else {
                    ExtensionConsumerSupport::Unsupported {
                        scope,
                        reason: "this adapter cannot encode opaque slots",
                        guidance: "use pkg.nxrt.state.slots@1 or omit checkpoint for private state",
                    }
                };
                admit_exact(
                    ExtensionSurface::StateCheckpoint,
                    &c.adapter,
                    &c.version,
                    format!("pipeline.workflow.slot_groups.{group}.checkpoint"),
                    support,
                    "use pkg.nxrt.state.slots@1 or omit checkpoint for private state",
                )?;
            } else {
                private_group.get_or_insert_with(|| format!("slot_groups.{group}"));
            }
            if g.recovery.branch_access == BranchAccess::Denied {
                blocked_branch.get_or_insert_with(|| format!("slot_groups.{group}"));
            }
        }
        Ok(Self {
            checkpoint: None,
            blocked_branch,
            private_group,
        })
    }

    fn require_private(compiled: &nxrt_metadata::lowering::CompiledWorkflow) -> Result<()> {
        for (name, group) in compiled.state_plan().opaque_slots().groups() {
            ensure!(
                group.checkpoint.is_none(),
                "slot_groups.{name}.checkpoint requires an explicit ManagedWorkflow, omit checkpoint for private execution"
            );
        }
        Ok(())
    }

    fn require_portable(&self) -> Result<()> {
        self.require_branch()?;
        if let Some(group) = &self.private_group {
            anyhow::bail!(
                "{group} is private, declare pkg.nxrt.state.slots@1 on every opaque group and use only workflow-owned tensor carries"
            );
        }
        Ok(())
    }

    fn require_branch(&self) -> Result<()> {
        if let Some(group) = &self.blocked_branch {
            anyhow::bail!("{group}.recovery.branch_access denies branching this bundle");
        }
        Ok(())
    }
}

/// Immutable binding plan and its exclusively owned graph executors.
pub struct ManagedComponents {
    policy: Arc<BundlePolicy>,
    slots: BTreeMap<String, (SlotInitializer, SharedStateInput)>,
    components: BTreeMap<String, BoundInvocation>,
}

/// A caller-owned publication scope. Dropping the last owner releases the
/// bundle. An independent branch shares immutable values at one committed cut.
pub struct ManagedState<C = ()> {
    policy: Arc<BundlePolicy>,
    head: StateHandle<StateSlots<C>>,
}

impl<C> ManagedState<C> {
    pub fn version(&self) -> Result<StateVersion> {
        Ok(self.head.version()?)
    }

    /// Retain one complete, immutable cut. Pins own their storage grants.
    pub fn snapshot(&self) -> Result<ManagedSnapshot<C>> {
        Ok(ManagedSnapshot {
            policy: self.policy.clone(),
            pin: self.head.pin()?,
        })
    }

    /// Compare against the caller's observed version before reserving.
    /// Even a sibling fork from the same program is a different lineage.
    pub fn restore(
        &self,
        expected: &StateVersion,
        snapshot: &ManagedSnapshot<C>,
    ) -> Result<StateVersion> {
        Ok(self.head.reserve(expected)?.restore(&snapshot.pin)?)
    }

    /// Recompute a suffix from a complete earlier snapshot of this state.
    /// Keep the original bundle live until [Self::promote] succeeds against
    /// `expected`. The caller is responsible for matching the input prefix.
    pub fn fork_for_replay(
        &self,
        expected: &StateVersion,
        checkpoint: &ManagedSnapshot<C>,
    ) -> Result<(Self, ForkPoint)> {
        self.policy.require_branch()?;
        let (head, point) = self.head.fork_for_replay(expected, &checkpoint.pin)?;
        Ok((
            Self {
                policy: self.policy.clone(),
                head,
            },
            point,
        ))
    }

    /// Publish one complete child snapshot if this parent still matches
    /// its fork point. No component can select a different boundary.
    pub fn promote(
        &self,
        point: &ForkPoint,
        selected: &ManagedSnapshot<C>,
    ) -> Result<ManagedSnapshot<C>> {
        self.promote_path(point, &[], selected)
    }

    /// Install one descendant snapshot without advancing intermediate states.
    /// Pair each intermediate with the fork point it issued, starting with
    /// the direct child. On a conflict all snapshots remain available.
    pub fn promote_path(
        &self,
        point: &ForkPoint,
        intermediates: &[(&ManagedState<C>, &ForkPoint)],
        selected: &ManagedSnapshot<C>,
    ) -> Result<ManagedSnapshot<C>> {
        self.policy.require_branch()?;
        let ticket = self.head.reserve(point.parent())?;
        let path: Vec<_> = intermediates
            .iter()
            .map(|&(state, edge)| (&state.head, edge))
            .collect();
        let pin = ticket.promote_path(point, &path, &selected.pin)?;
        Ok(ManagedSnapshot {
            policy: self.policy.clone(),
            pin,
        })
    }

    pub fn fork(&self) -> Result<Self> {
        self.snapshot()?.fork()
    }
}

/// An in-process committed version. It exposes neither raw publication
/// authority nor a portable checkpoint format.
pub struct ManagedSnapshot<C = ()> {
    policy: Arc<BundlePolicy>,
    pin: VersionPin<StateSlots<C>>,
}

impl<C> ManagedSnapshot<C> {
    /// The application checkpoint belonging to this exact version.
    pub fn carry(&self) -> &C {
        self.pin.get().carry()
    }

    pub fn version(&self) -> &StateVersion {
        self.pin.version()
    }

    /// Keep the direct parent identity for a later [ManagedState::promote].
    pub fn fork_for_promotion(&self) -> Result<(ManagedState<C>, ForkPoint)> {
        self.policy.require_branch()?;
        let (head, point) = self.pin.fork_for_promotion();
        Ok((
            ManagedState {
                policy: self.policy.clone(),
                head,
            },
            point,
        ))
    }

    pub fn fork(&self) -> Result<ManagedState<C>> {
        self.policy.require_branch()?;
        Ok(ManagedState {
            policy: self.policy.clone(),
            head: self.pin.fork(),
        })
    }
}

/// One provisional chunk of synchronized appends. Its outputs belong to the full invocation.
/// Publishing an interior cut returns only a pin on the selected state.
#[must_use = "select a row prefix, publish a nonempty prefix, or drop to abort"]
pub struct ManagedAppendChunk<C = ()> {
    policy: Arc<BundlePolicy>,
    staged: PendingAppendChunk<C>,
}

impl<C> ManagedAppendChunk<C> {
    pub fn rows(&self) -> NonZeroUsize {
        self.staged.rows()
    }

    /// Maximum publishable prefix, which can be shorter than the physical width.
    pub fn valid_rows(&self) -> usize {
        self.staged.valid_rows()
    }

    /// Exclude trailing padding from every publication path. The same valid
    /// prefix must apply to all slots and lanes. Inspection still sees all rows.
    pub fn limit_valid_rows(mut self, valid: usize) -> Result<Self> {
        self.staged = self.staged.limit_valid_rows(valid)?;
        Ok(self)
    }

    pub fn cancellation(&self) -> WriteCancellation {
        self.staged.cancellation()
    }

    pub fn inspect(&self) -> Result<&HashMap<String, SessionOutput>> {
        Ok(self.staged.inspect()?)
    }

    /// Commit a nonempty prefix together with its application checkpoint.
    pub fn publish_with(self, accepted: NonZeroUsize, carry: C) -> Result<ManagedSnapshot<C>> {
        Ok(ManagedSnapshot {
            policy: self.policy,
            pin: self
                .staged
                .select_prefix(accepted.get())?
                .publish_with(carry)?
                .state,
        })
    }

    /// Keep the accepted state as step one under the original writer.
    /// Zero rows selects the exact base. Publishing step one still advances
    /// the epoch, so drop the chunk to abort without committing.
    /// `limit` includes this step. All chunk outputs are discarded. Use
    /// [ManagedComponents::advance] to compute a correction before publishing.
    pub fn select_prefix(
        self,
        accepted: usize,
        limit: NonZeroUsize,
    ) -> Result<ManagedTrajectory<C>> {
        Ok(ManagedTrajectory {
            policy: self.policy,
            staged: self.staged.select_prefix(accepted)?.retain(limit),
        })
    }
}

/// An opt-in set of exact outcomes under one exclusive writer. Each step
/// is one completed invocation, independent of the number of rows it wrote.
#[must_use = "publish one boundary or drop to reject every step"]
pub struct ManagedTrajectory<C = ()> {
    policy: Arc<BundlePolicy>,
    staged: SlotTrajectory<C>,
}

impl<C> ManagedTrajectory<C> {
    /// Total completed invocations, including discarded boundaries.
    pub fn steps(&self) -> NonZeroUsize {
        self.staged.steps()
    }

    /// Current private outcome. [Self::steps] still counts discarded calls.
    pub fn tip_step(&self) -> NonZeroUsize {
        self.staged.tip_step()
    }

    /// Restore an earlier joint outcome under the existing writer. No
    /// publication occurs. A failed recovery leaves the choices intact.
    /// See [SlotTrajectory::rewind] for limits and cancellation.
    pub fn rewind(&mut self, step: NonZeroUsize) -> Result<()> {
        Ok(self.staged.rewind(step)?)
    }

    /// Original one-based invocation numbers, in ascending order.
    pub fn retained_steps(
        &self,
    ) -> impl DoubleEndedIterator<Item = NonZeroUsize> + ExactSizeIterator + '_ {
        self.staged.retained_steps()
    }

    /// Find an eligible boundary without changing what publication accepts.
    pub fn latest_retained_at_or_before(
        &self,
        requested: NonZeroUsize,
    ) -> Result<Option<NonZeroUsize>> {
        Ok(self.staged.latest_retained_at_or_before(requested)?)
    }

    /// Release earlier choices and their outputs. The current step stays
    /// available. See [SlotTrajectory::retain_steps] for prefix dependencies.
    pub fn retain_steps(mut self, keep: impl FnMut(NonZeroUsize) -> bool) -> Result<Self> {
        self.staged = self.staged.retain_steps(keep)?;
        Ok(self)
    }

    /// Measure the backing of displaced pins relative to the base and tip.
    pub fn slot_retention(&self) -> Result<StateStorageRetention> {
        Ok(self.staged.slot_retention()?)
    }

    /// Preview the earliest choice in a suffix fitting the extra slot
    /// backing budget. See [SlotTrajectory::earliest_retained_within].
    pub fn earliest_retained_within(&self, max_additional_bytes: u64) -> Result<NonZeroUsize> {
        Ok(self.staged.earliest_retained_within(max_additional_bytes)?)
    }

    /// Bound the number of additional immutable slot versions for this attempt.
    pub fn limit_snapshots(mut self, limit: usize) -> Result<Self> {
        self.staged = self.staged.limit_snapshots(limit)?;
        Ok(self)
    }

    pub fn retained_snapshots(&self) -> usize {
        self.staged.retained_snapshots()
    }

    pub fn recovery(
        &self,
        step: NonZeroUsize,
        slot: &str,
    ) -> Result<nxrt_session::state::SlotRecovery> {
        Ok(self.staged.recovery(step, slot)?)
    }

    pub fn cancellation(&self) -> WriteCancellation {
        self.staged.cancellation()
    }

    /// Borrow provisional decision inputs. Do not stream these to consumers.
    pub fn inspect(&self, step: NonZeroUsize) -> Result<&HashMap<String, SessionOutput>> {
        Ok(self.staged.inspect(step)?)
    }

    /// Reject every invocation and commit only the caller checkpoint.
    /// This advances the epoch. Drop the trajectory to abort instead.
    pub fn publish_base_with(self, carry: C) -> Result<ManagedSnapshot<C>> {
        Ok(ManagedSnapshot {
            policy: self.policy,
            pin: self.staged.publish_base_with(carry)?,
        })
    }

    /// The returned pin identifies exactly the outcome that was published,
    /// even if another writer advances the same head immediately afterwards.
    pub fn publish_with(
        self,
        step: NonZeroUsize,
        carry: C,
    ) -> Result<(ManagedSnapshot<C>, HashMap<String, SessionOutput>)> {
        let result = self.staged.publish_with(step, carry)?;
        Ok((
            ManagedSnapshot {
                policy: self.policy,
                pin: result.state,
            },
            result.outputs,
        ))
    }
}

impl ManagedAppendChunk {
    pub fn publish(self, accepted: NonZeroUsize) -> Result<ManagedSnapshot> {
        self.publish_with(accepted, ())
    }
}

impl ManagedTrajectory {
    pub fn publish(
        self,
        step: NonZeroUsize,
    ) -> Result<(ManagedSnapshot, HashMap<String, SessionOutput>)> {
        self.publish_with(step, ())
    }
}

impl ManagedComponents {
    /// Return the private pools relinquished by component, excluding
    /// unsupported and already parked sessions. No state is exported.
    pub fn park_fixed_feedback(
        &mut self,
    ) -> BTreeMap<String, nxrt_ep_api::state_region::FeedbackStorage> {
        self.components
            .iter_mut()
            .filter_map(|(name, call)| call.park_fixed_feedback().map(|pool| (name.clone(), pool)))
            .collect()
    }

    /// Sessions must be exactly the components referenced by the slots.
    /// Graphs prove type, lineage and constraints. A shared name alone
    /// cannot authorize cross-session sharing.
    pub fn bind(
        view: WorkflowView<'_>,
        sessions: BTreeMap<String, InvocationSession>,
    ) -> Result<Self> {
        let compiled =
            nxrt_metadata::lowering::compile_workflow(view).map_err(anyhow::Error::msg)?;
        ensure!(
            view.program.state.is_empty()
                && view.program.effects.is_empty()
                && compiled.state_plan().tensor_groups().next().is_none(),
            "direct opaque execution cannot coordinate workflow tensor state or external effects"
        );
        BundlePolicy::require_private(&compiled)?;
        ensure!(
            !compiled.state_plan().opaque_slots().groups().is_empty(),
            "declare slot_groups before binding managed components"
        );
        Self::bind_plan(view, &compiled, BundlePolicy::resolve(&compiled)?, sessions)
    }

    fn bind_plan(
        view: WorkflowView<'_>,
        compiled: &nxrt_metadata::lowering::CompiledWorkflow,
        policy: BundlePolicy,
        mut sessions: BTreeMap<String, InvocationSession>,
    ) -> Result<Self> {
        let bindings = compiled.state_plan().opaque_slots();
        let mut slots = BTreeMap::new();
        for (group, g) in bindings.groups() {
            for (id, slot) in &g.binding.slots {
                let mut shared: Option<SharedStateInput> = None;
                for (component, b) in &slot.bindings {
                    let path =
                        format!("slot_groups.{group}.binding.slots.{id}.bindings.{component}");
                    let session = sessions
                        .get(component)
                        .with_context(|| format!("{path} requires a graph session"))?;
                    let ty = &slot.value_type;
                    for (ports, name) in [
                        (session.inputs(), Some(&b.input)),
                        (session.outputs(), b.successor.as_ref()),
                    ] {
                        let Some(name) = name else { continue };
                        let port = ports.iter().find(|p| &p.name == name).with_context(|| {
                            format!("{path} references missing graph port {name:?}")
                        })?;
                        ensure!(
                            matches!(&port.kind, InvocationType::State{domain,name,..}
                            if domain == &ty.domain && name == &ty.name),
                            "{path} expects {}::{} on {name:?}, graph declares {:?}",
                            ty.domain,
                            ty.name,
                            port.kind
                        );
                    }
                    let input = session.shared_state_input(&b.input)?;
                    shared = Some(match shared {
                        None => input,
                        Some(previous) => previous.intersect(input).with_context(|| {
                            format!("{path} conflicts with earlier bindings of {id}")
                        })?,
                    });
                }
                let shared = shared.context("missing slot binding")?;
                match slot.initializer {
                    SlotInitializer::Zero => ensure!(
                        shared.bundle_spec().is_some_and(|b| b.has_static_shapes()),
                        "slot {id:?} needs a fixed-shape TensorBundle for zero initialization, use required for an explicit value"
                    ),
                    SlotInitializer::Empty => ensure!(
                        shared.bundle_spec().is_none() || shared.supports_empty_bundle(),
                        "slot {id:?} cannot start empty, use initializer required or zero for fixed shapes"
                    ),
                    SlotInitializer::Required => {}
                }
                slots.insert(id.clone(), (slot.initializer, shared));
            }
        }
        let mut components = BTreeMap::new();
        for name in bindings.components() {
            let c = &view.components[name];
            ensure!(
                c.effects.is_empty() && c.cache_affects_state.is_empty(),
                "direct invocation of {name} cannot manage external dependencies"
            );
            let session = sessions
                .remove(name)
                .with_context(|| format!("missing session for {name}"))?;
            let args = bindings
                .bindings(name)
                .map(|(slot, b)| SlotBinding {
                    slot,
                    input: &b.input,
                    successor: b.successor.as_deref(),
                })
                .collect::<Vec<_>>();
            let bound = session
                .bind_slots(&args)
                .with_context(|| format!("invalid slot lineage in {name}"))?;
            components.insert(name.to_owned(), bound);
        }
        ensure!(
            sessions.is_empty(),
            "unbound sessions {:?}, supply only components used by slots",
            sessions.keys()
        );
        Ok(Self {
            policy: Arc::new(policy),
            slots,
            components,
        })
    }

    /// Supply precisely the declared required values. Nothing is published
    /// if even one initializer fails.
    pub fn start(&self, initial: &[(&str, StateValue)]) -> Result<ManagedState> {
        self.start_with_carry(initial, ())
    }

    /// Keep an immutable application checkpoint on each committed version.
    /// Stage writes and supply the next checkpoint at publication. No graph
    /// input or package declaration is required for this in-process value.
    pub fn start_with_carry<C>(
        &self,
        initial: &[(&str, StateValue)],
        carry: C,
    ) -> Result<ManagedState<C>> {
        Ok(ManagedState {
            policy: self.policy.clone(),
            head: StateHandle::new(
                self.initial_slots(initial, &HostTensorAllocator::standalone())?
                    .with_carry(carry),
            ),
        })
    }

    fn initial_slots(
        &self,
        initial: &[(&str, StateValue)],
        allocator: &HostTensorAllocator,
    ) -> Result<StateSlots> {
        let mut supplied = BTreeMap::new();
        for (id, value) in initial {
            ensure!(
                matches!(self.slots.get(*id), Some((SlotInitializer::Required, _))),
                "slot {id:?} does not declare a required input"
            );
            ensure!(
                supplied.insert(*id, value).is_none(),
                "duplicate initial value for slot {id}"
            );
        }
        let mut values = Vec::with_capacity(self.slots.len());
        for (id, (init, input)) in &self.slots {
            let value = match init {
                SlotInitializer::Empty => input
                    .empty()
                    .with_context(|| format!("initializing slot {id}"))?,
                SlotInitializer::Zero => input
                    .zeroed_fields(allocator)
                    .with_context(|| format!("zeroing slot {id}"))?,
                SlotInitializer::Required => {
                    let value = supplied
                        .get(id.as_str())
                        .copied()
                        .with_context(|| format!("missing initial value for slot {id}"))?;
                    input
                        .validate(value)
                        .with_context(|| format!("invalid initial value for slot {id}"))?;
                    value.clone()
                }
            };
            values.push((id.as_str(), value));
        }
        Ok(StateSlots::new(&values)?)
    }

    /// Select a synchronized row prefix inside one invocation. The caller
    /// determines row correspondence across all selected appends.
    pub fn stage_append_chunk<'a, C>(
        &mut self,
        component: &str,
        state: &ManagedState<C>,
        expected: &StateVersion,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<ManagedAppendChunk<C>> {
        let invocation = self.invocation(component, &state.policy)?;
        let staged = invocation
            .stage_append_chunk(state.head.reserve(expected)?, tensors)
            .with_context(|| format!("staging append chunk for component {component}"))?;
        Ok(ManagedAppendChunk {
            policy: state.policy.clone(),
            staged,
        })
    }

    /// Begin an optional bounded trajectory. Dropping it selects the
    /// unchanged base without creating a new epoch.
    pub fn stage<'a, C>(
        &mut self,
        component: &str,
        state: &ManagedState<C>,
        expected: &StateVersion,
        limit: NonZeroUsize,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<ManagedTrajectory<C>> {
        let invocation = self.invocation(component, &state.policy)?;
        let ticket = state.head.reserve(expected)?;
        let staged = invocation
            .stage(ticket, tensors)
            .with_context(|| format!("staging managed component {component}"))?
            .retain(limit);
        Ok(ManagedTrajectory {
            policy: state.policy.clone(),
            staged,
        })
    }

    /// Run another writer against the previous private outcome. On any error
    /// the entire attempt retires and the committed head remains unchanged.
    pub fn advance<'a, C>(
        &mut self,
        component: &str,
        mut trajectory: ManagedTrajectory<C>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<ManagedTrajectory<C>> {
        let invocation = self.invocation(component, &trajectory.policy)?;
        trajectory.staged = trajectory
            .staged
            .advance(invocation, tensors)
            .with_context(|| format!("advancing managed component {component}"))?;
        Ok(trajectory)
    }

    /// Discard only the current boundary while advancing from its state.
    /// A failure consumes the attempt, just as with advance.
    pub fn advance_replacing_tip<'a, C>(
        &mut self,
        component: &str,
        mut trajectory: ManagedTrajectory<C>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<ManagedTrajectory<C>> {
        let invocation = self.invocation(component, &trajectory.policy)?;
        trajectory.staged = trajectory
            .staged
            .advance_replacing_tip(invocation, tensors)
            .with_context(|| {
                format!("advancing managed component {component} while replacing the tip")
            })?;
        Ok(trajectory)
    }

    /// Discard every private result and run a correction on the original
    /// slots under the same reservation. See [SlotTrajectory::advance_from_base].
    pub fn advance_from_base<'a, C>(
        &mut self,
        component: &str,
        mut trajectory: ManagedTrajectory<C>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<ManagedTrajectory<C>> {
        let invocation = self.invocation(component, &trajectory.policy)?;
        trajectory.staged = trajectory
            .staged
            .advance_from_base(invocation, tensors)
            .with_context(|| format!("restarting managed component {component} from the base"))?;
        Ok(trajectory)
    }

    /// Evaluate a read-only component on an explicit pin, including when
    /// the live head has advanced. No write authority passes to the reader.
    pub fn read<'a, C>(
        &mut self,
        component: &str,
        snapshot: &ManagedSnapshot<C>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<HashMap<String, SessionOutput>> {
        let call = self.invocation(component, &snapshot.policy)?;
        let result = call
            .read(&snapshot.pin, tensors)
            .with_context(|| format!("reading managed component {component} from a snapshot"))?;
        Ok(result.outputs)
    }

    fn invocation(
        &mut self,
        component: &str,
        policy: &Arc<BundlePolicy>,
    ) -> Result<&mut BoundInvocation> {
        ensure!(
            Arc::ptr_eq(&self.policy, policy),
            "foreign managed state, start a bundle with this program"
        );
        self.components
            .get_mut(component)
            .with_context(|| format!("unknown managed component {component:?}"))
    }

    /// Readers pin one cut. A writer publishes every selected successor
    /// together before exposing any tensor output.
    pub fn run<'a>(
        &mut self,
        component: &str,
        state: &ManagedState,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<HashMap<String, SessionOutput>> {
        let invocation = self.invocation(component, &state.policy)?;
        let base = state.head.pin()?;
        let result = if invocation.is_read_only() {
            invocation.read(&base, tensors)
        } else {
            invocation.run(state.head.reserve(base.version())?, tensors)
        }
        .with_context(|| format!("running managed component {component}"))?;
        Ok(result.outputs)
    }
}
