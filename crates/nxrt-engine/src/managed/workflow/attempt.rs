//! Bounded recovery at whole workflow turns. Keep the committed worker
//! untouched until all participants have reached the same chosen boundary.

use super::*;
use crate::{GenerationBoundary, GenerationControl, PipelineTensors};

struct Cut {
    // Attempt-local position, independent of any program's turn cursor.
    turn: NonZeroUsize,
    state: ManagedWorkflowState,
    // A round trip may end on the original program but still crosses an
    // ownership boundary. Rewinding must also rewind this fact.
    crossed_owner: bool,
}

/// Read-only host view of an uncommitted output. Borrowing the attempt
/// prevents retaining this view across a rewind, discard or publication.
pub struct ProvisionalTensor<'a> {
    pub shape: &'a [i64],
    pub dtype: nxrt_ir::DataType,
    pub bytes: &'a [u8],
}

/// An exclusive publication right for one caller-owned workflow state.
/// The original is boundary zero. Each successful private turn adds an
/// output. Only retained boundaries may be selected for rewind or publication.
/// Dropping the attempt or failing a transition publishes nothing.
/// The program itself remains available for unrelated requests between turns.
#[must_use = "publish a retained boundary or drop the attempt to abort"]
pub struct WorkflowAttempt<'a> {
    parent: &'a mut ManagedWorkflowState,
    // Publication must include every accepted output, even if its worker
    // has already advanced and can no longer serve as a rewind point.
    outputs: Vec<PipelineOutputs>,
    cuts: Vec<Cut>,
    limit: NonZeroUsize,
    control: GenerationControl,
}

impl ManagedWorkflow {
    /// Admit at most `limit` turns on the current path, including turns
    /// without a retained worker. A group denying branch access declines
    /// before dispatch. Normal single-turn execution needs no history.
    /// Supply one fresh control for the entire attempt.
    pub fn attempt<'a>(
        &self,
        parent: &'a mut ManagedWorkflowState,
        limit: NonZeroUsize,
        control: GenerationControl,
    ) -> Result<WorkflowAttempt<'a>> {
        self.check(parent)?;
        parent.policy.require_branch()?;
        Ok(WorkflowAttempt {
            parent,
            outputs: Vec::new(),
            cuts: Vec::new(),
            limit,
            control,
        })
    }
}

impl WorkflowAttempt<'_> {
    /// Number of completed turns on this path, including output-only turns.
    pub fn turns(&self) -> usize {
        self.outputs.len()
    }

    /// Measure intermediate workers over the parent and current tip.
    /// Provisional outputs and interpreter tables are outside this report.
    pub fn slot_retention(
        &self,
        scope: SlotScope<&str>,
    ) -> Result<nxrt_session::state::StateStorageRetention> {
        self.check_active()?;
        let mut earlier = self.cuts.iter();
        let tip = earlier.next_back();
        scope.retention(
            std::iter::once(Ok(self.parent.frame())).chain(tip.map(|cut| Ok(cut.state.frame()))),
            earlier.map(|cut| Ok(cut.state.frame())),
        )
    }

    /// First turn of the longest retained suffix fitting the extra opaque
    /// slot budget over the parent and tip. Returns None before the first
    /// turn. Tensor carries and outputs are outside the selected scope.
    /// Apply with [Self::retain_turns] to release earlier workers explicitly.
    pub fn earliest_retained_within(
        &self,
        scope: SlotScope<&str>,
        max_additional_bytes: u64,
    ) -> Result<Option<NonZeroUsize>> {
        self.check_active()?;
        let Some((tip, earlier)) = self.cuts.split_last() else {
            return Ok(None);
        };
        let mut live = Vec::new();
        scope.collect(
            [Ok(self.parent.frame()), Ok(tip.state.frame())],
            &mut live,
            std::convert::identity,
        )?;
        ensure!(
            !live.is_empty(),
            "no opaque slots in {scope:?}, select a workflow with state slots"
        );
        if earlier.is_empty() {
            return Ok(Some(tip.turn));
        }
        let mut saved = Vec::new();
        for cut in earlier.iter().rev() {
            scope.collect([Ok(cut.state.frame())], &mut saved, |pin| (cut.turn, pin))?;
        }
        let excess = nxrt_session::state::StateStorageUsage::first_over_budget(
            live,
            saved,
            max_additional_bytes,
        )
        .with_context(|| format!("measuring backing for {scope:?}"))?;
        let first = self
            .cuts
            .partition_point(|cut| excess.is_some_and(|end| cut.turn <= end));
        Ok(Some(self.cuts[first].turn))
    }

    /// One-based attempt positions available for both rewind and publication.
    pub fn retained_turns(
        &self,
    ) -> impl DoubleEndedIterator<Item = NonZeroUsize> + ExactSizeIterator + '_ {
        self.cuts.iter().map(|cut| cut.turn)
    }

    /// Release earlier workers where `keep` returns false. The predicate
    /// visits only retained turns before the tip in ascending order.
    /// Keep all provisional outputs for ordered delivery on publication.
    /// Neither the attempt limit nor the tip's ownership history changes.
    pub fn retain_turns(mut self, mut keep: impl FnMut(NonZeroUsize) -> bool) -> Result<Self> {
        self.check_active()?;
        let tip = self.turns();
        self.cuts
            .retain(|cut| cut.turn.get() == tip || keep(cut.turn));
        Ok(self)
    }

    /// Find the latest complete worker at or before `requested`. Zero
    /// denotes the unchanged parent, which can be selected by rewind only.
    pub fn latest_retained_at_or_before(&self, requested: usize) -> Result<usize> {
        self.check_active()?;
        Ok(self
            .cuts_through(requested)
            .last()
            .map_or(0, |cut| cut.turn.get()))
    }

    fn cuts_through(&self, turns: usize) -> &[Cut] {
        if turns >= self.turns() {
            return &self.cuts;
        }
        let end = self.cuts.partition_point(|cut| cut.turn.get() <= turns);
        &self.cuts[..end]
    }

    // Queries must not consume a public output checkpoint.
    fn check_active(&self) -> Result<()> {
        if self.control.cancellation_requested() {
            return Err(crate::GenerationCancelled {
                boundary: GenerationBoundary::BeforeAcceptedPrefixCommit,
            }
            .into());
        }
        Ok(())
    }

    /// Inspect any provisional output on this path, including output-only
    /// turns. Publication records stay private until the attempt commits.
    pub fn inspect(&self, turn: NonZeroUsize, output: &str) -> Result<ProvisionalTensor<'_>> {
        self.check_active()?;
        let staged = self
            .outputs
            .get(turn.get() - 1)
            .with_context(|| format!(
                "cannot inspect {output:?} at turn {turn} after {} completed turns, advance the workflow first or choose an existing output on this path",
                self.turns()
            ))?;
        let value = staged.aggregate(output).with_context(|| {
            format!("turn {turn} has no aggregate output {output:?}, choose a materialized tensor")
        })?;
        Ok(ProvisionalTensor {
            shape: value.shape(),
            dtype: value.dtype(),
            bytes: value.as_raw_bytes()?,
        })
    }

    /// Run a complete tensor turn on a private fork. This consumes the
    /// attempt so a later failure cannot accidentally publish an earlier cut.
    pub fn advance(self, program: &mut ManagedWorkflow, inputs: PipelineTensors) -> Result<Self> {
        self.advance_inner(program, inputs, None)
    }

    /// Advance the latest private worker in place instead of forking it.
    /// Its prior output stays in the accepted stream but its old state
    /// cannot be selected. Earlier retained workers remain available.
    /// After a move, pass the destination program.
    pub fn advance_replacing_tip(
        mut self,
        program: &mut ManagedWorkflow,
        inputs: PipelineTensors,
    ) -> Result<Self> {
        self.prepare_turn()?;
        let last = self.cuts.pop().context(
            "no private workflow turn to replace, start with advance or an explicit transfer",
        )?;
        self.run_private(program, inputs, last.state, last.crossed_owner)
    }

    /// Run the first turn of a different program using only shared committed
    /// payloads. [ManagedWorkflow::plan_handoff] defines the contracts the
    /// caller must verify. Both programs must allow branching. The destination
    /// starts its own turn count and output cursors. Publishing a prefix that
    /// includes the move retires the source's execution and replay rights.
    /// Use [Self::advance_migrated] to allow copies across owners or scopes.
    pub fn advance_handoff(
        self,
        destination: &mut ManagedWorkflow,
        inputs: PipelineTensors,
    ) -> Result<Self> {
        self.advance_inner(destination, inputs, Some(Transfer::Handoff))
    }

    /// Like [Self::advance_handoff], with the explicit Host copy budget and
    /// lossless owner migration of [ManagedWorkflow::plan_migration]. The
    /// caller still vouches for the semantics of the two different programs.
    pub fn advance_migrated(
        self,
        destination: &mut ManagedWorkflow,
        inputs: PipelineTensors,
        max_host_bytes: u64,
    ) -> Result<Self> {
        self.advance_inner(destination, inputs, Some(Transfer::Migrate(max_host_bytes)))
    }

    /// Resume on another load of the same package and execute its first
    /// turn privately. [ManagedWorkflow::plan_resume] defines identity,
    /// authorization and the copy budget for this move. No files are written.
    ///
    /// Publishing a prefix containing the move transfers execution rights
    /// and starts a fresh lineage. A discarded suffix grants no rights.
    /// Failure drops the entire attempt. Retry explicitly from the parent.
    pub fn advance_resumed(
        self,
        destination: &mut ManagedWorkflow,
        inputs: PipelineTensors,
        max_host_bytes: u64,
    ) -> Result<Self> {
        self.advance_inner(destination, inputs, Some(Transfer::Resume(max_host_bytes)))
    }

    fn advance_inner(
        self,
        program: &mut ManagedWorkflow,
        inputs: PipelineTensors,
        transfer: Option<Transfer>,
    ) -> Result<Self> {
        self.advance_checked(program, inputs, transfer, |_| Ok(()))
    }

    pub(super) fn advance_checked(
        mut self,
        program: &mut ManagedWorkflow,
        inputs: PipelineTensors,
        transfer: Option<Transfer>,
        check: impl FnOnce(&WorkflowHandoff<'_>) -> Result<()>,
    ) -> Result<Self> {
        self.prepare_turn()?;
        self.cuts
            .try_reserve(1)
            .context("reserve a retained workflow turn")?;
        let (source, crossed_owner) = match self.cuts.last_mut() {
            Some(last) => (&mut last.state, last.crossed_owner),
            None => (&mut *self.parent, false),
        };
        let state = match transfer {
            Some(mode) => {
                // Even the first private turn can be inspected and discarded.
                // An immediate move into a non-branchable program is weaker.
                program.graphs.policy.require_branch()?;
                let plan = program.plan_transfer(source, mode)?;
                ensure!(
                    !matches!(mode, Transfer::Handoff) || plan.host_copy_bytes() == 0,
                    "handoff requires {} Host payload bytes, share the allocation scope or use advance_migrated with an explicit budget",
                    plan.host_copy_bytes()
                );
                check(&plan)?;
                plan.stage()?.1
            }
            None => program.fork(source)?,
        };
        self.run_private(program, inputs, state, crossed_owner || transfer.is_some())
    }

    fn prepare_turn(&mut self) -> Result<()> {
        ensure!(
            self.turns() < self.limit.get(),
            "managed workflow reached its limit of {} turns, shorten the attempt or increase the limit",
            self.limit
        );
        self.control.check(GenerationBoundary::BeforeWorkflowNode)?;
        self.outputs
            .try_reserve(1)
            .context("reserve provisional workflow outputs")
    }

    fn run_private(
        mut self,
        program: &mut ManagedWorkflow,
        inputs: PipelineTensors,
        mut state: ManagedWorkflowState,
        crossed_owner: bool,
    ) -> Result<Self> {
        // An inner commit belongs only to the private worker. It observes
        // cancellation but cannot consume the outer publication authority.
        let outer = self.control.clone();
        let local =
            GenerationControl::from_cancellation_probe(move || outer.cancellation_requested());
        let request = tensor_request(inputs).with_generation_control(local);
        let outputs = program.run(&mut state, request)?;
        self.outputs.push(outputs);
        self.cuts.push(Cut {
            turn: NonZeroUsize::new(self.turns()).expect("just added an output"),
            state,
            crossed_owner,
        });
        Ok(self)
    }

    /// Discard a suffix before taking a different path. Zero returns to the
    /// parent. The next ordinary advance must use the retained worker's
    /// program. No participant is sliced or inferred from a token count.
    pub fn rewind(mut self, turns: usize) -> Result<Self> {
        let retained = self.cuts_through(turns);
        ensure!(
            turns == 0 || retained.last().is_some_and(|cut| cut.turn.get() == turns),
            "cannot rewind to turn {turns} after {} turns, choose a position from retained_turns() or zero for the parent",
            self.turns()
        );
        self.cuts.truncate(retained.len());
        self.outputs.truncate(turns);
        Ok(self)
    }

    /// Publish exactly the requested prefix and return its outputs in order.
    /// For zero accepted turns drop this attempt, or rewind to zero and run
    /// the caller's decision turn before publishing.
    pub fn publish(self, turn: NonZeroUsize) -> Result<Vec<PipelineOutputs>> {
        let mut selected = self.rewind(turn.get())?;
        let last = selected.cuts.pop().expect("checked nonempty prefix");
        drop(selected.cuts);
        selected
            .control
            .check(GenerationBoundary::BeforeAcceptedPrefixCommit)?;
        selected.control.require_commit()?;
        let old = if last.crossed_owner {
            // As in immediate installation, retire old replay and promotion
            // rights only when the move actually wins publication.
            std::mem::replace(selected.parent, last.state)
        } else {
            selected.parent.replace_committed(last.state)
        };
        selected.control.finish_commit();
        drop(old);
        Ok(selected.outputs)
    }
}
