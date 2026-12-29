//! Bounded recovery at whole workflow turns. Keep the committed worker
//! untouched until all participants have reached the same chosen boundary.

use super::*;
use crate::{GenerationBoundary, GenerationControl, PipelineTensors};

struct Turn {
    state: ManagedWorkflowState,
    outputs: PipelineOutputs,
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
/// The original is boundary zero. Each successful private turn adds one
/// boundary. Dropping the attempt or failing a transition publishes nothing.
/// The program itself remains available for unrelated requests between turns.
#[must_use = "publish a retained boundary or drop the attempt to abort"]
pub struct WorkflowAttempt<'a> {
    parent: &'a mut ManagedWorkflowState,
    turns: Vec<Turn>,
    limit: NonZeroUsize,
    control: GenerationControl,
}

impl ManagedWorkflow {
    /// Admit at most `limit` retained turns in addition to the parent. This
    /// path uses complete forks, so a group denying branch access declines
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
            turns: Vec::new(),
            limit,
            control,
        })
    }
}

impl WorkflowAttempt<'_> {
    /// Number of private turns retained on the current branch.
    pub fn turns(&self) -> usize {
        self.turns.len()
    }

    /// Inspect provisional tensors for a decision. Publication records stay
    /// private until the whole attempt wins the cancellation race.
    pub fn inspect(&self, turn: NonZeroUsize, output: &str) -> Result<ProvisionalTensor<'_>> {
        // Inspection cannot consume a public output checkpoint.
        if self.control.cancellation_requested() {
            return Err(crate::GenerationCancelled {
                boundary: GenerationBoundary::BeforeAcceptedPrefixCommit,
            }
            .into());
        }
        let staged = self
            .turns
            .get(turn.get() - 1)
            .with_context(|| format!("turn {turn} is not retained, choose 1..={}", self.turns()))?;
        let value = staged.outputs.aggregate(output).with_context(|| {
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
        ensure!(
            self.turns() < self.limit.get(),
            "managed workflow reached its {} retained turns, shorten the attempt or increase the limit",
            self.limit
        );
        self.control.check(GenerationBoundary::BeforeWorkflowNode)?;
        self.turns
            .try_reserve(1)
            .context("reserve a retained workflow turn")?;
        let (source, crossed_owner) = match self.turns.last_mut() {
            Some(last) => (&mut last.state, last.crossed_owner),
            None => (&mut *self.parent, false),
        };
        let mut state = match transfer {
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
        // An inner commit belongs only to the private worker. It observes
        // cancellation but cannot consume the outer publication authority.
        let outer = self.control.clone();
        let local =
            GenerationControl::from_cancellation_probe(move || outer.cancellation_requested());
        let request = tensor_request(inputs).with_generation_control(local);
        let outputs = program.run(&mut state, request)?;
        self.turns.push(Turn {
            state,
            outputs,
            crossed_owner: crossed_owner || transfer.is_some(),
        });
        Ok(self)
    }

    /// Discard a suffix before taking a different path. Zero returns to the
    /// parent. The next ordinary advance must use the retained worker's
    /// program. No participant is sliced or inferred from a token count.
    pub fn rewind(mut self, turns: usize) -> Result<Self> {
        ensure!(
            turns <= self.turns(),
            "cannot rewind to turn {turns}, retained range is 0..={}",
            self.turns()
        );
        self.turns.truncate(turns);
        Ok(self)
    }

    /// Publish exactly the requested prefix and return its outputs in order.
    /// For zero accepted turns drop this attempt, or rewind to zero and run
    /// the caller's decision turn before publishing.
    pub fn publish(self, turn: NonZeroUsize) -> Result<Vec<PipelineOutputs>> {
        let mut selected = self.rewind(turn.get())?;
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(turn.get())
            .context("reserve accepted workflow outputs")?;
        let last = selected.turns.pop().expect("checked nonempty prefix");
        outputs.extend(selected.turns.into_iter().map(|t| t.outputs));
        outputs.push(last.outputs);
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
        Ok(outputs)
    }
}
