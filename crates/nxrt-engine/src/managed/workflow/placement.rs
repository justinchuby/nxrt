//! Optional placement over admitted programs. Keep the incumbent and the
//! winning destination borrowed until the first forward has committed.
use super::*;
use crate::{GenerationControl, PipelineTensors};

/// A comparison at one committed cut. K is a caller label, never a resource
/// identifier. Dropping the comparison releases the borrows without moving
/// anything. The caller supplies estimates for the same workload throughout.
#[must_use]
pub struct WorkflowPlacement<'a, K> {
    current: &'a mut ManagedWorkflow,
    state: &'a mut ManagedWorkflowState,
    budget: SwitchBudget,
    best: Option<(K, &'a mut ManagedWorkflow, QuotedTransfer)>,
}

impl ManagedWorkflow {
    /// Consider other executions of this package program for the next tensor
    /// turn. No profiling, allocation of destination state or graph execution
    /// is performed during comparison. The caller authorizes each candidate
    /// for this deployment and isolation domain as in [Self::plan_resume].
    pub fn placement<'a, K>(
        &'a mut self,
        state: &'a mut ManagedWorkflowState,
        budget: SwitchBudget,
    ) -> Result<WorkflowPlacement<'a, K>> {
        self.check(state)?;
        Ok(WorkflowPlacement {
            current: self,
            state,
            budget,
            best: None,
        })
    }
}

impl<'a, K> WorkflowPlacement<'a, K> {
    /// Price the real copy and staging requirements of one exact resume.
    /// An incompatible candidate returns an error without displacing the
    /// best offer. Equal net savings prefer the earlier offer.
    pub fn consider(
        &mut self,
        key: K,
        destination: &'a mut ManagedWorkflow,
        estimate: SwitchEstimate,
    ) -> Result<SwitchQuote> {
        let plan = destination.plan_resume(self.state, u64::MAX)?;
        let quote = plan
            .slot_plan
            .quote(self.budget, estimate, plan.host_footprint()?);
        if quote.eligible
            && self
                .best
                .as_ref()
                .is_none_or(|(_, _, best)| quote.savings_ns > best.quote.savings_ns)
        {
            let offer = plan.slot_plan.bind_quote(quote);
            drop(plan);
            self.best = Some((key, destination, offer));
        }
        Ok(quote)
    }

    /// None keeps the incumbent. This is a forecast, never an allocation grant.
    pub fn selected(&self) -> Option<(&K, SwitchQuote)> {
        self.best.as_ref().map(|(key, _, offer)| (key, offer.quote))
    }

    /// Return the selected label only after committing its first turn.
    /// Recheck routes, copy, destination and scratch bounds before moving.
    /// A failed move leaves the incumbent in charge without trying another program.
    pub fn run(
        self,
        inputs: PipelineTensors,
        control: GenerationControl,
    ) -> Result<(Option<K>, PipelineOutputs)> {
        let Some((key, destination, offer)) = self.best else {
            let request = tensor_request(inputs).with_generation_control(control);
            return Ok((None, self.current.run(self.state, request)?));
        };
        let one = NonZeroUsize::MIN;
        let mut outputs = self
            .current
            .attempt(self.state, one, control)?
            .advance_checked(
                destination,
                inputs,
                Some(Transfer::Resume(offer.quote.copy_bytes)),
                |plan| plan.slot_plan.check_quote(offer),
            )?
            .publish(one)?;
        Ok((Some(key), outputs.pop().expect("one accepted turn")))
    }
}
