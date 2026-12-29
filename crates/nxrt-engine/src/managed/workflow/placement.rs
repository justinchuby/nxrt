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
    workload: SwitchWorkload<'a>,
    best: Option<(K, &'a mut ManagedWorkflow, QuotedTransfer)>,
}

impl ManagedWorkflow {
    /// Consider other executions of this package program for the next tensor
    /// turn. No profiling, allocation of destination state or graph execution
    /// is performed during comparison. The caller authorizes each candidate
    /// for this deployment and isolation domain as in [Self::plan_resume].
    /// Pass [SwitchWorkload] to include one direct append per selected KV
    /// slot. Otherwise the execution estimate must cover every write.
    pub fn placement<'a, K>(
        &'a mut self,
        state: &'a mut ManagedWorkflowState,
        workload: impl Into<SwitchWorkload<'a>>,
    ) -> Result<WorkflowPlacement<'a, K>> {
        self.check(state)?;
        Ok(WorkflowPlacement {
            current: self,
            state,
            workload: workload.into(),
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
        let (quote, appends) = plan.slot_plan.quote(
            &plan.state.slots,
            self.workload,
            estimate,
            plan.host_footprint()?,
        )?;
        if quote.eligible
            && self
                .best
                .as_ref()
                .is_none_or(|(_, _, best)| quote.savings_ns > best.quote.savings_ns)
        {
            let offer = plan.slot_plan.bind_quote(quote, appends);
            drop(plan);
            self.best = Some((key, destination, offer));
        }
        Ok(quote)
    }

    /// None keeps the incumbent. This is a forecast, never an allocation grant.
    pub fn selected(&self) -> Option<(&K, SwitchQuote)> {
        self.best.as_ref().map(|(key, _, offer)| (key, offer.quote))
    }

    /// Inspect the winning offer's next KV writes. Empty for the incumbent.
    pub fn kv_appends(
        &self,
    ) -> impl Iterator<Item = (&str, NonZeroUsize, nxrt_session::state::KvAppendFootprint)> {
        self.best
            .iter()
            .flat_map(|(_, _, offer)| offer.kv_appends())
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
                |plan| plan.slot_plan.check_quote(offer, &plan.state.slots),
            )?
            .publish(one)?;
        Ok((Some(key), outputs.pop().expect("one accepted turn")))
    }
}
