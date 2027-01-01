use super::*;

impl WorkflowRuntime {
    // A retained pass can outlive a session and can be inspected after
    // other turns have run. Only its own final bindings describe that cut.
    pub(super) fn retained_binding(&self, cell: &str) -> anyhow::Result<&str> {
        use nxrt_metadata::state_plan::StateFinalWriter;
        let Some(StateFinalWriter::Writer(writer)) = self
            .resolved_state_plan()
            .cell(cell)
            .and_then(|state| state.final_writer.as_ref())
        else {
            anyhow::bail!(
                "state cell '{cell}' has no unique final tensor writer, declare a writer or an explicit loop or branch result"
            );
        };
        Ok(&writer.binding)
    }

    pub(super) fn retained_state_value<'a>(
        &self,
        run: &'a PipelineTensors,
        cell: &str,
    ) -> anyhow::Result<&'a Value> {
        let binding = self.retained_binding(cell)?;
        run.get(binding)
            .with_context(|| missing_retained_value(cell, binding))
    }

    /// Move the declared rollback cells out of one completed pass.
    /// The state plan resolves both target and proposer writes.
    pub fn speculative_rollback_state(
        &self,
        pass: RetainedWorkflowPass,
    ) -> anyhow::Result<PipelineTensors> {
        pass.ensure_owner(self)?;
        let contract = self
            .plan
            .speculative
            .as_ref()
            .context("package declares no speculative contract")?;
        let mut tensors = pass.into_tensors();
        let mut state = PipelineTensors::with_capacity(contract.rollback_state.len());
        let mut owners = std::collections::HashMap::<&str, &str>::new();
        for cell in &contract.rollback_state {
            let binding = self.retained_binding(cell)?;
            // Only a binding shared by two logical cells needs an alias or copy.
            let value = if let Some(owner) = owners.get(binding) {
                clone_value(&state[*owner])?
            } else {
                owners.insert(binding, cell);
                tensors
                    .remove(binding)
                    .with_context(|| missing_retained_value(cell, binding))?
            };
            state.insert(cell.clone(), value);
        }
        Ok(state)
    }

    pub(super) fn dense_history(&self) -> anyhow::Result<(&SpeculativeContract, &[usize])> {
        let contract = self
            .plan
            .speculative
            .as_ref()
            .context("package declares no speculative contract")?;
        let plan = self.resolved_state_plan();
        // The contract and state plan share one immutable owner. Resolve
        // the ordered axes once, lazily, even across workflow workers.
        let axes = self
            .plan
            .dense_prefix_axes
            .get_or_init(|| dense_prefix_axes(plan, contract))
            .as_ref()
            .map_err(|err| anyhow::anyhow!("{err:#}"))?;
        Ok((contract, axes))
    }

    /// Select a common dense prefix of complete append histories. Truncation
    /// requires a zero-based retained history. Trimmed windows, ring buffers,
    /// recurrent values and compressed records require other recovery plans.
    /// The caller's bundle remains unchanged on any error.
    pub fn rollback_speculative_state(
        &self,
        state: &mut PipelineTensors,
        length: usize,
    ) -> anyhow::Result<()> {
        let (contract, axes) = self.dense_history()?;
        let plan = self.resolved_state_plan();
        let mut symbols = std::collections::HashMap::new();
        let mut operations = Vec::with_capacity(axes.len());
        let dynamic_symbols = Default::default();
        for (name, &axis) in contract.rollback_state.iter().zip(axes) {
            let cell = plan.cell(name).expect("resolved prefix participant");
            let value = state
                .get(name)
                .with_context(|| format!("rollback_state cell '{name}' has no value to undo"))?;
            super::super::workflow::validate_workflow_value(
                name,
                value,
                &cell.contract,
                &mut symbols,
                &dynamic_symbols,
            )?;
            let extent = value
                .shape()
                .get(axis)
                .and_then(|&n| usize::try_from(n).ok())
                .with_context(|| {
                    format!("rollback_state cell '{name}' has no valid extent on axis {axis}")
                })?;
            anyhow::ensure!(
                length <= extent,
                "rollback_state cell '{name}' holds {extent} positions, cannot recover prefix {length}"
            );
            operations.push((name, axis, extent));
        }
        // Prepare privately where each value lives. No host staging and no
        // writes to the caller's map until every provider has succeeded.
        let mut staged = Vec::with_capacity(operations.len());
        for (name, axis, extent) in operations {
            if length == extent {
                continue;
            }
            let value = &state[name];
            let prefix = super::super::device_ops::tensor_ops_for(value)?
                .truncate_axis(value, axis, length)
                .with_context(|| format!("failed to roll back state cell '{name}'"))?;
            staged.push((name, prefix));
        }
        for (name, prefix) in staged {
            *state.get_mut(name).expect("validated input") = prefix;
        }
        Ok(())
    }

    /// Bring `value` into `ops`' residency, counting anything it brings back.
    ///
    /// Adoption is the seam's one sanctioned crossing, so this is the one place
    /// besides an argmax read-back where a device byte can reach the host — and
    /// therefore the one place besides [`Self::argmax_token`] that has to say
    /// so. A value already in the right residency is aliased and counts
    /// nothing.
    pub(super) fn adopt_into(
        &self,
        ops: &dyn super::super::device_ops::ResidentTensorOps,
        value: &Value,
    ) -> anyhow::Result<Value> {
        let source = super::super::device_ops::residency_of(value)?;
        if source != ops.residency() && ops.residency() == super::super::device_ops::Residency::Host
        {
            let bytes = (value.numel() * value.dtype().byte_size()) as u64;
            self.worker.counters.device_readback_bytes.set(
                self.worker
                    .counters
                    .device_readback_bytes
                    .get()
                    .saturating_add(bytes),
            );
        }
        ops.adopt(value)
    }
}
