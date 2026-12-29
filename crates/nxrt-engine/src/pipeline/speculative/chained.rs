//! Suffix-only execution for a single dense, invocation-scoped chain.
//! Publication and the target's token selection policy stay with the caller.

use std::rc::Rc;

use anyhow::{Context as _, Result, ensure};
use nxrt_metadata::{RuntimeInputRole, SemanticInputRole, WorkflowInputSource, WorkflowStateScope};
use nxrt_model_io::Value;

use super::super::OutputVisibility;
use super::{
    ChainedProposal, ChainedProposalOptions, PipelineTensors, ProposalAcceptance,
    RetainedWorkflowPass, WorkflowRuntime,
};
use crate::{GeneratePrompt, PipelineGenerateRequest};

/// The next target distribution to consult. A selector reads the final
/// prefix logits once, then only rows on the accepted path.
#[derive(Clone, Copy)]
pub enum ChainedPrediction<'a> {
    /// Select the guaranteed first token from the last prefix output.
    Prefix(&'a RetainedWorkflowPass),
    /// Select the token following input `row` (zero-based within the block).
    Verified {
        pass: &'a RetainedWorkflowPass,
        row: usize,
    },
}

/// A complete prefix ready for the next prediction. The selection state
/// precedes the draw from this pass. Borrow it to retry or branch on the
/// original worker without prefill or a second copy of the history.
pub struct ChainedPrefix<S> {
    pass: RetainedWorkflowPass,
    selection: Rc<S>,
    position: usize,
    seed_token: i64,
}

impl<S> ChainedPrefix<S> {
    /// Read the exact retained bindings, including the final prefix logits.
    pub fn pass(&self) -> &RetainedWorkflowPass {
        &self.pass
    }

    pub fn selection_state(&self) -> &S {
        &self.selection
    }

    pub fn materialized_len(&self) -> usize {
        self.position
    }
}

/// A private checkpoint after selection. The pending target token travels
/// with the exact history it follows. Each resume returns an independent
/// prefix. Drop the checkpoint when retries are no longer needed.
pub struct VerifiedChainedBlock<S> {
    selection: Rc<S>,
    origin: Rc<()>,
    history: PipelineTensors,
    position: usize,
    proposal: ChainedProposal,
    decision: ProposalAcceptance,
}

impl<S> VerifiedChainedBlock<S> {
    /// Private policy snapshot after all committed predictions, including
    /// the pending one. Discard the block to abandon this snapshot.
    pub fn selection_state(&self) -> &S {
        &self.selection
    }

    pub fn proposal(&self) -> &ChainedProposal {
        &self.proposal
    }

    pub fn decision(&self) -> &ProposalAcceptance {
        &self.decision
    }

    /// Absolute position of the next input, excluding the pending token.
    pub fn materialized_len(&self) -> usize {
        self.position
    }
}

impl WorkflowRuntime {
    // Only a complete set of directly seeded, dense append histories can
    // round-trip through a fresh invocation. Session owners and opaque
    // stores have their own publication and recovery mechanisms.
    fn resolve_chained_prompt(&self) -> Result<String> {
        let (contract, _) = self.dense_history()?;
        let plan = self.resolved_state_plan();
        let workflow = &self.plan.workflow;
        ensure!(
            !contract.rollback_state.is_empty()
                && plan.opaque_slots().groups().is_empty()
                && workflow.effects.is_empty()
                && self.plan.adapter_service.is_none(),
            "suffix verification needs dense invocation histories without opaque slots, effects or adapters, use managed recovery for this workflow"
        );
        for (name, cell) in plan.cells() {
            ensure!(
                cell.lifecycle.scope == WorkflowStateScope::Invocation
                    && (!cell.transaction.required || contract.rollback_state.contains(name)),
                "state '{name}' cannot be carried by this block, include every semantic invocation cell in rollback_state or use its managed owner"
            );
        }
        for component in [&contract.target, &contract.proposer] {
            ensure!(
                super::super::execution_admission::invocation_count(&workflow.steps, component)
                    == 1,
                "ambiguous chained binding for '{component}', use a single invocation per target and proposer"
            );
        }
        let bindings = super::component_invocation(&workflow.steps, &contract.target)
            .context("chained target needs a direct invocation for suffix execution")?
            .0;
        let mut prompts = workflow.inputs.iter().filter(|(name, input)| {
            matches!(
                input.role,
                SemanticInputRole::Runtime {
                    role: RuntimeInputRole::PromptTokens,
                    ..
                }
            ) && bindings.values().any(|source| source == *name)
        });
        let (prompt, _) = prompts.next().context(
            "chained verification needs a target input directly bound to a runtime prompt_tokens workflow input"
        )?;
        ensure!(
            prompts.next().is_none(),
            "ambiguous chained target tokens, bind exactly one prompt_tokens workflow input"
        );
        let mut occupied = std::collections::HashSet::from([prompt.as_str()]);
        for name in &contract.rollback_state {
            let cell = plan.cell(name).expect("dense history participant");
            let seed = &cell.source.binding;
            ensure!(
                occupied.insert(seed.as_str())
                    && cell.readers.iter().any(|reader| matches!(reader,
                        nxrt_metadata::state_plan::StateReader::ComponentPort {component,binding,..}
                            if component == &contract.target && binding == seed))
                    && cell.writers.len() == 1
                    && cell.writers[0].component.as_ref() == Some(&contract.target),
                "state '{name}' must carry one append from target '{}' with a distinct direct input '{seed}', use exact recovery for transformed histories",
                contract.target
            );
        }
        Ok(prompt.clone())
    }

    fn chained_prompt(&self) -> Result<&str> {
        self.plan
            .chained_prompt
            .get_or_init(|| self.resolve_chained_prompt())
            .as_ref()
            .map(String::as_str)
            .map_err(|err| anyhow::anyhow!("{err:#}"))
    }

    fn check_chained_request(&self, request: &PipelineGenerateRequest) -> Result<&str> {
        let prompt = self.chained_prompt()?;
        ensure!(
            request.session_id.is_none()
                && request.component_overrides.is_empty()
                && matches!(&request.request.prompt, GeneratePrompt::TokenIds(ids) if ids.is_empty()),
            "chained suffixes own their token and history inputs, use an anonymous request with empty TokenIds and no component overrides"
        );
        let (contract, _) = self.dense_history()?;
        let seeds = contract.rollback_state.iter().map(|cell| {
            self.resolved_state_plan()
                .cell(cell)
                .expect("resolved rollback member")
                .source
                .binding
                .as_str()
        });
        for name in std::iter::once(prompt).chain(seeds) {
            let declaration = self.plan.workflow.inputs.get(name).with_context(|| {
                format!("chained input '{name}' must be a direct workflow input")
            })?;
            let occupied = match &declaration.source {
                WorkflowInputSource::Application { name } => request.inputs.contains_key(name),
                WorkflowInputSource::Request => false,
                _ => anyhow::bail!(
                    "chained input '{name}' must accept request or application tensors"
                ),
            };
            ensure!(
                !occupied && !request.inputs.contains_key(name),
                "chained input '{name}' is already supplied, omit both the input and its application alias"
            );
        }
        Ok(prompt)
    }

    fn bind_chained_suffix<'a>(
        &self,
        prompt: &str,
        request: &mut PipelineGenerateRequest,
        history: impl Fn(&str) -> Result<&'a Value>,
        tokens: &[i64],
    ) -> Result<()> {
        request.inputs.insert(
            prompt.to_owned(),
            Value::from_slice_i64(tokens, &[1, i64::try_from(tokens.len())?])?,
        );
        for cell in &self.dense_history()?.0.rollback_state {
            let seed = &self
                .resolved_state_plan()
                .cell(cell)
                .expect("resolved rollback member")
                .source
                .binding;
            let value = history(cell)?
                .try_alias_clone()
                .with_context(|| format!("chained history '{cell}' lost its backing owner"))??;
            request.inputs.insert(seed.clone(), value);
        }
        Ok(())
    }

    // Compare each live extent independently. Different layers need not
    // use the same symbolic dimension or even the same physical axis.
    fn chained_position(&self, pass: &RetainedWorkflowPass) -> Result<usize> {
        pass.ensure_owner(self)?;
        ensure!(
            pass.standalone,
            "run the chained prefix without a named session or component overrides"
        );
        let (contract, axes) = self.dense_history()?;
        let mut position = None;
        for (name, &axis) in contract.rollback_state.iter().zip(axes) {
            let value = self.retained_state_value(&pass.tensors, name)?;
            let extent = value
                .shape()
                .get(axis)
                .and_then(|&n| usize::try_from(n).ok())
                .with_context(|| {
                    format!("invalid chained history '{name}', check its sequence axis {axis}")
                })?;
            ensure!(
                position.is_none_or(|n| n == extent),
                "chained history '{name}' has {extent} positions, supply a prefix with one common materialized length"
            );
            position = Some(extent);
        }
        position.context("suffix verification needs at least one append history in rollback_state")
    }

    pub(crate) fn chained_prefix<S>(
        &self,
        mut pass: RetainedWorkflowPass,
        selection: Rc<S>,
    ) -> Result<ChainedPrefix<S>> {
        let position = self.chained_position(&pass)?;
        let prompt = self.chained_prompt()?;
        let ids = pass
            .tensors
            .get(prompt)
            .context("retained prefix lacks its prompt_tokens input")?;
        ensure!(
            matches!(ids.shape(), [1, n] if *n > 0)
                && ids.dtype() == nxrt_model_io::DataType::Int64,
            "chained suffixes require one nonempty Int64 token row, got {:?} {:?}",
            ids.dtype(),
            ids.shape()
        );
        let last = ids
            .as_raw_bytes()
            .context("keep chained prompt token IDs host-readable")?
            .last_chunk::<8>()
            .context("empty prompt_tokens backing")?;
        let seed_token = i64::from_le_bytes(*last);
        for name in &self.dense_history()?.0.rollback_state {
            pin_history(&mut pass.tensors, self.retained_binding(name)?)?;
        }
        Ok(ChainedPrefix {
            pass,
            selection,
            position,
            seed_token,
        })
    }

    pub(crate) fn verify_chained_block<S: Clone>(
        &mut self,
        prefix: &ChainedPrefix<S>,
        width: usize,
        mut request: PipelineGenerateRequest,
        select: impl Fn(&mut S, ChainedPrediction<'_>) -> Result<i64>,
    ) -> Result<VerifiedChainedBlock<S>> {
        prefix.pass.ensure_owner(self)?;
        Self::check_chained_width(self.dense_history()?.0, width)?;
        let position = prefix.position;
        let prompt = self.check_chained_request(&request)?;
        let mut selection = prefix.selection_state().clone();
        let mut predict = |input: ChainedPrediction<'_>| -> Result<i64> {
            let id = select(&mut selection, input)?;
            ensure!(
                id >= 0,
                "selector returned negative token ID {id}, return a vocabulary index"
            );
            Ok(id)
        };
        let proposal = self.propose_chained(
            &prefix.pass,
            ChainedProposalOptions {
                seed_token: prefix.seed_token,
                guaranteed_token: predict(ChainedPrediction::Prefix(&prefix.pass))?,
                width,
            },
        )?;
        self.bind_chained_suffix(
            prompt,
            &mut request,
            |name| self.retained_state_value(&prefix.pass.tensors, name),
            &proposal.tokens,
        )?;
        let verified = self.run_workflow_retained(request, OutputVisibility::Private)?;
        ensure!(
            position.checked_add(proposal.tokens.len()) == Some(self.chained_position(&verified)?),
            "verification did not append exactly the proposal width, check the target's history bindings"
        );
        let decision = ProposalAcceptance::select(&proposal, |row| {
            predict(ChainedPrediction::Verified {
                pass: &verified,
                row,
            })
        })?;
        let mut history = self.speculative_rollback_state(verified)?;
        let position = position + decision.materialized().len();
        self.rollback_speculative_state(&mut history, position)?;
        for name in &self.dense_history()?.0.rollback_state {
            pin_history(&mut history, name)?;
        }
        Ok(VerifiedChainedBlock {
            selection: Rc::new(selection),
            origin: self.worker.publication_origin.clone(),
            history,
            position,
            proposal,
            decision,
        })
    }

    pub(crate) fn resume_chained_block<S>(
        &mut self,
        block: &VerifiedChainedBlock<S>,
        mut request: PipelineGenerateRequest,
    ) -> Result<ChainedPrefix<S>> {
        ensure!(
            Rc::ptr_eq(&self.worker.publication_origin, &block.origin),
            "verified block belongs to a different workflow worker, resume on the original engine"
        );
        let prompt = self.check_chained_request(&request)?;
        self.bind_chained_suffix(
            prompt,
            &mut request,
            |name| block.history.get(name).context("missing verified history"),
            &[block.decision.pending_token()],
        )?;
        let pass = self.run_workflow_retained(request, OutputVisibility::Private)?;
        let prefix = self.chained_prefix(pass, Rc::clone(&block.selection))?;
        ensure!(
            block.position.checked_add(1) == Some(prefix.position),
            "resume did not append exactly one pending token, check the target's history bindings"
        );
        Ok(prefix)
    }
}

// Called on a private map before exposing the checkpoint. Preserve view
// offsets and device owners. Convert inline host storage to a shared owner
// once so every subsequent attempt can borrow its window without copying.
fn pin_history(values: &mut PipelineTensors, name: &str) -> Result<()> {
    let value = values
        .get(name)
        .with_context(|| format!("missing history '{name}'"))?;
    // A view over borrowed external storage cannot extend its lifetime.
    let mut root = value;
    while let Some(owner) = root.alias_owner() {
        root = owner;
    }
    if root.placement().is_some() {
        root.try_alias_clone().with_context(|| {
            format!("external history '{name}' needs an owning provider allocation for retries")
        })??;
        return Ok(());
    }
    if value.alias_owner().is_some() {
        return Ok(());
    }
    let (key, value) = values.remove_entry(name).expect("checked history");
    let shape = value.shape().to_vec();
    values.insert(key, Value::into_alias_with_shape(value, &shape)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::device_ops::tensor_ops_for;
    use nxrt_model_io::{DataType, MemoryPlacement};

    #[test]
    fn retry_pins_preserve_nonzero_history_offsets() -> Result<()> {
        let owner = Value::from_slice_i64(&[10, 20, 30, 40], &[4])?;
        let owner = Value::into_alias_with_shape(owner, &[4])?;
        let address = owner.data_ptr_addr()? + std::mem::size_of::<i64>();
        let window = tensor_ops_for(&owner)?.slice_axis(&owner, 0, 1, 2)?;
        drop(owner);
        let mut values = PipelineTensors::from([("window".into(), window)]);
        pin_history(&mut values, "window")?;
        let retry = values["window"].try_alias_clone().unwrap()?;
        drop(values);
        assert_eq!(retry.data_ptr_addr()?, address);
        assert_eq!(retry.to_vec_i64()?, [20, 30]);
        Ok(())
    }

    #[test]
    fn retry_pins_reject_views_over_unowned_storage() -> Result<()> {
        let mut buffer = [1i64, 2];
        // SAFETY: the aligned CPU array outlives the view and its source.
        // No other code accesses the array while the view is live.
        let borrowed = unsafe {
            Value::from_external_memory(
                buffer.as_mut_ptr().cast(),
                std::mem::size_of_val(&buffer),
                &[2],
                DataType::Int64,
                &MemoryPlacement::cpu(),
            )?
        };
        let source = Value::into_alias_with_shape(borrowed, &[2])?;
        let view = tensor_ops_for(&source)?.last_along_axis(&source, 0)?;
        let mut values = PipelineTensors::from([("window".into(), view)]);
        let error = pin_history(&mut values, "window").unwrap_err();
        assert!(
            error.to_string().contains("owning provider allocation"),
            "{error:#}"
        );
        Ok(())
    }
}
