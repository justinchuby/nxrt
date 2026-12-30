//! Workers for caller-supplied graph sessions. Each state owns one private
//! interpreter worker. The immutable plan and executable graphs are shared.
mod handoff;
use super::*;

use nxrt_metadata::state_plan::{ResolvedStateCell, ResolvedStatePlan};

fn carries(plan: &ResolvedStatePlan) -> impl Iterator<Item = (&str, &ResolvedStateCell)> {
    plan.session_cells()
        .filter(|(_, cell)| cell.transaction.required)
}

pub(crate) struct ManagedPlan {
    plan: Arc<runtime_state::WorkflowPlan>,
    scope: crate::ProcessorAllocationScope,
    assets: Arc<nxrt_model_io::PipelineAssets>,
}

impl ManagedPlan {
    pub(crate) fn assets(&self) -> &nxrt_model_io::PipelineAssets {
        &self.assets
    }
    pub(crate) fn new(
        workflow: WorkflowSpec,
        compiled: nxrt_metadata::lowering::CompiledWorkflow,
        scope: crate::ProcessorAllocationScope,
        assets: Option<Arc<nxrt_model_io::PipelineAssets>>,
    ) -> Self {
        let plan = WorkflowRuntime::hosted_plan(
            assets
                .as_ref()
                .map(|a| a.directory.root.clone())
                .unwrap_or_default(),
            workflow,
            compiled,
            EngineDecodeBackend::Native,
            MemoryStrategyPlan::unknown(0, None, "caller owns the admitted graph sessions"),
            None,
            WorkflowExecutionAdmission::Admitted,
        );
        let assets = assets.unwrap_or_else(|| {
            let directory = PipelineModelDirectory {
                root: Default::default(),
                metadata_path: None,
                spec: nxrt_metadata::PipelineSpec {
                    workflow: plan.workflow.clone(),
                    additional_workflows: Default::default(),
                },
                adapters: None,
                metadata: None,
                preprocessing: None,
                model_paths: Default::default(),
                tokenizer_assets: nxrt_model_io::PipelineTokenizerAssets {
                    shared: None,
                    per_component: Default::default(),
                },
            };
            Arc::new(nxrt_model_io::PipelineAssets::hosted(
                directory,
                Default::default(),
                None,
            ))
        });
        Self {
            plan,
            scope,
            assets,
        }
    }

    pub(crate) fn worker(&self) -> WorkflowRuntime {
        let models = WorkflowModels::from_assets(self.assets.clone());
        WorkflowRuntime {
            plan: self.plan.clone(),
            worker: runtime_state::WorkerRuntimeState::new(self.scope.clone()),
            backend: runtime_state::WorkerBackend::new(models, None),
        }
    }

    /// After package identity has been proven, price the same values as
    /// capture_committed_maps. An uninitialized cell stays absent on resume.
    pub(crate) fn resume_copy_bytes(
        &self,
        source: &WorkflowRuntime,
        session: &str,
    ) -> anyhow::Result<u64> {
        source.require_session_idle(session)?;
        let values = source.worker.session_state.borrow();
        let outputs = source.worker.session_outputs.borrow();
        let cells = carries(source.resolved_state_plan())
            .filter_map(|(name, _)| values.get_cell(session, name).map(|value| (name, value)));
        let retained = outputs
            .iter()
            .filter(|((owner, _, _), _)| owner == session)
            .filter_map(|((_, name, _), state)| state.payload.as_ref().map(|v| (name.as_str(), v)));
        cells
            .chain(retained)
            .try_fold(0u64, |total, (name, value)| {
                let bytes = value
                    .host_copy_bytes(&self.scope)
                    .with_context(|| format!("cannot resume committed workflow value {name:?}"))?;
                total
                    .checked_add(bytes)
                    .context("resume payload exceeds u64, reduce retained workflow state")
            })
    }

    /// Validate both inventories before allocating any destination storage.
    /// Component names and control flow may differ. Session leases and the
    /// interpretation of each committed tensor must agree across the cut.
    pub(crate) fn check_carries(
        &self,
        source: &WorkflowRuntime,
        session: &str,
    ) -> anyhow::Result<u64> {
        source.require_session_idle(session)?;
        let from = &source.plan.compiled_workflow;
        let to = &self.plan.compiled_workflow;
        let prior = from.state_plan();
        let next = to.state_plan();
        if carries(prior).next().is_none() && carries(next).next().is_none() {
            return Ok(0);
        }
        let old = &source.plan.workflow;
        let new = &self.plan.workflow;
        let values = source.worker.session_state.borrow();
        let mut symbols = HashMap::new();
        let dynamic = workflow::workflow_dynamic_symbols(new);
        let mut checked_groups = HashSet::new();
        let mut bytes = 0u64;
        for (name, cell) in carries(prior) {
            let value = values.get_cell(session, name).with_context(|| format!(
                "source session tensor cell {name:?} has no committed value, run the producer before handoff"
            ))?;
            let target = next.cell(name).with_context(|| {
                format!(
                    "handoff would drop session tensor cell {name:?}, declare it in the destination"
                )
            })?;
            let source_spec = old
                .state
                .get(name)
                .with_context(|| format!("missing source cell declaration {name:?}"))?;
            let target_spec = new
                .state
                .get(name)
                .with_context(|| format!("missing target cell declaration {name:?}"))?;
            let carrier = from.session_state().carrier(name);
            for (field, matches) in [
                (
                    "carry mechanism",
                    carrier.is_some() && carrier == to.session_state().carrier(name),
                ),
                (
                    "transaction participation",
                    cell.transaction == target.transaction,
                ),
                ("lifecycle", cell.lifecycle == target.lifecycle),
                ("tensor contract", cell.contract == target.contract),
                ("semantic role", cell.semantic_role == target.semantic_role),
                ("update relation", cell.update == target.update),
                ("service", cell.service == target.service),
                (
                    "recurrence",
                    source_spec.recurrence == target_spec.recurrence,
                ),
                ("session lease", source_spec.session == target_spec.session),
                (
                    "session input binding",
                    old.manifest.session_input_cells.contains(name)
                        == new.manifest.session_input_cells.contains(name),
                ),
            ] {
                anyhow::ensure!(
                    matches,
                    "incompatible {field} for session tensor cell {name:?}, match both declarations or convert explicitly"
                );
            }
            if let Some(service) = &cell.service
                && checked_groups.insert(&service.group)
            {
                let group = &service.group;
                anyhow::ensure!(
                    prior.tensor_group(group).is_some_and(|a| next
                        .tensor_group(group)
                        .is_some_and(|b| a.binding == b.binding)),
                    "tensor group {group:?} changed its binding, keep the same storage interpretation or convert explicitly"
                );
            }
            workflow::validate_workflow_value(
                name,
                value,
                &target.contract,
                &mut symbols,
                &dynamic,
            )?;
            let cost = value
                .host_copy_bytes(&self.scope)
                .with_context(|| format!("cannot hand off session tensor cell {name:?}"))?;
            bytes = bytes
                .checked_add(cost)
                .context("handoff payload exceeds u64, reduce session state")?;
        }
        for (name, _) in carries(next) {
            anyhow::ensure!(
                prior.cell(name).is_some_and(|c| c.transaction.required
                    && c.lifecycle.scope == nxrt_metadata::WorkflowStateScope::Session),
                "missing source session tensor cell {name:?}, supply the complete destination inventory"
            );
        }
        Ok(bytes)
    }

    /// Only called under the handoff's exclusive source borrow. Reuse the
    /// durable value's own funding rule. The destination is private through
    /// the final allocation so even a late failure needs no undo.
    pub(crate) fn worker_with_carries(
        &self,
        source: &WorkflowRuntime,
        session: &str,
    ) -> anyhow::Result<WorkflowRuntime> {
        let worker = self.worker();
        let mut cells = carries(source.resolved_state_plan()).peekable();
        if cells.peek().is_none() {
            return Ok(worker);
        }
        let values = source.worker.session_state.borrow();
        let mut writes = session_tables::StagedSessionWrites::new(&self.scope);
        for (name, _) in cells {
            let value = values.get_cell(session, name).with_context(|| {
                format!("missing committed session tensor cell {name:?}, replan the handoff")
            })?;
            let key = session_tables::PreparedSessionKey::cell(&self.scope, session, name)
                .with_context(|| {
                    format!("reserve handoff key for {name:?}, check destination Host headroom")
                })?;
            let carried = value.try_clone(&self.scope).with_context(|| {
                format!("stage session tensor cell {name:?}, check destination Host headroom")
            })?;
            writes.push(key, carried)?;
        }
        worker
            .worker
            .session_state
            .borrow_mut()
            .prepare(writes)?
            .publish();
        Ok(worker)
    }

    pub(crate) fn fork(
        &self,
        source: &WorkflowRuntime,
        session: &str,
    ) -> anyhow::Result<WorkflowRuntime> {
        let snapshot = source.capture_session_state(session, &self.scope)?;
        let worker = self.worker();
        worker.install_session_fork(session, snapshot, None)?;
        Ok(worker)
    }
}

impl WorkflowRuntime {
    pub(crate) fn execute_managed(
        &self,
        request: PipelineGenerateRequest,
        host: &mut dyn WorkflowNodeHost,
    ) -> anyhow::Result<PipelineOutputs> {
        let mut plan = WorkflowExecutionPlan::new_managed(self, request)?;
        let (values, rows) = plan.execute_retained_with_host(&mut Some(host))?;
        let publications = std::mem::take(&mut *self.worker.last_output_publications.borrow_mut());
        Ok(self.package_outputs(values, rows, publications))
    }
}

impl CommittedWorkflowSessionState {
    pub(super) fn require_initial(&self, logical_tokens: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            logical_tokens == 0
                && self.semantic_state.is_empty()
                && self.outputs.is_empty()
                && self.effects.iter().all(|(_, cursor)| *cursor == 0),
            "cannot transfer committed workflow data without its slot frame, restore a complete checkpoint"
        );
        Ok(())
    }
}

impl WorkflowRuntime {
    // The caller has checked both package identities and observed versions.
    fn handoff_backends<'a>(
        &'a self,
        target: &str,
        source: &'a Self,
    ) -> anyhow::Result<(
        std::cell::Ref<'a, crate::managed::ManagedBackend>,
        std::cell::RefMut<'a, crate::managed::ManagedBackend>,
    )> {
        self.require_session_idle(target)?;
        let unsupported = "direct handoff requires two managed workflows, use migrate_session_at_version for portable files";
        let from_backend = source
            .backend
            .managed
            .as_ref()
            .context(unsupported)?
            .try_borrow()
            .context("wait for the source workflow turn to finish")?;
        let backend = self
            .backend
            .managed
            .as_ref()
            .context(unsupported)?
            .try_borrow_mut()
            .context("wait for the destination workflow turn to finish")?;
        Ok((from_backend, backend))
    }

    pub(crate) fn quote_managed_handoff(
        &self,
        target: &str,
        source: &Self,
        from: &str,
        workload: crate::managed::SwitchWorkload<'_>,
        estimate: crate::managed::SwitchEstimate,
    ) -> anyhow::Result<crate::managed::SessionEstimate> {
        let (from_backend, backend) = self.handoff_backends(target, source)?;
        backend.quote_handoff(&from_backend, source, from, workload, estimate)
    }

    pub(crate) fn handoff_managed(
        &self,
        target: &str,
        source: &Self,
        from: &str,
        logical_tokens: usize,
        limit: crate::managed::HandoffLimit,
    ) -> anyhow::Result<crate::managed::ManagedSessionHandoff> {
        let (from_backend, mut backend) = self.handoff_backends(target, source)?;
        let (slots, report) = backend.stage_handoff(&from_backend, source, from, limit)?;
        let maps = source.capture_committed_maps(from, &self.worker.session_allocation_scope)?;
        if slots.is_none() {
            maps.require_initial(logical_tokens)?;
        }
        self.install_managed_cut(&mut backend, target, slots, maps)?;
        Ok(report)
    }

    pub(super) fn install_managed_cut(
        &self,
        backend: &mut crate::managed::ManagedBackend,
        target: &str,
        slots: Option<Arc<nxrt_session::state::StateSlots>>,
        maps: CommittedWorkflowSessionState,
    ) -> anyhow::Result<()> {
        let publish = backend.prepare_restore(target, slots)?;
        let version = self.prepare_session_replacement_version(target)?;
        maps.install(&self.worker, target, version)?;
        publish();
        Ok(())
    }

    pub(crate) fn bind_managed_backend(&mut self, backend: crate::managed::ManagedBackend) {
        self.backend.managed = Some(Box::new(std::cell::RefCell::new(backend)));
    }
}

impl crate::Engine {
    /// Inspect committed opaque slots across distinct named sessions. Only the
    /// requested references contribute, even in a shared page pool. No
    /// allocation identifiers, page contents or extra pins escape the call.
    pub fn workflow_slot_storage(
        &self,
        sessions: &[&str],
        scope: crate::managed::SlotScope<&str>,
    ) -> anyhow::Result<nxrt_session::state::StateStorageUsage> {
        Ok(self.workflow_slot_retention(sessions, &[], scope)?.live)
    }

    /// Measure the union of selected live sessions and local checkpoints.
    /// The source session may have advanced or closed. Supply a cloned pin
    /// only once. Separate captures count as separate references.
    pub fn workflow_slot_retention(
        &self,
        sessions: &[&str],
        checkpoints: &[crate::managed::WorkflowSlotPin<'_>],
        scope: crate::managed::SlotScope<&str>,
    ) -> anyhow::Result<nxrt_session::state::StateStorageRetention> {
        use crate::managed::WorkflowSlotPin;
        let runtime = self.workflow_runtime();
        let backend = runtime
            .backend
            .managed
            .as_ref()
            .context("no managed slots, open a workflow package with slot_groups")?
            .try_borrow()
            .context("wait for the active workflow turn to complete")?;
        let mut names = std::collections::HashSet::new();
        let live = sessions.iter().map(|&session| {
            anyhow::ensure!(
                names.insert(session),
                "duplicate session {session:?}, supply each session once when measuring {scope:?}"
            );
            let slots = backend.committed_slots(session).with_context(|| {
                format!("no committed history for session {session:?}, run a named turn first")
            })?;
            Ok((runtime, slots.as_ref()))
        });
        let mut seen = std::collections::HashSet::new();
        let saved = checkpoints.iter().enumerate().map(|(index, pin)| {
            let cut = match *pin {
                WorkflowSlotPin::Session(pin) => pin.workflow_pin()?,
                WorkflowSlotPin::Workflow(cut) => cut,
            };
            runtime.require_local_checkpoint(cut)?;
            anyhow::ensure!(
                seen.insert(std::ptr::from_ref(cut)),
                "duplicate checkpoint at index {index}, supply each pin only once"
            );
            let frame = cut.snapshot.managed.as_ref().context(
                "checkpoint has no managed frame, select a checkpoint from a workflow with slot_groups"
            )?;
            Ok((runtime, backend.pinned_slots(frame)?))
        });
        scope.retention(live, saved)
    }

    /// Export independent Host copies from a committed, named workflow turn.
    pub fn export_workflow_kv(
        &self,
        session: &str,
        slot: &str,
    ) -> anyhow::Result<[nxrt_session::Tensor; 2]> {
        self.workflow_runtime()
            .backend
            .managed
            .as_ref()
            .context("no managed slots, open a workflow package with slot_groups")?
            .try_borrow()
            .context("wait for the active workflow turn to complete")?
            .export_kv(session, slot)
    }
}
