//! Workers for caller-supplied graph sessions. Each state owns one private
//! interpreter worker. The immutable plan and executable graphs are shared.
use super::*;

pub(crate) struct ManagedPlan {
    plan: Arc<runtime_state::WorkflowPlan>,
    scope: crate::ProcessorAllocationScope,
    assets: Arc<nxrt_model_io::PipelineAssets>,
}

impl ManagedPlan {
    pub(crate) fn new(
        workflow: WorkflowSpec,
        compiled: nxrt_metadata::lowering::CompiledWorkflow,
        scope: crate::ProcessorAllocationScope,
        assets: Option<nxrt_model_io::PipelineAssets>,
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
            nxrt_model_io::PipelineAssets::hosted(directory, Default::default(), None)
        });
        Self {
            plan,
            scope,
            assets: Arc::new(assets),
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

    pub(crate) fn fork(
        &self,
        source: &WorkflowRuntime,
        session: &str,
    ) -> anyhow::Result<WorkflowRuntime> {
        let snapshot = source.capture_session_state(session, &self.scope)?;
        let worker = self.worker();
        worker.install_session_fork(session, snapshot)?;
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

impl WorkflowRuntime {
    pub(crate) fn bind_managed_backend(&mut self, backend: crate::managed::ManagedBackend) {
        self.backend.managed = Some(Box::new(std::cell::RefCell::new(backend)));
    }
}

impl crate::Engine {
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
