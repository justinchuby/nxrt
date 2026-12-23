//! Workers for caller-supplied graph sessions. Each state owns one private
//! interpreter worker. The immutable plan and executable graphs are shared.
use super::*;

pub(crate) struct ManagedPlan {
    plan: Arc<runtime_state::WorkflowPlan>,
    scope: crate::ProcessorAllocationScope,
}

impl ManagedPlan {
    pub(crate) fn new(
        workflow: WorkflowSpec,
        compiled: nxrt_metadata::lowering::CompiledWorkflow,
        scope: crate::ProcessorAllocationScope,
    ) -> Self {
        let plan = WorkflowRuntime::hosted_plan(
            Default::default(),
            workflow,
            compiled,
            EngineDecodeBackend::Native,
            MemoryStrategyPlan::unknown(0, None, "caller owns the admitted graph sessions"),
            None,
            WorkflowExecutionAdmission::Admitted,
        );
        Self { plan, scope }
    }

    pub(crate) fn worker(&self) -> WorkflowRuntime {
        // No path is resolved here. Every executable graph is bound in memory.
        let directory = PipelineModelDirectory {
            root: Default::default(),
            metadata_path: None,
            spec: nxrt_metadata::PipelineSpec {
                workflow: self.plan.workflow.clone(),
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
        let models = WorkflowModels::hosted(
            directory,
            crate::engine::session_options_with_load_limits(Default::default()),
            None,
        );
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
