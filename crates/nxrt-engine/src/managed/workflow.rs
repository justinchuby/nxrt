//! Host an authored workflow with explicitly supplied graph executors.
//! The existing interpreter owns control flow, tensor carries and publication.
use super::*;
use crate::pipeline::{
    self, ManagedPlan, PipelineGenerateRequest, PipelineOutputs, WorkflowNodeHost,
    WorkflowNodeRequest, WorkflowRuntime,
};
use nxrt_metadata::{
    ComponentImplementation, PipelineSpec, StateManagement, WorkflowInputSource,
    WorkflowPublicationMode, WorkflowStep,
};
use nxrt_session::{HostTensorAllocator, InferenceSession};
use std::collections::BTreeSet;

// Each private worker owns exactly one session. This key never crosses
// workers and the caller cannot substitute a different session ID.
const SESSION: &str = "managed";

/// One immutable interpreter plan, with reusable component sessions.
pub struct ManagedWorkflow {
    plan: ManagedPlan,
    graphs: ManagedComponents,
    tensors: BTreeMap<String, InferenceSession>,
    allocator: HostTensorAllocator,
}

/// Exclusive ownership makes publication of the tensor and opaque participants
/// unobservable until the complete turn returns. Drop to release the worker.
pub struct ManagedWorkflowState {
    policy: Arc<BundlePolicy>,
    slots: Arc<StateSlots>,
    runtime: WorkflowRuntime,
}

impl ManagedWorkflowState {
    /// Counts committed workflow turns, including read-only turns.
    pub fn turn(&self) -> u64 {
        self.runtime.session_turn_version(SESSION)
    }
}

impl ManagedWorkflow {
    /// Bind every invoked graph. Tensor-only sessions must be free of hidden
    /// semantic state. Explicit tensor carries stay with the interpreter.
    pub fn bind(
        view: WorkflowView<'_>,
        sessions: BTreeMap<String, InvocationSession>,
        tensors: BTreeMap<String, InferenceSession>,
        allocator: HostTensorAllocator,
        scope: crate::ProcessorAllocationScope,
    ) -> Result<Self> {
        let mut spec = PipelineSpec {
            workflow: view.resolved_program(),
            additional_workflows: Default::default(),
        };
        spec.workflow
            .expand_state_groups()
            .map_err(anyhow::Error::msg)?;
        nxrt_metadata::validate_pipeline_spec(&spec)?;
        let w = spec.workflow;
        ensure!(
            w.effects.is_empty() && w.publication_mode == WorkflowPublicationMode::CommitOnly,
            "in-memory managed workflows require commit_only and no external effects"
        );
        for (id, input) in &w.inputs {
            ensure!(
                !matches!(
                    input.role,
                    nxrt_metadata::SemanticInputRole::Runtime {
                        role: nxrt_metadata::RuntimeInputRole::RowSelection,
                        ..
                    }
                ),
                "input {id} selects rows but managed slots currently advance as whole values"
            );
            ensure!(
                !matches!(input.source, WorkflowInputSource::Artifact { .. }),
                "input {id} needs an artifact, supply a bound value or use a package loader"
            );
        }
        for (id, cell) in &w.state {
            ensure!(
                cell.management != StateManagement::External,
                "tensor cell {id} needs an external storage participant, supply an SSA workflow carry"
            );
        }
        let compiled =
            nxrt_metadata::lowering::compile_workflow(w.view()).map_err(anyhow::Error::msg)?;
        let graphs = ManagedComponents::bind_plan(w.view(), &compiled, sessions)?;
        let mut signatures = BTreeMap::new();
        for (id, bound) in &graphs.components {
            let names = |ports: &[nxrt_session::state::InvocationPort]| {
                ports
                    .iter()
                    .filter(|p| matches!(p.kind, InvocationType::Tensor { .. }))
                    .map(|p| p.name.clone())
                    .collect::<BTreeSet<_>>()
            };
            signatures.insert(
                id,
                (
                    names(bound.session().inputs()),
                    names(bound.session().outputs()),
                ),
            );
        }
        for (id, session) in &tensors {
            ensure!(
                !signatures.contains_key(id),
                "component {id} has both a tensor and an opaque executor"
            );
            let mut stateful = false;
            session
                .visit_initial_node_execution_states(|_, _| {
                    stateful = true;
                    Ok(())
                })
                .with_context(|| {
                    format!("inspect tensor executor {id} before managed execution")
                })?;
            ensure!(
                !stateful,
                "tensor component {id} has private node state, use explicit state inputs"
            );
            let names = |ports: &[nxrt_session::IoMeta]| {
                ports
                    .iter()
                    .map(|p| p.name.clone())
                    .collect::<BTreeSet<_>>()
            };
            signatures.insert(id, (names(session.inputs()), names(session.outputs())));
        }
        let mut used = BTreeSet::new();
        for step in pipeline::generation::walk_steps(&w.steps) {
            let WorkflowStep::Invoke {
                component,
                inputs,
                outputs,
                ..
            } = step
            else {
                continue;
            };
            let declaration = &w.components[component];
            ensure!(
                matches!(
                    declaration.implementation,
                    ComponentImplementation::Graph | ComponentImplementation::Onnx { .. }
                ) && !declaration.application_overridable
                    && declaration.effects.is_empty()
                    && declaration.cache_affects_state.is_empty()
                    && declaration.row_scope.is_none(),
                "component {component} requires a fixed graph without hidden state, overrides or effects"
            );
            let (expected, available) = signatures
                .get(component)
                .with_context(|| format!("missing executor for invoked component {component}"))?;
            ensure!(
                inputs.keys().eq(expected.iter()),
                "component {component} expects tensor inputs {expected:?}, workflow binds {:?}",
                inputs.keys()
            );
            for name in outputs.keys() {
                ensure!(
                    available.contains(name),
                    "component {component} has no tensor output {name:?}, choose from {available:?}"
                );
            }
            used.insert(component);
        }
        for id in signatures.keys() {
            ensure!(
                used.contains(id),
                "executor {id} is never invoked by the selected workflow"
            );
        }
        drop(signatures);
        Ok(Self {
            plan: ManagedPlan::new(w, compiled, scope),
            graphs,
            tensors,
            allocator,
        })
    }

    pub fn start(&self, initial: &[(&str, StateValue)]) -> Result<ManagedWorkflowState> {
        Ok(ManagedWorkflowState {
            policy: self.graphs.policy.clone(),
            slots: Arc::new(self.graphs.initial_slots(initial)?),
            runtime: self.plan.worker(),
        })
    }

    fn check(&self, state: &ManagedWorkflowState) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.graphs.policy, &state.policy),
            "foreign workflow state, start with this managed workflow"
        );
        Ok(())
    }

    /// Share immutable opaque values and capture the interpreter's committed
    /// semantic cells and output cursors under their existing allocation scope.
    pub fn fork(&self, source: &ManagedWorkflowState) -> Result<ManagedWorkflowState> {
        self.check(source)?;
        source.policy.require_branch()?;
        Ok(ManagedWorkflowState {
            policy: source.policy.clone(),
            slots: source.slots.clone(),
            runtime: self.plan.fork(&source.runtime, SESSION)?,
        })
    }

    /// Run a tensor workflow without constructing a generation prompt.
    pub fn run_tensors(
        &mut self,
        state: &mut ManagedWorkflowState,
        inputs: pipeline::PipelineTensors,
    ) -> Result<PipelineOutputs> {
        let mut request = PipelineGenerateRequest::new(crate::GenerateRequest::new(
            crate::GeneratePrompt::TokenIds(Vec::new()),
        ));
        request.inputs = inputs;
        self.run(state, request)
    }

    /// Execute one complete workflow turn. The state object selects the
    /// session. Cancellation uses the request's ordinary generation control.
    pub fn run(
        &mut self,
        state: &mut ManagedWorkflowState,
        request: PipelineGenerateRequest,
    ) -> Result<PipelineOutputs> {
        self.check(state)?;
        ensure!(
            request.session_id.is_none(),
            "a managed workflow state already owns its session, omit session_id"
        );
        let mut host = Host {
            graphs: &mut self.graphs,
            tensors: &mut self.tensors,
            allocator: &self.allocator,
            frame: state.slots.clone(),
            committed: &mut state.slots,
        };
        state
            .runtime
            .execute_managed(request.with_session_id(SESSION), &mut host)
    }
}

struct Host<'a> {
    graphs: &'a mut ManagedComponents,
    tensors: &'a mut BTreeMap<String, InferenceSession>,
    allocator: &'a HostTensorAllocator,
    frame: Arc<StateSlots>,
    committed: &'a mut Arc<StateSlots>,
}

impl WorkflowNodeHost for Host<'_> {
    fn hosted_contracts(&self) -> &'static [&'static str] {
        &[]
    }

    fn hosts_invocation(
        &self,
        component: &str,
        _: &BTreeMap<String, String>,
        _: &BTreeMap<String, String>,
    ) -> bool {
        self.graphs.components.contains_key(component) || self.tensors.contains_key(component)
    }

    fn execute_contract_node(&mut self, request: WorkflowNodeRequest<'_>) -> Result<bool> {
        let component = request.component;
        let value = |port: &str, name: &str| {
            request.values.get(name).with_context(|| {
                format!("component {component} input {port} requires SSA value {name}")
            })
        };
        let mut outputs = if let Some(graph) = self.graphs.components.get_mut(component) {
            let inputs = request
                .inputs
                .iter()
                .map(|(port, name)| {
                    Ok((
                        port.as_str(),
                        pipeline::value_to_native_tensor(
                            component,
                            port,
                            value(port, name)?,
                            self.allocator,
                        )?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let feeds = inputs
                .iter()
                .map(|(name, tensor)| (*name, tensor))
                .collect::<Vec<_>>();
            graph
                .apply(&mut self.frame, &feeds)
                .with_context(|| format!("invoke managed graph {component}"))?
        } else {
            let session = self
                .tensors
                .get_mut(component)
                .with_context(|| format!("missing graph {component}"))?;
            let inputs = request
                .inputs
                .iter()
                .map(|(port, name)| Ok((port.as_str(), value(port, name)?)))
                .collect::<Result<Vec<_>>>()?;
            let results = pipeline::run_managed_tensor(component, session, &inputs, self.allocator)
                .with_context(|| format!("invoke tensor graph {component}"))?;
            ensure!(
                results.len() == session.outputs().len(),
                "tensor component {component} returned the wrong output count"
            );
            session
                .outputs()
                .iter()
                .map(|p| p.name.clone())
                .zip(results)
                .collect()
        };
        for (port, name) in request.outputs {
            let result = outputs
                .remove(port)
                .with_context(|| format!("component {component} did not produce {port}"))?;
            request.values.insert(
                name.clone(),
                pipeline::native_tensor_to_value(component, port, result)?,
            );
        }
        Ok(true)
    }

    fn commit_participants(&mut self) {
        std::mem::swap(self.committed, &mut self.frame);
    }
}
