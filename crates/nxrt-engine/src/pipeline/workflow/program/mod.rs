//! Execution of checked, expanded tensor programs against prepared graph sessions.
pub use crate::processors::policy::{SelectionRequest, TokenSelector};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::DataType;
use nxrt_metadata::program::{resolve::*, *};
use nxrt_session::{HostTensorAllocator, InferenceSession, IoMeta, Tensor};
use std::sync::Arc;
pub(crate) mod decoder;
mod device;
pub use device::{DeviceCompiler, DeviceExecutable, DeviceOperation, DeviceResult};
mod execute;
pub use decoder::DecoderDispatch;

mod plugin_graph;
mod projection;
pub use projection::RetainedProjection;
mod steps;
pub use steps::{
    PreparedStep, StepBindings, StepCandidate, StepCompletion, StepEvent, StepProvider,
    StepRegistry,
};
mod revisions;
pub use revisions::{RevisionId, RevisionSink, Update};

enum Destination<'a> {
    Branch(&'a mut BranchState),
    Revision(revisions::Delivery<'a>),
}
/// Placement policy. All modes interpret the same expanded instructions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Strategy {
    /// Disable optional provider operations.
    Reference,
    /// Use compatible provider operations when available.
    #[default]
    Automatic,
}
mod tensor_feedback;
#[cfg(test)]
mod tests;
mod values;
pub(crate) use tensor_feedback::FeedbackState;
pub use tensor_feedback::TensorFeedback;
pub(crate) use values::check as check_tensor;

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub instructions: usize,
    pub events: usize,
    /// Aggregate bytes admitted across fills, inputs, graph results and concatenations.
    /// Session-owned intermediates use their provider's memory policy.
    pub bytes: usize,
}

#[derive(Default)]
pub struct Committed {
    pub values: Names<Arc<Tensor>>,
    pub events: Vec<(String, Arc<Tensor>)>,
    pub invocations: Vec<usize>,
}
mod recovery;
mod state;
use nxrt_mobius::assembly::program::tensor_type;
use nxrt_session::state::{InvocationSession, StateSlots, StateValue};
pub use recovery::{BranchState, Checkpoint};
struct Graphs<'a>(
    &'a Names<InferenceSession>,
    &'a Names<Signature>,
    &'a StepBindings,
);
/// Native application drivers available during assembly and session binding.
pub struct NativeDrivers;
impl Environment for NativeDrivers {
    fn protocol(&self, id: &str, output: &Output) -> Outcome<()> {
        if id == revisions::CHUNKS {
            if output.shape.is_empty() {
                return Err(Issue::Invalid(
                    "chunks require at least one append axis".into(),
                ));
            }
            return Ok(());
        }
        EmptyEnvironment.protocol(id, output)
    }
    fn driver(&self, contract: &str, view: &Interface, programs: &Names<Program>) -> Outcome<()> {
        if contract == nxrt_metadata::application::REGULAR_GRID {
            return Ok(());
        }
        if contract == SPECULATION && view.program.is_some() {
            // The checked document owns the single-program binding.
            return Ok(());
        }
        if contract == SPECULATION {
            return crate::application::speculation::Roles::read(view, programs)
                .map(|_| ())
                .map_err(|e| Issue::Unavailable(format!("{e:#}")));
        }
        if contract == generation::CONTRACT {
            return crate::application::generation::support(view, programs);
        }
        if contract == crate::transcription::paired::program::CONTRACT {
            return crate::transcription::paired::program::Roles::read(view, programs)
                .map(|_| ())
                .map_err(|e| Issue::Unavailable(format!("{e:#}")));
        }
        if contract == crate::transcription::transducer::CONTRACT {
            return crate::transcription::transducer::Profile::read(view, programs)
                .map(|_| ())
                .map_err(|e| Issue::Unavailable(format!("{e:#}")));
        }
        if crate::application::finite_driver_id(contract).is_some() {
            return crate::application::finite_interface(contract, view, programs)
                .map(|_| ())
                .map_err(|e| Issue::Unavailable(format!("{e:#}")));
        }
        if contract == crate::transcription::acoustic::CONTRACT {
            return crate::transcription::acoustic::AcousticInterface::read(view, programs)
                .map(|_| ())
                .map_err(|e| Issue::Unavailable(format!("{e:#}")));
        }
        if contract == ctc::CONTRACT {
            return ctc::Ctc::bind(view, programs)
                .map(|_| ())
                .map_err(|e| Issue::Invalid(e.to_string()));
        }
        if contract == nxrt_metadata::program::prompts::CONTRACT {
            return nxrt_metadata::program::prompts::PromptRows::bind(view, programs)
                .map(|_| ())
                .map_err(|e| Issue::Invalid(e.to_string()));
        }
        if contract == audio::CONTRACT {
            return audio::Audio::from_interface(view, programs)
                .map(|_| ())
                .map_err(|e| Issue::Invalid(e.to_string()));
        }
        tensor_feedback::support(contract, view, programs)
    }
}
impl Environment for Graphs<'_> {
    fn host(&self, key: &str, id: &str, params: &Parameters) -> Outcome<Signature> {
        self.2.host(key, id, params)
    }
    fn protocol(&self, id: &str, output: &Output) -> Outcome<()> {
        self.2.protocol(id, output)
    }
    fn driver(&self, contract: &str, view: &Interface, programs: &Names<Program>) -> Outcome<()> {
        self.2.driver(contract, view, programs)
    }
    fn graph(&self, key: &str, path: &str) -> Outcome<Signature> {
        if let Some(sig) = self.1.get(key) {
            return Ok(sig.clone());
        }
        let session = self
            .0
            .get(path)
            .ok_or_else(|| Issue::Unavailable(format!("provide the graph session for {path}")))?;
        let ports = |ports: &[IoMeta]| -> Outcome<Names<TensorType>> {
            let mut result = Names::new();
            for p in ports {
                let t = tensor_type(p.dtype, &p.shape)
                    .map_err(|e| Issue::Unavailable(format!("port {}: {e}", p.name)))?;
                if result.insert(p.name.clone(), t).is_some() {
                    return Err(Issue::Invalid(format!(
                        "duplicate port {}, use unique graph names",
                        p.name
                    )));
                }
            }
            Ok(result)
        };
        Ok(Signature {
            defaults: nxrt_mobius::assembly::program::overridable_inputs(session.graph()),
            inputs: ports(session.inputs())?,
            outputs: ports(session.outputs())?,
            ..Default::default()
        })
    }
}
enum Target {
    Host(steps::BoundStep),
    Tensor(usize),
    State(Vec<String>),
}
struct Bound {
    key: String,
    target: Target,
    inputs: Vec<String>,
    outputs: Vec<usize>,
}
pub struct ProgramRuntime {
    device_programs: Names<Box<dyn DeviceExecutable>>,
    // Keep capacity across requests, never retain an input or candidate lease.
    registers: Vec<Option<Arc<Tensor>>>,
    pending: Vec<(Register, Arc<Tensor>)>,
    strategy: Strategy,
    owner: Arc<()>,
    state: state::Stateful,
    resolved: ResolvedPackage,
    sessions: Vec<InferenceSession>,
    bindings: Vec<Option<Bound>>,
    // Reservations outlive all sessions, including the stateful invocations.
    placements: Names<Box<dyn crate::native_decode::HostPlacementRun>>,
    allocator: HostTensorAllocator,
}

impl ProgramRuntime {
    /// Prepare an in-memory assembly or a reopened selection. Each session
    /// keeps its own graph and retains the original immutable weight owner.
    /// Prepare the union of selected programs and required interface roles.
    /// Each reachable component is prepared once. Independent siblings have
    /// already been checked by assembly and need no device session or owner.
    pub fn from_product(
        product: &nxrt_model_io::program::Product,
        entries: &[&str],
        resources: &nxrt_session::SessionResources,
        owners: &Names<nxrt_session::state::StateOwner>,
        initial: Names<StateValue>,
        allocator: HostTensorAllocator,
    ) -> Result<Self> {
        StepBindings::default().prepare(product, entries, resources, owners, initial, allocator)
    }
    /// Session keys are package-relative graph paths. Repeated references share a session.
    pub fn bind(
        document: CheckedDocument,
        sessions: Names<InferenceSession>,
        allocator: HostTensorAllocator,
    ) -> Result<Self> {
        Self::bind_with_state(document, sessions, Names::new(), Names::new(), allocator)
    }
    /// Supply stateful sessions by component key. Each session proves the declared
    /// slot lineage before any program can run. Tensor-only sessions use paths.
    pub fn bind_with_state(
        document: CheckedDocument,
        sessions: Names<InferenceSession>,
        stateful: Names<InvocationSession>,
        initial: Names<StateValue>,
        allocator: HostTensorAllocator,
    ) -> Result<Self> {
        StepBindings::default().bind(document, sessions, stateful, initial, allocator)
    }
}
impl StepBindings {
    /// Prepare an in-memory assembly or a reopened selection. Each session
    /// keeps its own graph and retains the original immutable weight owner.
    /// Prepare the union of selected programs and required interface roles.
    /// Each reachable component is prepared once. Independent siblings have
    /// already been checked by assembly and need no device session or owner.
    pub fn prepare(
        mut self,
        product: &nxrt_model_io::program::Product,
        entries: &[&str],
        resources: &nxrt_session::SessionResources,
        owners: &Names<nxrt_session::state::StateOwner>,
        initial: Names<StateValue>,
        allocator: HostTensorAllocator,
    ) -> Result<ProgramRuntime> {
        let resolved = product
            .metadata()
            .context("program preparation requires a checked declaration")?;
        let refreshed = self.refresh(resolved)?;
        let resolved = refreshed.as_ref().unwrap_or(resolved);
        let checked = resolved.declaration();
        ensure!(
            !entries.is_empty(),
            "select at least one program to prepare"
        );
        let mut needed = std::collections::BTreeSet::new();
        let required = checked
            .document()
            .interfaces
            .values()
            .filter(|view| view.requirement == Requirement::Required)
            .flat_map(|view| {
                view.program
                    .iter()
                    .chain(view.programs.iter().flat_map(|roles| roles.values()))
            })
            .map(String::as_str);
        for entry in entries.iter().copied().chain(required) {
            for id in &resolved.program(entry)?.components {
                needed.insert(resolved.components()[id.0].0.as_str());
            }
        }
        let doc = checked.document();
        self.select(&needed);
        for (key, status) in resolved.components() {
            if needed.contains(key.as_str())
                && let Component::Host {
                    host, parameters, ..
                } = &doc.components[key]
            {
                let signature = self
                    .host(key, host, parameters)
                    .with_context(|| format!("components.{key}"))?;
                ensure!(
                    status.as_ref().ok() == Some(&signature),
                    "components.{key}: provider signature changed, reassemble the product"
                );
            }
        }
        let placement = self.placement.take();
        if let Some((policy, _)) = &placement {
            policy
                .validate_components(&product.components().map(|(id, _)| id).collect::<Vec<_>>())?;
        }
        let mut placements = Names::new();
        let mut device_sources = Names::new();
        let mut sessions = Names::new();
        let mut stateful = Names::new();
        ensure!(
            owners.keys().all(|k| doc.state.contains_key(k)),
            "supply owners only for declared slots"
        );
        for (key, entry) in product.components() {
            if !needed.contains(key) {
                continue;
            }
            let Some(Component::Graph { graph, slots }) = doc.components.get(key) else {
                bail!("components.{key}: missing graph binding, reassemble the selected product")
            };
            let mut ir = entry.component().graph().clone();
            let placed;
            let resources = if let Some((policy, scope)) = &placement
                && let Some(owner) = policy
                    .for_component(key, scope)
                    .with_context(|| format!("select Host placement for components.{key}"))?
            {
                nxrt_session::apply_dimension_overrides(&mut ir, owner.component_dimensions())
                    .with_context(|| {
                        format!("bind components.{key} dimensions for Host placement")
                    })?;
                let (provider, run) = crate::native_decode::attach_host_placement(
                    owner.as_ref(),
                    allocator.provider().clone(),
                    scope,
                )
                .with_context(|| format!("attach Host placement for components.{key}"))?;
                if slots.is_empty()
                    && run.program_plugin().is_some()
                    && plugin_graph::candidate(&ir)
                {
                    device_sources.insert(key.to_owned(), (ir.clone(), entry.weights().clone()));
                }
                placements.insert(key.to_owned(), run);
                placed = resources
                    .clone()
                    .with_providers(nxrt_session::ExecutionProviderOrder::new(provider));
                &placed
            } else {
                resources
            };
            let weights = entry.weights().clone();
            if slots.is_empty() {
                let session = resources
                    .builder()
                    .model_graph(ir, weights)
                    .build()
                    .with_context(|| format!("prepare components.{key} ({graph})"))?;
                sessions.insert(graph.clone(), session);
            } else {
                let bindings = slots
                    .iter()
                    .map(|(name, b)| {
                        let owner = owners.get(name).with_context(|| {
                            format!("components.{key}.slots.{name}: supply a matching state owner")
                        })?;
                        Ok((b.input.as_str(), owner.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let session = InvocationSession::new(ir, weights, resources.clone(), &bindings)
                    .with_context(|| format!("prepare opaque components.{key} ({graph})"))?;
                stateful.insert(key.to_owned(), session);
            }
        }
        let mut runtime = self.bind(checked.clone(), sessions, stateful, initial, allocator)?;
        for entry in entries {
            runtime.package().program(entry)?;
        }
        if let Some((_, scope)) = placement {
            for (index, binding) in runtime.bindings.iter().enumerate() {
                let Some(binding) = binding else { continue };
                let Some(run) = placements.get(&binding.key) else {
                    continue;
                };
                let graph = match binding.target {
                    Target::Tensor(n) => Some(runtime.sessions[n].graph()),
                    Target::State(_) => runtime.state.invocations[index]
                        .as_ref()
                        .and_then(|session| session.session().tensor_projection_graph()),
                    Target::Host(_) => None,
                };
                let graph = graph.with_context(|| format!(
                    "components.{} has no complete tensor graph for Host placement, leave store operations unrouted",
                    binding.key
                ))?;
                run.commit(graph, &scope).with_context(|| {
                    format!("commit Host placement for components.{}", binding.key)
                })?;
            }
            runtime.placements = placements;
            if !device_sources.is_empty() {
                for entry in entries {
                    if let Err(err) =
                        runtime.compile_plugin_program(entry, &device_sources, resources)
                    {
                        tracing::debug!(error=%err,program=*entry,"device preparation declined before execution");
                    }
                }
            }
        }
        Ok(runtime)
    }

    /// Supply stateful sessions by component key. Each session proves the declared
    /// slot lineage before any program can run. Tensor-only sessions use paths.
    pub fn bind(
        &self,
        document: CheckedDocument,
        sessions: Names<InferenceSession>,
        stateful: Names<InvocationSession>,
        initial: Names<StateValue>,
        allocator: HostTensorAllocator,
    ) -> Result<ProgramRuntime> {
        let state = state::Stateful::bind(document.document(), stateful, initial, &allocator)?;
        let resolved = document.resolve(&Graphs(&sessions, &state.signatures, self))?;
        let paths: Names<_> = sessions
            .keys()
            .enumerate()
            .map(|(i, k)| (k.clone(), i))
            .collect();
        let mut bindings = vec![];
        for (key, status) in resolved.components() {
            let Ok(sig) = status else {
                bindings.push(None);
                continue;
            };
            let Component::Graph { graph, .. } = &resolved.declaration().document().components[key]
            else {
                bindings.push(Some(Bound {
                    key: key.clone(),
                    target: Target::Host(self.bind_step(key, &allocator)?),
                    inputs: sig.inputs.keys().cloned().collect(),
                    outputs: (0..sig.outputs.len()).collect(),
                }));
                continue;
            };
            if state.signatures.contains_key(key) {
                bindings.push(Some(Bound {
                    key: key.clone(),
                    target: Target::State(sig.outputs.keys().cloned().collect()),
                    inputs: sig.inputs.keys().cloned().collect(),
                    outputs: (0..sig.outputs.len()).collect(),
                }));
                continue;
            }
            let outputs = sessions[graph]
                .outputs()
                .iter()
                .map(|p| {
                    sig.outputs
                        .keys()
                        .position(|name| *name == p.name)
                        .context("session output changed during binding, prepare the graph again")
                })
                .collect::<Result<_>>()?;
            bindings.push(Some(Bound {
                key: key.clone(),
                target: Target::Tensor(paths[graph]),
                inputs: sig.inputs.keys().cloned().collect(),
                outputs,
            }));
        }
        Ok(ProgramRuntime {
            device_programs: Names::new(),
            registers: Vec::new(),
            pending: Vec::new(),
            owner: Arc::new(()),
            strategy: Strategy::default(),
            state,
            resolved,
            sessions: sessions.into_values().collect(),
            bindings,
            placements: Names::new(),
            allocator,
        })
    }
}
impl ProgramRuntime {
    pub(crate) fn greedy_token(&self, entry: &str, logits: &Tensor) -> Result<Option<u32>> {
        if self.strategy == Strategy::Reference
            || self.placements.is_empty()
            || nxrt_ir::sample_logits::single_row_vocab(&logits.shape).is_none()
            || logits.dtype != DataType::Float32
        {
            return Ok(None);
        }
        let plan = self.resolved.program(entry)?;
        let [
            Instruction::Invoke {
                component, outputs, ..
            },
            tail @ ..,
        ] = plan.body.as_slice()
        else {
            return Ok(None);
        };
        if !tail.iter().all(|op| matches!(op, Instruction::Emit { value: Some(value), .. } if outputs.contains(value))) {
            return Ok(None);
        }
        let key = &self.resolved.components()[component.0].0;
        match self.placements.get(key) {
            Some(owner) => owner.greedy_token(logits),
            None => Ok(None),
        }
    }

    /// Explicit provider assignments committed for the selected graph sessions.
    pub fn component_providers(&self) -> Names<String> {
        self.placements
            .iter()
            .filter_map(|(id, run)| Some((id.clone(), run.component_provider_name()?.to_owned())))
            .collect()
    }
    pub fn state(&self, slot: &str) -> Result<&StateValue> {
        Ok(self
            .state
            .slots
            .as_ref()
            .context("no state slots bound, supply a stateful component")?
            .get(slot)?)
    }
    /// Stream eager CPU temporaries for a variable-size phase. Preserve the
    /// resident buffers of repeated steps, even when two component names
    /// resolve to the same graph session. Device paths may capture addresses.
    pub(crate) fn stream_phase_activations(&mut self, phase: &str, repeated: &str) -> Result<()> {
        let sessions = |entry: &str| -> Result<std::collections::BTreeSet<usize>> {
            Ok(self
                .resolved
                .program(entry)?
                .components
                .iter()
                .filter_map(|id| match self.bindings.get(id.0)?.as_ref()?.target {
                    Target::Tensor(index) => Some(index),
                    _ => None,
                })
                .collect())
        };
        let once = sessions(phase)?;
        let resident = sessions(repeated)?;
        for &index in once.difference(&resident) {
            let session = &mut self.sessions[index];
            if session.device_id().device_type == nxrt_ir::DeviceType::Cpu
                && session.heterogeneous_placement_report().is_none()
            {
                session.set_release_dead_values(true);
            }
        }
        Ok(())
    }

    pub fn set_strategy(&mut self, strategy: Strategy) {
        self.strategy = strategy;
    }
    pub(crate) fn allocator(&self) -> HostTensorAllocator {
        self.allocator.clone()
    }
    /// Bind the encoder only after the selected producer and driver resolve.
    pub fn audio(&self, key: &str) -> Result<crate::pipeline::ProgramAudio> {
        self.resolved
            .interfaces()
            .get(key)
            .with_context(|| format!("interfaces.{key}: select a declared audio interface"))?
            .as_ref()
            .map_err(Clone::clone)?;
        crate::pipeline::ProgramAudio::bind(self.resolved.declaration(), key)
    }

    pub(crate) fn bind_interface(&mut self, key: &str) -> Result<()> {
        Ok(self.resolved.bind_interface(key)?)
    }
    pub fn package(&self) -> &ResolvedPackage {
        &self.resolved
    }
    pub fn run(
        &mut self,
        key: &str,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        self.execute(key, None, inputs, budget, cancelled, None)
    }
    /// Run a program while retaining shared, immutable input tensors.
    pub fn run_shared(
        &mut self,
        key: &str,
        inputs: Names<Arc<Tensor>>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        self.execute(key, None, inputs, budget, cancelled, None)
    }
    pub fn project(
        &mut self,
        key: &str,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        let (view, _) = self.resolved.projection(key)?;
        let entry = view.program.clone().context("projection needs a program")?;
        let view = view.clone();
        self.execute(&entry, Some(&view), inputs, budget, cancelled, None)
    }
    fn execute<T: Into<Arc<Tensor>>>(
        &mut self,
        key: &str,
        view: Option<&Interface>,
        inputs: Names<T>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
        target: Option<Destination<'_>>,
    ) -> Result<Committed> {
        let plan = self.resolved.program(key)?;
        let declaration = &self.resolved.declaration().document().programs[key];
        let (branch, mut delivery) = match target {
            None => (None, None),
            Some(Destination::Branch(branch)) => (Some(branch), None),
            Some(Destination::Revision(tx)) => (None, Some(tx)),
        };
        ensure!(
            delivery.is_some() || declaration.publication == Publication::CommitOnly,
            "programs.{key}: provisional revisions require run_revising with a rollback-capable sink"
        );
        let mut frame = execute::Frame::new(
            plan,
            &self.allocator,
            &self.bindings,
            &mut self.sessions,
            &mut self.state,
            budget,
            cancelled,
        );
        if self.strategy == Strategy::Automatic {
            frame.device_program = self.device_programs.get(key).map(Box::as_ref);
        }
        if let Some(tx) = &mut delivery {
            frame.sink = Some((tx.id, &mut *tx.sink));
        }
        if let Some(child) = &branch {
            frame.candidate = Some(child.0.slots.clone());
        }
        frame.registers = std::mem::take(&mut self.registers);
        frame.pending = std::mem::take(&mut self.pending);
        let result = frame.run(declaration, view, inputs);
        frame.registers.clear();
        frame.pending.clear();
        self.registers = std::mem::take(&mut frame.registers);
        self.pending = std::mem::take(&mut frame.pending);
        let committed = result.with_context(|| format!("programs.{key} failed before commit"))?;
        if let Some(child) = branch {
            child.0.slots = frame
                .candidate
                .context("missing branch state after execution")?;
        } else {
            self.state.slots = frame.candidate;
        }
        if let Some(tx) = delivery {
            tx.commit();
        }
        Ok(committed)
    }
}
#[cfg(test)]
mod generation_tests;
