//! Explicit trust for pure tensor steps. No driver or EP fallback.
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Discovery validates parameters without opening a session or allocating scratch.
pub trait StepProvider: Send + Sync {
    fn resolve(&self, parameters: &Parameters) -> Outcome<StepCandidate>;
}

type Prepare = dyn Fn(&HostTensorAllocator) -> Result<Box<dyn PreparedStep>> + Send + Sync;

pub struct StepCandidate {
    pub signature: Signature,
    pub prepare: Box<Prepare>,
}

/// A submitted operation owns its event, scratch and output leases. The
/// interpreter retains the input tensors and prepared step until wait returns.
/// Complete or drain all submitted work even on cancellation or error.
pub trait StepEvent: Send {
    fn wait(self: Box<Self>, cancelled: &dyn Fn() -> bool) -> Result<Vec<Tensor>>;
}

/// Return tensors in lexical output-port order. Synchronous calls allocate no event.
pub enum StepCompletion {
    Ready(Vec<Tensor>),
    Pending(Box<dyn StepEvent>),
}

pub trait PreparedStep: Send + Sync {
    /// Offer a bound operation to whole-program device compilation.
    fn device_operation(&self) -> Option<DeviceOperation> {
        None
    }

    /// Explicitly opt individual ports into direct device views. The runtime
    /// never stages an incompatible view to Host implicitly.
    fn accepts_input(&self, _port: &str, input: &Tensor) -> bool {
        input.device().is_host_accessible()
    }

    /// Borrow arguments for submission only. Retain no borrowed descriptors.
    /// A failed submission must drain any work it already submitted.
    fn invoke(
        &self,
        allocator: &HostTensorAllocator,
        inputs: &[(&str, &Tensor)],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<StepCompletion>;
}

#[derive(Clone)]
struct Registration {
    provider: Arc<dyn StepProvider>,
    live: Arc<AtomicBool>,
}

/// Clones copy the set of registrations and share their revocation guards.
#[derive(Default, Clone)]
pub struct StepRegistry(Names<Registration>);
impl std::fmt::Debug for StepRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.0.keys()).finish()
    }
}
impl StepRegistry {
    pub fn register(&mut self, contract: &str, provider: Arc<dyn StepProvider>) -> Result<()> {
        validate_contract(contract)?;
        ensure!(
            !self
                .0
                .get(contract)
                .is_some_and(|r| r.live.load(Ordering::Acquire)),
            "step {contract} already registered, revoke it first"
        );
        self.0.insert(
            contract.into(),
            Registration {
                provider,
                live: Arc::new(AtomicBool::new(true)),
            },
        );
        Ok(())
    }
    pub fn revoke(&mut self, contract: &str) -> bool {
        self.0
            .remove(contract)
            .is_some_and(|r| r.live.swap(false, Ordering::AcqRel))
    }
    pub fn resolve(&self, checked: &CheckedDocument) -> StepBindings {
        let mut bindings = StepBindings::default();
        for (key, component) in &checked.document().components {
            let Component::Host {
                host, parameters, ..
            } = component
            else {
                continue;
            };
            let Some(reg) = self.0.get(host) else {
                continue;
            };
            let live = reg.live.clone();
            let candidate = active(&live, host).and_then(|()| reg.provider.resolve(parameters));
            bindings.choices.insert(
                key.clone(),
                Arc::new(Choice {
                    contract: host.clone(),
                    parameters: parameters.clone(),
                    candidate,
                    live,
                }),
            );
        }
        bindings
    }
}
fn active(live: &AtomicBool, id: &str) -> Outcome<()> {
    if live.load(Ordering::Acquire) {
        Ok(())
    } else {
        Err(Issue::Unavailable(format!(
            "step {id} revoked, register and prepare again"
        )))
    }
}
struct Choice {
    contract: String,
    parameters: Parameters,
    candidate: Outcome<StepCandidate>,
    live: Arc<AtomicBool>,
}

/// Immutable per-declaration snapshot shared by inspection and preparation.
#[derive(Clone, Default)]
pub struct StepBindings {
    pub(super) placement: Option<(
        Arc<dyn crate::native_decode::HostPlacement>,
        crate::ProcessorAllocationScope,
    )>,
    choices: Names<Arc<Choice>>,
    // Only interfaces validated by the inspecting host for this declaration.
    pub(crate) adapters: Vec<Interface>,
    disabled: std::collections::BTreeSet<String>,
}
impl Environment for StepBindings {
    fn driver(&self, contract: &str, view: &Interface, programs: &Names<Program>) -> Outcome<()> {
        if self.disabled.contains(contract) {
            return Err(Issue::Unavailable(format!(
                "enable application driver {contract} in EngineConfig"
            )));
        }
        if self.adapters.contains(view) {
            return Ok(());
        }
        NativeDrivers.driver(contract, view, programs)
    }
    fn protocol(&self, id: &str, output: &Output) -> Outcome<()> {
        NativeDrivers.protocol(id, output)
    }
    fn host(&self, key: &str, id: &str, params: &Parameters) -> Outcome<Signature> {
        let Some(choice) = self.choices.get(key) else {
            return EmptyEnvironment.host(key, id, params);
        };
        if choice.contract != id || &choice.parameters != params {
            return Err(Issue::Invalid(format!(
                "step {id} changed, resolve the new declaration"
            )));
        }
        active(&choice.live, id)?;
        let sig = &choice.candidate.as_ref().map_err(Clone::clone)?.signature;
        if !sig.defaults.is_empty() || !sig.effects.is_empty() || !sig.state_inputs.is_empty() {
            return Err(Issue::Unavailable(format!(
                "step {id} requires support beyond pure tensor ports"
            )));
        }
        Ok(sig.clone())
    }
}
impl StepBindings {
    pub(crate) fn placed(
        mut self,
        policy: Option<Arc<dyn crate::native_decode::HostPlacement>>,
        scope: &crate::ProcessorAllocationScope,
    ) -> Self {
        self.placement = policy.map(|p| (p, scope.clone()));
        self
    }
    pub(crate) fn for_worker(&self, scope: &crate::ProcessorAllocationScope) -> Self {
        self.clone()
            .placed(self.placement.as_ref().map(|(p, _)| p.clone()), scope)
    }
    pub(crate) fn configure(mut self, disabled: std::collections::BTreeSet<String>) -> Self {
        self.disabled = disabled;
        self
    }
    pub(crate) fn enabled(&self, contract: &str) -> bool {
        !self.disabled.contains(contract)
    }
    /// Assembly and execution can use different driver and step environments.
    /// Reuse only graph facts when a registration or driver policy changes.
    pub(crate) fn refresh(&self, old: &ResolvedPackage) -> Outcome<Option<ResolvedPackage>> {
        let doc = old.declaration().document();
        let changed = old.interfaces().iter().any(|(key, status)| {
            let view = &doc.interfaces[key];
            view.contract
                .as_ref()
                .is_some_and(|id| self.driver(id, view, &doc.programs).is_ok() != status.is_ok())
        });
        if !changed
            && !old
                .components()
                .iter()
                .any(|(key, status)| status.is_err() && self.choices.contains_key(key))
        {
            return Ok(None);
        }
        let mut facts = Names::new();
        for (key, status) in old.components() {
            if let Ok(sig) = status
                && matches!(
                    old.declaration().document().components[key],
                    Component::Graph { .. }
                )
            {
                facts.insert(key.clone(), sig.clone());
            }
        }
        old.declaration()
            .clone()
            .resolve(&Graphs(&Names::new(), &facts, self))
            .map(Some)
    }
    pub(super) fn select(&mut self, needed: &std::collections::BTreeSet<&str>) {
        self.choices.retain(|key, _| needed.contains(key.as_str()));
    }
    pub(super) fn bind_step(
        &self,
        key: &str,
        allocator: &HostTensorAllocator,
    ) -> Result<BoundStep> {
        let choice = self
            .choices
            .get(key)
            .context("resolve the requested step before binding")?;
        active(&choice.live, &choice.contract)?;
        let candidate = choice.candidate.as_ref().map_err(Clone::clone)?;
        let step = (candidate.prepare)(allocator)
            .with_context(|| format!("prepare components.{key} ({})", choice.contract))?;
        active(&choice.live, &choice.contract)?;
        Ok(BoundStep {
            step,
            live: choice.live.clone(),
            contract: choice.contract.clone(),
        })
    }
}
pub(super) struct BoundStep {
    pub step: Box<dyn PreparedStep>,
    live: Arc<AtomicBool>,
    contract: String,
}
impl BoundStep {
    pub fn check(&self) -> Outcome<()> {
        active(&self.live, &self.contract)
    }
}
