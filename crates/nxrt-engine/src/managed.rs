//! Direct invocation of a workflow's opaque graph components. The caller
//! selects the component and supplies tensor arguments. This API does not
//! interpret workflow steps or authorize package entrypoints.
use anyhow::{Context, Result, ensure};
use nxrt_metadata::{BranchAccess, SlotInitializer, WorkflowView};
use nxrt_session::{
    Tensor,
    state::{
        BoundInvocation, InvocationSession, InvocationType, SharedStateInput, SlotBinding,
        StateHandle, StateSlots, StateValue, StateVersion,
    },
};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

struct BundlePolicy {
    blocked_branch: Option<String>,
}

/// Immutable binding plan and its exclusively owned graph executors.
pub struct ManagedComponents {
    policy: Arc<BundlePolicy>,
    slots: BTreeMap<String, (SlotInitializer, SharedStateInput)>,
    components: BTreeMap<String, BoundInvocation>,
}

/// A caller-owned publication scope. Dropping the last owner releases the
/// bundle. An independent branch shares immutable values at one committed cut.
pub struct ManagedState {
    policy: Arc<BundlePolicy>,
    head: StateHandle<StateSlots>,
}

impl ManagedState {
    pub fn version(&self) -> Result<StateVersion> {
        Ok(self.head.version()?)
    }

    pub fn fork(&self) -> Result<Self> {
        if let Some(group) = &self.policy.blocked_branch {
            anyhow::bail!(
                "slot_groups.{group}.recovery.branch_access denies branching this bundle"
            );
        }
        Ok(Self {
            policy: self.policy.clone(),
            head: self.head.pin()?.fork(),
        })
    }
}

impl ManagedComponents {
    /// Sessions must be exactly the components referenced by the slots.
    /// Graphs prove type, lineage and constraints. A shared name alone
    /// cannot authorize cross-session sharing.
    pub fn bind(
        view: WorkflowView<'_>,
        mut sessions: BTreeMap<String, InvocationSession>,
    ) -> Result<Self> {
        let bindings = view.slot_bindings().map_err(anyhow::Error::msg)?;
        ensure!(
            !bindings.is_empty(),
            "declare slot_groups before binding managed components"
        );
        ensure!(
            view.program.state.is_empty() && view.program.effects.is_empty(),
            "direct opaque execution cannot coordinate workflow tensor state or external effects"
        );
        let mut slots = BTreeMap::new();
        let mut blocked_branch = None;
        for (group, g) in &view.program.slot_groups {
            ensure!(
                g.extension.is_none() && g.checkpoint.is_none() && g.retention.is_none(),
                "slot_groups.{group} requires an extension, checkpoint or retention service unavailable for direct invocation"
            );
            if g.recovery.branch_access == BranchAccess::Denied {
                blocked_branch.get_or_insert_with(|| group.clone());
            }
            for (id, slot) in &g.binding.slots {
                let mut shared: Option<SharedStateInput> = None;
                for (component, b) in &slot.bindings {
                    let path =
                        format!("slot_groups.{group}.binding.slots.{id}.bindings.{component}");
                    let session = sessions
                        .get(component)
                        .with_context(|| format!("{path} requires a graph session"))?;
                    let ty = &slot.value_type;
                    for (ports, name) in [
                        (session.inputs(), Some(&b.input)),
                        (session.outputs(), b.successor.as_ref()),
                    ] {
                        let Some(name) = name else { continue };
                        let port = ports.iter().find(|p| &p.name == name).with_context(|| {
                            format!("{path} references missing graph port {name:?}")
                        })?;
                        ensure!(
                            matches!(&port.kind, InvocationType::State{domain,name,..}
                            if domain == &ty.domain && name == &ty.name),
                            "{path} expects {}::{} on {name:?}, graph declares {:?}",
                            ty.domain,
                            ty.name,
                            port.kind
                        );
                    }
                    let input = session.shared_state_input(&b.input)?;
                    shared = Some(match shared {
                        None => input,
                        Some(previous) => previous.intersect(input).with_context(|| {
                            format!("{path} conflicts with earlier bindings of {id}")
                        })?,
                    });
                }
                slots.insert(
                    id.clone(),
                    (slot.initializer, shared.context("missing slot binding")?),
                );
            }
        }
        let mut components = BTreeMap::new();
        for (name, ports) in bindings {
            let c = &view.components[name];
            ensure!(
                c.effects.is_empty() && c.cache_affects_state.is_empty(),
                "direct invocation of {name} cannot manage external dependencies"
            );
            let session = sessions
                .remove(name)
                .with_context(|| format!("missing session for {name}"))?;
            let args = ports
                .into_iter()
                .map(|(slot, b)| SlotBinding {
                    slot,
                    input: &b.input,
                    successor: b.successor.as_deref(),
                })
                .collect::<Vec<_>>();
            let bound = session
                .bind_slots(&args)
                .with_context(|| format!("invalid slot lineage in {name}"))?;
            components.insert(name.to_owned(), bound);
        }
        ensure!(
            sessions.is_empty(),
            "unbound sessions {:?}, supply only components used by slots",
            sessions.keys()
        );
        Ok(Self {
            policy: Arc::new(BundlePolicy { blocked_branch }),
            slots,
            components,
        })
    }

    /// Supply precisely the declared required values. Nothing is published
    /// if even one initializer fails.
    pub fn start(&self, initial: &[(&str, StateValue)]) -> Result<ManagedState> {
        let mut supplied = BTreeMap::new();
        for (id, value) in initial {
            ensure!(
                matches!(self.slots.get(*id), Some((SlotInitializer::Required, _))),
                "slot {id:?} does not declare a required input"
            );
            ensure!(
                supplied.insert(*id, value).is_none(),
                "duplicate initial value for slot {id}"
            );
        }
        let mut values = Vec::with_capacity(self.slots.len());
        for (id, (init, input)) in &self.slots {
            let value = match init {
                SlotInitializer::Empty => input
                    .empty()
                    .with_context(|| format!("initializing slot {id}"))?,
                SlotInitializer::Required => {
                    let value = supplied
                        .get(id.as_str())
                        .copied()
                        .with_context(|| format!("missing initial value for slot {id}"))?;
                    input
                        .validate(value)
                        .with_context(|| format!("invalid initial value for slot {id}"))?;
                    value.clone()
                }
            };
            values.push((id.as_str(), value));
        }
        Ok(ManagedState {
            policy: self.policy.clone(),
            head: StateSlots::start(&values)?,
        })
    }

    /// Readers pin one cut. A writer publishes every selected successor
    /// together before exposing any tensor output.
    pub fn run(
        &mut self,
        component: &str,
        state: &ManagedState,
        tensors: &[(&str, &Tensor)],
    ) -> Result<HashMap<String, Tensor>> {
        ensure!(
            Arc::ptr_eq(&self.policy, &state.policy),
            "foreign managed state, start a bundle with this program"
        );
        let invocation = self
            .components
            .get_mut(component)
            .with_context(|| format!("unknown managed component {component:?}"))?;
        let base = state.head.pin()?;
        let result = if invocation.is_read_only() {
            invocation.read(&base, tensors)
        } else {
            invocation.run(state.head.reserve(base.version())?, tensors)
        }
        .with_context(|| format!("running managed component {component}"))?;
        Ok(result.outputs)
    }
}
