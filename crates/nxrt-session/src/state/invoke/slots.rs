//! Optional named bindings for native state. A caller chooses the transaction
//! boundary by placing values in one handle. Grouping and retention are separate.
use super::*;
use crate::state::{StateHandle, VersionPin, WriteTicket};

/// One local input, with an optional explicit successor for the logical slot.
#[derive(Clone, Copy, Debug)]
pub struct SlotBinding<'a> {
    pub slot: &'a str,
    pub input: &'a str,
    pub successor: Option<&'a str>,
}

/// One immutable version of a caller-defined atomic bundle.
#[derive(Clone)]
pub struct StateSlots(HashMap<Arc<str>, StateValue>);

impl StateSlots {
    pub fn start(values: &[(&str, StateValue)]) -> Result<StateHandle<Self>> {
        let mut slots = HashMap::with_capacity(values.len());
        for (slot, value) in values {
            if slot.is_empty() || slots.insert(Arc::from(*slot), value.clone()).is_some() {
                return Err(rejected(format!(
                    "invalid or repeated slot {slot:?}, initialize each named slot once"
                )));
            }
        }
        if slots.is_empty() {
            return Err(rejected("provide at least one initial state slot".into()));
        }
        Ok(StateHandle::new(Self(slots)))
    }

    pub fn get(&self, slot: &str) -> Result<&StateValue> {
        self.0.get(slot).ok_or_else(|| {
            rejected(format!(
                "missing slot {slot:?}, initialize it before running this entrypoint"
            ))
        })
    }
}

struct Resolved {
    slot: String,
    input: String,
    successor: Option<String>,
}

pub struct BoundInvocation {
    session: InvocationSession,
    bindings: Box<[Resolved]>,
    selected: HashSet<ValueId>,
}

/// The exact version used by a reader or committed by a writer.
pub struct SlotResults {
    pub outputs: HashMap<String, Tensor>,
    pub state: VersionPin<StateSlots>,
}

/// Owned synchronous results stay private through cancellation and commit.
#[must_use = "publish the complete bundle or drop to abort"]
pub struct PendingInvocation {
    ticket: WriteTicket<StateSlots>,
    candidate: StateSlots,
    outputs: HashMap<String, Tensor>,
}

impl PendingInvocation {
    pub fn publish(self) -> Result<SlotResults> {
        let state = self.ticket.publish_pinned(self.candidate)?;
        Ok(SlotResults {
            state,
            outputs: self.outputs,
        })
    }
}

impl InvocationSession {
    /// Resolve the entrypoint once. Every state input has an explicit role.
    /// An update requires a named descendant of this exact input, even
    /// when two slots happen to share their owner or geometry.
    pub fn bind_slots(self, bindings: &[SlotBinding<'_>]) -> Result<BoundInvocation> {
        let mut slots = HashMap::new();
        let mut inputs = HashMap::new();
        let mut selected = HashSet::new();
        let mut resolved = Vec::with_capacity(bindings.len());
        let updated = self
            .plan()
            .source_operations()
            .filter_map(|op| match op {
                KvOp::Update {
                    past: KvSource::Native(id),
                    ..
                } => Some(id),
                _ => None,
            })
            .collect::<HashSet<_>>();
        let outputs = self
            .outputs
            .iter()
            .map(|p| (p.name.as_str(), p))
            .collect::<HashMap<_, _>>();
        for (i, binding) in bindings.iter().enumerate() {
            let SlotBinding {
                slot,
                input,
                successor,
            } = *binding;
            if slot.is_empty() {
                return Err(rejected(format!(
                    "binding {i} for {input:?} needs a nonempty slot name"
                )));
            }
            if let Some(first) = slots.insert(slot, i) {
                return Err(rejected(format!(
                    "bindings {first} and {i} both target slot {slot:?}, bind it once"
                )));
            }
            let (root, _, _) = self.state_input(input)?;
            if let Some(first) = inputs.insert(root, i) {
                return Err(rejected(format!(
                    "bindings {first} and {i} both use state input {input:?}, bind it once"
                )));
            }
            if let Some(name) = successor {
                let Some(port) = outputs
                    .get(name)
                    .filter(|p| p.root == Some(root) && p.id != root)
                else {
                    return Err(rejected(format!(
                        "slot {slot:?} cannot publish {name:?}, choose a state output descended from input {input:?}"
                    )));
                };
                selected.insert(port.id);
            } else if updated.contains(&root) {
                return Err(rejected(format!(
                    "slot {slot:?} advances input {input:?}, select an explicit successor or use raw invocation"
                )));
            }
            resolved.push(Resolved {
                slot: slot.into(),
                input: input.into(),
                successor: successor.map(str::to_owned),
            });
        }
        if let Some(p) = self
            .inputs
            .iter()
            .find(|p| p.root.is_some() && !inputs.contains_key(&p.id))
        {
            return Err(rejected(format!(
                "missing slot for state input {:?}, bind every state input",
                p.name
            )));
        }
        Ok(BoundInvocation {
            session: self,
            bindings: resolved.into_boxed_slice(),
            selected,
        })
    }
}

impl BoundInvocation {
    /// A reader needs only a pin and cannot publish a new version.
    pub fn is_read_only(&self) -> bool {
        self.selected.is_empty()
    }

    /// Discover the signature and construct initial values after binding.
    pub fn session(&self) -> &InvocationSession {
        &self.session
    }

    fn evaluate(
        &mut self,
        base: &StateSlots,
        tensors: &[(&str, &Tensor)],
    ) -> Result<InvocationOutputs> {
        let values = self
            .bindings
            .iter()
            .map(|b| Ok((b.input.as_str(), base.get(&b.slot)?)))
            .collect::<Result<Vec<_>>>()?;
        self.session
            .invoke_selected(tensors, &values, Some(&self.selected))
    }

    /// A read observes the supplied pin, even while a writer is active.
    pub fn read(
        &mut self,
        base: &VersionPin<StateSlots>,
        tensors: &[(&str, &Tensor)],
    ) -> Result<SlotResults> {
        if !self.selected.is_empty() {
            return Err(rejected(
                "this entrypoint updates state, reserve a write ticket and call run".into(),
            ));
        }
        let result = self.evaluate(base.get(), tensors)?;
        Ok(SlotResults {
            outputs: result.tensors,
            state: base.clone(),
        })
    }

    pub fn run(
        &mut self,
        ticket: WriteTicket<StateSlots>,
        tensors: &[(&str, &Tensor)],
    ) -> Result<SlotResults> {
        self.stage(ticket, tensors)?.publish()
    }

    /// Evaluate against one immutable base and retain all results privately.
    /// Unselected sibling outputs are dropped. Untouched slots keep their pins.
    pub fn stage(
        &mut self,
        ticket: WriteTicket<StateSlots>,
        tensors: &[(&str, &Tensor)],
    ) -> Result<PendingInvocation> {
        if self.selected.is_empty() {
            return Err(rejected(
                "read-only entrypoint, call read with a pinned version".into(),
            ));
        }
        ticket.ensure_active()?;
        let base = ticket.base().get();
        let mut result = self.evaluate(base, tensors)?;
        ticket.ensure_active()?;
        let mut candidate = base.clone();
        for b in &self.bindings {
            if let Some(name) = &b.successor {
                let value = result.states.remove(name).ok_or_else(|| {
                    rejected(format!(
                        "missing successor {name:?} for slot {:?}, check the execution result",
                        b.slot
                    ))
                })?;
                *candidate
                    .0
                    .get_mut(b.slot.as_str())
                    .expect("resolved in evaluate") = value;
            }
        }
        Ok(PendingInvocation {
            ticket,
            candidate,
            outputs: result.tensors,
        })
    }
}
