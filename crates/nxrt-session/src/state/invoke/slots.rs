//! Optional named bindings for native state. A caller chooses the transaction
//! boundary by placing values in one handle. Grouping and retention are separate.
use super::*;
mod frame;
use crate::state::{
    FixedBundleProgram, FixedBundleStep, FixedBundleVersion, StateHandle, VersionPin, WriteTicket,
};
pub use frame::SlotFrame;

/// One local input, with an optional explicit successor for the logical slot.
#[derive(Clone, Copy, Debug)]
pub struct SlotBinding<'a> {
    pub slot: &'a str,
    pub input: &'a str,
    pub successor: Option<&'a str>,
}

/// Borrow an ordinary tensor from the previous invocation for this input.
/// Stateful ports are connected separately by [SlotBinding].
#[derive(Clone, Copy, Debug)]
pub struct TensorLink<'a> {
    pub output: &'a str,
    pub input: &'a str,
}

impl TensorLink<'_> {
    fn resolve<'a>(&self, outputs: &'a HashMap<String, SessionOutput>) -> Result<&'a Tensor> {
        let Self { output, input } = self;
        outputs.get(*output).and_then(SessionOutput::as_tensor)
            .ok_or_else(|| rejected(format!(
                "cannot link output {output:?} to input {input:?}, select a tensor output of the preceding invocation"
            )))
    }

    pub(in crate::state) fn with_fixed_inputs<'a, R>(
        outputs: &HashMap<String, SessionOutput>,
        target: &mut FixedBundleProgram,
        links: &[TensorLink<'_>],
        tensors: StateInputs<'a>,
        run: impl FnOnce(&mut FixedBundleProgram, usize, &[nxrt_ep_api::TensorView<'_>]) -> R,
    ) -> Result<R> {
        let linked = links
            .iter()
            .map(|link| Ok((link.input, link.resolve(outputs)?.borrow_host()?)));
        let extra = tensors
            .iter()
            .map(|(name, input)| Ok((name, input.host()?)));
        target.with_host_inputs(linked.chain(extra), run)
    }
}

/// One immutable version of a caller-defined atomic bundle.
/// Optional application data travels with the same pin, fork and restore.
/// Keep it immutable, including through shared references. It never enters
/// the graph or the provider. Only the caller knows the value at a cut.
#[derive(Clone)]
pub struct StateSlots<C = ()>(HashMap<Arc<str>, StateValue>, C);

impl StateSlots {
    pub(in crate::state) fn slot_count(&self) -> usize {
        self.0.len()
    }

    pub fn start(values: &[(&str, StateValue)]) -> Result<StateHandle<Self>> {
        Ok(StateHandle::new(Self::new(values)?))
    }

    /// Prepare an owned bundle for a caller that already has a transaction.
    pub fn new(values: &[(&str, StateValue)]) -> Result<Self> {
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
        Ok(Self(slots, ()))
    }

    /// Attach application data before creating a [StateHandle]. Each
    /// subsequent write requires an explicit successor via
    /// [PendingInvocation::publish_with] or [SlotTrajectory::publish_with].
    pub fn with_carry<C>(self, carry: C) -> StateSlots<C> {
        StateSlots(self.0, carry)
    }
}

impl<C> StateSlots<C> {
    /// Application data committed at exactly this version.
    pub fn carry(&self) -> &C {
        &self.1
    }

    pub(in crate::state) fn lookup(&self, slot: &str) -> Option<&StateValue> {
        self.0.get(slot)
    }

    pub fn get(&self, slot: &str) -> Result<&StateValue> {
        self.lookup(slot).ok_or_else(|| {
            rejected(format!(
                "missing slot {slot:?}, initialize it before running this entrypoint"
            ))
        })
    }
}

struct Resolved {
    slot: String,
    input: String,
    /// Index of the selected output, including its exact transition proof.
    successor: Option<usize>,
}

pub struct BoundInvocation {
    session: InvocationSession,
    bindings: Box<[Resolved]>,
    selected: HashSet<ValueId>,
}

/// Named ordinary outputs paired with the exact version used by a reader
/// or committed by a writer. The state can remain in its device bank.
pub struct SlotResults<T = StateSlots> {
    pub outputs: HashMap<String, SessionOutput>,
    pub state: VersionPin<T>,
}

struct Candidate {
    state: StateSlots,
    outputs: HashMap<String, SessionOutput>,
}

/// Owned synchronous results stay private through cancellation and commit.
#[must_use = "publish the complete bundle or drop to abort"]
pub struct PendingInvocation<T = StateSlots> {
    ticket: WriteTicket<T>,
    point: Candidate,
}

impl<T> PendingInvocation<T> {
    pub(in crate::state) fn from_fixed(
        ticket: WriteTicket<T>,
        state: StateSlots,
        outputs: HashMap<String, SessionOutput>,
    ) -> Self {
        Self {
            ticket,
            point: Candidate { state, outputs },
        }
    }

    /// Run a fixed program on the latest private slots. The program must
    /// bind the entire group. Inspect ordinary outputs before this call.
    /// Only state crosses this boundary and any failure aborts the chain.
    pub fn plan_fixed(self, target: &mut FixedBundleProgram) -> Result<FixedBundleStep<'_, T>> {
        target.plan_private_host(self.ticket, self.point.state, 0)
    }

    /// Plan a fixed step with the private slots, linked outputs and additional
    /// Host feeds. The callback receives ordinary inputs in graph order and
    /// a transfer budget covering all of them plus state. Borrowed views last
    /// only through the callback. A submitted operation can outlive it.
    pub fn with_fixed<'a, R, E: From<crate::SessionError>>(
        self,
        target: &mut FixedBundleProgram,
        links: &[TensorLink<'_>],
        tensors: impl Into<StateInputs<'a>>,
        run: impl FnOnce(
            FixedBundleStep<'_, T>,
            &[nxrt_ep_api::TensorView<'_>],
        ) -> std::result::Result<R, E>,
    ) -> std::result::Result<R, E> {
        self.ticket
            .ensure_active()
            .map_err(crate::SessionError::from)?;
        let Candidate { state, outputs } = self.point;
        TensorLink::with_fixed_inputs(
            &outputs,
            target,
            links,
            tensors.into(),
            |target, bytes, inputs| {
                run(target.plan_private_host(self.ticket, state, bytes)?, inputs)
            },
        )?
    }

    /// Provisional outputs for the decision maker. Drop to abort.
    /// Deliver results to consumers only after successful publication.
    pub fn inspect(&self) -> Result<&HashMap<String, SessionOutput>> {
        self.ticket.ensure_active()?;
        Ok(&self.point.outputs)
    }

    /// Run another session under the original ticket. It sees the latest
    /// private slots and may also borrow ordinary outputs from the last call.
    /// Only its ordinary results survive. Any error aborts the entire attempt.
    /// For an existing slot writer, [PendingInvocation::retain] preserves selectable cuts.
    pub fn then<'a>(
        mut self,
        next: &mut BoundInvocation,
        links: &[TensorLink<'_>],
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<Self> {
        let tensors = tensors.into();
        let mut linked;
        let feeds = if links.is_empty() {
            tensors
        } else {
            linked = tensors.arguments(tensors.iter().len() + links.len());
            for (name, value) in tensors.iter() {
                linked.push(name, value)?;
            }
            for link in links {
                let value = link.resolve(&self.point.outputs)?;
                linked.push(link.input, Input::Tensor(value))?;
            }
            linked.state_inputs()
        };
        let mut result = next.evaluate_checked(&self.ticket, &self.point.state, feeds)?;
        next.replace(&mut self.point.state, &mut result);
        self.point.outputs = result.outputs;
        Ok(self)
    }
}

impl PendingInvocation<FixedBundleVersion> {
    /// Commit the completed Host step and retire all fixed writer aliases
    /// in one decision. Keep the returned handle for subsequent slot calls.
    pub fn publish_to_host(self) -> Result<(StateHandle<StateSlots>, SlotResults)> {
        let (head, state) = self.ticket.publish_into(self.point.state)?;
        Ok((
            head,
            SlotResults {
                state,
                outputs: self.point.outputs,
            },
        ))
    }
}

impl PendingInvocation {
    pub fn publish(self) -> Result<SlotResults> {
        self.publish_with(())
    }
}

impl<C> PendingInvocation<StateSlots<C>> {
    /// Publish both the private graph results and the caller's successor
    /// in one epoch. Prepare the carry privately. Cancellation can still
    /// win until publication, so defer external effects until success.
    pub fn publish_with(self, carry: C) -> Result<SlotResults<StateSlots<C>>> {
        let state = self
            .ticket
            .publish_pinned(self.point.state.with_carry(carry))?;
        Ok(SlotResults {
            state,
            outputs: self.point.outputs,
        })
    }

    /// Opt into retaining exact invocation boundaries under this reservation.
    /// The current result counts as one cut, including all preceding
    /// [Self::then] calls. Earlier intermediate results cannot be selected.
    pub fn retain(self, limit: NonZeroUsize) -> SlotTrajectory<C> {
        SlotTrajectory::new(self.ticket, limit, self.point)
    }
}

mod chunk;
pub use chunk::PendingAppendChunk;
mod trajectory;
pub use trajectory::{SlotRecovery, SlotTrajectory};

impl InvocationSession {
    /// Resolve the entrypoint once. Every state input has an explicit role.
    /// An update requires a named descendant of this exact input, even
    /// when two slots happen to share their owner or geometry.
    pub fn bind_slots(mut self, bindings: &[SlotBinding<'_>]) -> Result<BoundInvocation> {
        let mut slots = HashMap::new();
        let mut inputs = HashMap::new();
        let mut selected = HashSet::new();
        let mut resolved = Vec::with_capacity(bindings.len());
        let outputs = self
            .outputs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.as_str(), i))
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
            let (source, _) = self.state_input(input)?;
            let root = source.id;
            if let Some(first) = inputs.insert(root, i) {
                return Err(rejected(format!(
                    "bindings {first} and {i} both use state input {input:?}, bind it once"
                )));
            }
            let successor = if let Some(name) = successor {
                let Some(&index) = outputs.get(name).filter(|&&i| {
                    let p = &self.outputs[i];
                    p.lineage.is_some_and(|v| v.root == root) && p.id != root
                }) else {
                    return Err(rejected(format!(
                        "slot {slot:?} cannot publish {name:?}, choose a state output descended from input {input:?}"
                    )));
                };
                selected.insert(self.outputs[index].id);
                Some(index)
            } else if source.lineage.is_some_and(|v| v.updated) {
                return Err(rejected(format!(
                    "slot {slot:?} advances input {input:?}, select an explicit successor or use raw invocation"
                )));
            } else {
                None
            };
            resolved.push(Resolved {
                slot: slot.into(),
                input: input.into(),
                successor,
            });
        }
        if let Some(p) = self
            .inputs
            .iter()
            .find(|p| p.lineage.is_some() && !inputs.contains_key(&p.id))
        {
            return Err(rejected(format!(
                "missing slot for state input {:?}, bind every state input",
                p.name
            )));
        }
        if let Execution::Fixed(plan) = &mut self.execution {
            plan.bind_slots(bindings);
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

    /// See [InvocationSession::park_fixed_feedback]. A private frame
    /// holds an exclusive borrow until all of its steps are finished.
    pub fn park_fixed_feedback(&mut self) -> Option<nxrt_ep_api::state_region::FeedbackStorage> {
        self.session.park_fixed_feedback()
    }

    fn evaluate<C>(
        &mut self,
        base: &StateSlots<C>,
        tensors: StateInputs<'_>,
    ) -> Result<InvocationOutputs> {
        let values = self
            .bindings
            .iter()
            .map(|b| Ok((b.input.as_str(), base.get(&b.slot)?)))
            .collect::<Result<Vec<_>>>()?;
        let result = self
            .session
            .invoke_selected(tensors, &values, Some(&self.selected))?;
        // Validate all successors before changing any member. Binding proved
        // distinct successor lineages and evaluate resolved every input.
        for b in &self.bindings {
            if let Some(index) = b.successor
                && !result
                    .states
                    .contains_key(&self.session.outputs[index].name)
            {
                let name = &self.session.outputs[index].name;
                return Err(rejected(format!(
                    "missing successor {name:?} for slot {:?}, check the execution result",
                    b.slot
                )));
            }
        }
        Ok(result)
    }

    /// A read observes the supplied pin, even while a writer is active.
    pub fn read<'a, C>(
        &mut self,
        base: &VersionPin<StateSlots<C>>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<SlotResults<StateSlots<C>>> {
        if !self.selected.is_empty() {
            return Err(rejected(
                "this entrypoint updates state, reserve a write ticket and call run".into(),
            ));
        }
        let result = self.evaluate(base.get(), tensors.into())?;
        Ok(SlotResults {
            outputs: result.outputs,
            state: base.clone(),
        })
    }

    pub fn run<'a>(
        &mut self,
        ticket: WriteTicket<StateSlots>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<SlotResults> {
        self.stage(ticket, tensors)?.publish()
    }

    /// Evaluate against one immutable base and retain all results privately.
    /// Unselected sibling outputs are dropped. Untouched slots keep their pins.
    pub fn stage<'a, C>(
        &mut self,
        ticket: WriteTicket<StateSlots<C>>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<PendingInvocation<StateSlots<C>>> {
        let point = self.stage_candidate(&ticket, ticket.base().get(), tensors.into())?;
        Ok(PendingInvocation { ticket, point })
    }

    /// Run from an exact Host checkpoint without touching the source device
    /// or moving its writer first. The ticket stays with the private results.
    /// On error or drop, reserve again against the original version.
    pub fn stage_from_fixed<'a>(
        &mut self,
        ticket: WriteTicket<FixedBundleVersion>,
        checkpoint: &VersionPin<StateSlots>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<PendingInvocation<FixedBundleVersion>> {
        checkpoint.version().check(ticket.base().version())?;
        let point = self.stage_candidate(&ticket, checkpoint.get(), tensors.into())?;
        Ok(PendingInvocation { ticket, point })
    }

    fn stage_candidate<T, C>(
        &mut self,
        ticket: &WriteTicket<T>,
        base: &StateSlots<C>,
        tensors: StateInputs<'_>,
    ) -> Result<Candidate> {
        let mut result = self.evaluate_writer(ticket, base, tensors)?;
        // Only graph slots advance during execution. Never duplicate or
        // implicitly reuse the application data from an earlier cut.
        let mut state = StateSlots(base.0.clone(), ());
        self.replace(&mut state, &mut result);
        Ok(Candidate {
            state,
            outputs: result.outputs,
        })
    }

    fn evaluate_writer<T, C>(
        &mut self,
        ticket: &WriteTicket<T>,
        base: &StateSlots<C>,
        tensors: StateInputs<'_>,
    ) -> Result<InvocationOutputs> {
        if self.selected.is_empty() {
            return Err(rejected(
                "read-only entrypoint, call read with a pinned version".into(),
            ));
        }
        self.evaluate_checked(ticket, base, tensors)
    }

    // A chain can end in a read of private state. Only the first call
    // needs a successor to justify the original write reservation.
    fn evaluate_checked<T, C>(
        &mut self,
        ticket: &WriteTicket<T>,
        base: &StateSlots<C>,
        tensors: StateInputs<'_>,
    ) -> Result<InvocationOutputs> {
        ticket.ensure_active()?;
        let result = self.evaluate(base, tensors)?;
        ticket.ensure_active()?;
        Ok(result)
    }

    /// Advance a private workflow frame. The caller owns publication of the
    /// complete turn. Copy the slot map only on the first write to a shared
    /// cut. A reader never changes the frame.
    pub fn apply<'a>(
        &mut self,
        frame: &mut Arc<StateSlots>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<HashMap<String, SessionOutput>> {
        let mut result = self.evaluate(frame, tensors.into())?;
        if !self.is_read_only() {
            self.replace(Arc::make_mut(frame), &mut result);
        }
        Ok(result.outputs)
    }

    fn replace(&self, candidate: &mut StateSlots, result: &mut InvocationOutputs) {
        for b in &self.bindings {
            if let Some(index) = b.successor {
                let value = result
                    .states
                    .remove(&self.session.outputs[index].name)
                    .expect("validated distinct successor");
                *candidate
                    .0
                    .get_mut(b.slot.as_str())
                    .expect("resolved in evaluate") = value;
            }
        }
    }
}
