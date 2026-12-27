//! Explicit feedback for ordinary and guarded tensor graphs.
//! The spec is an in-process capability. Port names are local to a program.
pub(super) mod growth;
pub(super) mod resident;

use super::{
    InferenceSession, Result, StateHandle, StateInput, StateSession, Tensor, VersionPin,
    WriteTicket, rejected,
};
use crate::{HostTensorRef, IoMeta, SharedWeightGroup};
use nxrt_ir::DataType;
use std::{collections::HashSet, sync::Arc};

#[derive(Clone, Copy, Debug)]
pub enum StateExtent {
    Fixed(usize),
    /// Includes zero, for example an initially empty history.
    AtMost(usize),
}

impl StateExtent {
    fn accepts(self, n: usize) -> bool {
        match self {
            Self::Fixed(k) => k == n,
            Self::AtMost(limit) => n <= limit,
        }
    }
}

/// One member of an atomic bundle. Names identify logical roles across graphs.
pub struct TensorSlot {
    pub name: String,
    pub dtype: DataType,
    pub shape: Vec<StateExtent>,
}

impl TensorSlot {
    fn check(&self, tensor: &Tensor) -> Result<()> {
        if tensor.dtype != self.dtype
            || tensor.shape.len() != self.shape.len()
            || !self
                .shape
                .iter()
                .zip(&tensor.shape)
                .all(|(dim, &n)| dim.accepts(n))
        {
            return Err(rejected(format!(
                "state slot {:?} expects {:?} {:?}, got {:?} {:?}, supply a compatible bundle",
                self.name, self.dtype, self.shape, tensor.dtype, tensor.shape
            )));
        }
        if tensor.retained_host_owner().is_some() {
            return Err(rejected(format!(
                "state slot {:?} has a mutable retained cache, supply an independent tensor",
                self.name
            )));
        }
        tensor.try_as_host_bytes().map_err(|error| {
            rejected(format!(
                "state slot {:?} requires completed contiguous Host storage, {error}",
                self.name
            ))
        })?;
        Ok(())
    }

    fn check_profile(&self, port: &IoMeta, tensor: &Tensor) -> Result<()> {
        if !port
            .shape
            .iter()
            .zip(&tensor.shape)
            .all(|(dim, &n)| dim.as_static().is_none_or(|k| k == n))
        {
            return Err(rejected(format!(
                "state slot {:?} has shape {:?}, select a profile matching port {:?} {:?}",
                self.name, tensor.shape, port.name, port.shape
            )));
        }
        Ok(())
    }

    fn port(&self, name: &str, ports: &[IoMeta], side: &str) -> Result<usize> {
        let mut matches = ports.iter().enumerate().filter(|(_, p)| p.name == name);
        if let Some((index, port)) = matches.next()
            && matches.next().is_none()
            && !name.is_empty()
            && port.dtype == self.dtype
            && port.shape.len() == self.shape.len()
            && self
                .shape
                .iter()
                .zip(&port.shape)
                .all(|(&dim, n)| n.as_static().is_none_or(|n| dim.accepts(n)))
        {
            return Ok(index);
        }
        Err(rejected(format!(
            "state slot {:?} needs a unique {side} {name:?} compatible with {:?} {:?}, check the prepared graph signature",
            self.name, self.dtype, self.shape
        )))
    }
}

struct Schema {
    weights: SharedWeightGroup,
    slots: Vec<TensorSlot>,
}

/// Issue one spec per compatible semantic and isolation scope. Clone that
/// spec for authorized siblings. Equal geometry never grants compatibility.
#[derive(Clone)]
pub struct TensorStateSpec(Arc<Schema>);

/// Immutable committed Host feedback. Neither the spec nor group membership
/// gives access to a request without its handle or pin.
pub struct TensorState {
    spec: TensorStateSpec,
    values: Vec<Tensor>,
}

impl TensorState {
    pub fn get(&self, slot: &str) -> Option<&Tensor> {
        self.spec
            .0
            .slots
            .iter()
            .position(|s| s.name == slot)
            .map(|i| &self.values[i])
    }
}

impl TensorStateSpec {
    pub fn new(weights: &SharedWeightGroup, slots: Vec<TensorSlot>) -> Result<Self> {
        if slots.is_empty() {
            return Err(rejected(
                "feedback needs at least one slot, use ordinary run for a stateless program".into(),
            ));
        }
        let mut names = HashSet::new();
        for s in &slots {
            if s.name.trim().is_empty()
                || !names.insert(&s.name)
                || matches!(s.dtype, DataType::Undefined | DataType::String)
            {
                return Err(rejected(format!(
                    "invalid state slot {:?} ({:?}), use unique names and fixed-width tensor types",
                    s.name, s.dtype
                )));
            }
        }
        Ok(Self(Arc::new(Schema {
            weights: weights.clone(),
            slots,
        })))
    }

    /// Move owned initial tensors into a new independent lineage.
    pub fn start(&self, initial: Vec<(&str, Tensor)>) -> Result<StateHandle<TensorState>> {
        Ok(StateHandle::new(self.initial(initial)?))
    }

    /// Construct a complete initial value for a larger transaction domain.
    pub fn initial(&self, initial: Vec<(&str, Tensor)>) -> Result<TensorState> {
        let mut values: Vec<_> = self.0.slots.iter().map(|_| None).collect();
        for (name, tensor) in initial {
            let i = self.index(name)?;
            self.0.slots[i].check(&tensor)?;
            if values[i]
                .replace(tensor.into_owned_host_contiguous()?)
                .is_some()
            {
                return Err(rejected(format!(
                    "duplicate initial state {name:?}, supply each slot once"
                )));
            }
        }
        self.assemble(values)
    }

    fn index(&self, name: &str) -> Result<usize> {
        self.0
            .slots
            .iter()
            .position(|s| s.name == name)
            .ok_or_else(|| {
                rejected(format!(
                    "unknown feedback slot {name:?}, use a declared logical name"
                ))
            })
    }

    fn assemble(&self, values: Vec<Option<Tensor>>) -> Result<TensorState> {
        let values = values
            .into_iter()
            .enumerate()
            .map(|(i, value)| {
                value.ok_or_else(|| {
                    rejected(format!(
                        "missing state slot {:?}, supply the complete bundle",
                        self.0.slots[i].name
                    ))
                })
            })
            .collect::<Result<_>>()?;
        Ok(TensorState {
            spec: self.clone(),
            values,
        })
    }
}

/// A caller-authorized full replacement. Input and output names may differ
/// between executors sharing the same slot.
#[derive(Clone, Copy)]
pub struct GraphStateBinding<'a> {
    pub slot: &'a str,
    pub input: &'a str,
    pub output: &'a str,
}

struct PortPair {
    input: usize,
    output: usize,
}

struct PortMap {
    // One pair per slot in schema order, independent of caller port order.
    pairs: Vec<PortPair>,
    outputs: Vec<Option<usize>>,
}

impl TensorStateSpec {
    fn map(&self, session: &InferenceSession, ports: &[GraphStateBinding<'_>]) -> Result<PortMap> {
        if !session
            .weight_sharing_group()
            .is_some_and(|g| g.ptr_eq(&self.0.weights))
        {
            return Err(rejected(
                "foreign or absent weight group, build siblings with the spec's weight_sharing_group"
                    .into(),
            ));
        }
        super::require_explicit_state(session)?;
        let mut pairs: Vec<_> = self.0.slots.iter().map(|_| None).collect();
        let mut sources = HashSet::new();
        let mut outputs = vec![None; session.outputs().len()];
        for port in ports {
            let i = self.index(port.slot)?;
            let slot = &self.0.slots[i];
            let input = slot.port(port.input, session.inputs(), "input")?;
            let output = slot.port(port.output, session.outputs(), "output")?;
            if pairs[i].is_some() || !sources.insert(input) || outputs[output].replace(i).is_some()
            {
                return Err(rejected(format!(
                    "overlapping feedback for {:?} through {:?} and {:?}, bind each port once",
                    port.slot, port.input, port.output
                )));
            }
            let graph = session.graph();
            for (ids, index) in [(graph.inputs(), input), (graph.outputs(), output)] {
                if !ids.get(index).is_some_and(|&id| {
                    let value = graph.value(id);
                    value.rank() == Some(slot.shape.len())
                }) {
                    return Err(rejected(format!(
                        "state slot {:?} requires a matching prepared tensor port with known rank",
                        slot.name
                    )));
                }
            }
            pairs[i] = Some(PortPair { input, output });
        }
        if ports.len() != self.0.slots.len() {
            return Err(rejected(format!(
                "incomplete feedback, expected {} slots, got {}",
                self.0.slots.len(),
                ports.len()
            )));
        }
        let pairs = pairs
            .into_iter()
            .map(|pair| pair.expect("one pair per slot"))
            .collect();
        Ok(PortMap { pairs, outputs })
    }
}

enum Program {
    Plain(InferenceSession),
    Guarded(StateSession),
}

impl Program {
    fn session(&self) -> &InferenceSession {
        match self {
            Self::Plain(s) => s,
            Self::Guarded(s) => &s.session,
        }
    }
}

impl InferenceSession {
    pub fn bind_state(
        self,
        spec: &TensorStateSpec,
        ports: &[GraphStateBinding<'_>],
    ) -> Result<FeedbackSession> {
        FeedbackSession::bind(Program::Plain(self), spec, ports)
    }
}

impl StateSession {
    /// Retain all KV guards, including visibility checks on each call.
    pub fn bind_state(
        self,
        spec: &TensorStateSpec,
        ports: &[GraphStateBinding<'_>],
    ) -> Result<FeedbackSession> {
        FeedbackSession::bind(Program::Guarded(self), spec, ports)
    }
}

// Reborrow the external feeds for the shorter lifetime of a ticket
// or private growth candidate, then bind all slots in the same mode.
enum Feeds<'a> {
    Tensors(&'a [(&'a str, &'a Tensor)]),
    Scoped(&'a [(&'a str, HostTensorRef<'a>)]),
}

/// A checked graph-specific mapping. Does not retain a request's current head.
pub struct FeedbackSession {
    program: Program,
    spec: TensorStateSpec,
    inputs: Vec<(IoMeta, usize)>,
    outputs: Vec<Option<usize>>,
}

/// Private output of a synchronous transition. The enclosing writer owns
/// the publication decision, including all other resources in its bundle.
#[must_use]
pub struct StagedFeedback {
    pub outputs: Vec<Tensor>,
    pub state: TensorState,
}

pub struct PublishedStep {
    /// Non-feedback outputs in graph order.
    pub outputs: Vec<Tensor>,
    /// Precise committed feedback, even if another call is already running.
    pub state: VersionPin<TensorState>,
}

pub enum StateDecision {
    Publish,
    Abort,
}

impl FeedbackSession {
    fn bind(
        program: Program,
        spec: &TensorStateSpec,
        ports: &[GraphStateBinding<'_>],
    ) -> Result<Self> {
        let session = program.session();
        let PortMap { pairs, outputs } = spec.map(session, ports)?;
        let inputs = pairs
            .into_iter()
            .enumerate()
            .map(|(slot, pair)| (session.inputs()[pair.input].clone(), slot))
            .collect();
        if let Program::Guarded(s) = &program {
            let links = ports
                .iter()
                .map(|p| (p.input, p.output))
                .collect::<Vec<_>>();
            s.plan.validate_feedback(&links).map_err(rejected)?;
        }
        Ok(Self {
            program,
            spec: spec.clone(),
            inputs,
            outputs,
        })
    }

    pub fn run(
        &mut self,
        ticket: WriteTicket<TensorState>,
        inputs: &[(&str, &Tensor)],
    ) -> Result<PublishedStep> {
        self.run_accepted(ticket, Feeds::Tensors(inputs))
    }

    /// Lend external fixed-width Host inputs and the pinned slots for one
    /// synchronous step. Outputs and the published state own their storage.
    pub fn run_scoped_host_inputs(
        &mut self,
        ticket: WriteTicket<TensorState>,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<PublishedStep> {
        self.run_accepted(ticket, Feeds::Scoped(inputs))
    }

    fn run_accepted(
        &mut self,
        ticket: WriteTicket<TensorState>,
        inputs: Feeds<'_>,
    ) -> Result<PublishedStep> {
        self.decide(ticket, inputs, |_| Ok(StateDecision::Publish))?
            .ok_or_else(|| rejected("missing publication for an accepted step".into()))
    }

    /// Decide once on complete graph outputs in original order, outside the
    /// coordinator lock. Do not perform external effects in this callback.
    /// Errors, unwind and Abort leave the whole previous bundle visible.
    pub fn run_with_decision(
        &mut self,
        ticket: WriteTicket<TensorState>,
        inputs: &[(&str, &Tensor)],
        decide: impl FnOnce(&[Tensor]) -> Result<StateDecision>,
    ) -> Result<Option<PublishedStep>> {
        self.decide(ticket, Feeds::Tensors(inputs), decide)
    }

    /// Like [Self::run_with_decision], with scoped Host inputs. The
    /// executor releases all input loans before calling the decision maker.
    pub fn run_scoped_host_inputs_with_decision(
        &mut self,
        ticket: WriteTicket<TensorState>,
        inputs: &[(&str, HostTensorRef<'_>)],
        decide: impl FnOnce(&[Tensor]) -> Result<StateDecision>,
    ) -> Result<Option<PublishedStep>> {
        self.decide(ticket, Feeds::Scoped(inputs), decide)
    }

    fn decide(
        &mut self,
        ticket: WriteTicket<TensorState>,
        inputs: Feeds<'_>,
        decide: impl FnOnce(&[Tensor]) -> Result<StateDecision>,
    ) -> Result<Option<PublishedStep>> {
        ticket.ensure_active()?;
        let result = self.evaluate(ticket.base().get(), inputs)?;
        ticket.ensure_active()?;
        if matches!(decide(&result)?, StateDecision::Abort) {
            return Ok(None);
        }
        let staged = self.collect_feedback(result)?;
        let state = ticket.publish_pinned(staged.state)?;
        Ok(Some(PublishedStep {
            outputs: staged.outputs,
            state,
        }))
    }

    /// Compose feedback with other work under one outer write ticket. This
    /// computes an owned successor without publishing any intermediate head.
    pub fn stage(
        &mut self,
        base: &TensorState,
        inputs: &[(&str, &Tensor)],
    ) -> Result<StagedFeedback> {
        let result = self.evaluate(base, Feeds::Tensors(inputs))?;
        self.collect_feedback(result)
    }

    /// Stage an owned candidate under the caller's outer ticket. The
    /// caller can recycle input storage before deciding whether to publish.
    pub fn stage_scoped_host_inputs(
        &mut self,
        base: &TensorState,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<StagedFeedback> {
        let result = self.evaluate(base, Feeds::Scoped(inputs))?;
        self.collect_feedback(result)
    }

    fn evaluate(&mut self, base: &TensorState, inputs: Feeds<'_>) -> Result<Vec<Tensor>> {
        if !Arc::ptr_eq(&self.spec.0, &base.spec.0) {
            return Err(rejected(
                "foreign state spec, use the same authorized spec across sibling sessions".into(),
            ));
        }
        self.evaluate_slots(inputs, |i| &base.values[i])
    }

    fn evaluate_slots<'a>(
        &mut self,
        inputs: Feeds<'a>,
        value_at: impl Fn(usize) -> &'a Tensor,
    ) -> Result<Vec<Tensor>> {
        match inputs {
            Feeds::Tensors(inputs) => self.execute(inputs, value_at),
            Feeds::Scoped(inputs) => self.execute(inputs, value_at),
        }
    }

    fn execute<'a, I: StateInput<'a>>(
        &mut self,
        inputs: &[(&str, I)],
        value_at: impl Fn(usize) -> &'a Tensor,
    ) -> Result<Vec<Tensor>> {
        let mut feeds = Vec::with_capacity(self.inputs.len() + inputs.len());
        for &(name, value) in inputs {
            if self.inputs.iter().any(|(p, _)| p.name == name) {
                return Err(rejected(format!(
                    "input {name:?} is bound to a state slot, remove the override"
                )));
            }
            feeds.push((name, value));
        }
        for (port, slot) in &self.inputs {
            let value = value_at(*slot);
            self.spec.0.slots[*slot].check_profile(port, value)?;
            feeds.push((port.name.as_str(), I::slot(value)?));
        }
        let result = match &mut self.program {
            Program::Plain(s) => I::execute(s, &feeds)?,
            Program::Guarded(s) => s.run_checked(&feeds)?,
        };
        if result.len() != self.outputs.len() {
            return Err(rejected(format!(
                "feedback expected {} graph outputs, got {}",
                self.outputs.len(),
                result.len()
            )));
        }
        for ((value, slot), port) in result
            .iter()
            .zip(&self.outputs)
            .zip(self.program.session().outputs())
        {
            if let Some(i) = *slot {
                self.spec.0.slots[i].check(value)?;
                self.spec.0.slots[i].check_profile(port, value)?;
            }
        }
        Ok(result)
    }

    fn collect_feedback(&self, result: Vec<Tensor>) -> Result<StagedFeedback> {
        let mut outputs = Vec::with_capacity(result.len() - self.inputs.len());
        let mut next: Vec<_> = self.inputs.iter().map(|_| None).collect();
        for (value, slot) in result.into_iter().zip(&self.outputs) {
            if let Some(i) = *slot {
                next[i] = Some(value.into_owned_host_contiguous()?);
            } else {
                outputs.push(value);
            }
        }
        Ok(StagedFeedback {
            outputs,
            state: self.spec.assemble(next)?,
        })
    }
}

#[cfg(test)]
mod tests;
