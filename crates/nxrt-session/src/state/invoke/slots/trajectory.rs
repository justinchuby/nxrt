//! Retain the latest complete bundle and record what each write displaced.
//! Every step is an invocation boundary, even when slots advance unequally.
use super::*;
use std::collections::BTreeMap;

/// How one slot at a selected invocation boundary can be recovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotRecovery {
    /// The exact immutable version is still pinned.
    Retained,
    /// Fork this logical prefix from a pinned descendant.
    ExactPrefix { rows: usize },
}

struct Change {
    /// Last step at which the displaced version was current.
    through: NonZeroUsize,
    before: Before,
}

enum Before {
    Pin(StateValue),
    Prefix(usize),
}

/// Resolve only within a continuous chain of proven appends. An imported
/// tensor or a store decline ends the chain, even if lengths still increase.
fn resolve<'a>(
    tip: &'a StateValue,
    changes: &'a [Change],
    step: NonZeroUsize,
) -> (SlotRecovery, &'a StateValue) {
    let i = changes.partition_point(|change| change.through < step);
    let Some(change) = changes.get(i) else {
        return (SlotRecovery::Retained, tip);
    };
    match &change.before {
        Before::Pin(value) => (SlotRecovery::Retained, value),
        Before::Prefix(rows) => {
            let anchor = changes[i + 1..]
                .iter()
                .find_map(|later| match &later.before {
                    Before::Pin(value) => Some(value),
                    Before::Prefix(_) => None,
                })
                .unwrap_or(tip);
            (SlotRecovery::ExactPrefix { rows: *rows }, anchor)
        }
    }
}

/// Exact post-invocation outcomes under one reservation. Only displaced
/// slots need records. The output tensors remain private until publication.
#[must_use = "publish one retained boundary or drop to abort"]
pub struct SlotTrajectory {
    ticket: WriteTicket<StateSlots>,
    limit: NonZeroUsize,
    tip: StateSlots,
    // Resolve participants in stable slot order, independent of graph traversal.
    changes: BTreeMap<Arc<str>, Vec<Change>>,
    outputs: Vec<HashMap<String, Tensor>>,
    pins: usize,
    max_pins: usize,
}

impl SlotTrajectory {
    pub(super) fn new(
        ticket: WriteTicket<StateSlots>,
        limit: NonZeroUsize,
        first: Candidate,
    ) -> Self {
        Self {
            ticket,
            limit,
            tip: first.state,
            changes: BTreeMap::new(),
            outputs: vec![first.outputs],
            pins: 0,
            max_pins: usize::MAX,
        }
    }

    pub fn cancellation(&self) -> crate::state::WriteCancellation<StateSlots> {
        self.ticket.cancellation()
    }

    pub fn steps(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.outputs.len()).expect("the first outcome is always available")
    }

    /// Limit additional immutable slot versions retained after a step.
    /// Excludes the base, latest bundle, outputs and private execution workspace.
    /// Zero requires exact prefix recovery for every subsequent overwrite.
    pub fn limit_snapshots(mut self, limit: usize) -> Result<Self> {
        self.ticket.ensure_active()?;
        if self.pins > limit {
            return Err(rejected(format!(
                "already retaining {} intermediate slot versions, raise the snapshot limit {limit} or shorten the attempt",
                self.pins
            )));
        }
        self.max_pins = limit;
        Ok(self)
    }

    pub fn retained_snapshots(&self) -> usize {
        self.pins
    }

    fn index(&self, step: NonZeroUsize) -> Result<usize> {
        self.ticket.ensure_active()?;
        if step > self.steps() {
            return Err(rejected(format!(
                "requested invocation {step}, choose a retained boundary in 1..={} or drop the attempt",
                self.steps()
            )));
        }
        Ok(step.get() - 1)
    }

    /// Provisional outputs for the decision maker only.
    pub fn inspect(&self, step: NonZeroUsize) -> Result<&HashMap<String, Tensor>> {
        Ok(&self.outputs[self.index(step)?])
    }

    pub fn recovery(&self, step: NonZeroUsize, slot: &str) -> Result<SlotRecovery> {
        self.index(step)?;
        let tip = self.tip.get(slot)?;
        Ok(self
            .changes
            .get(slot)
            .map_or(SlotRecovery::Retained, |changes| {
                resolve(tip, changes, step).0
            }))
    }

    /// A failed dispatch or budget check consumes the entire attempt. The
    /// previous bundle stays pinned until the replacement has been validated.
    pub fn advance(
        mut self,
        next: &mut BoundInvocation,
        tensors: &[(&str, &Tensor)],
    ) -> Result<Self> {
        let through = self.steps();
        if through >= self.limit {
            return Err(rejected(format!(
                "retained invocation limit {} reached, reduce the proposed sequence or reserve a larger limit",
                self.limit
            )));
        }
        self.outputs
            .try_reserve(1)
            .map_err(|e| rejected(format!("cannot retain another invocation boundary: {e}")))?;
        let mut result = next.evaluate_writer(&self.ticket, &self.tip, tensors)?;
        for binding in &next.bindings {
            let Some(name) = &binding.successor else {
                continue;
            };
            let (slot, previous) = self
                .tip
                .0
                .get_key_value(binding.slot.as_str())
                .expect("validated slot binding");
            let before = if result.states[name].exact_append().is_some() {
                Before::Prefix(previous.history().length)
            } else {
                if self.pins >= self.max_pins {
                    return Err(rejected(format!(
                        "slot {slot:?} needs an exact snapshot after invocation {through}, no proven prefix fork and snapshot limit {} reached, increase the limit or shorten the attempt",
                        self.max_pins
                    )));
                }
                self.pins += 1;
                Before::Pin(previous.clone())
            };
            let changes = self.changes.entry(slot.clone()).or_default();
            changes
                .try_reserve(1)
                .map_err(|e| rejected(format!("cannot retain boundary for slot {slot:?}: {e}")))?;
            changes.push(Change { through, before });
        }
        next.replace(&mut self.tip, &mut result);
        self.outputs.push(result.tensors);
        Ok(self)
    }

    /// Recover at most one prefix per affected slot. Recheck the writer
    /// before store work and again at the single atomic publication.
    pub fn publish(mut self, step: NonZeroUsize) -> Result<SlotResults> {
        let index = self.index(step)?;
        if step < self.steps() {
            for (slot, changes) in &self.changes {
                self.ticket.ensure_active()?;
                let tip = self.tip.0.get_mut(slot).expect("recorded slot");
                let (method, source) = resolve(tip, changes, step);
                *tip = match method {
                    SlotRecovery::Retained => source.clone(),
                    SlotRecovery::ExactPrefix { rows } => {
                        source.fork_prefix(rows).map_err(|source| {
                            crate::SessionError::SlotRecoveryFailed {
                                slot: slot.to_string(),
                                step: step.get(),
                                rows,
                                source: Box::new(source),
                            }
                        })?
                    }
                };
            }
        }
        let point = Candidate {
            state: self.tip,
            outputs: self.outputs.swap_remove(index),
        };
        drop((self.changes, self.outputs));
        point.publish(self.ticket)
    }
}
