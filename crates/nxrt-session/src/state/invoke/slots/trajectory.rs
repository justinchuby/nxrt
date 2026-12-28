//! Retain the latest complete bundle and record what each write displaced.
//! Every step is an invocation boundary, even when slots advance unequally.
use super::*;
use std::collections::BTreeMap;

/// How one slot at a selected invocation boundary can be recovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotRecovery {
    /// The exact immutable version is still pinned.
    Retained,
    /// Fork the indicated length along the append axis from a pinned descendant.
    ExactPrefix { rows: usize },
}

struct Change {
    /// Last step at which the displaced version was current.
    through: NonZeroUsize,
    before: Before,
}

enum Before {
    Base,
    Pin(StateValue),
    Prefix(usize),
}

/// Resolve only within a continuous chain of proven appends. An imported
/// tensor or a store decline ends the chain, even if lengths still increase.
fn resolve<'a>(
    base: &'a StateValue,
    tip: &'a StateValue,
    changes: &'a [Change],
    step: NonZeroUsize,
) -> (SlotRecovery, &'a StateValue) {
    let i = changes.partition_point(|change| change.through < step);
    let Some(change) = changes.get(i) else {
        return (SlotRecovery::Retained, tip);
    };
    match &change.before {
        Before::Base => (SlotRecovery::Retained, base),
        Before::Pin(value) => (SlotRecovery::Retained, value),
        Before::Prefix(rows) => {
            let anchor = changes[i + 1..]
                .iter()
                .find_map(|later| match &later.before {
                    Before::Base => Some(base),
                    Before::Pin(value) => Some(value),
                    Before::Prefix(_) => None,
                })
                .unwrap_or(tip);
            (SlotRecovery::ExactPrefix { rows: *rows }, anchor)
        }
    }
}

/// Exact post-invocation outcomes under one reservation. Only displaced
/// slots need records. The outputs remain private until publication.
#[must_use = "publish one retained boundary or drop to abort"]
pub struct SlotTrajectory {
    ticket: WriteTicket<StateSlots>,
    limit: NonZeroUsize,
    tip: StateSlots,
    // Resolve participants in stable slot order, independent of graph traversal.
    changes: BTreeMap<Arc<str>, Vec<Change>>,
    outputs: Vec<HashMap<String, SessionOutput>>,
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

    pub fn cancellation(&self) -> crate::state::WriteCancellation {
        self.ticket.cancellation()
    }

    pub fn steps(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.outputs.len()).expect("the first outcome is always available")
    }

    /// Limit additional immutable slot versions retained after a step.
    /// Excludes the base, latest bundle, outputs and private execution workspace.
    /// Zero permits overwriting only the base or a recoverable prefix.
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
    pub fn inspect(&self, step: NonZeroUsize) -> Result<&HashMap<String, SessionOutput>> {
        Ok(&self.outputs[self.index(step)?])
    }

    pub fn recovery(&self, step: NonZeroUsize, slot: &str) -> Result<SlotRecovery> {
        self.index(step)?;
        let tip = self.tip.get(slot)?;
        let Some(changes) = self.changes.get(slot) else {
            return Ok(SlotRecovery::Retained);
        };
        Ok(resolve(self.ticket.base().get().get(slot)?, tip, changes, step).0)
    }

    /// A failed dispatch or budget check consumes the entire attempt. The
    /// previous bundle stays pinned until the replacement has been validated.
    pub fn advance<'a>(
        mut self,
        next: &mut BoundInvocation,
        tensors: impl Into<StateInputs<'a>>,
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
        let mut result = next.evaluate_writer(&self.ticket, &self.tip, tensors.into())?;
        for binding in &next.bindings {
            let Some(index) = binding.successor else {
                continue;
            };
            let name = &next.session.outputs[index].name;
            let (slot, previous) = self
                .tip
                .0
                .get_key_value(binding.slot.as_str())
                .expect("validated slot binding");
            let successor = &result.states[name];
            if successor.snapshot_key() == previous.snapshot_key() {
                continue;
            }
            let before = if previous.snapshot_key()
                == self.ticket.base().get().get(slot)?.snapshot_key()
            {
                Before::Base
            } else if let Some(rows) = successor.recoverable_parent_rows(previous)? {
                Before::Prefix(rows)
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
        self.outputs.push(result.outputs);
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
                let base = self.ticket.base().get().get(slot)?;
                let (method, source) = resolve(base, tip, changes, step);
                *tip = match method {
                    SlotRecovery::Retained => source.clone(),
                    SlotRecovery::ExactPrefix { rows } => {
                        source.recover_prefix(slot, step, rows)?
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
