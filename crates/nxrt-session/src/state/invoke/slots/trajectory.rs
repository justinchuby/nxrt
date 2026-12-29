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

fn recover(
    slot: &str,
    step: NonZeroUsize,
    base: &StateValue,
    tip: &StateValue,
    changes: &[Change],
) -> Result<StateValue> {
    let (method, source) = resolve(base, tip, changes, step);
    match method {
        SlotRecovery::Retained => Ok(source.clone()),
        SlotRecovery::ExactPrefix { rows } => source.recover_prefix(slot, step, rows),
    }
}

struct Outcome {
    step: NonZeroUsize,
    outputs: HashMap<String, SessionOutput>,
}

enum Advance {
    KeepTip,
    ReplaceTip,
    FromBase,
}

/// Exact post-invocation outcomes under one reservation. Only displaced
/// slots need records. The outputs remain private until publication.
#[must_use = "publish one retained boundary or drop to abort"]
pub struct SlotTrajectory<C = ()> {
    ticket: WriteTicket<StateSlots<C>>,
    limit: NonZeroUsize,
    // Invocation IDs name the original outputs. Rewind cannot refund the
    // work or allow a stale selection to name a replacement invocation.
    issued: NonZeroUsize,
    tip: StateSlots,
    // Resolve participants in stable slot order, independent of graph traversal.
    changes: BTreeMap<Arc<str>, Vec<Change>>,
    outcomes: Vec<Outcome>,
    pins: usize,
    max_pins: usize,
}

impl<C> SlotTrajectory<C> {
    pub(super) fn new(
        ticket: WriteTicket<StateSlots<C>>,
        limit: NonZeroUsize,
        first: Candidate,
    ) -> Self {
        Self {
            ticket,
            limit,
            issued: NonZeroUsize::MIN,
            tip: first.state,
            changes: BTreeMap::new(),
            outcomes: vec![Outcome {
                step: NonZeroUsize::MIN,
                outputs: first.outputs,
            }],
            pins: 0,
            max_pins: usize::MAX,
        }
    }

    pub fn cancellation(&self) -> crate::state::WriteCancellation {
        self.ticket.cancellation()
    }

    /// Total completed invocations, including discarded boundaries.
    pub fn steps(&self) -> NonZeroUsize {
        self.issued
    }

    /// Current private boundary. After rewind this may precede [Self::steps].
    pub fn tip_step(&self) -> NonZeroUsize {
        self.outcomes
            .last()
            .expect("the tip is always available")
            .step
    }

    /// Original one-based invocation numbers, in ascending order.
    pub fn retained_steps(
        &self,
    ) -> impl DoubleEndedIterator<Item = NonZeroUsize> + ExactSizeIterator + '_ {
        self.outcomes.iter().map(|outcome| outcome.step)
    }

    /// Find a candidate shared by every slot. This never changes the
    /// selection for `publish`. If no choice fits, drop the attempt or
    /// use [Self::advance_from_base] to replace all of it.
    pub fn latest_retained_at_or_before(
        &self,
        requested: NonZeroUsize,
    ) -> Result<Option<NonZeroUsize>> {
        self.ticket.ensure_active()?;
        let end = self
            .outcomes
            .partition_point(|outcome| outcome.step <= requested);
        Ok(self.outcomes[..end].last().map(|outcome| outcome.step))
    }

    /// Release earlier outcomes where `keep` returns false. Visit only
    /// retained steps before the tip, in order. The tip, original step
    /// numbers, invocation limit and publication ticket stay unchanged.
    /// Dropped outputs cannot be inspected. A displaced version may remain
    /// pinned if it proves an exact prefix for a surviving outcome.
    pub fn retain_steps(mut self, mut keep: impl FnMut(NonZeroUsize) -> bool) -> Result<Self> {
        self.ticket.ensure_active()?;
        let tip = self.tip_step();
        let count = self.outcomes.len();
        self.outcomes.retain(|o| o.step == tip || keep(o.step));
        if self.outcomes.len() == count {
            return Ok(self);
        }

        // A change covers the steps after the preceding change through
        // its own boundary. Skip gaps without walking every unchanged slot
        // at every step. An exact prefix needs the first subsequent full
        // version, even if the outcome that supplied it was just dropped.
        self.pins = 0;
        if self.outcomes.len() == 1 {
            self.changes.clear();
            return Ok(self);
        }
        self.changes.retain(|_, changes| {
            let mut remaining = self.outcomes.as_slice();
            let mut needs_anchor = false;
            changes.retain(|change| {
                let end = remaining.partition_point(|o| o.step <= change.through);
                remaining = &remaining[end..];
                let visible = end != 0;
                if matches!(change.before, Before::Prefix(_)) {
                    needs_anchor |= visible;
                    return visible;
                }
                let required = visible || needs_anchor;
                needs_anchor = false;
                if required && matches!(change.before, Before::Pin(_)) {
                    self.pins += 1;
                }
                required
            });
            !changes.is_empty()
        });
        Ok(self)
    }

    fn live_slots(&self) -> impl Iterator<Item = &StateValue> {
        self.ticket
            .base()
            .get()
            .0
            .values()
            .chain(self.tip.0.values())
    }

    fn displaced(&self) -> impl Iterator<Item = (NonZeroUsize, &StateValue)> {
        self.changes
            .values()
            .flatten()
            .filter_map(|change| match &change.before {
                Before::Pin(value) => Some((change.through, value)),
                _ => None,
            })
    }

    /// Compare the base and tip with their union including all displaced
    /// pins. Prefix lengths and ordinary outputs contribute no slot backing.
    pub fn slot_retention(&self) -> Result<StateStorageRetention> {
        self.ticket.ensure_active()?;
        StateStorageUsage::measure_retention(self.live_slots(), self.displaced().map(|(_, v)| v))
    }

    /// First step of the longest suffix of retained choices that fits the
    /// extra slot backing budget over the base and tip. Gaps stay gaps.
    /// This only inspects the attempt. Apply the result with [Self::retain_steps].
    pub fn earliest_retained_within(&self, max_additional_bytes: u64) -> Result<NonZeroUsize> {
        self.ticket.ensure_active()?;
        if self.pins == 0 {
            return Ok(self.outcomes[0].step);
        }
        // Every remaining pin serves the last retained step <= through.
        // Either that step sees the pin directly or it needs the pin as
        // its first full anchor after a prefix. Later steps never need it.
        let mut pins = Vec::new();
        pins.try_reserve(self.pins).map_err(|e| {
            rejected(format!(
                "cannot order displaced snapshots, shorten the attempt: {e}"
            ))
        })?;
        pins.extend(self.displaced());
        pins.sort_unstable_by_key(|&(through, _)| std::cmp::Reverse(through));
        let excess =
            StateStorageUsage::first_over_budget(self.live_slots(), pins, max_additional_bytes)?;
        let first = self
            .outcomes
            .partition_point(|o| excess.is_some_and(|end| o.step <= end));
        // No displaced pin can reach the tip.
        Ok(self.outcomes[first].step)
    }

    /// Limit additional immutable slot versions retained after a step.
    /// Excludes the base, latest bundle, outputs and private execution workspace.
    /// Zero forbids pinning displaced versions, including prefix anchors.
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
        if self.outcomes.len() == self.steps().get() && step <= self.steps() {
            return Ok(step.get() - 1);
        }
        self.outcomes.binary_search_by_key(&step, |outcome| outcome.step)
            .map_err(|_| rejected(format!(
                "invocation {step} unavailable after {} calls, choose a boundary from retained_steps() or drop the attempt",
                self.steps()
            )))
    }

    /// Provisional outputs for the decision maker only.
    pub fn inspect(&self, step: NonZeroUsize) -> Result<&HashMap<String, SessionOutput>> {
        Ok(&self.outcomes[self.index(step)?].outputs)
    }

    pub fn recovery(&self, step: NonZeroUsize, slot: &str) -> Result<SlotRecovery> {
        self.index(step)?;
        let tip = self.tip.get(slot)?;
        let Some(changes) = self.changes.get(slot) else {
            return Ok(SlotRecovery::Retained);
        };
        Ok(resolve(self.ticket.base().get().get(slot)?, tip, changes, step).0)
    }

    /// Keep the current boundary and run the next writer. Failure of
    /// any advance method consumes the entire attempt.
    pub fn advance<'a>(
        self,
        next: &mut BoundInvocation,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<Self> {
        self.advance_inner(next, tensors.into(), Advance::KeepTip)
    }

    /// Run the next writer on the current state but discard the current
    /// boundary and its outputs. Earlier retained steps remain selectable.
    pub fn advance_replacing_tip<'a>(
        self,
        next: &mut BoundInvocation,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<Self> {
        self.advance_inner(next, tensors.into(), Advance::ReplaceTip)
    }

    /// Discard all private outcomes and run one writer on the original
    /// committed slots. The correction gets a fresh step under the same
    /// ticket, execution limit and snapshot limit. Failure aborts the attempt.
    pub fn advance_from_base<'a>(
        self,
        next: &mut BoundInvocation,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<Self> {
        self.advance_inner(next, tensors.into(), Advance::FromBase)
    }

    // Only consuming operations may discard the tip. Release even slots
    // first changed by the initial call, which have no displacement record.
    fn discard_to_base(&mut self) -> Result<()> {
        self.ticket.ensure_active()?;
        self.outcomes.clear();
        self.changes.clear();
        self.pins = 0;
        self.tip.0.clone_from(&self.ticket.base().get().0);
        Ok(())
    }

    fn advance_inner(
        mut self,
        next: &mut BoundInvocation,
        tensors: StateInputs<'_>,
        mode: Advance,
    ) -> Result<Self> {
        let through = self.tip_step();
        if self.issued >= self.limit {
            return Err(rejected(format!(
                "invocation limit {} reached, reduce the proposed sequence or reserve a larger limit",
                self.limit
            )));
        }
        match mode {
            Advance::KeepTip => self
                .outcomes
                .try_reserve(1)
                .map_err(|e| rejected(format!("cannot retain another invocation boundary: {e}")))?,
            Advance::ReplaceTip => {
                self.outcomes.pop();
            }
            Advance::FromBase => self.discard_to_base()?,
        }
        let mut result = next.evaluate_writer(&self.ticket, &self.tip, tensors)?;
        if let Some(last) = self.outcomes.last() {
            self.record_changes(next, &result, through, last.step)?;
        }
        next.replace(&mut self.tip, &mut result);
        self.issued = self.issued.checked_add(1).expect("below invocation limit");
        self.outcomes.push(Outcome {
            step: self.issued,
            outputs: result.outputs,
        });
        Ok(self)
    }

    fn record_changes(
        &mut self,
        next: &BoundInvocation,
        result: &InvocationOutputs,
        through: NonZeroUsize,
        last_retained: NonZeroUsize,
    ) -> Result<()> {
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
            let changes = self.changes.entry(slot.clone()).or_default();
            // A slot can survive many skipped calls unchanged. Its version
            // is needed if a retained call still sees it, or if it anchors
            // an earlier prefix and the new write breaks that chain.
            let visible = changes
                .last()
                .is_none_or(|change| change.through < last_retained);
            if !visible && !matches!(changes.last().map(|c| &c.before), Some(Before::Prefix(_))) {
                continue;
            }
            let before = if previous.snapshot_key()
                == self.ticket.base().get().get(slot)?.snapshot_key()
            {
                Before::Base
            } else if let Some(rows) = successor.recoverable_parent_rows(previous)? {
                if !visible {
                    continue;
                }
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
            changes
                .try_reserve(1)
                .map_err(|e| rejected(format!("cannot retain boundary for slot {slot:?}: {e}")))?;
            changes.push(Change { through, before });
        }
        Ok(())
    }

    /// Return to a retained boundary without publishing or releasing the
    /// writer. Discard later outcomes and release superseded pins. Earlier
    /// choices remain selectable. The next call gets a fresh invocation ID
    /// and counts against the original limit.
    ///
    /// On failure the trajectory is unchanged. Cancellation still revokes
    /// the writer. Use [Self::advance_from_base] to replace even the first call.
    pub fn rewind(&mut self, step: NonZeroUsize) -> Result<()> {
        let index = self.index(step)?;
        if step == self.tip_step() {
            return Ok(());
        }

        // Resolve every slot against the original anchors before editing
        // any chain. A later store can still decline a prefix fork.
        let mut prepared = Vec::new();
        prepared.try_reserve(self.changes.len()).map_err(|e| {
            rejected(format!(
                "cannot stage slot recovery at invocation {step}: {e}"
            ))
        })?;
        for (slot, changes) in &mut self.changes {
            let keep = changes.partition_point(|change| change.through < step);
            if keep == changes.len() {
                continue;
            }
            self.ticket.ensure_active()?;
            let tip = self.tip.get(slot)?;
            let base = self.ticket.base().get().get(slot)?;
            let restored = recover(slot, step, base, tip, changes)?;
            // A store can return a readable child that lacks another
            // exact fork. Do not strand an earlier choice behind it.
            if matches!(
                changes[..keep].last().map(|c| &c.before),
                Some(Before::Prefix(_))
            ) && !restored.can_anchor_prefixes()
            {
                return Err(rejected(format!(
                    "slot {slot:?} cannot retain earlier prefixes after rewind to {step}, release earlier choices or publish the selected step directly"
                )));
            }
            prepared.push((slot, restored, changes, keep));
        }
        self.ticket.ensure_active()?;
        for (slot, restored, changes, keep) in prepared {
            *self.tip.0.get_mut(slot).expect("prepared slot") = restored;
            self.pins -= changes[keep..]
                .iter()
                .filter(|c| matches!(c.before, Before::Pin(_)))
                .count();
            changes.truncate(keep);
        }
        self.changes.retain(|_, changes| !changes.is_empty());
        self.outcomes.truncate(index + 1);
        Ok(())
    }

    /// Reject every invocation and publish a new caller checkpoint with
    /// the original slots. This advances the epoch and returns no proposal
    /// outputs. Drop the trajectory to leave the epoch and carry unchanged.
    pub fn publish_base_with(mut self, carry: C) -> Result<VersionPin<StateSlots<C>>> {
        self.discard_to_base()?;
        Ok(self.ticket.publish_pinned(self.tip.with_carry(carry))?)
    }

    /// Recover at most one prefix per affected slot. Recheck the writer
    /// before store work and again at the single atomic publication.
    /// Supply the application data for this exact step. Slot retention
    /// and rewind never capture or interpolate application checkpoints.
    pub fn publish_with(
        mut self,
        step: NonZeroUsize,
        carry: C,
    ) -> Result<SlotResults<StateSlots<C>>> {
        let index = self.index(step)?;
        if step < self.tip_step() {
            for (slot, changes) in &self.changes {
                self.ticket.ensure_active()?;
                let tip = self.tip.0.get_mut(slot).expect("recorded slot");
                let base = self.ticket.base().get().get(slot)?;
                *tip = recover(slot, step, base, tip, changes)?;
            }
        }
        let point = Candidate {
            state: self.tip,
            outputs: self.outcomes.swap_remove(index).outputs,
        };
        drop((self.changes, self.outcomes));
        PendingInvocation {
            ticket: self.ticket,
            point,
        }
        .publish_with(carry)
    }
}

impl SlotTrajectory {
    /// Recover and publish one complete invocation boundary.
    pub fn publish(self, step: NonZeroUsize) -> Result<SlotResults> {
        self.publish_with(step, ())
    }
}
