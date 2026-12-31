//! A single invocation with a common interior cut across independent appends.
//! The graph proves the state prefixes. It need not prove that a tensor
//! output is causal, so no full-chunk output is published as a prefix.
use super::*;

use std::collections::BTreeMap;

#[must_use = "select a row prefix, publish a nonempty prefix, or drop to abort"]
pub struct PendingAppendChunk<C = ()> {
    pending: PendingInvocation<StateSlots<C>>,
    rows: NonZeroUsize,
    valid_rows: usize,
    // Original logical lengths can differ even when the width is shared.
    cuts: BTreeMap<Arc<str>, Cut>,
}

enum Cut {
    Kv { start: usize },
    Field { axis: usize, start: usize },
}

impl BoundInvocation {
    /// Stage one synchronized row chunk. All selected successors must be
    /// direct appends with the same positive row count. Each row may
    /// depend on earlier rows through proven causal reads. Other inputs
    /// may be read-only. Only the caller can assert that a row denotes
    /// the same decision across all slots.
    pub fn stage_append_chunk<'a, C>(
        &mut self,
        ticket: WriteTicket<StateSlots<C>>,
        tensors: impl Into<StateInputs<'a>>,
    ) -> Result<PendingAppendChunk<C>> {
        ticket.ensure_active()?;
        let tensors = tensors.into();
        let feeds = tensors.iter().collect::<HashMap<_, _>>();
        let mut cuts = BTreeMap::new();
        let mut width = None;
        let appends = self
            .session
            .kv_plan()
            .into_iter()
            .flat_map(KvPlan::prefix_appends)
            .filter_map(|(past, next, inputs)| {
                self.selected
                    .contains(&next.anchor())
                    .then_some(((past.anchor(), next.anchor()), inputs))
            })
            .collect::<HashMap<_, _>>();
        for b in &self.bindings {
            let Some(index) = b.successor else { continue };
            let output = &self.session.outputs[index];
            let (port, shared) = self.session.state_input(&b.input)?;
            let (slot, base) = ticket
                .base()
                .get()
                .0
                .get_key_value(b.slot.as_str())
                .ok_or_else(|| {
                    rejected(format!(
                        "missing slot {:?}, initialize it before staging a chunk",
                        b.slot
                    ))
                })?;
            let mut require_width = |name: &str, axis: usize| -> Result<()> {
                let rows = feeds
                    .get(name)
                    .and_then(|x| x.shape().get(axis))
                    .copied()
                    .and_then(NonZeroUsize::new)
                    .ok_or_else(|| {
                        rejected(format!(
                            "slot {slot:?} requires a nonempty row dimension on input {name:?}"
                        ))
                    })?;
                let expected = *width.get_or_insert(rows);
                if rows != expected {
                    return Err(rejected(format!(
                        "slot {slot:?} appends {rows} rows from {name:?}, supply {expected} rows for every synchronized write"
                    )));
                }
                Ok(())
            };
            let cut = if let Some((axis, name)) = &output.append {
                require_width(name, *axis)?;
                Cut::Field {
                    axis: *axis,
                    start: base.field_rows(*axis)?,
                }
            } else {
                let (owner, _) = shared.kv().map_err(|_| rejected(format!(
                    "slot {slot:?} replaces a full bundle, use whole invocation recovery instead of a row cut"
                )))?;
                let Some(operands) = appends.get(&(port.id, output.id)) else {
                    return Err(rejected(format!(
                        "slot {slot:?} needs one direct append with row-local or proven causal inputs for interior cuts, use whole invocations or validated replay"
                    )));
                };
                for operand in operands.feeds() {
                    require_width(operand.name, operand.axis)?;
                }
                if width.is_some_and(|n| n.get() > 1) && !owner.supports_chunk_prefixes() {
                    return Err(rejected(format!(
                        "slot {slot:?} cannot guarantee exact imported prefixes, retain whole invocations or choose an exact store"
                    )));
                }
                Cut::Kv {
                    start: base.history()?.length,
                }
            };
            cuts.insert(slot.clone(), cut);
        }
        let rows = width.ok_or_else(|| rejected("no append writer, use a pinned read".into()))?;
        let pending = self.stage(ticket, tensors)?;
        for (slot, cut) in &cuts {
            let value = pending.point.state.get(slot)?;
            let added = match *cut {
                Cut::Kv { start } => {
                    if rows.get() > 1 && !value.has_exact_prefixes() {
                        return Err(rejected(format!(
                            "slot {slot:?} cannot provide the promised exact prefix, retain whole invocations"
                        )));
                    }
                    value.history()?.length.checked_sub(start)
                }
                Cut::Field { axis, start } => value.field_rows(axis)?.checked_sub(start),
            };
            if added != Some(rows.get()) {
                return Err(rejected(format!(
                    "slot {slot:?} did not append the verified {rows} rows, discard this candidate"
                )));
            }
        }
        Ok(PendingAppendChunk {
            pending,
            rows,
            valid_rows: rows.get(),
            cuts,
        })
    }
}

impl<C> PendingAppendChunk<C> {
    /// Physical width of the staged append, including any trailing padding.
    pub fn rows(&self) -> NonZeroUsize {
        self.rows
    }

    /// Maximum publishable prefix across all synchronized slots and lanes.
    pub fn valid_rows(&self) -> usize {
        self.valid_rows
    }

    /// Restrict publication to a caller-proven leading segment. This may
    /// only narrow the current bound. All staged tensors remain physical
    /// decision inputs. Group lanes with different valid lengths separately.
    pub fn limit_valid_rows(mut self, valid: usize) -> Result<Self> {
        self.pending.ticket.ensure_active()?;
        self.check_prefix(valid)?;
        self.valid_rows = valid;
        Ok(self)
    }

    fn check_prefix(&self, count: usize) -> Result<()> {
        if count > self.valid_rows {
            return Err(rejected(format!(
                "requested {count} rows from a {}-row chunk, choose at most {} valid rows or drop this chunk",
                self.rows, self.valid_rows
            )));
        }
        Ok(())
    }

    pub fn cancellation(&self) -> crate::state::WriteCancellation {
        self.pending.ticket.cancellation()
    }

    /// Whole-chunk decision inputs only. Even an early query can see rejected rows.
    pub fn inspect(&self) -> Result<&HashMap<String, SessionOutput>> {
        self.pending.inspect()
    }

    /// Keep the selected state private under the original writer. Continue
    /// with [PendingInvocation::then] or [PendingInvocation::retain].
    /// Choose zero to discard all proposed rows and continue from the exact
    /// base, or commit only a new carry. Publishing still advances the epoch.
    /// Drop the chunk instead to leave the version unchanged.
    /// The result has no tensor outputs, even at full width. Inspect the
    /// original chunk before selection. A failed selection aborts the writer.
    /// For application data, pass the carry at the chosen cut to
    /// [PendingInvocation::publish_with] after all corrections.
    pub fn select_prefix(self, accepted: usize) -> Result<PendingInvocation<StateSlots<C>>> {
        self.pending.ticket.ensure_active()?;
        self.check_prefix(accepted)?;
        let PendingInvocation { ticket, point } = self.pending;
        let Candidate { mut state, outputs } = point;
        drop(outputs);
        if accepted < self.rows.get() {
            for (slot, cut) in self.cuts {
                ticket.ensure_active()?;
                let current = state.0.get_mut(&slot).expect("verified selected slot");
                // Restore the original pin even for a nonempty history. No
                // prefix reconstruction or store allocation is needed at zero.
                let Some(accepted) = NonZeroUsize::new(accepted) else {
                    *current = ticket.base().get().get(&slot)?.clone();
                    continue;
                };
                // Staging checked start + full width against the actual length.
                *current = match cut {
                    Cut::Kv { start } => {
                        current.recover_prefix(&slot, NonZeroUsize::MIN, start + accepted.get())?
                    }
                    Cut::Field { axis, start } => {
                        let prior = ticket.base().get().get(&slot)?;
                        current
                            .accept_field_rows(prior, axis, start, accepted)
                            .map_err(|source| crate::SessionError::SlotRecoveryFailed {
                                slot: slot.to_string(),
                                step: 1,
                                rows: start + accepted.get(),
                                source: Box::new(source),
                            })?
                    }
                };
            }
        }
        ticket.ensure_active()?;
        Ok(PendingInvocation {
            ticket,
            point: Candidate {
                state,
                outputs: HashMap::new(),
            },
        })
    }
}

impl PendingAppendChunk {
    /// Publish only state. Drop this object to accept zero rows without
    /// spending an epoch. Failed cuts release every private version.
    pub fn publish(self, accepted: NonZeroUsize) -> Result<VersionPin<StateSlots>> {
        Ok(self.select_prefix(accepted.get())?.publish()?.state)
    }
}
