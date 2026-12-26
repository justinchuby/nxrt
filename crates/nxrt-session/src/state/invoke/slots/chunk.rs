//! A single invocation with a common interior cut across independent appends.
//! The graph proves the state prefixes. It need not prove that a tensor
//! output is causal, so no full-chunk output is published as a prefix.
use super::*;
use nxrt_ir::state::KvSource;
use std::collections::BTreeMap;

#[must_use = "publish a nonempty KV prefix or drop to reject the entire chunk"]
pub struct PendingKvChunk {
    pending: PendingInvocation,
    rows: NonZeroUsize,
    // Original logical lengths can differ even when the width is shared.
    starts: BTreeMap<Arc<str>, usize>,
}

impl BoundInvocation {
    /// Stage one synchronized row chunk. All selected successors must be
    /// direct appends to bound inputs from public K/V feeds, with the same
    /// positive row count. Other inputs may be read-only. Only the caller
    /// can assert that a row denotes the same decision across all slots.
    pub fn stage_kv_chunk(
        &mut self,
        ticket: WriteTicket<StateSlots>,
        tensors: &[(&str, &Tensor)],
    ) -> Result<PendingKvChunk> {
        ticket.ensure_active()?;
        let feeds = tensors.iter().copied().collect::<HashMap<_, _>>();
        let mut starts = BTreeMap::new();
        let mut width = None;
        {
            let plan = self.session.kv_plan().ok_or_else(|| {
                rejected("interior row cuts require a KV append graph, use whole invocation recovery for bundles".into())
            })?;
            let appends = plan
                .direct_appends()
                .filter_map(|(past, next, inputs)| {
                    let (KvSource::Native(input), KvSource::Native(output)) = (past, next) else {
                        return None;
                    };
                    self.selected.contains(&output).then_some((input, inputs))
                })
                .collect::<HashMap<_, _>>();
            for b in &self.bindings {
                if b.successor.is_none() {
                    continue;
                }
                let (port, shared) = self.session.state_input(&b.input)?;
                let (owner, _) = shared.kv().map_err(|_| rejected(format!(
                    "slot {:?} replaces a full bundle, use whole invocation recovery instead of a KV row cut", b.slot
                )))?;
                let Some(operands) = appends.get(&port.id) else {
                    return Err(rejected(format!(
                        "slot {:?} needs one direct append from graph inputs for interior cuts, use whole invocations or validated replay",
                        b.slot
                    )));
                };
                for name in operands {
                    let rows = feeds
                        .get(name)
                        .and_then(|x| x.shape.get(2))
                        .copied()
                        .and_then(NonZeroUsize::new)
                        .ok_or_else(|| {
                            rejected(format!(
                                "slot {:?} requires a nonempty row dimension on input {name:?}",
                                b.slot
                            ))
                        })?;
                    let expected = *width.get_or_insert(rows);
                    if rows != expected {
                        return Err(rejected(format!(
                            "slot {:?} appends {rows} rows from {name:?}, supply {expected} rows for every synchronized write",
                            b.slot
                        )));
                    }
                }
                if width.is_some_and(|n| n.get() > 1) && !owner.supports_chunk_prefixes() {
                    return Err(rejected(format!(
                        "slot {:?} cannot guarantee exact imported prefixes, retain whole invocations or choose an exact store",
                        b.slot
                    )));
                }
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
                starts.insert(slot.clone(), base.history()?.length);
            }
        }
        let rows = width.ok_or_else(|| rejected("no KV writer, use a pinned read".into()))?;
        let pending = self.stage(ticket, tensors)?;
        for (slot, &start) in &starts {
            let value = pending.point.state.get(slot)?;
            if rows.get() > 1 && !value.has_exact_prefixes() {
                return Err(rejected(format!(
                    "slot {slot:?} cannot provide the promised exact prefix, retain whole invocations"
                )));
            }
            if value.history()?.length.checked_sub(start) != Some(rows.get()) {
                return Err(rejected(format!(
                    "slot {slot:?} did not append the verified {rows} rows, discard this candidate"
                )));
            }
        }
        Ok(PendingKvChunk {
            pending,
            rows,
            starts,
        })
    }
}

impl PendingKvChunk {
    pub fn rows(&self) -> NonZeroUsize {
        self.rows
    }

    pub fn cancellation(&self) -> crate::state::WriteCancellation<StateSlots> {
        self.pending.ticket.cancellation()
    }

    /// Whole-chunk decision inputs only. Even an early query can see rejected rows.
    pub fn inspect(&self) -> Result<&HashMap<String, Tensor>> {
        self.pending.ticket.ensure_active()?;
        Ok(&self.pending.point.outputs)
    }

    /// Publish only state. Drop this object to accept zero rows without
    /// spending an epoch. Failed cuts release every private version.
    pub fn publish(self, accepted: NonZeroUsize) -> Result<VersionPin<StateSlots>> {
        let PendingInvocation { ticket, point } = self.pending;
        ticket.ensure_active()?;
        if accepted > self.rows {
            return Err(rejected(format!(
                "requested {accepted} rows, choose at most {} or drop this chunk",
                self.rows
            )));
        }
        let Candidate { mut state, outputs } = point;
        drop(outputs);
        if accepted < self.rows {
            for (slot, start) in self.starts {
                ticket.ensure_active()?;
                let current = state.0.get_mut(&slot).expect("verified selected slot");
                // Staging checked start + full width against the actual length.
                let rows = start + accepted.get();
                *current = current.recover_prefix(&slot, NonZeroUsize::MIN, rows)?;
            }
        }
        Ok(ticket.publish_pinned(state)?)
    }
}
