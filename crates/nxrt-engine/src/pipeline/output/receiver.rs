//! One ordered receiver per engine session. Preserve chunk boundaries because
//! tensor append axes and media semantics belong to the output contract.
use super::*;
use crate::application::transport::Limits;
use std::{collections::BTreeSet, rc::Rc};

type Key = (String, OutputStreamId);

#[derive(Clone, Default)]
struct Head {
    cursor: RevisionStreamState,
    chunks: Vec<Rc<Value>>,
    bytes: usize,
}

#[derive(Clone)]
pub struct PublicationView {
    heads: BTreeMap<Key, Head>,
    validator: RevisionEnvelopeValidator,
    items: usize,
    bytes: usize,
}

impl PublicationView {
    /// Materialized outputs use their output name as the stream. Events
    /// include only the current turn. Revisions retain the active lineage.
    pub fn chunks(&self, output: &str, stream: &str) -> impl Iterator<Item = &Value> {
        self.heads
            .get(&(output.into(), OutputStreamId(stream.into())))
            .into_iter()
            .flat_map(|h| h.chunks.iter().map(Rc::as_ref))
    }

    fn working(&self) -> Self {
        let mut next = self.clone();
        for ((output, _), head) in &mut next.heads {
            if matches!(next.validator.outputs[output], WorkflowOutputFamily::Events) {
                next.items -= head.chunks.len();
                next.bytes -= head.bytes;
                head.chunks.clear();
                head.bytes = 0;
            }
        }
        next
    }

    fn push(
        &mut self,
        frame: &WorkflowOutputPublication,
        tx: Option<TurnTransactionId>,
        expected: OutputFinality,
        limits: Limits,
    ) -> Result<Key> {
        use TypedRevisionOperation::*;
        use WorkflowOutputPublication::*;
        let (output, stream, operation, payload, finality) = match frame {
            Materialized {
                output,
                operation,
                payload,
                finality,
            } => {
                ensure!(
                    matches!(
                        self.validator.outputs.get(output),
                        Some(WorkflowOutputFamily::Materialized)
                    ) && matches!(operation, Append | Replace),
                    "unexpected materialized {operation:?} for {output:?}, verify output declarations"
                );
                (
                    output,
                    OutputStreamId(output.clone()),
                    *operation,
                    Some(payload),
                    *finality,
                )
            }
            Event {
                output,
                stream,
                payload,
                finality,
                ..
            } => {
                ensure!(
                    !stream.0.is_empty()
                        && matches!(
                            self.validator.outputs.get(output),
                            Some(WorkflowOutputFamily::Events)
                        ),
                    "unexpected event {output:?}/{stream:?}, check stream identity and event declarations"
                );
                (output, stream.clone(), Append, Some(payload), *finality)
            }
            Revision(r) => {
                ensure!(
                    Some(r.transaction) == tx,
                    "revision belongs to {:?}, expected {tx:?}, deliver one turn in order",
                    r.transaction
                );
                (
                    &r.output,
                    r.stream.clone(),
                    r.operation,
                    r.payload.as_ref(),
                    r.finality,
                )
            }
            _ => bail!(
                "unexpected transaction resolution in payload batch, deliver only the original frames"
            ),
        };
        ensure!(
            finality == expected,
            "output {output:?} has {finality:?} finality, expected {expected:?}, check the publication mode"
        );
        let key = (output.clone(), stream);
        let old = self.heads.get(&key);
        ensure!(
            old.is_some() || self.heads.len() < limits.items.get(),
            "output {key:?} exceeds {} streams, increase the receiver item limit",
            limits.items
        );
        let clear = matches!(operation, Replace | Retract);
        let retained = old.filter(|_| clear);
        let raw = payload
            .map(Value::as_raw_bytes)
            .transpose()
            .with_context(|| format!("stage {key:?} on the host before delivery"))?;
        let items = (self.items - retained.map_or(0, |h| h.chunks.len()))
            .checked_add(usize::from(payload.is_some()));
        let bytes =
            (self.bytes - retained.map_or(0, |h| h.bytes)).checked_add(raw.map_or(0, |b| b.len()));
        let (Some(items), Some(bytes)) = (items, bytes) else {
            bail!("receiver size overflow at {key:?}, reduce the output size")
        };
        ensure!(
            items <= limits.items.get() && bytes <= limits.bytes.get(),
            "output {key:?} needs {items} chunks and {bytes} payload bytes, increase receiver limits {limits:?}"
        );
        let chunk = payload.map(clone_value).transpose()?.map(Rc::new);
        let cursor = match frame {
            Revision(r) => {
                self.validator.apply_with_finality(r, expected)?;
                self.validator.state(output, &key.1)
            }
            _ => {
                let n = old
                    .map_or(0, |h| h.cursor.sequence)
                    .checked_add(1)
                    .context("output sequence exhausted, start a new session")?;
                if let Event { sequence, .. } = frame {
                    ensure!(
                        sequence.0 == n,
                        "event {key:?} expected sequence {n}, got {sequence:?}, restore the missing events"
                    );
                }
                RevisionStreamState {
                    sequence: n,
                    revision: n,
                    lineage: n,
                    closed: false,
                }
            }
        };
        let head = self.heads.entry(key.clone()).or_default();
        head.cursor = cursor;
        if clear {
            head.chunks.clear();
            head.bytes = 0;
        }
        if let Some(value) = chunk {
            head.bytes += raw.map_or(0, |b| b.len());
            head.chunks.push(value);
        }
        self.items = items;
        self.bytes = bytes;
        Ok(key)
    }
}

struct Preview {
    tx: TurnTransactionId,
    baseline: TurnBaselineId,
    view: PublicationView,
    touched: BTreeSet<Key>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Resolution {
    Pending,
    Committed,
    Aborted(TurnAbortReason),
}

/// Logical bounds per view on host payload bytes, chunks and stream count.
/// A preview and the committed view may coexist. The receiver does not
/// reserve producer memory or change the engine's transaction decision.
pub struct PublicationReceiver {
    mode: TurnPublicationMode,
    committed: PublicationView,
    pending: Option<Preview>,
    limits: Limits,
}

impl PublicationReceiver {
    pub fn new(workflow: &WorkflowSpec, limits: Limits) -> Self {
        Self {
            mode: workflow.publication_mode.into(),
            committed: PublicationView {
                heads: BTreeMap::new(),
                validator: RevisionEnvelopeValidator::new(
                    workflow
                        .outputs
                        .iter()
                        .map(|(k, v)| (k.clone(), v.family.clone())),
                ),
                items: 0,
                bytes: 0,
            },
            pending: None,
            limits,
        }
    }

    pub fn committed(&self) -> &PublicationView {
        &self.committed
    }

    pub fn preview(&self) -> Option<&PublicationView> {
        self.pending.as_ref().map(|p| &p.view)
    }

    pub fn begin(&mut self, tx: TurnTransactionId, baseline: TurnBaselineId) -> Result<()> {
        ensure!(
            self.pending.is_none(),
            "cannot admit {tx:?}, resolve the previous turn first"
        );
        ensure!(
            self.mode == TurnPublicationMode::ProvisionalRevisions,
            "commit-only output has no preview, deliver the complete committed batch"
        );
        self.pending = Some(Preview {
            tx,
            baseline,
            view: self.committed.working(),
            touched: BTreeSet::new(),
        });
        Ok(())
    }

    /// Apply exactly one live frame. A failed frame leaves the visible
    /// projection intact. Only the engine can supply the resolution.
    pub fn receive(&mut self, frame: &WorkflowOutputPublication) -> Result<Resolution> {
        use WorkflowOutputPublication::*;
        let p = self
            .pending
            .as_mut()
            .context("no open preview, begin with the admitted transaction and baseline")?;
        match frame {
            TransactionCommitted {
                transaction,
                baseline,
            }
            | AbortToBaseline {
                transaction,
                baseline,
                ..
            } => {
                ensure!(
                    (*transaction, *baseline) == (p.tx, p.baseline),
                    "unexpected resolution {transaction:?}/{baseline:?}, deliver {:?}/{:?} first",
                    p.tx,
                    p.baseline
                );
            }
            _ => {
                let key =
                    p.view
                        .push(frame, Some(p.tx), OutputFinality::Provisional, self.limits)?;
                p.touched.insert(key);
                return Ok(Resolution::Pending);
            }
        }
        if let AbortToBaseline {
            reason, streams, ..
        } = frame
        {
            let mut seen = BTreeSet::new();
            for s in streams {
                let key = (s.output.clone(), s.stream.clone());
                let c = self
                    .committed
                    .heads
                    .get(&key)
                    .map(|h| h.cursor)
                    .unwrap_or_default();
                ensure!(
                    self.committed.validator.outputs.contains_key(&s.output)
                        && !s.stream.0.is_empty()
                        && (s.head, s.sequence, s.lineage, s.closed)
                            == (c.revision, c.sequence, c.lineage, c.closed)
                        && seen.insert(key),
                    "invalid or duplicate abort cursor {s:?}, restore the exact admission baseline"
                );
            }
            ensure!(
                p.touched.is_subset(&seen),
                "abort omitted visible streams, deliver all admission cursors"
            );
            self.pending = None;
            Ok(Resolution::Aborted(*reason))
        } else {
            p.view.check_closed()?;
            self.committed = self
                .pending
                .take()
                .context("missing preview during commit")?
                .view;
            Ok(Resolution::Committed)
        }
    }

    /// Atomic delivery from an already committed engine journal. The
    /// commit-only mode has no synthetic terminal record. Delivery errors
    /// leave this view unchanged and never authorize re-execution.
    pub fn deliver_committed(&mut self, frames: &[WorkflowOutputPublication]) -> Result<()> {
        ensure!(
            self.pending.is_none(),
            "resolve the active preview before delivering a committed batch"
        );
        let (frames, tx, finality) = match frames.split_last() {
            Some((
                WorkflowOutputPublication::TransactionCommitted { transaction, .. },
                payloads,
            )) => (payloads, Some(*transaction), OutputFinality::Provisional),
            _ => (frames, None, OutputFinality::Final),
        };
        ensure!(
            (self.mode == TurnPublicationMode::CommitOnly) == (finality == OutputFinality::Final),
            "journal resolution disagrees with {:?}, deliver the complete journal for this workflow",
            self.mode
        );
        self.fold(frames, tx, finality)
    }

    pub(crate) fn limits(&self) -> Limits {
        self.limits
    }

    // This receiver stays private to the consuming execution plan until
    // transaction.commit succeeds. On any error the plan drops the view.
    pub(crate) fn stage(&mut self, journal: &OutputPublicationJournal) -> Result<()> {
        let finality = match journal.publication_mode {
            TurnPublicationMode::CommitOnly => OutputFinality::Final,
            TurnPublicationMode::ProvisionalRevisions => OutputFinality::Provisional,
        };
        self.fold(&journal.publications, Some(journal.transaction), finality)
    }

    fn fold(
        &mut self,
        frames: &[WorkflowOutputPublication],
        mut tx: Option<TurnTransactionId>,
        finality: OutputFinality,
    ) -> Result<()> {
        let mut next = self.committed.working();
        for frame in frames {
            if let WorkflowOutputPublication::Revision(r) = frame {
                tx.get_or_insert(r.transaction);
            }
            next.push(frame, tx, finality, self.limits)?;
        }
        next.check_closed()?;
        self.committed = next;
        Ok(())
    }
}

impl PublicationView {
    fn check_closed(&self) -> Result<()> {
        for (key, cursor) in &self.validator.streams {
            ensure!(
                cursor.closed,
                "missing finalize for {key:?}, restore the full ordered revision trace"
            );
        }
        Ok(())
    }
}
