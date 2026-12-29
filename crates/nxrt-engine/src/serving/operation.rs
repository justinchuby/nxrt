//! Opt-in lost-response recovery for one in-process serving scope.
//! The application authenticates the scope, assigns increasing operation
//! numbers and hashes all semantic inputs. Retire records only after delivery
//! or explicit abandonment. Do not reconstruct a window after process loss
//! and blindly resubmit an uncertain request.

use nxrt_session::state::{
    StateConflict, StateHandle, StateVersion, WriteOutcome, WriteReceipt, WriteTicket,
};
use std::{
    collections::BTreeMap,
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

/// Stable across retries. Include model, conditioning and sampling parameters
/// in the canonical digest. The version includes the in-process lineage.
#[derive(Clone, PartialEq, Eq)]
pub struct OperationKey {
    pub number: u64,
    pub input_digest: [u8; 32],
    pub expected: StateVersion,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum OperationError {
    #[error(
        "operation {0} has different inputs or a different base version. Use the original key or issue a new operation"
    )]
    Conflict(u64),
    #[error(
        "operation {0} is pending or committed. Recover its recorded outcome before proceeding"
    )]
    Recorded(u64),
    #[error(
        "operation {0} has no retained receipt in this window. Reconcile its outcome before proceeding"
    )]
    Unknown(u64),
    #[error(
        "response window is full. Acknowledge or abandon a completed operation before admitting more work"
    )]
    Full,
    #[error(
        "operation {0} has a different attempt. Recover the current receipt before retiring the result"
    )]
    WrongAttempt(u64),
    #[error(
        "the attempt already resolved. Stage the result before publication and recover the original receipt"
    )]
    Resolved,
    #[error(transparent)]
    State(#[from] StateConflict),
}

/// Evidence returned only after observing a terminal outcome. The receipt
/// retains no result, model data or cancellation rights.
#[derive(Clone, Debug)]
pub struct OperationReceipt(WriteReceipt);

/// A publication receipt says nothing about delivery to an external sink.
pub enum OperationOutcome<R> {
    Pending,
    Aborted(OperationReceipt),
    Committed {
        receipt: OperationReceipt,
        version: StateVersion,
        /// Missing if the caller committed without staging a result.
        /// Recover separately or surface uncertainty. Never resample.
        result: Option<Arc<R>>,
    },
}

struct Record<R> {
    key: OperationKey,
    receipt: WriteReceipt,
    result: Mutex<Option<Arc<R>>>,
}

/// Single-use authority for the result of one exact attempt. An aborted
/// writer cannot populate the slot of a replacement, even for the same key.
#[must_use = "stage the response before publishing to enable result recovery"]
pub struct ResponseSlot<R>(Arc<Record<R>>);

impl<R> ResponseSlot<R> {
    /// Stage an immutable result or a separately funded result reference.
    /// No external effects. The record exposes it only on publication.
    pub fn stage(self, result: R) -> Result<(), OperationError> {
        let result = Arc::new(result);
        let mut slot = self
            .0
            .result
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.0.receipt.outcome().is_some() {
            return Err(OperationError::Resolved);
        }
        *slot = Some(result);
        Ok(())
    }
}

/// Bounded receipt index owned by the serving scheduler. It holds no model
/// state unless the caller explicitly stores it as R. Use a compact response
/// or a charged result reference. The bound counts records, not payload bytes.
pub struct OperationWindow<R> {
    limit: NonZeroUsize,
    latest: Option<u64>,
    records: BTreeMap<u64, Arc<Record<R>>>,
}

impl<R> OperationWindow<R> {
    /// Open a fresh scope. After process loss use `resume_after` with the
    /// recorded issuance bound, or reject requests from the old scope.
    pub fn new(limit: NonZeroUsize) -> Self {
        Self {
            limit,
            latest: None,
            records: BTreeMap::new(),
        }
    }

    /// Start a replacement window after losing the in-process receipts.
    /// Supply the highest operation number durably issued in this scope,
    /// including outstanding intents. Earlier numbers remain uncertain
    /// even if the restored state has the expected contents.
    pub fn resume_after(limit: NonZeroUsize, issued_through: u64) -> Self {
        Self {
            latest: Some(issued_through),
            ..Self::new(limit)
        }
    }

    fn matching(&self, key: &OperationKey) -> Result<&Record<R>, OperationError> {
        match self.records.get(&key.number) {
            None => Err(OperationError::Unknown(key.number)),
            Some(record) if record.key != *key => Err(OperationError::Conflict(key.number)),
            Some(record) => Ok(record),
        }
    }

    /// Register before dispatch. A proven abort can retry the same key with a
    /// fresh attempt. A stale epoch alone is never proof of a successful call.
    pub fn reserve<T>(
        &mut self,
        head: &StateHandle<T>,
        key: &OperationKey,
    ) -> Result<(WriteTicket<T>, ResponseSlot<R>), OperationError> {
        if self.latest.is_some_and(|n| key.number <= n) {
            if self.matching(key)?.receipt.outcome() != Some(&WriteOutcome::Aborted) {
                return Err(OperationError::Recorded(key.number));
            }
        } else if self.records.len() >= self.limit.get() {
            return Err(OperationError::Full);
        }
        let ticket = head.reserve(&key.expected)?;
        let record = Arc::new(Record {
            key: key.clone(),
            receipt: ticket.receipt(),
            result: Mutex::new(None),
        });
        self.latest = Some(self.latest.map_or(key.number, |n| n.max(key.number)));
        self.records.insert(key.number, record.clone());
        Ok((ticket, ResponseSlot(record)))
    }

    /// Resolve from the reservation's actual outcome even if the head has
    /// advanced or its owner has gone away. This never cancels or dispatches.
    pub fn recover(&self, key: &OperationKey) -> Result<OperationOutcome<R>, OperationError> {
        let record = self.matching(key)?;
        Ok(match record.receipt.outcome() {
            None => OperationOutcome::Pending,
            Some(WriteOutcome::Aborted) => {
                OperationOutcome::Aborted(OperationReceipt(record.receipt.clone()))
            }
            Some(WriteOutcome::Published(version)) => OperationOutcome::Committed {
                receipt: OperationReceipt(record.receipt.clone()),
                version: version.clone(),
                // Synchronize with a stage that began just before publication.
                result: record
                    .result
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone(),
            },
        })
    }

    /// Release after acknowledgement or explicit abandonment. Only a
    /// terminal observation of this exact attempt can retire its result.
    /// Retired numbers remain closed even when the window becomes empty.
    pub fn retire(
        &mut self,
        key: &OperationKey,
        observed: &OperationReceipt,
    ) -> Result<(), OperationError> {
        if !self.matching(key)?.receipt.same_attempt(&observed.0) {
            return Err(OperationError::WrongAttempt(key.number));
        }
        self.records.remove(&key.number);
        Ok(())
    }
}
