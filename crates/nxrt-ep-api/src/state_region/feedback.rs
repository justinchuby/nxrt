//! Fixed-bank feedback for whole, explicitly projected TensorBundle graphs.
//! This in-process profile has its own private versions. It does not borrow a
//! store or require a synchronous kernel to hold a borrow across completion.
use super::StateSupport;
use crate::{EpError, Result, TensorMut, TensorView};
use nxrt_ir::state::FixedBundleFeedback;
use std::{any::Any, sync::Arc, time::Duration};

#[derive(Clone, Copy, Debug)]
pub struct FeedbackCapacity {
    /// Include the committed base, retained snapshots and every in-flight write.
    pub banks: usize,
    /// Number of outstanding invocations, including unread results.
    pub lanes: usize,
    /// All banks and staging buffers. Excludes model, driver and caller memory.
    pub max_buffer_bytes: usize,
}

impl FeedbackCapacity {
    pub fn validate(self) -> Result<()> {
        if self.banks < 2 {
            return Err(EpError::KernelFailed(
                "feedback needs at least two banks for private writes".into(),
            ));
        }
        if self.lanes == 0 || self.lanes >= self.banks {
            return Err(EpError::KernelFailed(format!(
                "requested {} lanes with {} feedback banks. Reserve one base bank plus one bank per lane, with at least one lane",
                self.lanes, self.banks
            )));
        }
        Ok(())
    }
}

/// Actual storage across all banks and lanes after binding.
#[derive(Clone, Copy, Debug)]
pub struct FeedbackStorage {
    pub lanes: usize,
    pub banks: usize,
    /// Logical bytes of one complete state.
    pub state_bytes: usize,
    /// Physical bytes across all state banks, including padding.
    pub bank_bytes: usize,
    /// Physical bytes used by ordinary input and output buffers.
    pub staging_bytes: usize,
}

/// Reusable slots in an already allocated pool. A retained snapshot pins
/// one bank regardless of how many readers share it. A pending result keeps
/// its leases until consumed or drained, even after logical cancellation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FeedbackAvailability {
    pub free_banks: usize,
    pub free_lanes: usize,
}

impl FeedbackAvailability {
    /// Uploading a state only needs a destination bank.
    pub fn can_seed(self) -> bool {
        self.free_banks > 0
    }

    /// Advancing an existing local base needs a private bank and a lane.
    pub fn can_submit(self) -> bool {
        self.can_seed() && self.free_lanes > 0
    }
}

pub trait FixedBundleCompiler: Send + Sync {
    /// Explicit opt-in to lossless checkpoint transfer. Every accepted
    /// program must preserve all field bits through read and seed, including
    /// signed zeros and NaN payloads. Compute precision is independent.
    fn supports_exact_transfer(&self) -> bool {
        false
    }

    /// Inspect all ports and operations without compiling, reserving buffers
    /// or touching request state. Decline unsupported precision or layout.
    fn probe(&self, graph: &FixedBundleFeedback, capacity: FeedbackCapacity) -> StateSupport;
    /// A compile error after acceptance is terminal. Own all dependencies.
    fn compile(
        &self,
        graph: &FixedBundleFeedback,
        capacity: FeedbackCapacity,
    ) -> Result<Box<dyn FixedBundleKernel>>;
}

/// An immutable, pinned tuple. Read fields in source input order, then
/// schema order. The version must remain readable after kernel destruction.
pub trait FeedbackSnapshot: Any {
    fn read(&self, fields: &mut [TensorMut]) -> Result<()>;
}

/// Own every lease through completion, even when abandoned. Dropping
/// the owner may block. Neither timeout nor cancellation proves completion.
pub trait FeedbackDrain {
    /// A timeout leaves the request intact. Readiness includes failure.
    fn wait_timeout(&self, timeout: Duration) -> bool;
    fn discard(self: Box<Self>) -> Result<()>;
}

/// One accepted submission. Only finish may expose a successor.
pub trait FeedbackSubmission: FeedbackDrain {
    fn finish(self: Box<Self>, outputs: &mut [TensorMut]) -> Result<Box<dyn FeedbackSnapshot>>;
    /// Give up the result and transfer the leases to a movable drain
    /// without waiting. Thread-affine providers return `Err(self)` intact.
    fn try_into_drain(
        self: Box<Self>,
    ) -> std::result::Result<Box<dyn FeedbackDrain + Send>, Box<dyn FeedbackSubmission>>;
}

/// Reusable compiled code and binding requirements for one projection.
/// Retain no request mappings, state, bank or lane leases. Recheck capacity
/// at each binding, including any limits imposed by the original compilation.
pub trait FixedBundleFactory: Send + Sync {
    fn bind(self: Arc<Self>, capacity: FeedbackCapacity) -> Result<Box<dyn FixedBundleKernel>>;
}

/// A local execution instance. State fields follow the projected links.
/// Ordinary ports stay in graph order. Check all Host views and reject
/// foreign versions before execution. Never retain borrowed Host storage.
pub trait FixedBundleKernel {
    /// Opt into rebinding a completed snapshot as a local read-only input.
    /// Prove physical compatibility, including device context, layout and
    /// synchronization. Pin the original storage and funding through the
    /// last reader or submission, even after the source kernel is dropped.
    /// Never copy payloads, reserve a bank or submit work here. Return None
    /// when unsupported. Logical slot authorization belongs to the caller.
    fn share_snapshot(&self, _source: &dyn FeedbackSnapshot) -> Option<Box<dyn FeedbackSnapshot>> {
        None
    }

    /// Opt in only when fresh, independent execution instances can be
    /// created without reusing this instance's mutable resources.
    fn factory(&self) -> Option<Arc<dyn FixedBundleFactory>> {
        None
    }

    fn storage(&self) -> FeedbackStorage;
    /// Optional, advisory observation. Never wait for completion or reserve
    /// resources here. Concurrent releases can make counts conservative.
    /// Check actual leases again on seed, stage and submit.
    fn availability(&mut self) -> Option<FeedbackAvailability> {
        None
    }

    fn seed(&mut self, fields: &[TensorView]) -> Result<Box<dyn FeedbackSnapshot>>;
    fn stage(
        &mut self,
        base: &dyn FeedbackSnapshot,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<Box<dyn FeedbackSnapshot>>;
    fn submit(
        &mut self,
        base: &dyn FeedbackSnapshot,
        inputs: &[TensorView],
    ) -> Result<Box<dyn FeedbackSubmission>>;
}
