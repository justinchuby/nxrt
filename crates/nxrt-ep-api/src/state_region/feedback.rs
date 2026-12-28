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
    /// Compile without allocating feedback banks, staging or request mappings.
    /// A returned factory must support movable instances. Check the compiled
    /// layout against capacity now and check actual allocations again on bind.
    /// None declines this allocation policy before compilation. Errors after
    /// acceptance are terminal and must not trigger eager allocation.
    fn prepare_movable(
        &self,
        _graph: &FixedBundleFeedback,
        _capacity: FeedbackCapacity,
    ) -> Result<Option<Arc<dyn FixedBundleFactory>>> {
        Ok(None)
    }

    /// A compile error after acceptance is terminal. Own all dependencies.
    fn compile(
        &self,
        graph: &FixedBundleFeedback,
        capacity: FeedbackCapacity,
    ) -> Result<Box<dyn FixedBundleKernel>>;
}

/// For each destination field, the index to borrow in the source snapshot.
/// The default identity works at any width and needs no mapping allocation.
/// A nonidentity order always covers the entire tuple exactly once.
#[derive(Clone, Debug, Default)]
pub struct FeedbackFieldOrder(Option<Arc<[usize]>>);

impl FeedbackFieldOrder {
    pub fn new(indices: Vec<usize>) -> Result<Self> {
        if indices.iter().copied().eq(0..indices.len()) {
            return Ok(Self::default());
        }
        let mut seen = vec![false; indices.len()];
        for &i in &indices {
            if i >= seen.len() || std::mem::replace(&mut seen[i], true) {
                return Err(EpError::KernelFailed(format!(
                    "invalid feedback field {i}, supply each source field in 0..{} exactly once",
                    indices.len()
                )));
            }
        }
        Ok(Self(Some(indices.into())))
    }

    /// None means identity. Providers unable to reorder must decline Some.
    pub fn indices(&self) -> Option<&[usize]> {
        self.0.as_deref()
    }

    /// Resolve a chain directly against the original allocation. Reject
    /// mismatched widths even when the destination would use a valid subset.
    pub fn through(&self, source: &Self, fields: usize) -> Option<Self> {
        if [self, source]
            .iter()
            .any(|map| map.indices().is_some_and(|v| v.len() != fields))
        {
            return None;
        }
        match (self.indices(), source.indices()) {
            (None, _) => Some(source.clone()),
            (_, None) => Some(self.clone()),
            (Some(to), Some(from)) => {
                // Composing bijections of the same width preserves bijectivity.
                if to.iter().map(|&i| from[i]).eq(0..fields) {
                    return Some(Self::default());
                }
                Some(Self(Some(to.iter().map(|&i| from[i]).collect())))
            }
        }
    }
}

/// An immutable, pinned tuple. Read fields in source input order, then
/// schema order. The version must remain readable after kernel destruction.
pub trait FeedbackSnapshot: Any {
    /// Opt into moving an idle completed bank with a session between threads.
    /// This never transfers a pending submission or permits concurrent use.
    fn into_movable(self: Box<Self>) -> Option<Box<dyn FeedbackSnapshot + Send>> {
        None
    }

    fn read(&self, fields: &mut [TensorMut]) -> Result<()>;
}

/// Own every lease through completion, even when abandoned. Dropping
/// the owner may block. Neither timeout nor cancellation proves completion.
pub trait FeedbackDrain {
    /// A timeout leaves the request intact. Readiness includes failure.
    fn wait_timeout(&self, timeout: Duration) -> bool;
    fn discard(self: Box<Self>) -> Result<()>;
}

/// Fenced ordinary outputs in producer order. The provider retains their
/// allocation independently of the state bank. A declined direct binding
/// must leave this lease readable without rerunning the producer.
pub trait FeedbackOutputs: Any {
    /// Consume the lease after validating and filling the Host destinations.
    fn read(self: Box<Self>, outputs: &mut [TensorMut]) -> Result<()>;
}

/// Private result of one successful forward. Either lease can outlive
/// the other, the submission and the originating kernel.
pub struct CompletedFeedback {
    pub state: Box<dyn FeedbackSnapshot>,
    pub outputs: Box<dyn FeedbackOutputs>,
}

/// One accepted submission. Only successful completion may expose a successor.
pub trait FeedbackSubmission: FeedbackDrain {
    /// Wait for success without reading outputs or releasing their storage.
    fn complete(self: Box<Self>) -> Result<CompletedFeedback>;

    /// Providers may fuse completion and immediate Host delivery.
    fn finish(self: Box<Self>, outputs: &mut [TensorMut]) -> Result<Box<dyn FeedbackSnapshot>> {
        let result = self.complete()?;
        result.outputs.read(outputs)?;
        Ok(result.state)
    }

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
    /// Opt into moving an idle execution instance with a session between threads.
    /// This never transfers a pending submission or permits concurrent use.
    fn into_movable(self: Box<Self>) -> Option<Box<dyn FixedBundleKernel + Send>> {
        None
    }

    /// Opt into rebinding a completed snapshot as a local read-only input.
    /// Prove physical compatibility, including device context, layout and
    /// synchronization. Pin the original storage and funding through the
    /// last reader or submission, even after the source kernel is dropped.
    /// Never copy payloads, reserve a bank or submit work here. Return None
    /// when unsupported. Logical slot authorization belongs to the caller.
    /// Apply the complete field order to the source's logical fields on
    /// both readback and dispatch. Decline unsupported permutations.
    fn share_snapshot(
        &self,
        _source: &dyn FeedbackSnapshot,
        _order: &FeedbackFieldOrder,
    ) -> Option<Box<dyn FeedbackSnapshot>> {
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
    /// Bind completed ordinary outputs directly, with one source index
    /// per ordinary input in graph order. Check the opaque output type,
    /// indices, layout, access and funding independently of the local base.
    /// Retain every borrowed allocation through retirement. No payload
    /// copies or implicit staging. None declines without submitting work.
    fn submit_resident(
        &mut self,
        _base: &dyn FeedbackSnapshot,
        _outputs: &dyn FeedbackOutputs,
        _indices: &[usize],
    ) -> Result<Option<Box<dyn FeedbackSubmission>>> {
        Ok(None)
    }

    fn submit(
        &mut self,
        base: &dyn FeedbackSnapshot,
        inputs: &[TensorView],
    ) -> Result<Box<dyn FeedbackSubmission>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_order_composes_only_complete_bijections() {
        for bad in [vec![0, 0], vec![2, 0]] {
            assert!(
                FeedbackFieldOrder::new(bad)
                    .unwrap_err()
                    .to_string()
                    .contains("exactly once")
            );
        }
        let direct = FeedbackFieldOrder::new(vec![0, 1, 2]).unwrap();
        assert!(direct.indices().is_none());
        let rotate = FeedbackFieldOrder::new(vec![1, 2, 0]).unwrap();
        let reverse = FeedbackFieldOrder::new(vec![2, 1, 0]).unwrap();
        assert_eq!(
            reverse.through(&rotate, 3).unwrap().indices().unwrap(),
            [0, 2, 1]
        );
        assert!(reverse.through(&reverse, 3).unwrap().indices().is_none());
        assert!(direct.through(&rotate, 2).is_none());
        assert!(rotate.through(&direct, 4).is_none());
    }
}
