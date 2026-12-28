//! An opt-in witness for a portable state file. Losing the owner leaves
//! the last committed revision valid. Explicit retirement invalidates it.
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// Process-local observation of one committed session revision. This holds
/// neither the session nor its worker alive.
pub struct SessionRevision(Arc<AtomicBool>);

impl SessionRevision {
    /// Fence the old owner before using this observation for recovery.
    /// A live owner could otherwise commit immediately after this check.
    pub fn is_current(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// All observers at one cut share a flag. Publication never allocates.
/// Dropping a worker is deliberately distinct from closing a session.
#[derive(Clone, Default)]
pub(crate) struct RevisionObservers(Option<Arc<AtomicBool>>);

impl RevisionObservers {
    pub(crate) fn observe(&mut self) -> SessionRevision {
        SessionRevision(
            self.0
                .get_or_insert_with(|| Arc::new(AtomicBool::new(true)))
                .clone(),
        )
    }

    pub(crate) fn invalidate(&mut self) {
        if let Some(current) = self.0.take() {
            current.store(false, Ordering::Release);
        }
    }
}
