//! Optimistic concurrency for a named decoder. The stamp owns no buffers.
//! A checkpoint can carry the same stamp plus the data needed to restore it.

use super::*;

/// An engine-local observation of a committed Native conversation. Copying
/// the stamp neither pins the session nor keeps a decoder or history alive.
/// Equal token counts and even identical tokens do not imply equal versions.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NativeSessionVersion {
    pub(super) origin: SessionForkOrigin,
    pub(super) source: SessionId,
    pub(super) epoch: u64,
    revision: model::NativeSessionCommitVersion,
}

impl NativeSessionVersion {
    pub(super) fn capture(
        origin: SessionForkOrigin,
        source: SessionId,
        state: &NativeSessionState,
    ) -> Self {
        Self {
            origin,
            source,
            epoch: state.generation,
            revision: state.commit_version,
        }
    }

    /// Owner within the engine that issued the stamp.
    pub fn session_id(self) -> SessionId {
        self.source
    }
}

impl std::fmt::Debug for NativeSessionVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeSessionVersion")
            .field("source", &self.source)
            .field("epoch", &self.epoch)
            .field("revision", &self.revision)
            .finish_non_exhaustive()
    }
}

/// The expected Native history is no longer current on this engine.
#[derive(Debug, thiserror::Error)]
#[error(
    "Native token delta for session {session} has a foreign, expired or stale base version. Reconcile the complete prompt on the owning engine before submitting another delta"
)]
pub struct NativeDeltaConflict {
    pub session: SessionId,
}
