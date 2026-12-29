//! Optimistic concurrency for a named session. The stamp owns no buffers.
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

/// One named session at a committed boundary. The caller chooses the
/// request inputs. Only the engine can issue a stamp for the current owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionVersion {
    Native(NativeSessionVersion),
    Workflow(WorkflowSessionVersion),
}

impl SessionVersion {
    pub fn session_id(&self) -> SessionId {
        match self {
            Self::Native(version) => version.session_id(),
            Self::Workflow(version) => version.session,
        }
    }
}

/// The same incarnation and turn number used by prepared workflow plans.
/// No tensor data or ownership of the worker is retained.
#[derive(Clone)]
pub struct WorkflowSessionVersion {
    session: SessionId,
    turn: crate::pipeline::SessionTurnVersion,
}

impl PartialEq for WorkflowSessionVersion {
    fn eq(&self, other: &Self) -> bool {
        self.session == other.session && self.turn.matches(&other.turn)
    }
}
impl Eq for WorkflowSessionVersion {}

impl std::fmt::Debug for WorkflowSessionVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkflowSessionVersion")
            .field("session", &self.session)
            .field("turn", &self.turn.value())
            .finish_non_exhaustive()
    }
}

impl Engine {
    /// Observe a named owner before releasing it to another caller. This
    /// requires neither checkpoint permission nor a portable state codec.
    pub fn session_version(&self, session: SessionId) -> anyhow::Result<SessionVersion> {
        if self.holds_decode_core() {
            return self
                .native_session_version(session)
                .map(SessionVersion::Native);
        }
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&session),
            "workflow session {session} is absent. Create or restore the session before observing its version"
        );
        let turn = self
            .workflow
            .bind_session_turn_version(&session.to_string())?;
        Ok(SessionVersion::Workflow(WorkflowSessionVersion {
            session,
            turn,
        }))
    }

    /// Check a stamp against the actual owner selected by a caller or lease.
    /// Hold exclusive access through the operation. Checking a version does
    /// not retain state or grant permission to snapshot, fork or write.
    pub fn require_session_version(
        &self,
        session: SessionId,
        expected: &SessionVersion,
    ) -> Result<(), SessionVersionConflict> {
        if expected.session_id() != session {
            return Err(SessionVersionConflict { session });
        }
        match expected {
            SessionVersion::Native(stamp) => self.native_state_at_version(*stamp).map(|_| ()),
            SessionVersion::Workflow(stamp)
                if self.workflow_sessions.contains_key(&session)
                    && self
                        .workflow
                        .session_version_matches(&session.to_string(), &stamp.turn) =>
            {
                Ok(())
            }
            SessionVersion::Workflow(_) => Err(SessionVersionConflict { session }),
        }
    }
}

/// The expected session revision is no longer current on this engine.
#[derive(Debug, thiserror::Error)]
#[error(
    "Session {session} has a foreign, expired or stale base version. Reconcile the request with the current state on its owning engine before retrying"
)]
pub struct SessionVersionConflict {
    pub session: SessionId,
}

/// The supplied input cannot be reconciled with a versioned decoder turn.
#[derive(Debug, thiserror::Error)]
#[error(
    "Versioned Native generation needs exact token IDs for Append mode or the complete text or token IDs for Full mode. Use a workflow for multi-row inputs or media"
)]
pub struct InvalidNativeSessionPrompt;

impl Engine {
    /// Compare the complete owner identity under the borrow used by the
    /// operation. A stamp never admits a lookup by local session ID alone.
    pub(super) fn native_state_at_version(
        &self,
        expected: NativeSessionVersion,
    ) -> Result<&NativeSessionState, SessionVersionConflict> {
        let session = expected.session_id();
        self.native_sessions
            .get(&session)
            .filter(|state| {
                NativeSessionVersion::capture(self.session_fork_origin, session, state) == expected
            })
            .ok_or(SessionVersionConflict { session })
    }
}
