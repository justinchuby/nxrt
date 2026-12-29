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

impl WorkflowSessionVersion {
    fn require_child(&self, turn: &crate::pipeline::SessionTurnVersion) -> anyhow::Result<()> {
        anyhow::ensure!(
            turn.branches_from(&self.turn),
            "workflow selection requires a direct child of unchanged session {}, supply every intermediate in fork order or fork a fresh candidate",
            self.session
        );
        Ok(())
    }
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

/// A reusable pin of one committed session version on this worker. Cloning
/// shares the retained data. Drop the last pin to release its references.
/// Use [SessionTransfer] for a portable or cross-worker handoff.
#[derive(Clone)]
pub struct SessionCheckpoint(std::rc::Rc<PinnedSession>);

// Keep the stamp and the captured data inseparable. In particular a caller
// cannot pair another child's content with a legitimate fork point.
enum PinnedSession {
    Native(NativeSessionCheckpoint),
    Workflow(SessionId, crate::pipeline::WorkflowSessionCheckpoint),
}

enum WorkflowChild<'a> {
    Live(&'a WorkflowSessionVersion),
    Pinned(SessionId, &'a crate::pipeline::WorkflowSessionCheckpoint),
}

impl std::fmt::Debug for SessionCheckpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionCheckpoint")
            .field("version", &self.version())
            .finish_non_exhaustive()
    }
}

impl SessionCheckpoint {
    pub(crate) fn workflow_pin(&self) -> anyhow::Result<&crate::WorkflowSessionCheckpoint> {
        match &*self.0 {
            PinnedSession::Workflow(_, cut) => Ok(cut),
            PinnedSession::Native(_) => anyhow::bail!(
                "Native decoder checkpoint has no workflow slots, select a managed workflow checkpoint"
            ),
        }
    }

    /// The original observation, even after one or more restorations.
    pub fn version(&self) -> SessionVersion {
        match &*self.0 {
            PinnedSession::Native(cut) => SessionVersion::Native(cut.version()),
            PinnedSession::Workflow(session, cut) => {
                SessionVersion::Workflow(WorkflowSessionVersion {
                    session: *session,
                    turn: cut.turn.clone(),
                })
            }
        }
    }

    /// Create an independent child at this exact version without restoring
    /// or reopening its source. The direct parent is the pinned turn itself.
    /// Later turns on the source cannot accept this child's publications.
    pub fn fork(&self, engine: &mut Engine) -> anyhow::Result<SessionId> {
        match &*self.0 {
            PinnedSession::Native(cut) => Ok(engine.fork_native_checkpoint(cut)?),
            PinnedSession::Workflow(source, cut) => {
                engine.check_session_branch_policy(*source)?;
                let snapshot = engine.workflow.copy_local_checkpoint(cut)?;
                Ok(engine.install_workflow_child(&cut.turn, snapshot, cut.counted_tokens)?)
            }
        }
    }

    /// Roll this same owner back only if its current revision still matches
    /// the caller's observation. Reset, close or owner replacement invalidates
    /// the right to restore, even at an identical logical position.
    pub fn restore_at_version(
        &self,
        engine: &mut Engine,
        current: &SessionVersion,
    ) -> anyhow::Result<SessionVersion> {
        let session = current.session_id();
        engine.require_session_version(session, current)?;
        match (&*self.0, current) {
            (PinnedSession::Native(cut), SessionVersion::Native(now))
                if cut.session_id() == session
                    && cut.version.origin == now.origin
                    && cut.version.epoch == now.epoch =>
            {
                engine
                    .restore_native_checkpoint_turn(cut)
                    .map(SessionVersion::Native)
            }
            (PinnedSession::Workflow(owner, cut), SessionVersion::Workflow(now))
                if *owner == session && cut.turn.same_owner(&now.turn) =>
            {
                let turn = engine.restore_workflow_checkpoint_turn(&session.to_string(), cut)?;
                Ok(SessionVersion::Workflow(WorkflowSessionVersion {
                    session,
                    turn,
                }))
            }
            _ => Err(SessionVersionConflict { session }.into()),
        }
    }

    /// Select this exact cut of a direct child, even after the live child
    /// advances or closes. An unchanged parent at the fork point is required.
    pub fn promote_at_version(
        &self,
        engine: &mut Engine,
        parent: &SessionVersion,
    ) -> anyhow::Result<SessionVersion> {
        self.promote_path_at_version(engine, parent, &[])
    }

    /// Publish this pinned turn once, leaving all intermediate sessions
    /// intact. Supply their current versions in order from the destination's
    /// child to the pin's direct parent. Only the pinned leaf may have closed.
    /// A refused selection leaves the pin available for retry.
    pub fn promote_path_at_version(
        &self,
        engine: &mut Engine,
        parent: &SessionVersion,
        intermediates: &[SessionVersion],
    ) -> anyhow::Result<SessionVersion> {
        engine.require_session_version(parent.session_id(), parent)?;
        match (&*self.0, parent) {
            (PinnedSession::Native(cut), SessionVersion::Native(base)) => engine
                .promote_native_checkpoint_path(*base, intermediates, cut)
                .map(SessionVersion::Native),
            (PinnedSession::Workflow(owner, cut), SessionVersion::Workflow(base)) => engine
                .select_workflow_child(base, intermediates, WorkflowChild::Pinned(*owner, cut)),
            _ => Err(SessionVersionConflict {
                session: parent.session_id(),
            }
            .into()),
        }
    }
}

impl Engine {
    /// Retain the observed version before releasing a named session. A
    /// stale stamp fails before capture or allocation of a state payload.
    pub fn checkpoint_session_at_version(
        &mut self,
        expected: &SessionVersion,
    ) -> anyhow::Result<SessionCheckpoint> {
        let session = expected.session_id();
        self.require_session_version(session, expected)?;
        let pin = match expected {
            SessionVersion::Native(_) => {
                PinnedSession::Native(self.checkpoint_native_session(session)?)
            }
            SessionVersion::Workflow(_) => PinnedSession::Workflow(
                session,
                self.checkpoint_workflow_session(&session.to_string())?,
            ),
        };
        Ok(SessionCheckpoint(std::rc::Rc::new(pin)))
    }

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

    /// Select a direct, live local branch at the observed versions. A
    /// successful choice advances the parent once. The child remains usable.
    /// Selection does not deliver outputs or perform external effects.
    pub fn promote_session_at_version(
        &mut self,
        expected_parent: &SessionVersion,
        selected: &SessionVersion,
    ) -> anyhow::Result<SessionVersion> {
        self.promote_session_path_at_version(expected_parent, &[], selected)
    }

    /// Publish a live descendant directly into the observed destination.
    /// List each intermediate version in root-to-leaf order, excluding
    /// the endpoints. Every session must still be at its observed version
    /// and every edge must still be a direct fork. Only the destination
    /// advances. Use [SessionCheckpoint::promote_path_at_version] to select
    /// an earlier turn after the leaf advances or closes.
    pub fn promote_session_path_at_version(
        &mut self,
        expected_parent: &SessionVersion,
        intermediates: &[SessionVersion],
        selected: &SessionVersion,
    ) -> anyhow::Result<SessionVersion> {
        if let (SessionVersion::Native(parent), SessionVersion::Native(child)) =
            (expected_parent, selected)
        {
            return self
                .promote_native_live_path(*parent, intermediates, *child)
                .map(SessionVersion::Native);
        }
        let target = expected_parent.session_id();
        let source = selected.session_id();
        self.require_session_version(target, expected_parent)?;
        self.require_session_version(source, selected)?;
        let (SessionVersion::Workflow(parent), SessionVersion::Workflow(child)) =
            (expected_parent, selected)
        else {
            anyhow::bail!("session kinds differ, select a direct fork on the same engine");
        };
        self.select_workflow_child(parent, intermediates, WorkflowChild::Live(child))
    }

    fn select_workflow_child(
        &mut self,
        parent: &WorkflowSessionVersion,
        intermediates: &[SessionVersion],
        choice: WorkflowChild<'_>,
    ) -> anyhow::Result<SessionVersion> {
        let (source, child) = match choice {
            WorkflowChild::Live(v) => (v.session, &v.turn),
            WorkflowChild::Pinned(id, cut) => (id, &cut.turn),
        };
        let target = parent.session;
        let mut edge = child;
        for step in intermediates.iter().rev() {
            let SessionVersion::Workflow(v) = step else {
                anyhow::bail!(
                    "session {} is a Native intermediate, supply only workflow versions from this engine",
                    step.session_id()
                );
            };
            self.require_session_version(v.session, step)?;
            v.require_child(edge)?;
            edge = &v.turn;
        }
        parent.require_child(edge)?;
        self.check_session_branch_policy(source)?;
        let (snapshot, count) = if let WorkflowChild::Pinned(_, cut) = choice {
            (
                self.workflow.copy_local_checkpoint(cut)?,
                cut.counted_tokens,
            )
        } else {
            let scope = self.processor_allocation_scope()?;
            let snapshot = self
                .workflow
                .capture_session_state(&source.to_string(), &scope)?;
            let count = *self
                .workflow_sessions
                .get(&source)
                .context("workflow child disappeared, recheck both sessions before selecting")?;
            (snapshot, count)
        };
        let destination = self
            .workflow_sessions
            .get_mut(&target)
            .context("workflow parent disappeared, recheck both sessions before selecting")?;
        let turn =
            self.workflow
                .promote_session_snapshot(&target.to_string(), &parent.turn, snapshot)?;
        *destination = count;
        Ok(SessionVersion::Workflow(WorkflowSessionVersion {
            session: target,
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
    "Versioned Native generation needs exact token IDs for Append mode or the complete text or token IDs for Full mode. Bind only direct decoder tensors. Use an interpreted workflow for multi-row or component inputs and a stateless request for projected or windowed media"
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
