//! Complete supported workflow-fork participants. Keep the authored map
//! participant separate so publishing it cannot silently discard components.
use super::{
    PreparedSessionVersionReplacement, SessionTurnVersion, WorkflowRuntime,
    committed_state::CommittedWorkflowSessionState,
};
use anyhow::Context;
use std::sync::Arc;

pub(crate) struct WorkflowSessionSnapshot {
    pub(super) maps: CommittedWorkflowSessionState,
    pub(super) managed: Option<crate::managed::ManagedFork>,
    pub(super) native_components: Option<super::native_component::NativeComponentSnapshot>,
}
impl WorkflowSessionSnapshot {
    pub(crate) fn has_native_component_state(&self) -> bool {
        self.native_components.is_some()
    }
}

pub(super) struct ForkBase {
    incarnation: Arc<()>,
    position: usize,
    value: u64,
}

impl PreparedSessionVersionReplacement<'_> {
    fn pending_turn(&mut self) -> &mut SessionTurnVersion {
        self.pending
            .as_mut()
            .expect("an unpublished replacement owns its version")
    }

    fn keep_owner(&mut self, owner: &SessionTurnVersion) {
        let next = self.pending_turn();
        next.incarnation = owner.incarnation.clone();
        next.parent = owner.parent.clone();
    }

    pub(super) fn keep_rewound_owner(&mut self, owner: &SessionTurnVersion, position: usize) {
        self.keep_owner(owner);
        // Truncating inherited history breaks descent even if later turns
        // happen to bring the length back to the original fork point.
        if owner
            .parent
            .as_ref()
            .is_some_and(|base| position < base.position)
        {
            self.pending_turn().parent = None;
        }
    }

    pub(super) fn set_fork_base(&mut self, parent: &SessionTurnVersion, position: usize) {
        self.pending_turn().parent = Some(Arc::new(ForkBase {
            incarnation: parent.incarnation.clone(),
            value: parent.value,
            position,
        }));
    }
}

impl SessionTurnVersion {
    pub(crate) fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.incarnation, &other.incarnation)
    }

    pub(crate) fn branches_from(&self, parent: &Self) -> bool {
        self.parent.as_ref().is_some_and(|base| {
            base.value == parent.value && Arc::ptr_eq(&base.incarnation, &parent.incarnation)
        })
    }
}

impl WorkflowRuntime {
    /// Pin a complete committed turn. This operation does not export a
    /// portable checkpoint or grant permission to create another owner.
    pub fn checkpoint_session(
        &self,
        session_id: &str,
    ) -> anyhow::Result<super::WorkflowSessionCheckpoint> {
        self.reject_candidate_tree_raw_execution("WorkflowRuntime::checkpoint_session")?;
        self.reject_dflash_raw_execution("WorkflowRuntime::checkpoint_session")?;
        self.require_session_idle(session_id)?;
        if self.plan.decode_backend == crate::EngineDecodeBackend::Native
            && self.has_session_encoder_source()
        {
            anyhow::ensure!(
                self.worker
                    .session_turn_versions
                    .borrow()
                    .contains_key(session_id),
                "cannot checkpoint hosted encoder session '{session_id}' before admitting a named turn"
            );
        }
        let snapshot =
            self.capture_session_state(session_id, &self.worker.session_allocation_scope)?;
        let turn = self.bind_session_turn_version(session_id)?;
        Ok(super::WorkflowSessionCheckpoint {
            snapshot,
            worker: self.worker.publication_origin.clone(),
            turn,
            counted_tokens: 0,
        })
    }

    /// Restore every participant from one cut. A distinct owner also needs
    /// permission to branch, even if its logical position happens to match.
    pub(crate) fn restore_session_checkpoint(
        &mut self,
        session_id: &str,
        checkpoint: &super::WorkflowSessionCheckpoint,
    ) -> anyhow::Result<SessionTurnVersion> {
        self.require_session_idle(session_id)?;
        self.require_local_checkpoint(checkpoint)?;
        let same_owner = self
            .worker
            .session_turn_versions
            .borrow()
            .get(session_id)
            .is_some_and(|stamp| stamp.same_owner(&checkpoint.turn));
        let snapshot = &checkpoint.snapshot;
        if self.plan.decode_backend == crate::EngineDecodeBackend::Native
            && self.has_session_encoder_source()
        {
            self.validate_encoder_checkpoint(session_id, &snapshot.maps.semantic_state)?;
            anyhow::ensure!(
                same_owner,
                "hosted encoder checkpoint belongs to a different session or reset epoch, capture a checkpoint in the current epoch"
            );
        }
        if !same_owner {
            self.require_checkpoint_branch_access()?;
        }
        let mut version = self.prepare_session_replacement_version(session_id)?;
        if same_owner {
            // Only a retained cut of this exact owner can prove its fork
            // point. An independent import never acquires a parent edge.
            version.keep_owner(&checkpoint.turn);
        }
        let copy = self.copy_session_snapshot(snapshot)?;
        self.replace_session_snapshot(session_id, version, copy, false)
    }

    pub(crate) fn copy_local_checkpoint(
        &self,
        checkpoint: &super::WorkflowSessionCheckpoint,
    ) -> anyhow::Result<WorkflowSessionSnapshot> {
        self.require_local_checkpoint(checkpoint)?;
        self.copy_session_snapshot(&checkpoint.snapshot)
    }

    pub(super) fn require_local_checkpoint(
        &self,
        checkpoint: &super::WorkflowSessionCheckpoint,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            std::rc::Rc::ptr_eq(&self.worker.publication_origin, &checkpoint.worker),
            "workflow checkpoint belongs to a different plan or worker, restore on the original engine or use a portable state file"
        );
        Ok(())
    }

    fn copy_session_snapshot(
        &self,
        snapshot: &WorkflowSessionSnapshot,
    ) -> anyhow::Result<WorkflowSessionSnapshot> {
        let maps = snapshot
            .maps
            .try_clone(&self.worker.session_allocation_scope)?;
        let native_components = snapshot
            .native_components
            .as_ref()
            .map(|saved| {
                self.backend
                    .native_components
                    .as_ref()
                    .context(
                        "missing Native checkpoint components, restore on the original worker",
                    )?
                    .try_borrow()
                    .context("wait for the Native component turn before restoring")?
                    .copy_fork_snapshot(saved)
            })
            .transpose()?;
        Ok(WorkflowSessionSnapshot {
            maps,
            native_components,
            managed: snapshot.managed.clone(),
        })
    }

    /// Both live versions and the direct edge were checked under exclusive
    /// Engine access. Stage all participants before replacing the first map.
    pub(crate) fn promote_session_snapshot(
        &self,
        target: &str,
        base: &SessionTurnVersion,
        selected: WorkflowSessionSnapshot,
    ) -> anyhow::Result<SessionTurnVersion> {
        let mut version = self.prepare_session_replacement_version(target)?;
        // A nested choice advances this owner, preserving only its own
        // outgoing right. Never copy the selected child's edge back to it.
        version.keep_owner(base);
        self.replace_session_snapshot(target, version, selected, true)
    }

    fn replace_session_snapshot(
        &self,
        target: &str,
        mut version: PreparedSessionVersionReplacement<'_>,
        selected: WorkflowSessionSnapshot,
        selecting_child: bool,
    ) -> anyhow::Result<SessionTurnVersion> {
        let next = version.pending_turn().clone();
        let mut backend;
        let slots = match (&self.backend.managed, selected.managed) {
            (None, None) => None,
            (Some(owner), Some(frame)) => {
                backend = owner
                    .try_borrow_mut()
                    .context("wait for the managed turn before replacing state")?;
                Some(backend.prepare_snapshot_replacement(target, frame, selecting_child)?)
            }
            _ => anyhow::bail!(
                "opaque slot ownership differs for {target:?}, restore on the original worker"
            ),
        };
        let components = if let Some(snapshot) = selected.native_components {
            let set = self.backend.native_components.as_ref().context(
                "missing Native components for replacement, restore on the original worker",
            )?;
            let prepared = set
                .try_borrow_mut()
                .context("wait for the Native component turn before replacing state")?
                .prepare_portable_replacement(target, snapshot)?;
            Some((set, prepared))
        } else {
            None
        };
        selected
            .maps
            .install_preserving(&self.worker, target, version, |name| {
                // Advisory values belong to this live session and are excluded
                // from rollback. Selecting a child still replaces the full owner.
                !selecting_child
                    && self
                        .resolved_state_plan()
                        .cell(name)
                        .is_some_and(|cell| !cell.transaction.required)
            })?;
        if let Some((set, prepared)) = components {
            set.borrow_mut().publish_portable_replacement(prepared);
        }
        if let Some(publish) = slots {
            publish();
        }
        Ok(next)
    }
}
