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
    value: u64,
}

impl PreparedSessionVersionReplacement<'_> {
    fn pending_turn(&mut self) -> &mut SessionTurnVersion {
        self.pending
            .as_mut()
            .expect("an unpublished replacement owns its version")
    }

    pub(super) fn set_fork_base(&mut self, parent: &SessionTurnVersion) {
        self.pending_turn().parent = Some(Arc::new(ForkBase {
            incarnation: parent.incarnation.clone(),
            value: parent.value,
        }));
    }
}

impl SessionTurnVersion {
    pub(crate) fn branches_from(&self, parent: &Self) -> bool {
        self.parent.as_ref().is_some_and(|base| {
            base.value == parent.value && Arc::ptr_eq(&base.incarnation, &parent.incarnation)
        })
    }
}

impl WorkflowRuntime {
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
        version.pending_turn().parent = base.parent.clone();
        let next = version.pending_turn().clone();
        let mut backend;
        let slots = match (&self.backend.managed, selected.managed) {
            (None, None) => None,
            (Some(owner), Some(frame)) => {
                backend = owner
                    .try_borrow_mut()
                    .context("wait for the managed turn before promoting a child")?;
                Some(backend.prepare_promotion(target, frame)?)
            }
            _ => anyhow::bail!("opaque slot ownership differs for {target:?}, select a local fork"),
        };
        let components = if let Some(snapshot) = selected.native_components {
            let set = self.backend.native_components.as_ref().context(
                "missing Native components for promotion, select a branch on the original worker",
            )?;
            let prepared = set
                .try_borrow_mut()
                .context("wait for the Native component turn before promotion")?
                .prepare_portable_replacement(target, snapshot)?;
            Some((set, prepared))
        } else {
            None
        };
        selected.maps.install(&self.worker, target, version)?;
        if let Some((set, prepared)) = components {
            set.borrow_mut().publish_portable_replacement(prepared);
        }
        if let Some(publish) = slots {
            publish();
        }
        Ok(next)
    }
}
