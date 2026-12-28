//! Complete supported workflow-fork participants. Keep the authored map
//! participant separate so publishing it cannot silently discard components.
use super::committed_state::CommittedWorkflowSessionState;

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
