//! Complete semantic session-fork admission and publication.

use super::*;
use nxrt_metadata::{StateManagement, state_plan::StateSemanticRole};
use std::collections::BTreeSet;

mod native;

/// Semantic participant reproduced by a session fork.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SessionForkParticipantKind {
    LogicalPosition,
    Kv,
    RecurrentOrConvolution,
    GenericFeatureState,
    /// A declared slot whose representation stays private to its owner.
    OpaqueSlot,
    KernelExecutionState,
    TokenContextHistory,
    RandomState,
    GrammarConstraint,
    ContinuationCursor,
    TransactionalEffect,
    OutputPublication,
    SpeculativeCascade,
}

/// Inspectable participant entry in the one admitted fork plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionForkParticipant {
    pub kind: SessionForkParticipantKind,
    pub name: String,
    pub state_type: String,
    pub backend: String,
}

impl SessionForkParticipant {
    fn new(
        kind: SessionForkParticipantKind,
        name: impl Into<String>,
        state_type: impl Into<String>,
        backend: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            name: name.into(),
            state_type: state_type.into(),
            backend: backend.into(),
        }
    }
}

/// An owned semantic fork preparation.
///
/// The private payload owns the captured participant copies. Consuming the plan
/// in [`Engine::fork_session`] validates its destination and reserves publication
/// capacity before any child state becomes visible. A rejected publication
/// leaves the source and existing conversations intact.
pub struct SessionForkPlan {
    source: SessionId,
    position: SessionPosition,
    participants: Vec<SessionForkParticipant>,
    prepared: PreparedSessionFork,
}

impl std::fmt::Debug for SessionForkPlan {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionForkPlan")
            .field("source", &self.source)
            .field("position", &self.position)
            .field("origin_generation", &self.prepared.origin().generation())
            .field("participants", &self.participants)
            .finish_non_exhaustive()
    }
}

impl SessionForkPlan {
    pub fn source(&self) -> SessionId {
        self.source
    }

    pub fn position(&self) -> SessionPosition {
        self.position
    }

    pub fn participants(&self) -> &[SessionForkParticipant] {
        &self.participants
    }
}

/// Actionable semantic-fork admission/publication failure.
#[derive(Debug, Clone, thiserror::Error)]
pub enum SessionForkError {
    #[error("session {session} not found")]
    SessionNotFound { session: SessionId },
    #[error(
        "cannot fork session {session} at token {requested}; current committed length is {current}"
    )]
    PositionOutOfBounds {
        session: SessionId,
        requested: usize,
        current: usize,
    },
    #[error(
        "cannot fork session {session} at token {requested}: participant '{participant}' only has \
         a complete committed baseline at token {current}; checkpoint/fork at that boundary or \
         use a backend that retains rollback-bound participant snapshots"
    )]
    PositionNotCommitted {
        session: SessionId,
        requested: usize,
        current: usize,
        participant: String,
    },
    #[error(
        "cannot fork participant '{participant}' state '{state}' type '{state_type}' on backend \
         '{backend}': {reason}"
    )]
    UnsupportedParticipant {
        participant: String,
        state: String,
        state_type: String,
        backend: String,
        reason: String,
    },
    #[error(
        "failed to snapshot fork participant '{participant}' state '{state}' type '{state_type}' \
         on backend '{backend}': {reason}"
    )]
    SnapshotFailed {
        participant: String,
        state: String,
        state_type: String,
        backend: String,
        reason: String,
    },
    #[error(
        "session fork plan for source {session} at token {position} is stale: {reason}; prepare a \
         new plan from the current committed baseline"
    )]
    StalePlan {
        session: SessionId,
        position: usize,
        reason: String,
    },
    #[error(
        "session fork plan for source {session} at token {position} belongs to a different runtime \
         ownership domain (plan generation {plan_generation}, current engine generation \
         {current_generation}); plans cannot cross engine instances, worker/session-routing \
         domains, backend instances, or engine restarts; prepare a new plan on the engine that \
         currently owns the source session"
    )]
    ForeignOrigin {
        session: SessionId,
        position: usize,
        plan_generation: u64,
        current_generation: u64,
    },
    #[error(
        "session fork plan for source {session} at token {position} belongs to stale engine \
         generation {plan_generation}; the current engine generation is {current_generation}; \
         prepare a new plan from the current engine generation"
    )]
    StaleOrigin {
        session: SessionId,
        position: usize,
        plan_generation: u64,
        current_generation: u64,
    },
    #[error(
        "cannot publish {backend:?} fork for source {session}: engine session limit {maximum} is full; close an unused session or raise the configured bound; forks never evict existing conversations"
    )]
    SessionLimit {
        session: SessionId,
        maximum: usize,
        backend: EngineDecodeBackend,
    },
    #[error("cannot publish semantic session fork: {0}")]
    Publication(String),
}

enum PreparedSessionFork {
    Native(native::PreparedNativeFork),
    Workflow(PreparedWorkflowFork),
}

impl PreparedSessionFork {
    fn origin(&self) -> SessionForkOrigin {
        match self {
            Self::Native(prepared) => prepared.version.origin,
            Self::Workflow(prepared) => prepared.origin,
        }
    }
}

struct PreparedWorkflowFork {
    origin: SessionForkOrigin,
    source_version: crate::pipeline::SessionTurnVersion,
    snapshot: crate::pipeline::WorkflowSessionSnapshot,
}

impl Engine {
    /// Preflight and snapshot every semantic participant before a child exists.
    pub fn prepare_session_fork(
        &mut self,
        source: SessionId,
        position: SessionPosition,
    ) -> Result<SessionForkPlan, SessionForkError> {
        if !self.holds_decode_core() {
            return self.prepare_workflow_session_fork(source, position);
        }
        self.prepare_native_session_fork(source, position)
    }

    /// Capture the observed turn only if it still belongs to this source.
    /// Check before snapshotting and again at publication via the plan.
    /// An unchanged token position alone cannot identify a workflow turn.
    pub fn prepare_session_fork_at_version(
        &mut self,
        source: SessionId,
        expected: &SessionVersion,
    ) -> anyhow::Result<SessionForkPlan> {
        self.require_session_version(source, expected)?;
        let position = self.session_position(source)?;
        Ok(self.prepare_session_fork(source, position)?)
    }

    /// Publish a child from a fully admitted plan.
    pub fn fork_session(&mut self, plan: SessionForkPlan) -> Result<SessionId, SessionForkError> {
        self.validate_session_fork_origin(plan.source, plan.position, plan.prepared.origin())?;
        let SessionForkPlan {
            source,
            position,
            prepared,
            ..
        } = plan;
        match prepared {
            PreparedSessionFork::Native(prepared) => {
                self.publish_native_session_fork(source, position, prepared)
            }
            PreparedSessionFork::Workflow(prepared) => {
                self.publish_workflow_session_fork(source, position, prepared)
            }
        }
    }

    fn validate_session_fork_origin(
        &self,
        source: SessionId,
        position: SessionPosition,
        origin: SessionForkOrigin,
    ) -> Result<(), SessionForkError> {
        if origin == self.session_fork_origin {
            return Ok(());
        }
        let error = if origin.same_domain(self.session_fork_origin) {
            SessionForkError::StaleOrigin {
                session: source,
                position: position.get(),
                plan_generation: origin.generation(),
                current_generation: self.session_fork_origin.generation(),
            }
        } else {
            SessionForkError::ForeignOrigin {
                session: source,
                position: position.get(),
                plan_generation: origin.generation(),
                current_generation: self.session_fork_origin.generation(),
            }
        };
        Err(error)
    }

    #[cfg(test)]
    pub(crate) fn advance_session_fork_generation_for_test(&mut self) {
        self.session_fork_origin = self.session_fork_origin.next_generation_for_test();
    }

    fn workflow_committed_token_position(
        &self,
        source: SessionId,
    ) -> Result<usize, SessionForkError> {
        super::runtime::hosted_logical_len(self, source)
            .ok_or(SessionForkError::SessionNotFound { session: source })
    }

    /// Check the same branch permissions and participant closure as a local
    /// fork, without snapshotting or allocating a second session. A portable
    /// caller must separately prove a complete cut, identity and freshness.
    /// The source ID identifies the branch in diagnostics, not authorization.
    pub fn check_session_branch_policy(&self, source: SessionId) -> Result<(), SessionForkError> {
        if self.holds_decode_core() {
            self.check_native_branch_policy()
        } else {
            self.check_workflow_branch_kind(source)?;
            self.workflow.require_checkpoint_branch_access()
        }
    }

    fn check_workflow_branch_kind(&self, source: SessionId) -> Result<(), SessionForkError> {
        if self.workflow.is_candidate_tree() {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "candidate_tree.accepted_path".to_string(),
                state: source.to_string(),
                state_type:
                    "proposer, target, recurrent, token-context, RNG, effect, and output state"
                        .to_string(),
                backend: "workflow-interpreter".to_string(),
                reason: "candidate-tree session fork is declined before child allocation until \
                         every accepted-path participant has a typed clone implementation"
                    .to_string(),
            });
        }
        if self.workflow.is_dflash() {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "dflash.accepted_prefix".to_string(),
                state: source.to_string(),
                state_type:
                    "target, draft-private, token-context, output, and logical-position state"
                        .to_string(),
                backend: "workflow-interpreter".to_string(),
                reason: "DFlash session fork is declined before child allocation until every \
                         accepted-prefix participant has a typed clone implementation"
                    .to_string(),
            });
        }
        Ok(())
    }

    fn prepare_workflow_session_fork(
        &self,
        source: SessionId,
        position: SessionPosition,
    ) -> Result<SessionForkPlan, SessionForkError> {
        self.workflow_sessions
            .get(&source)
            .copied()
            .ok_or(SessionForkError::SessionNotFound { session: source })?;
        self.check_workflow_branch_kind(source)?;
        let current = self.workflow_committed_token_position(source)?;
        validate_requested_position(
            source,
            position.get(),
            current,
            "workflow output/continuation",
        )?;
        let session = source.to_string();
        if self.workflow.session_has_active_turn(&session) {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "transaction".to_string(),
                state: session,
                state_type: "in-flight workflow turn".to_string(),
                backend: "workflow-interpreter".to_string(),
                reason: "fork is defined only at a committed boundary; wait for the active turn \
                         to commit or abort"
                    .to_string(),
            });
        }

        let participants = workflow_fork_participants(&self.workflow)?;
        let mut participants = participants;
        let source_version = self
            .workflow
            .bind_session_turn_version(&source.to_string())
            .map_err(|error| SessionForkError::SnapshotFailed {
                participant: "workflow.turn_version".into(),
                state: source.to_string(),
                state_type: "live named-session incarnation and committed version".into(),
                backend: "workflow-interpreter".into(),
                reason: format!("{error:#}"),
            })?;
        let snapshot = (|| -> anyhow::Result<_> {
            let scope = self.processor_allocation_scope()?;
            self.workflow
                .capture_session_state(&source.to_string(), &scope)
        })()
        .map_err(|error| SessionForkError::SnapshotFailed {
            participant: "workflow.semantic_state".to_string(),
            state: source.to_string(),
            state_type: "complete workflow semantic participants".to_string(),
            backend: "workflow-interpreter".to_string(),
            reason: format!("{error:#}"),
        })?;
        if snapshot.has_native_component_state() {
            participants
                .try_reserve(1)
                .map_err(|error| SessionForkError::SnapshotFailed {
                    participant: "native.components".into(),
                    state: source.to_string(),
                    state_type: "typed semantic kernel execution state".into(),
                    backend: "native-cpu".into(),
                    reason: format!("reserve component fork participant metadata: {error}"),
                })?;
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::KernelExecutionState,
                "native.components",
                "typed component/node/schema/payload state",
                "native-cpu",
            ));
        }
        Ok(SessionForkPlan {
            source,
            position,
            participants,
            prepared: PreparedSessionFork::Workflow(PreparedWorkflowFork {
                origin: self.session_fork_origin,
                source_version,
                snapshot,
            }),
        })
    }

    fn publish_workflow_session_fork(
        &mut self,
        source: SessionId,
        position: SessionPosition,
        prepared: PreparedWorkflowFork,
    ) -> Result<SessionId, SessionForkError> {
        let counted_tokens = self
            .workflow_sessions
            .get(&source)
            .copied()
            .ok_or(SessionForkError::SessionNotFound { session: source })?;
        let current = self.workflow_committed_token_position(source)?;
        let current_version = self.workflow.session_turn_version(&source.to_string());
        if current != position.get()
            || !self
                .workflow
                .session_version_matches(&source.to_string(), &prepared.source_version)
        {
            return Err(SessionForkError::StalePlan {
                session: source,
                position: position.get(),
                reason: format!(
                    "source is now at token {current}, committed version {current_version}, but \
                     the plan captured version {} or an earlier session incarnation",
                    prepared.source_version.value()
                ),
            });
        }
        self.install_workflow_child(&prepared.source_version, prepared.snapshot, counted_tokens)
    }

    pub(super) fn install_workflow_child(
        &mut self,
        parent: &crate::pipeline::SessionTurnVersion,
        snapshot: crate::pipeline::WorkflowSessionSnapshot,
        counted_tokens: usize,
    ) -> Result<SessionId, SessionForkError> {
        self.workflow_sessions.try_reserve(1).map_err(|error| {
            SessionForkError::Publication(format!(
                "failed to reserve the child workflow-session entry: {error}"
            ))
        })?;
        let child = self.fresh_workflow_session_id();
        self.workflow
            .install_session_fork(&child.to_string(), snapshot, Some(parent))
            .map_err(|error| SessionForkError::Publication(format!("{error:#}")))?;
        self.workflow_sessions.insert(child, counted_tokens);
        Ok(child)
    }
}

fn validate_requested_position(
    source: SessionId,
    requested: usize,
    current: usize,
    participant: &str,
) -> Result<(), SessionForkError> {
    if requested > current {
        return Err(SessionForkError::PositionOutOfBounds {
            session: source,
            requested,
            current,
        });
    }
    if requested < current {
        return Err(SessionForkError::PositionNotCommitted {
            session: source,
            requested,
            current,
            participant: participant.to_string(),
        });
    }
    Ok(())
}

fn workflow_fork_participants(
    workflow: &crate::pipeline::WorkflowRuntime,
) -> Result<Vec<SessionForkParticipant>, SessionForkError> {
    let backend = "workflow-interpreter";
    let mut participants = vec![
        SessionForkParticipant::new(
            SessionForkParticipantKind::LogicalPosition,
            "session.logical_position",
            "current committed invocation boundary",
            backend,
        ),
        SessionForkParticipant::new(
            SessionForkParticipantKind::RandomState,
            "turn_rng",
            "empty at committed boundary; next turn constructs an independent stream",
            "runtime",
        ),
        SessionForkParticipant::new(
            SessionForkParticipantKind::GrammarConstraint,
            "turn_constraints",
            "empty at committed boundary unless represented by semantic workflow state",
            "runtime",
        ),
    ];
    check_workflow_branch_groups(workflow, Some(&mut participants))?;
    for effect in workflow.transaction_effect_domains() {
        participants.push(SessionForkParticipant::new(
            SessionForkParticipantKind::TransactionalEffect,
            effect,
            "committed effect cursor",
            backend,
        ));
    }
    for output in workflow.output_names() {
        participants.push(SessionForkParticipant::new(
            SessionForkParticipantKind::OutputPublication,
            output,
            "committed head, cursor, lineage, and closure",
            backend,
        ));
    }
    participants.sort_by(|left, right| {
        (left.kind, left.name.as_str()).cmp(&(right.kind, right.name.as_str()))
    });
    Ok(participants)
}

impl crate::pipeline::WorkflowRuntime {
    pub(crate) fn require_checkpoint_branch_access(&self) -> Result<(), SessionForkError> {
        check_workflow_branch_groups(self, None)
    }
}

// Export and restore need the closure check without building a second
// inventory of diagnostic names for every component, effect and output.
fn check_workflow_branch_groups(
    workflow: &crate::pipeline::WorkflowRuntime,
    mut participants: Option<&mut Vec<SessionForkParticipant>>,
) -> Result<(), SessionForkError> {
    let backend = "workflow-interpreter";
    let state_plan = workflow.resolved_state_plan();
    let mut roots = BTreeSet::new();
    for (name, group) in state_plan.opaque_slots().groups() {
        roots.insert(name.as_str());
        let Some(participants) = participants.as_deref_mut() else {
            continue;
        };
        for (id, slot) in &group.binding.slots {
            let ty = &slot.value_type;
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::OpaqueSlot,
                id,
                format!("{}::{} in slot group {name}", ty.domain, ty.name),
                backend,
            ));
        }
    }
    for (_, cell) in state_plan
        .session_cells()
        .filter(|(_, cell)| cell.transaction.required)
    {
        let state_type = || format!("{:?}, rank {}", cell.contract.dtype, cell.contract.rank());
        if cell.lifecycle.management == StateManagement::External {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "workflow.semantic_state".to_string(),
                state: cell.identity.0.clone(),
                state_type: state_type(),
                backend: backend.to_string(),
                reason: "external storage exposes no typed clone/import participant".to_string(),
            });
        }
        if let Some(service) = &cell.service {
            roots.insert(service.group.as_str());
        }
        let Some(participants) = participants.as_deref_mut() else {
            continue;
        };
        let kind = match cell.semantic_role {
            StateSemanticRole::AttentionKv => SessionForkParticipantKind::Kv,
            StateSemanticRole::RecurrentOrConvolution => {
                SessionForkParticipantKind::RecurrentOrConvolution
            }
            StateSemanticRole::TokenContextHistory => {
                SessionForkParticipantKind::TokenContextHistory
            }
            StateSemanticRole::GrammarConstraint => SessionForkParticipantKind::GrammarConstraint,
            StateSemanticRole::Continuation => SessionForkParticipantKind::ContinuationCursor,
            StateSemanticRole::GenericFeature => SessionForkParticipantKind::GenericFeatureState,
        };
        participants.push(SessionForkParticipant::new(
            kind,
            cell.identity.0.clone(),
            state_type(),
            backend,
        ));
    }
    let unresolved = |name: &str| SessionForkError::UnsupportedParticipant {
        participant: "workflow.state_service".to_string(),
        state: name.to_string(),
        state_type: "unresolved state-service group".to_string(),
        backend: backend.to_string(),
        reason: "declare every recovery dependency before preparing a session fork".to_string(),
    };
    for name in state_plan.recovery_groups(roots).map_err(unresolved)? {
        let recovery = state_plan.recovery(name).ok_or_else(|| unresolved(name))?;
        let kind = state_plan.tensor_group(name).map(|s| s.binding.kind);
        require_branch_access(name, kind, recovery, backend)?;
        let Some(participants) = participants.as_deref_mut() else {
            continue;
        };
        for to in &recovery.coordinate_with {
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::SpeculativeCascade,
                format!("{name}->{to}"),
                "transitive state-service fork cascade",
                backend,
            ));
        }
    }
    Ok(())
}

fn require_branch_access(
    name: &str,
    kind: Option<nxrt_metadata::StateKind>,
    policy: &nxrt_metadata::StateRecovery,
    backend: &str,
) -> Result<(), SessionForkError> {
    if policy.branch_access == nxrt_metadata::BranchAccess::Allowed {
        return Ok(());
    }
    Err(SessionForkError::UnsupportedParticipant {
        participant: "workflow.state_service".to_string(),
        state: name.to_string(),
        state_type: kind.map_or_else(|| "opaque slot group".into(), |kind| format!("{kind:?} state service")),
        backend: backend.to_string(),
        reason: "recovery.branch_access denies an independent session. Require explicit authorization before preparing a fork".to_string(),
    })
}
