//! One owned committed workflow-map participant. Component kernel participants
//! are captured separately; this is not a complete portable Engine snapshot.
use super::{
    OutputStreamId, runtime_state::WorkerRuntimeState, turn_transaction::CommittedOutputState,
};
use std::sync::Arc;

pub(super) struct WorkflowSnapshotFunding {
    _raw: Option<Arc<crate::ProcessorExternalAdmission>>,
    _fresh: crate::ProcessorExternalAdmission,
}

pub(crate) struct CommittedWorkflowSessionState {
    pub(super) semantic_state: Vec<(String, super::WorkflowStateValue)>,
    pub(super) effects: Vec<(String, u64)>,
    pub(super) outputs: Vec<(String, OutputStreamId, CommittedOutputState)>,
    pub(super) turn_version: u64,
    pub(super) metadata: Arc<WorkflowSnapshotFunding>,
}
impl CommittedWorkflowSessionState {
    pub(super) fn metadata_bytes(
        cells: usize,
        effects: usize,
        outputs: usize,
        names: u64,
    ) -> anyhow::Result<u64> {
        use anyhow::Context;
        let wrapper = std::mem::size_of::<Self>();
        let header = (2 * std::mem::size_of::<usize>())
            .checked_next_multiple_of(std::mem::align_of::<WorkflowSnapshotFunding>())
            .context("workflow snapshot funding Arc header alignment overflows")?;
        let fixed = wrapper
            .checked_add(std::mem::size_of::<WorkflowSnapshotFunding>())
            .and_then(|n| n.checked_add(header))
            .and_then(|n| {
                n.checked_add(
                    cells.checked_mul(std::mem::size_of::<(String, super::WorkflowStateValue)>())?,
                )
            })
            .and_then(|n| n.checked_add(effects.checked_mul(std::mem::size_of::<(String, u64)>())?))
            .and_then(|n| {
                n.checked_add(outputs.checked_mul(std::mem::size_of::<(
                    String,
                    OutputStreamId,
                    CommittedOutputState,
                )>())?)
            })
            .context(
                "workflow snapshot descriptor capacity overflows; reduce the session inventory",
            )?;
        u64::try_from(fixed)?
            .checked_add(names)
            .context("workflow snapshot name capacity overflows")
    }
    /// Iterate borrowed live tables or a retained checkpoint twice. Admit
    /// all descriptors before cloning the first value into the new owner.
    pub(super) fn capture<'a, C, E, O>(
        scope: &crate::ProcessorAllocationScope,
        turn_version: u64,
        cells: impl Fn() -> C,
        effects: impl Fn() -> E,
        outputs: impl Fn() -> O,
    ) -> anyhow::Result<Self>
    where
        C: Iterator<Item = (&'a str, &'a super::WorkflowStateValue)>,
        E: Iterator<Item = (&'a str, u64)>,
        O: Iterator<Item = (&'a str, &'a OutputStreamId, &'a CommittedOutputState)>,
    {
        use super::session_tables::owned_string;
        use anyhow::Context;
        let mut names = 0u64;
        let mut count = |name: &str| -> anyhow::Result<()> {
            names = names
                .checked_add(u64::try_from(name.len())?)
                .context("workflow capture name inventory overflows")?;
            Ok(())
        };
        let (mut cell_count, mut effect_count, mut output_count) = (0, 0, 0);
        for (name, _) in cells() {
            count(name)?;
            cell_count += 1;
        }
        for (name, _) in effects() {
            count(name)?;
            effect_count += 1;
        }
        for (name, stream, _) in outputs() {
            count(name)?;
            count(&stream.0)?;
            output_count += 1;
        }
        let metadata = scope.reserve_external(
            Self::metadata_bytes(cell_count, effect_count, output_count, names)?,
            crate::ProcessorAllocationRole::History,
        ).context("admit complete workflow snapshot entry/name descriptors before copying, release Host headroom")?;
        let mut state = Vec::new();
        state
            .try_reserve_exact(cell_count)
            .context("reserve admitted workflow snapshot state slots")?;
        for (name, value) in cells() {
            state.push((
                owned_string(name)?,
                value
                    .try_clone(scope)
                    .with_context(|| format!("capture governed workflow state '{name}'"))?,
            ));
        }
        let mut cursors = Vec::new();
        cursors
            .try_reserve_exact(effect_count)
            .context("reserve admitted workflow snapshot effect slots")?;
        for (name, cursor) in effects() {
            cursors.push((owned_string(name)?, cursor));
        }
        let mut streams = Vec::new();
        streams
            .try_reserve_exact(output_count)
            .context("reserve admitted workflow snapshot output slots")?;
        for (name, stream, value) in outputs() {
            streams.push((
                owned_string(name)?,
                OutputStreamId(owned_string(&stream.0)?),
                CommittedOutputState {
                    head: value.head,
                    cursor: value.cursor,
                    lineage: value.lineage,
                    closed: value.closed,
                    payload: value
                        .payload
                        .as_ref()
                        .map(|v| v.try_clone(scope))
                        .transpose()?,
                },
            ));
        }
        Self::fund_captured(metadata, state, cursors, streams, turn_version)
    }

    pub(super) fn try_clone(
        &self,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        Self::capture(
            scope,
            self.turn_version,
            || {
                self.semantic_state
                    .iter()
                    .map(|(name, value)| (name.as_str(), value))
            },
            || {
                self.effects
                    .iter()
                    .map(|(name, cursor)| (name.as_str(), *cursor))
            },
            || {
                self.outputs
                    .iter()
                    .map(|(name, stream, value)| (name.as_str(), stream, value))
            },
        )
    }

    pub(super) fn fund_captured(
        mut funding: crate::ProcessorExternalAdmission,
        semantic_state: Vec<(String, super::WorkflowStateValue)>,
        effects: Vec<(String, u64)>,
        outputs: Vec<(String, OutputStreamId, CommittedOutputState)>,
        turn_version: u64,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;
        let mut names = 0u64;
        for name in semantic_state
            .iter()
            .map(|(name, _)| name)
            .chain(effects.iter().map(|(name, _)| name))
            .chain(
                outputs
                    .iter()
                    .flat_map(|(name, stream, _)| [name, &stream.0]),
            )
        {
            names = names
                .checked_add(u64::try_from(name.capacity())?)
                .context("workflow captured name capacity overflows")?;
        }
        let actual = Self::metadata_bytes(
            semantic_state.capacity(),
            effects.capacity(),
            outputs.capacity(),
            names,
        )?;
        anyhow::ensure!(
            actual <= funding.bytes(),
            "workflow captured descriptor capacity {actual} exceeds its admitted {} bytes; use exact-capacity state vectors and names",
            funding.bytes()
        );
        funding.shrink_to(actual);
        Ok(Self {
            semantic_state,
            effects,
            outputs,
            turn_version,
            metadata: Arc::new(WorkflowSnapshotFunding {
                _raw: None,
                _fresh: funding,
            }),
        })
    }
    pub(super) fn fund_imported(
        mut fresh: crate::ProcessorExternalAdmission,
        raw: Arc<crate::ProcessorExternalAdmission>,
        semantic_state: Vec<(String, super::WorkflowStateValue)>,
        effects: Vec<(String, u64)>,
        outputs: Vec<(String, OutputStreamId, CommittedOutputState)>,
        turn_version: u64,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;
        // Cell/effect/stream names and the effects Vec are moved from the
        // parsed manifest. Only per-stream output names are fresh copies.
        let names = outputs.iter().try_fold(0u64, |bytes, (name, _, _)| {
            bytes
                .checked_add(u64::try_from(name.capacity())?)
                .context("expanded workflow output-name capacity overflows")
        })?;
        let actual = Self::metadata_bytes(semantic_state.capacity(), 0, outputs.capacity(), names)?;
        anyhow::ensure!(
            actual <= fresh.bytes(),
            "expanded workflow import metadata capacity {actual} exceeds admitted {} bytes; use exact-capacity import vectors and output names",
            fresh.bytes()
        );
        fresh.shrink_to(actual);
        Ok(Self {
            semantic_state,
            effects,
            outputs,
            turn_version,
            metadata: Arc::new(WorkflowSnapshotFunding {
                _raw: Some(raw),
                _fresh: fresh,
            }),
        })
    }
    /// The caller validates package contracts and chooses the destination
    /// version/incarnation. All keys, vectors and table capacity are staged
    /// before any old target entry is removed; other sessions are untouched.
    pub(super) fn install(
        self,
        worker: &WorkerRuntimeState,
        target: &str,
        version: super::PreparedSessionVersionReplacement<'_>,
    ) -> anyhow::Result<()> {
        self.install_preserving(worker, target, version, |_| false)
    }

    pub(super) fn install_preserving(
        self,
        worker: &WorkerRuntimeState,
        target: &str,
        version: super::PreparedSessionVersionReplacement<'_>,
        preserve_cell: impl Fn(&str) -> bool,
    ) -> anyhow::Result<()> {
        version.ensure_target(worker, target)?;
        let scope = &worker.session_allocation_scope;
        let mut states = super::session_tables::StagedSessionWrites::new(scope);
        for (name, value) in self.semantic_state {
            states.push(
                super::session_tables::PreparedSessionKey::rekey_cell(
                    Arc::clone(&self.metadata),
                    scope,
                    target,
                    name,
                )?,
                value,
            )?;
        }
        let mut effects = super::session_tables::StagedSessionWrites::new(scope);
        for (name, cursor) in self.effects {
            effects.push(
                super::session_tables::PreparedSessionKey::rekey_cell(
                    Arc::clone(&self.metadata),
                    scope,
                    target,
                    name,
                )?,
                cursor,
            )?;
        }
        let mut outputs = super::session_tables::StagedSessionWrites::new(scope);
        for (name, stream, value) in self.outputs {
            outputs.push(
                super::session_tables::PreparedSessionKey::rekey_output(
                    Arc::clone(&self.metadata),
                    scope,
                    target,
                    name,
                    stream,
                )?,
                value,
            )?;
        }
        let mut state_map = worker.session_state.borrow_mut();
        let mut effect_map = worker.session_effects.borrow_mut();
        let mut output_map = worker.session_outputs.borrow_mut();
        let states = state_map.prepare(states)?;
        let effects = effect_map.prepare(effects)?;
        let outputs = output_map.prepare(outputs)?;
        states.publish_replacing(|(session, name), _| session != target || preserve_cell(name));
        effects.publish_replacing(|(session, _), _| session != target);
        outputs.publish_replacing(|(session, _, _), _| session != target);
        version.publish();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::session_tables::{PreparedSessionKey, StagedSessionWrites};
    use super::*;
    use crate::{ProcessorAllocationRole, ProcessorAllocationScope};
    use nxrt_model_io::Value;
    fn scalar(scope: &ProcessorAllocationScope, value: i64) -> super::super::WorkflowStateValue {
        super::super::WorkflowStateValue::capture(
            &Value::from_vec_i64(vec![value], &[]).unwrap(),
            scope,
        )
        .unwrap()
    }
    fn snapshot(scope: &ProcessorAllocationScope) -> CommittedWorkflowSessionState {
        let bytes = std::mem::size_of::<CommittedWorkflowSessionState>()
            + std::mem::size_of::<(String, super::super::WorkflowStateValue)>()
            + std::mem::size_of::<(String, u64)>()
            + std::mem::size_of::<(String, OutputStreamId, CommittedOutputState)>()
            + ["state", "effect", "output", "stream"]
                .iter()
                .map(|name| name.len())
                .sum::<usize>()
            + std::mem::size_of::<WorkflowSnapshotFunding>()
            + 2 * std::mem::size_of::<usize>();
        let metadata = Arc::new(WorkflowSnapshotFunding {
            _raw: None,
            _fresh: scope
                .reserve_external(bytes as u64, ProcessorAllocationRole::History)
                .unwrap(),
        });
        CommittedWorkflowSessionState {
            semantic_state: vec![("state".into(), scalar(scope, 41))],
            effects: vec![("effect".into(), 17)],
            outputs: vec![(
                "output".into(),
                OutputStreamId("stream".into()),
                CommittedOutputState {
                    head: 7,
                    cursor: 11,
                    lineage: 3,
                    closed: true,
                    payload: Some(scalar(scope, 53)),
                },
            )],
            turn_version: 19,
            metadata,
        }
    }
    fn put_state(worker: &WorkerRuntimeState, session: &str, cell: &str, value: i64) {
        let scope = &worker.session_allocation_scope;
        let mut writes = StagedSessionWrites::new(scope);
        writes
            .push(
                PreparedSessionKey::cell(scope, session, cell).unwrap(),
                scalar(scope, value),
            )
            .unwrap();
        worker
            .session_state
            .borrow_mut()
            .prepare(writes)
            .unwrap()
            .publish();
    }
    fn put_effect(worker: &WorkerRuntimeState, session: &str, effect: &str, value: u64) {
        let scope = &worker.session_allocation_scope;
        let mut writes = StagedSessionWrites::new(scope);
        writes
            .push(
                PreparedSessionKey::cell(scope, session, effect).unwrap(),
                value,
            )
            .unwrap();
        worker
            .session_effects
            .borrow_mut()
            .prepare(writes)
            .unwrap()
            .publish();
    }
    #[test]
    fn replacement_preserves_effect_output_facts_and_other_session_owners() {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let worker = WorkerRuntimeState::new(scope.clone());
        put_state(&worker, "target", "stale", 1);
        put_state(&worker, "other", "kept", 2);
        put_effect(&worker, "target", "stale", 1);
        put_effect(&worker, "other", "kept", 2);
        let mut outputs = StagedSessionWrites::new(&scope);
        outputs
            .push(
                PreparedSessionKey::output(
                    &scope,
                    "target",
                    "stale",
                    &OutputStreamId("old".into()),
                )
                .unwrap(),
                CommittedOutputState::default(),
            )
            .unwrap();
        worker
            .session_outputs
            .borrow_mut()
            .prepare(outputs)
            .unwrap()
            .publish();
        let state = snapshot(&scope);
        let version = super::super::PreparedSessionVersionReplacement::prepare(
            &worker,
            "target",
            state.turn_version,
        )
        .unwrap();
        state.install(&worker, "target", version).unwrap();
        assert_eq!(worker.session_state.borrow().len(), 2);
        assert_eq!(
            worker.session_state.borrow()[&("other".into(), "kept".into())]
                .to_vec_i64()
                .unwrap(),
            [2]
        );
        assert_eq!(
            worker.session_state.borrow()[&("target".into(), "state".into())]
                .to_vec_i64()
                .unwrap(),
            [41]
        );
        assert_eq!(worker.session_effects.borrow().len(), 2);
        assert_eq!(
            worker.session_effects.borrow()[&("target".into(), "effect".into())],
            17
        );
        let outputs = worker.session_outputs.borrow();
        assert_eq!(outputs.len(), 1);
        let output = &outputs[&(
            "target".into(),
            "output".into(),
            OutputStreamId("stream".into()),
        )];
        assert_eq!(
            (output.head, output.cursor, output.lineage, output.closed),
            (7, 11, 3, true)
        );
        assert_eq!(output.payload.as_ref().unwrap().to_vec_i64().unwrap(), [53]);
        assert_eq!(worker.session_turn_versions.borrow()["target"].value, 19);
    }
    #[test]
    fn active_target_refuses_before_any_committed_map_changes() {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let worker = WorkerRuntimeState::new(scope);
        worker.session_leases.borrow_mut().insert("busy".into());
        put_state(&worker, "busy", "before", 23);
        let error =
            match super::super::PreparedSessionVersionReplacement::prepare(&worker, "busy", 20) {
                Ok(_) => panic!("active destination must refuse before replacement admission"),
                Err(error) => error,
            };
        assert!(format!("{error:#}").contains("active turn"));
        assert_eq!(worker.session_state.borrow().len(), 1);
        assert_eq!(
            worker.session_state.borrow()[&("busy".into(), "before".into())]
                .to_vec_i64()
                .unwrap(),
            [23]
        );
        assert!(worker.session_effects.borrow().is_empty());
        assert!(worker.session_outputs.borrow().is_empty());
        assert!(worker.session_turn_versions.borrow().is_empty());
    }
}
