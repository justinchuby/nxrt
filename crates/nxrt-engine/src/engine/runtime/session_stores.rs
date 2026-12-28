use super::*;

/// Hosted sessions keep executable state in workflow-owned cells.
pub(super) struct HostedSessions<'a>(pub(super) &'a mut Engine);

impl SessionLen for HostedSessions<'_> {
    fn logical_len(&self, id: SessionId) -> Option<usize> {
        hosted_logical_len(self.0, id)
    }
}

impl SessionStore for HostedSessions<'_> {
    fn validate_rewind(&self, _id: SessionId, _target: CheckedPosition) -> anyhow::Result<()> {
        // The workflow checks its committed participants before staging any writes.
        Ok(())
    }

    fn rewind(&mut self, id: SessionId, target: CheckedPosition) -> anyhow::Result<()> {
        if self.0.decode_backend == EngineDecodeBackend::Native {
            if target.get() != target.current().get() {
                self.0
                    .workflow
                    .rewind_encoder_session_decoder(&id.to_string(), target.get())?;
                self.0.workflow_sessions.insert(id, target.get());
            }
            return Ok(());
        }
        anyhow::bail!(
            "cannot rewind hosted session {id} from token {} to {}: token rewind requires a supported Native workflow; use a workflow checkpoint or reset the session",
            target.current().get(),
            target.get()
        )
    }

    fn reset(&mut self, id: SessionId) -> anyhow::Result<()> {
        let count = self
            .0
            .workflow_sessions
            .get_mut(&id)
            .context("workflow session disappeared during reset")?;
        self.0.workflow.reset_session_state(&id.to_string())?;
        *count = 0;
        Ok(())
    }

    fn close(&mut self, id: SessionId) -> anyhow::Result<()> {
        self.0.workflow.forget_session(&id.to_string())?;
        self.0.workflow_sessions.remove(&id);
        Ok(())
    }
}

/// Named decoder sessions own their Native cursor and aligned proposer state.
pub(super) struct NativeSessions<'a>(pub(super) &'a mut Engine);

/// Commit a logical rewind only after any required materialized-state rewind.
///
/// A target at or beyond the decoder cursor removes only unmaterialized logical
/// tokens, so capability checks for a physical CSA/HCA rewind do not apply.
pub(super) fn apply_native_rewind(
    truncate_logical: impl FnOnce(usize),
    logical_target: usize,
    materialized_len: Option<usize>,
    rewind_materialized: impl FnOnce(usize) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    if let Some(current) = materialized_len {
        let target = logical_target.min(current);
        if target < current {
            rewind_materialized(target)?;
        }
    }
    truncate_logical(logical_target);
    Ok(())
}

pub(crate) fn poison_native_generation(
    sessions: &mut HashMap<SessionId, NativeSessionState>,
    identity: crate::native_decode::NativeLogicalStateIdentity,
    reason: String,
) -> bool {
    let Some(state) = sessions.get_mut(&identity.session_id) else {
        return false;
    };
    if state.generation != identity.generation {
        return false;
    }
    state.poison = Some(reason);
    true
}

pub(super) fn healthy_native_identity(
    id: SessionId,
    state: &NativeSessionState,
) -> anyhow::Result<crate::native_decode::NativeLogicalStateIdentity> {
    if let Some(reason) = &state.poison {
        anyhow::bail!(
            "native logical session {id} generation {} is poisoned after an atomic rollback \
             failed: {reason}; reset the session to start a clean generation or close it",
            state.generation
        );
    }
    Ok(crate::native_decode::NativeLogicalStateIdentity {
        session_id: id,
        generation: state.generation,
    })
}

impl SessionLen for NativeSessions<'_> {
    fn logical_len(&self, id: SessionId) -> Option<usize> {
        native_logical_len(self.0, id)
    }
}

impl SessionStore for NativeSessions<'_> {
    fn validate_rewind(&self, id: SessionId, _target: CheckedPosition) -> anyhow::Result<()> {
        self.0.ensure_native_session_dispatchable(id)?;
        // The native decoder validates any required physical move before the
        // logical tail is committed in `rewind`.
        Ok(())
    }

    fn rewind(&mut self, id: SessionId, target: CheckedPosition) -> anyhow::Result<()> {
        let engine = &mut *self.0;
        let identity = engine.ensure_native_session_dispatchable(id)?;
        let position = target.get();
        let state = &engine.native_sessions[&id];
        #[cfg(feature = "native-cuda")]
        anyhow::ensure!(
            state.parked_cuda_owner.is_none(),
            "cannot rewind parked CUDA session {id}; resume it with its checkpoint or reset the session"
        );
        let next_revision = (position < state.tokens.len())
            .then(|| engine.next_native_commit_version(id))
            .transpose()?;
        if engine.native_active_session != Some(id)
            && let Some(boundary) = &state.retained_execution
        {
            anyhow::ensure!(
                position >= boundary.snapshot().len(),
                "cannot rewind dormant Native session {id} to {position}: its exact materialized boundary is {}; restore a checkpoint at the desired position",
                boundary.snapshot().len()
            );
        }
        let materialized_len = if engine.native_active_session == Some(id) {
            engine
                .native_session
                .as_ref()
                .context("native decoder session is unavailable")?
                .ensure_logical_state(identity)?;
            Some(
                engine
                    .native_session
                    .as_ref()
                    .context("native decoder session is unavailable")?
                    .current_len(),
            )
        } else {
            None
        };
        let native_session = &mut engine.native_session;
        let logical_tokens = engine
            .native_sessions
            .get_mut(&id)
            .map(|state| &mut state.tokens);
        apply_native_rewind(
            |target| {
                if let Some(tokens) = logical_tokens {
                    tokens.truncate(target);
                }
            },
            position,
            materialized_len,
            |physical_target| {
                native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?
                    .rewind(physical_target)
            },
        )?;
        let last_access = engine.touch_native_session();
        if let Some(state) = engine.native_sessions.get_mut(&id) {
            state.last_access = last_access;
            if let Some(revision) = next_revision {
                if state
                    .fork_point
                    .as_ref()
                    .is_some_and(|base| position < base.position.get())
                {
                    state.fork_point = None;
                }
                state.publish_revision(revision);
                state.ngram_checkpoint = None;
                if materialized_len.is_some_and(|length| position < length) {
                    state.retained_execution = None;
                }
            }
        }
        Ok(())
    }

    fn reset(&mut self, id: SessionId) -> anyhow::Result<()> {
        let engine = &mut *self.0;
        let (identity, next_generation) = {
            let state = engine
                .native_sessions
                .get(&id)
                .with_context(|| format!("session {id} not found"))?;
            (
                crate::native_decode::NativeLogicalStateIdentity {
                    session_id: id,
                    generation: state.generation,
                },
                state
                    .generation
                    .checked_add(1)
                    .with_context(|| format!("native session {id} generation exhausted"))?,
            )
        };
        let was_active = engine.native_active_session == Some(id);
        let owns_physical = engine
            .native_session
            .as_ref()
            .is_some_and(|native| native.owns_logical_state(identity));
        if was_active || owns_physical {
            let native = engine
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            native.ensure_logical_state_owner(identity)?;
            native
                .reset_semantic_owner()
                .with_context(|| format!("reset physical state for native session {id}"))?;
        }
        let last_access = engine.native_access_counter.saturating_add(1);
        engine.native_access_counter = last_access;
        let state = engine
            .native_sessions
            .get_mut(&id)
            .expect("native session was preflighted before physical reset");
        state.retained_execution = None;
        #[cfg(feature = "native-cuda")]
        {
            state.parked_cuda_owner = None;
        }
        state.tokens.clear();
        state.ngram_checkpoint = None;
        state.last_access = last_access;
        state.fork_point = None;
        state.generation = next_generation;
        state.publish_revision(super::model::NativeSessionCommitVersion::initial());
        state.poison = None;
        if was_active || owns_physical {
            engine.native_active_session = None;
        }
        Ok(())
    }

    fn close(&mut self, id: SessionId) -> anyhow::Result<()> {
        let engine = &mut *self.0;
        let identity = engine
            .native_sessions
            .get(&id)
            .map(|state| crate::native_decode::NativeLogicalStateIdentity {
                session_id: id,
                generation: state.generation,
            })
            .with_context(|| format!("session {id} not found"))?;
        let was_active = engine.native_active_session == Some(id);
        let owns_physical = engine
            .native_session
            .as_ref()
            .is_some_and(|native| native.owns_logical_state(identity));
        if was_active || owns_physical {
            let native = engine
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            if was_active
                && native
                    .retire_active_resident_owner(&mut engine.resident_decoder_state)
                    .with_context(|| {
                        format!("retire physical state for closing native session {id}")
                    })?
            {
                native.current_len = 0;
            } else {
                native.ensure_logical_state_owner(identity)?;
                native.reset().with_context(|| {
                    format!("retire physical state for closing native session {id}")
                })?;
            }
        }
        engine.retire_native_session(id);
        if was_active || owns_physical {
            engine.native_active_session = None;
        }
        if engine.native_default_session == Some(id) {
            engine.native_default_session = None;
        }
        Ok(())
    }
}
