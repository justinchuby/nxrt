//! Real, funded Native core boundaries. No token execution occurs while preparing
//! or publishing a child; inactive owners require an actual retained capsule.
use super::*;
use crate::engine::model::{NativeRetainedExecution, NativeSessionCommitVersion};

pub(super) struct PreparedNativeFork {
    pub(super) version: NativeSessionVersion,
    tokens: TokenIds,
    boundary: NativeRetainedExecution,
}

fn snapshot_error(source: SessionId, reason: impl std::fmt::Display) -> SessionForkError {
    SessionForkError::SnapshotFailed {
        participant: "native.complete_execution".into(),
        state: source.to_string(),
        state_type: "funded host KV/carry/hidden/typed semantic kernel capsule".into(),
        backend: "native-host".into(),
        reason: reason.to_string(),
    }
}

impl Engine {
    pub(in crate::engine) fn plan_native_checkpoint(
        &mut self,
        source: SessionId,
        position: SessionPosition,
    ) -> Result<crate::engine::NativeSessionCheckpoint, SessionForkError> {
        let logical = self
            .native_sessions
            .get(&source)
            .ok_or(SessionForkError::SessionNotFound { session: source })?;
        validate_requested_position(
            source,
            position.get(),
            logical.tokens.len(),
            "complete Native semantic boundary",
        )?;
        if let Some(reason) = &logical.poison {
            return Err(snapshot_error(
                source,
                format!(
                    "source reset epoch {} is poisoned after rollback failure: {reason}; reset the source before capturing its state",
                    logical.generation
                ),
            ));
        }
        // These participants are separately mutable and are not part of a core
        // capsule. Derived, untrusted ngram caches can start cold on the child.
        super::super::native_proposer_state::NativeProposerState::require_supported(
            self.native_proposer.as_ref(),
        )
        .map_err(|error| {
            snapshot_error(
                source,
                format!("admit complete proposer participant: {error:#}"),
            )
        })?;
        let tokens = logical.tokens.clone();
        let ngram = logical.ngram_checkpoint.clone();
        let version = NativeSessionVersion::capture(self.session_fork_origin, source, logical);
        let native = self.native_session.as_mut().ok_or_else(|| {
            snapshot_error(source, "Native decoder is absent; reload this engine")
        })?;
        if !native.supports_past_snapshots() {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "native.complete_execution".into(), state: source.to_string(),
                state_type: "device-owned KV/semantic state".into(), backend: "native-device".into(),
                reason: "this provider has no complete host-owned snapshot participant; select a host-state provider or implement an explicit device fork instead of replaying tokens or copying devices implicitly".into(),
            });
        }
        let active = self.native_active_session == Some(source);
        let shared = if active {
            native
                .ensure_logical_state_owner(crate::native_decode::NativeLogicalStateIdentity {
                    session_id: source,
                    generation: version.epoch,
                })
                .map_err(|error| {
                    snapshot_error(
                        source,
                        format!("validate actual Native owner before capture: {error:#}"),
                    )
                })?;
            self.native_active_cut
                .get(version, native, self.native_proposer.as_ref())
                .map_err(|error| {
                    snapshot_error(source, format!("validate shared Host cut: {error:#}"))
                })?
        } else {
            None
        };
        let boundary = if let Some(shared) = shared {
            shared
        } else if active {
            let purpose = crate::native_decode::NativeSnapshotPurpose::Retained;
            let bytes = native.snapshot_reservation_for(purpose).map_err(|error| {
                snapshot_error(source, format!("inventory capture funding: {error:#}"))
            })?;
            let lease =
                super::super::native_session_snapshot::reserve(self.governor.memory(), bytes)
                    .map_err(|error| {
                        snapshot_error(
                            source,
                            format!("admit complete source capsule before capture: {error:#}"),
                        )
                    })?;
            let state = native.snapshot_past_with_purpose(purpose).map_err(|error| {
                snapshot_error(
                    source,
                    format!("admit complete source capsule and capture executable state without token replay: {error:#}"),
                )
            })?;
            let proposer = super::super::native_proposer_state::NativeProposerState::capture(
                self.native_proposer.as_ref(),
            )
            .map_err(|error| {
                snapshot_error(
                    source,
                    format!("capture complete source proposer: {error:#}"),
                )
            })?;
            NativeRetainedExecution::new(
                state,
                proposer,
                Some(lease),
                native.physical_output_origin().clone(),
            )
        } else if let Some(retained) = &logical.retained_execution {
            retained
                .proposer()
                .validate(self.native_proposer.as_ref())
                .map_err(|error| {
                    snapshot_error(
                        source,
                        format!("validate dormant proposer provider: {error:#}"),
                    )
                })?;
            retained.clone()
        } else if tokens.is_empty()
            && logical.commit_version == NativeSessionCommitVersion::initial()
        {
            // This generation has never committed a physical turn. Its declared
            // initial codec states are the actual initial boundary, not a replay.
            let state = native.empty_past_snapshot().map_err(|error| {
                snapshot_error(
                    source,
                    format!("capture declared initial boundary: {error:#}"),
                )
            })?;
            let proposer = super::super::native_proposer_state::NativeProposerState::initial(
                self.native_proposer.as_ref(),
            )
            .map_err(|error| {
                snapshot_error(
                    source,
                    format!("capture declared initial proposer: {error:#}"),
                )
            })?;
            NativeRetainedExecution::new(
                state,
                proposer,
                None,
                native.physical_output_origin().clone(),
            )
        } else {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "native.complete_execution".into(), state: source.to_string(),
                state_type: "inactive logical history without executable capsule".into(), backend: "native-host".into(),
                reason: "the source has no retained executable boundary; restore a saved checkpoint or reset the conversation before capturing its state; token replay cannot reproduce RNG/KV state".into(),
            });
        };
        boundary
            .prepare_host_cut(native, tokens.len())
            .map_err(|error| {
                snapshot_error(source, format!("validate complete Host cut: {error:#}"))
            })?;
        if active {
            self.native_active_cut.remember(version, &boundary);
        }
        Ok(crate::engine::NativeSessionCheckpoint {
            fork_point: logical.fork_point.clone(),
            prefix_scope: logical.prefix_scope,
            version,
            tokens,
            boundary: super::super::native_session_snapshot::NativeCheckpointBoundary::Host(
                boundary,
            ),
            ngram,
        })
    }

    pub(super) fn check_native_branch_policy(&self) -> Result<(), SessionForkError> {
        // The Native capsule spans the entire decoder. A dependency outside
        // that inventory cannot be reproduced by cloning its Host backing.
        if let Some(io) = self.metadata.decoder_io() {
            let names = io
                .state_groups
                .iter()
                .map(|g| &g.name)
                .collect::<BTreeSet<_>>();
            for group in &io.state_groups {
                require_branch_access(
                    &group.name,
                    Some(group.kind),
                    &group.recovery,
                    "native-host",
                )?;
                if let Some(missing) = group
                    .recovery
                    .coordinate_with
                    .iter()
                    .find(|name| !names.contains(*name))
                {
                    return Err(SessionForkError::UnsupportedParticipant {
                        participant: "native.complete_execution".into(),
                        state: missing.clone(),
                        state_type: "recovery dependency".into(),
                        backend: "native-host".into(),
                        reason: format!(
                            "group {:?} requires a participant outside the decoder. Use a workflow that can restore both groups",
                            group.name
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    pub(super) fn prepare_native_session_fork(
        &mut self,
        source: SessionId,
        position: SessionPosition,
    ) -> Result<SessionForkPlan, SessionForkError> {
        self.check_native_branch_policy()?;
        let checkpoint = self.plan_native_checkpoint(source, position)?;
        let native = self
            .native_session
            .as_ref()
            .expect("planner admitted decoder");
        let has_fixed_state = native.has_recurrent_state();
        let has_kv = native.kv_layer_count() > 0;
        let crate::engine::NativeSessionCheckpoint {
            version,
            tokens,
            boundary,
            ..
        } = checkpoint;
        let super::super::native_session_snapshot::NativeCheckpointBoundary::Host(boundary) =
            boundary
        else {
            unreachable!("native fork planner admits only host boundaries")
        };
        let saved = boundary.snapshot();
        let mut participants = vec![
            SessionForkParticipant::new(
                SessionForkParticipantKind::LogicalPosition,
                "native.logical_position",
                format!("{} committed logical tokens", tokens.len()),
                "native-host",
            ),
            SessionForkParticipant::new(
                SessionForkParticipantKind::ContinuationCursor,
                "native.continuation",
                format!(
                    "{} materialized tokens; pending selected tokens remain logical only",
                    saved.len()
                ),
                "native-host",
            ),
            SessionForkParticipant::new(
                SessionForkParticipantKind::RandomState,
                "turn_rng",
                "closed at the committed boundary; the next request supplies its sampler authority",
                "runtime",
            ),
            SessionForkParticipant::new(
                SessionForkParticipantKind::GrammarConstraint,
                "turn_constraints",
                "closed at the committed boundary; next turn constructs its own processors",
                "runtime",
            ),
            SessionForkParticipant::new(
                SessionForkParticipantKind::OutputPublication,
                "native.output",
                "closed committed output; no provisional delivery is copied",
                "runtime",
            ),
        ];
        if saved.tensor_state_entries() > 0 {
            participants.push(SessionForkParticipant::new(
                if has_kv {
                    SessionForkParticipantKind::Kv
                } else {
                    SessionForkParticipantKind::GenericFeatureState
                },
                "native.host_past",
                format!(
                    "{} complete host past/in-place KV entries",
                    saved.tensor_state_entries()
                ),
                "native-host",
            ));
        }
        if has_fixed_state {
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::RecurrentOrConvolution,
                "native.fixed_state",
                "complete recurrent/convolution/compressed carries in the capsule",
                "native-host",
            ));
        }
        if saved.semantic_state_entries() > 0 {
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::KernelExecutionState,
                "native.semantic_kernels",
                format!(
                    "{} typed node codec payloads, including persistent RNG progression",
                    saved.semantic_state_entries()
                ),
                "native-host",
            ));
        }
        if saved.hidden_state_elements() > 0 {
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::GenericFeatureState,
                "native.hidden",
                "immutable hidden owner with its original physical funding",
                "native-host",
            ));
        }
        if let Some(name) = boundary.proposer().participant_name() {
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::SpeculativeCascade,
                name,
                "complete actual funded independent proposer capsule at its closed execution boundary",
                "native-host",
            ));
        }
        Ok(SessionForkPlan {
            source,
            position,
            participants,
            prepared: PreparedSessionFork::Native(PreparedNativeFork {
                version,
                tokens,
                boundary,
            }),
        })
    }

    pub(super) fn publish_native_session_fork(
        &mut self,
        source: SessionId,
        position: SessionPosition,
        prepared: PreparedNativeFork,
    ) -> Result<SessionId, SessionForkError> {
        let state = self
            .native_sessions
            .get(&source)
            .ok_or(SessionForkError::SessionNotFound { session: source })?;
        if state.poison.is_some()
            || NativeSessionVersion::capture(self.session_fork_origin, source, state)
                != prepared.version
            || state.tokens.as_slice() != prepared.tokens.as_slice()
        {
            return Err(SessionForkError::StalePlan { session: source, position: position.get(), reason: "the source semantic commit/reset generation changed or became poisoned; token equality cannot stand in for its executable state version".into() });
        }
        self.install_native_child(prepared, state.prefix_scope)
    }

    pub(in crate::engine) fn fork_native_checkpoint(
        &mut self,
        cut: &NativeSessionCheckpoint,
    ) -> Result<SessionId, SessionForkError> {
        let source = cut.session_id();
        self.validate_session_fork_origin(source, cut.position(), cut.version.origin)?;
        self.check_native_branch_policy()?;
        let super::super::native_session_snapshot::NativeCheckpointBoundary::Host(boundary) =
            &cut.boundary
        else {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "native.complete_execution".into(),
                state: source.to_string(),
                state_type: "device-owned checkpoint".into(),
                backend: "native-device".into(),
                reason: "device checkpoint supports rollback on the original owner only, use a provider with a complete Host fork boundary".into(),
            });
        };
        self.install_native_child(
            PreparedNativeFork {
                version: cut.version,
                tokens: cut.tokens.clone(),
                boundary: boundary.clone(),
            },
            cut.prefix_scope,
        )
    }

    fn install_native_child(
        &mut self,
        prepared: PreparedNativeFork,
        prefix_scope: Option<crate::PrefixCacheScope>,
    ) -> Result<SessionId, SessionForkError> {
        let source = prepared.version.session_id();
        let position = SessionPosition::new(prepared.tokens.len());
        let native = self.native_session.as_ref().ok_or_else(|| {
            snapshot_error(source, "Native decoder is absent; reload this engine")
        })?;
        prepared
            .boundary
            .ensure_origin(native.physical_output_origin())
            .map_err(|error| {
                snapshot_error(source, format!("validate publication provider: {error:#}"))
            })?;
        prepared
            .boundary
            .proposer()
            .validate(self.native_proposer.as_ref())
            .map_err(|error| {
                snapshot_error(source, format!("validate publication proposer: {error:#}"))
            })?;
        // The plan itself retains the actual funded boundary. An ordinary
        // source's advisory cache may retire under pressure after preparation;
        // that is not a new semantic commit and does not invalidate this proof.
        self.check_native_session_capacity()
            .map_err(|limit| SessionForkError::SessionLimit {
                session: source,
                maximum: limit.maximum,
                backend: EngineDecodeBackend::Native,
            })?;
        self.native_sessions.try_reserve(1).map_err(|error| SessionForkError::Publication(format!("reserve the Native child entry before publication: {error}; release host memory and retry")))?;
        let child = self.next_native_session_id();
        let last_access = self.touch_native_session();
        self.native_sessions.insert(
            child,
            NativeSessionState {
                fork_point: Some(std::rc::Rc::new(crate::engine::model::NativeForkPoint {
                    parent: prepared.version,
                    position,
                    materialized: prepared.boundary.snapshot().len(),
                    conditioning: prepared.boundary.snapshot().conditioning_identity(),
                })),
                prefix_scope,
                observed: Default::default(),
                commit_version: NativeSessionCommitVersion::initial(),
                retained_execution: Some(prepared.boundary),
                #[cfg(feature = "native-cuda")]
                parked_cuda_owner: None,
                tokens: prepared.tokens,
                ngram_checkpoint: None,
                last_access,
                generation: 1,
                poison: None,
            },
        );
        // No physical owner switch, token execution, or LRU eviction is needed.
        Ok(child)
    }
}

#[cfg(test)]
mod tests;
