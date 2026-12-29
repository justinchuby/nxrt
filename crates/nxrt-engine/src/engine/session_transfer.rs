//! Each transfer owns its codec bounds, backing grant and any shared pins.
//! The caller owns routing, branch rights and publication of a new name.
mod payload;
use super::*;
use crate::managed::{
    HandoffLimit, ManagedSessionHandoff, SessionEstimate, SlotGroupEstimate, SwitchEstimate,
    SwitchQuote, SwitchWorkload,
};
use crate::{SessionRevision, SessionStateFileSummary};
use payload::CheckpointPayload;
pub use payload::SessionTransferStorage;

/// Storage and encoded bounds for either execution path. The source
/// chooses the applicable contract from the loaded session.
#[derive(Debug, Clone, Copy, Default)]
pub struct SessionTransferLimits {
    pub storage: SessionTransferStorage,
    pub native: crate::NativeStateFileLimits,
    pub workflow: crate::WorkflowStateFileLimits,
}

/// A generation handoff priced at two committed versions. Holds no slot pins,
/// engine borrows or memory grants. Drop it to keep both sessions unchanged.
#[must_use]
#[derive(Debug)]
pub struct ManagedSessionOffer {
    source: SessionVersion,
    target: SessionVersion,
    estimate: SessionEstimate,
}

impl ManagedSessionOffer {
    /// Inspect a copy. Editing it cannot authorize a move.
    pub fn quote(&self) -> SwitchQuote {
        self.estimate.transfer.quote
    }

    /// Requested KV writes, their row counts and incremental backing.
    pub fn kv_appends(
        &self,
    ) -> impl Iterator<
        Item = (
            &str,
            std::num::NonZeroUsize,
            nxrt_session::state::KvAppendFootprint,
        ),
    > {
        self.estimate.transfer.kv_appends()
    }

    /// The same forecasts used to compute [Self::quote], grouped by the
    /// committed source contract. Empty before the first committed frame.
    pub fn slot_group_estimates(&self) -> impl Iterator<Item = (&str, SlotGroupEstimate)> {
        self.estimate
            .groups
            .iter()
            .map(|(name, group)| (name.as_str(), *group))
    }

    fn require_eligible(&self) -> anyhow::Result<()> {
        let quote = self.quote();
        anyhow::ensure!(
            quote.eligible,
            "ineligible managed handoff ({} peak Host bytes, {} ns net savings), keep the current session or replan with sufficient headroom and savings",
            quote.peak_host_bytes,
            quote.savings_ns
        );
        Ok(())
    }

    /// Generate a buffered response on the destination before committing
    /// the move. An error leaves both original sessions current. On success
    /// the target owns the next turn. Inspect the returned retirement status
    /// separately, even if the response is empty.
    ///
    /// Supply a fresh whole-response control on the request or leave it unset.
    /// Omit the session name or use the quoted target. No output callback can
    /// observe the provisional turn.
    pub fn generate(
        self,
        source: &mut Engine,
        destination: &mut Engine,
        request: crate::PipelineGenerateRequest,
    ) -> anyhow::Result<crate::managed::HandoffGeneration> {
        self.require_eligible()?;
        let tokens = source.check_managed_handoff(&self.source, destination, &self.target)?;
        let original = self.source.session_id();
        let id = self.target.session_id();
        let (handoff, output) = destination.generate_managed_handoff(
            id,
            &source.workflow,
            &original.to_string(),
            tokens,
            self.estimate.transfer,
            request,
        )?;
        Ok(crate::managed::HandoffGeneration {
            output,
            handoff,
            retirement: source.retire_migrated_session(original, id),
        })
    }

    /// Commit this cut without running a generation step. Recheck both
    /// versions, the exact route and its storage bounds before staging.
    /// As for [Engine::handoff_managed_session_at_version], a
    /// [SessionRetirementFailure] means the destination has committed.
    pub fn install(
        self,
        source: &mut Engine,
        destination: &mut Engine,
    ) -> anyhow::Result<ManagedSessionHandoff> {
        self.require_eligible()?;
        source.install_managed_handoff(
            &self.source,
            destination,
            &self.target,
            HandoffLimit::Quoted(self.estimate.transfer),
        )
    }
}

enum Archive {
    Workflow(crate::WorkflowStateFileLimits),
    Shared {
        limits: crate::WorkflowStateFileLimits,
        pin: crate::pipeline::SharedSlotPin,
        allow_rebind: bool,
    },
    Native {
        limits: crate::NativeStateFileLimits,
        scope: Option<crate::PrefixCacheScope>,
    },
}

/// One immutable committed cut. Host and Disk are portable. SharedSlots
/// stays in its owner domain. MigratableSlots also permits exact rebind
/// under the original funding authority. No cut proves the source is current
/// or grants authority to branch, retire or publish a session.
pub struct SessionTransfer {
    payload: CheckpointPayload,
    archive: Archive,
}

impl SessionTransfer {
    /// Encoded bytes charged for this transfer, excluding shared slot pins.
    pub fn retained_bytes(&self) -> u64 {
        self.payload.retained_bytes()
    }

    /// Logical bytes kept alive by slot references. Multiple transfers
    /// may retain the same physical allocation under its original grant.
    pub fn pinned_slot_bytes(&self) -> u64 {
        match &self.archive {
            Archive::Shared { pin, .. } => pin.logical_bytes(),
            _ => 0,
        }
    }

    pub fn storage(&self) -> SessionTransferStorage {
        match self.archive {
            Archive::Shared {
                allow_rebind: true, ..
            } => SessionTransferStorage::MigratableSlots,
            Archive::Shared { .. } => SessionTransferStorage::SharedSlots,
            _ => self.payload.storage(),
        }
    }

    pub fn prefix_scope(&self) -> Option<crate::PrefixCacheScope> {
        match self.archive {
            Archive::Native { scope, .. } => scope,
            Archive::Workflow(_) | Archive::Shared { .. } => None,
        }
    }

    /// Required when a retained recovery point follows a reloaded worker.
    pub fn check_funding(&self, engine: &Engine) -> anyhow::Result<()> {
        self.payload.check_funding(engine)
    }

    /// Compare destination storage before creating a session. Only for
    /// managed workflows with opaque slots. Reads the bounded inventory
    /// without restoring state, validating the payload or reserving slots.
    /// [Self::restore_at_version] still verifies the complete cut and cap.
    pub fn estimate_slot_restore(
        &self,
        engine: &Engine,
    ) -> anyhow::Result<crate::managed::SlotRestoreEstimate> {
        self.payload.read_with(|mut reader| match &self.archive {
            Archive::Workflow(limits) => {
                engine.estimate_workflow_slot_restore(&mut reader, *limits)
            }
            Archive::Shared {
                limits,
                pin,
                allow_rebind,
            } => {
                if *allow_rebind {
                    self.check_funding(engine)?;
                }
                engine.workflow_file_identity()?;
                engine.workflow.estimate_managed_restore(
                    &mut reader,
                    *limits,
                    Some((pin, *allow_rebind)),
                )
            }
            Archive::Native { .. } => anyhow::bail!(
                "slot estimates require a managed workflow, use a managed workflow transfer"
            ),
        })
    }

    /// Create an unpublished, non-evicting destination. The caller owns
    /// cleanup if import or subsequent registry publication fails.
    pub fn create_destination(&self, engine: &mut Engine) -> anyhow::Result<SessionId> {
        match self.archive {
            Archive::Native { scope, .. } => engine.create_native_session_for_restore(scope),
            Archive::Workflow(_) | Archive::Shared { .. } => {
                anyhow::ensure!(
                    !engine.holds_decode_core(),
                    "workflow checkpoint requires a workflow worker. Choose a matching destination"
                );
                engine.create_session()
            }
        }
    }

    /// Replace exactly the observed destination. The transfer supplies neither
    /// local version authority nor permission to change the prefix scope.
    pub fn restore_at_version(
        &self,
        engine: &mut Engine,
        target: &SessionVersion,
    ) -> anyhow::Result<SessionStateFileSummary> {
        let id = target.session_id();
        engine.require_session_version(id, target)?;
        if let Archive::Native { scope, .. } = self.archive {
            require_scope(engine, id, scope)?;
        }
        self.payload.read_with(|mut reader| match self.archive {
            Archive::Shared {
                limits,
                ref pin,
                allow_rebind,
            } => {
                if allow_rebind {
                    self.check_funding(engine)?;
                }
                engine.workflow_file_identity()?;
                let count = engine.workflow_sessions.get_mut(&id).context(
                    "missing pinned slot destination, create a managed session before restoring",
                )?;
                let summary = engine.workflow.restore_shared_slots(
                    &id.to_string(),
                    pin,
                    allow_rebind,
                    &mut reader,
                    limits,
                )?;
                *count = summary.logical_tokens;
                Ok(summary)
            }
            Archive::Workflow(limits) => {
                engine.restore_workflow_session_state(id, &mut reader, limits)
            }
            Archive::Native { limits, .. } => {
                let restored = engine.restore_native_session_state(id, &mut reader, limits)?;
                Ok(SessionStateFileSummary {
                    logical_tokens: restored.logical_tokens,
                    materialized_tokens: Some(restored.materialized_tokens),
                    bytes: restored.bytes,
                })
            }
        })
    }

    #[cfg(feature = "workflow-test-support")]
    #[doc(hidden)]
    pub fn truncate_for_test(&mut self, size: usize) -> std::io::Result<()> {
        self.payload.truncate(size)
    }
}

fn require_scope(
    engine: &Engine,
    target: SessionId,
    scope: Option<crate::PrefixCacheScope>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        engine
            .native_sessions
            .get(&target)
            .is_some_and(|state| state.prefix_scope == scope),
        "Native transfer requires a decoder destination in the same prefix scope as the source. Create a matching session before migrating to {target}"
    );
    Ok(())
}

/// A downcastable post-publication error. The destination owns the new
/// state even when cleanup fails. Never retry the move as a new operation.
#[derive(Debug, thiserror::Error)]
#[error(
    "migration committed destination session {destination}, but source session {original} could not be closed. Use the destination and resolve source cleanup without retrying migration"
)]
pub struct SessionRetirementFailure {
    pub original: SessionId,
    pub destination: SessionId,
}

impl Engine {
    /// Capture the current committed cut and a non-owning freshness witness.
    /// Use an exclusive lease through publication or revalidate the witness
    /// after fencing the source. Retaining a cut does not pin the worker.
    pub fn capture_session_transfer(
        &mut self,
        id: SessionId,
        limits: SessionTransferLimits,
    ) -> anyhow::Result<(SessionTransfer, SessionRevision)> {
        let scope = self.external_host_allocation_scope()?;
        let prepare = |bytes| CheckpointPayload::new(&scope, limits.storage, bytes);
        let (payload, archive, revision) = if matches!(
            limits.storage,
            SessionTransferStorage::SharedSlots | SessionTransferStorage::MigratableSlots
        ) {
            anyhow::ensure!(
                !self.holds_decode_core(),
                "shared slots require a managed workflow, use Host or Disk for Native decoder sessions"
            );
            self.workflow_file_identity()?;
            let tokens = runtime::hosted_logical_len(self, id).with_context(|| {
                format!("cannot pin missing session {id}, create it before transfer")
            })?;
            let (payload, pin) = self.workflow.capture_shared_slots(
                &id.to_string(),
                tokens,
                limits.workflow,
                prepare,
            )?;
            (
                payload,
                Archive::Shared {
                    limits: limits.workflow,
                    pin,
                    allow_rebind: limits.storage == SessionTransferStorage::MigratableSlots,
                },
                self.observe_workflow_session_revision(id)?,
            )
        } else if self.holds_decode_core() {
            let (payload, revision, scope) =
                self.write_native_session_checkpoint(id, prepare, limits.native)?;
            (
                payload,
                Archive::Native {
                    limits: limits.native,
                    scope,
                },
                revision,
            )
        } else {
            let (payload, revision) =
                self.write_workflow_session_checkpoint(id, prepare, limits.workflow)?;
            (payload, Archive::Workflow(limits.workflow), revision)
        };
        Ok((
            SessionTransfer {
                payload: payload.complete()?,
                archive,
            },
            revision,
        ))
    }

    /// Bind a recovery witness to the installed cut without exporting again.
    pub fn observe_session_revision(&mut self, id: SessionId) -> anyhow::Result<SessionRevision> {
        if self.holds_decode_core() {
            self.observe_native_session_revision(id)
        } else {
            self.observe_workflow_session_revision(id)
        }
    }

    /// Move between two exclusively borrowed engines. Check both observed
    /// cuts before any encoding or backing reservation. Temporary storage is
    /// charged to the source and released before source retirement.
    /// A SessionRetirementFailure means publication already succeeded.
    pub fn migrate_session_at_version(
        &mut self,
        source: &SessionVersion,
        destination: &mut Engine,
        target: &SessionVersion,
        limits: SessionTransferLimits,
    ) -> anyhow::Result<SessionStateFileSummary> {
        let original = source.session_id();
        let id = target.session_id();
        destination.require_session_version(id, target)?;
        match source {
            SessionVersion::Native(stamp) => {
                let state = self.native_state_at_version(*stamp)?;
                require_scope(destination, id, state.prefix_scope)?;
            }
            SessionVersion::Workflow(_) => {
                self.require_session_version(original, source)?;
                destination.workflow_file_identity()?;
            }
        }
        let (transfer, _) = self.capture_session_transfer(original, limits)?;
        let summary = transfer.restore_at_version(destination, target)?;
        drop(transfer);
        self.retire_migrated_session(original, id)?;
        Ok(summary)
    }

    /// Compare a live generation session with an authorized destination in
    /// the same deployment. Supply estimates for the same future workload.
    /// Includes retained outputs, padded storage and peak transfer scratch.
    /// A changing store must offer an import bound. No session is moved and
    /// no history is exported until [ManagedSessionOffer::install] or
    /// [ManagedSessionOffer::generate].
    /// Pass [SwitchWorkload] to include the next direct KV appends. With
    /// a plain budget, include all writes in the execution estimate.
    pub fn quote_managed_session_handoff<'a>(
        &self,
        source: &SessionVersion,
        destination: &Engine,
        target: &SessionVersion,
        workload: impl Into<SwitchWorkload<'a>>,
        estimate: SwitchEstimate,
    ) -> anyhow::Result<ManagedSessionOffer> {
        self.check_managed_handoff(source, destination, target)?;
        let estimate = destination.workflow.quote_managed_handoff(
            &target.session_id().to_string(),
            &self.workflow,
            &source.session_id().to_string(),
            workload.into(),
            estimate,
        )?;
        Ok(ManagedSessionOffer {
            source: source.clone(),
            target: target.clone(),
            estimate,
        })
    }

    /// Move a committed managed workflow between exclusively borrowed engines
    /// in one trusted deployment. Both must admit the same checkpoint-enabled
    /// package. The caller authorizes sharing across their allocation domains.
    ///
    /// Identical slot owners retain immutable versions and their original
    /// grants. Other slots use lossless store migration. The limit covers
    /// logical Host copies (see [crate::managed::ManagedSessionHandoff]).
    /// No archive is encoded and there is no implicit file fallback.
    /// A SessionRetirementFailure means publication already succeeded.
    pub fn handoff_managed_session_at_version(
        &mut self,
        source: &SessionVersion,
        destination: &mut Engine,
        target: &SessionVersion,
        max_host_bytes: u64,
    ) -> anyhow::Result<ManagedSessionHandoff> {
        self.install_managed_handoff(
            source,
            destination,
            target,
            HandoffLimit::Logical(max_host_bytes),
        )
    }

    fn check_managed_handoff(
        &self,
        source: &SessionVersion,
        destination: &Engine,
        target: &SessionVersion,
    ) -> anyhow::Result<usize> {
        let original = source.session_id();
        let id = target.session_id();
        self.require_session_version(original, source)?;
        destination.require_session_version(id, target)?;
        anyhow::ensure!(
            self.workflow_file_identity()? == destination.workflow_file_identity()?,
            "package identity differs, hand off only between the same workflow, weights and input assets"
        );
        runtime::hosted_logical_len(self, original)
            .context("missing managed source session, create it before handoff")
    }

    fn install_managed_handoff(
        &mut self,
        source: &SessionVersion,
        destination: &mut Engine,
        target: &SessionVersion,
        limit: HandoffLimit,
    ) -> anyhow::Result<ManagedSessionHandoff> {
        let tokens = self.check_managed_handoff(source, destination, target)?;
        let original = source.session_id();
        let id = target.session_id();
        let count = destination
            .workflow_sessions
            .get_mut(&id)
            .context("missing managed destination session, create it before handoff")?;
        let report = destination.workflow.handoff_managed(
            &id.to_string(),
            &self.workflow,
            &original.to_string(),
            tokens,
            limit,
        )?;
        *count = tokens;
        self.retire_migrated_session(original, id)?;
        Ok(report)
    }

    fn retire_migrated_session(
        &mut self,
        original: SessionId,
        destination: SessionId,
    ) -> anyhow::Result<()> {
        self.close_session(original)
            .context(SessionRetirementFailure {
                original,
                destination,
            })?;
        Ok(())
    }
}
