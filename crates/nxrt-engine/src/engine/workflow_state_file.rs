//! Portable files for complete admitted generic Native CPU workflows.
use super::*;
use crate::pipeline::{SessionStateFileSummary, WorkflowStateFileLimits};
use std::io::Write;

impl Engine {
    pub(super) fn workflow_file_identity(&self) -> anyhow::Result<[u8; 32]> {
        self.require_workflow_execution_admitted()?;
        anyhow::ensure!(
            !self.holds_decode_core() && self.decode_backend == EngineDecodeBackend::Native,
            "generic workflow state files require an interpreted Native CPU workflow; use the Native decoder file API for decode-core packages"
        );
        self.workflow.portable_identity()
    }
    /// Price opaque slots from a managed generation file before creating
    /// a session. Rewind before [Self::restore_workflow_session_state].
    /// This reads the bounded manifest only, without checking payload integrity.
    pub fn estimate_workflow_slot_restore(
        &self,
        reader: &mut impl std::io::Read,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<crate::managed::SlotRestoreEstimate> {
        self.workflow_file_identity()?;
        self.workflow.estimate_managed_restore(reader, limits, None)
    }

    /// Write one finite checksummed workflow file. A caller must stage the
    /// writer and atomically publish it; an I/O failure can leave partial bytes.
    /// Logical tokens are observed Engine accounting, never a guessed KV cursor.
    /// Keep the matching package for restore. Its identity includes the contents
    /// of artifact-backed workflow inputs as loaded by this worker.
    pub fn write_workflow_session_state(
        &self,
        session: SessionId,
        writer: &mut impl std::io::Write,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<SessionStateFileSummary> {
        self.encode_workflow_session(session, |_| Ok(writer), limits)
            .map(|(summary, _)| summary)
    }

    fn encode_workflow_session<W: Write>(
        &self,
        session: SessionId,
        writer: impl FnOnce(u64) -> anyhow::Result<W>,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<(SessionStateFileSummary, W)> {
        self.workflow_file_identity()?;
        let tokens = super::runtime::hosted_logical_len(self, session).with_context(|| format!(
            "cannot write workflow session {session}: source is absent; create the session first"))?;
        self.workflow.write_session_file(
            &session.to_string(),
            tokens,
            writer,
            limits,
            &self.processor_allocation_scope()?,
        )
    }
    /// Export a portable cut and observe its exact local revision under the
    /// same exclusive owner. Keep the witness with the staged file. It grants
    /// no authority to restore or replace a live session.
    /// The writer factory receives the exact encoded length after the size
    /// checks and before the first byte. Return an error to refuse storage.
    /// Finalize the returned writer before publishing the checkpoint.
    pub fn write_workflow_session_checkpoint<W: std::io::Write>(
        &mut self,
        session: SessionId,
        writer: impl FnOnce(u64) -> anyhow::Result<W>,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<(W, crate::SessionRevision)> {
        let (_, writer) = self.encode_workflow_session(session, writer, limits)?;
        Ok((writer, self.observe_workflow_session_revision(session)?))
    }

    /// Observe the current local incarnation without writing another file.
    /// After restoring privately, keep this witness with the validated bytes
    /// before exposing the session. The witness alone grants no restore rights.
    pub fn observe_workflow_session_revision(
        &self,
        session: SessionId,
    ) -> anyhow::Result<crate::SessionRevision> {
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&session),
            "cannot observe workflow session {session}: session is absent, create or restore it first"
        );
        self.workflow.watch_session_revision(&session.to_string())
    }

    /// Restore a complete finite file across compatible Engine instances. Every
    /// manifest/payload/checksum/EOF and admission check precedes publication.
    /// Local destination incarnation is minted by the version authority; file
    /// data never supplies version/origin authority or a physical KV position.
    pub fn restore_workflow_session_state(
        &mut self,
        target: SessionId,
        reader: &mut impl std::io::Read,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<SessionStateFileSummary> {
        self.workflow_file_identity()?;
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&target),
            "cannot restore workflow session {target}: destination is absent; create it first"
        );
        let scope = self.processor_allocation_scope()?;
        let summary = self
            .workflow
            .restore_session_file(&target.to_string(), reader, limits, &scope)
            .with_context(|| {
                format!("restore complete workflow file into session {target} before publication")
            })?;
        // The exclusive Engine borrow retains this already-existing entry.
        *self
            .workflow_sessions
            .get_mut(&target)
            .expect("exclusive restore retains destination session") = summary.logical_tokens;
        Ok(summary)
    }
}
