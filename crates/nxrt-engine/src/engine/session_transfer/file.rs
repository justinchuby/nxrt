//! The destination selects the codec. Bytes never select a session or grant access.
use super::{
    Engine, SessionId, SessionRevision, SessionStateFileSummary, SessionVersion, require_scope,
};
use crate::{NativeStateFileLimits, PrefixCacheScope, WorkflowStateFileLimits};
use std::io::{Read, Write};

/// Host policy for a portable file. Only the active codec's limits apply.
/// Bind the scope to the saved record in trusted storage. The file itself
/// contains no scope authority. Use `None` for unscoped sessions and workflows.
#[derive(Clone, Copy, Debug, Default)]
pub struct SessionFileOptions {
    pub prefix_scope: Option<PrefixCacheScope>,
    pub native: NativeStateFileLimits,
    pub workflow: WorkflowStateFileLimits,
}

#[derive(Clone, Copy)]
pub(super) enum PortableFile {
    Native {
        limits: NativeStateFileLimits,
        scope: Option<PrefixCacheScope>,
    },
    Workflow(WorkflowStateFileLimits),
}

impl PortableFile {
    fn for_version(
        engine: &Engine,
        version: &SessionVersion,
        options: SessionFileOptions,
    ) -> anyhow::Result<Self> {
        engine.require_session_version(version.session_id(), version)?;
        let file = match version {
            SessionVersion::Native(_) => Self::Native {
                limits: options.native,
                scope: options.prefix_scope,
            },
            SessionVersion::Workflow(_) => {
                anyhow::ensure!(
                    options.prefix_scope.is_none(),
                    "workflow sessions have no decoder prefix scope, omit prefix_scope"
                );
                Self::Workflow(options.workflow)
            }
        };
        file.check_destination(engine, version)?;
        Ok(file)
    }

    pub(super) fn check_destination(
        self,
        engine: &Engine,
        target: &SessionVersion,
    ) -> anyhow::Result<()> {
        match (self, target) {
            (Self::Native { scope, .. }, SessionVersion::Native(_)) => {
                require_scope(engine, target.session_id(), scope)
            }
            (Self::Workflow(_), SessionVersion::Workflow(_)) => Ok(()),
            _ => anyhow::bail!("session checkpoint and destination use different execution paths"),
        }
    }

    pub(super) fn write<W: Write>(
        self,
        engine: &mut Engine,
        id: SessionId,
        writer: impl FnOnce(u64) -> anyhow::Result<W>,
    ) -> anyhow::Result<(W, SessionRevision)> {
        let writer = match self {
            Self::Native { limits, .. } => engine.encode_native_session(id, writer, limits)?.1,
            Self::Workflow(limits) => engine.encode_workflow_session(id, writer, limits)?.1,
        };
        Ok((writer, engine.observe_session_revision(id)?))
    }

    pub(super) fn restore(
        self,
        engine: &mut Engine,
        id: SessionId,
        reader: &mut impl Read,
    ) -> anyhow::Result<SessionStateFileSummary> {
        match self {
            Self::Workflow(limits) => engine.restore_workflow_session_state(id, reader, limits),
            Self::Native { limits, .. } => {
                let restored = engine.restore_native_session_state(id, reader, limits)?;
                Ok(SessionStateFileSummary {
                    logical_tokens: restored.logical_tokens,
                    materialized_tokens: Some(restored.materialized_tokens),
                    bytes: restored.bytes,
                })
            }
        }
    }
}

impl Engine {
    /// Stage the exact session version associated with a completed result.
    /// The writer factory receives the encoded byte count after version, scope
    /// and size checks. Refuse storage by returning an error. Keep the bytes
    /// private until success, then finalize the writer and publish the result
    /// and file together under the host's lease. The revision is local only.
    pub fn write_session_checkpoint_at_version<W: Write>(
        &mut self,
        expected: &SessionVersion,
        writer: impl FnOnce(u64) -> anyhow::Result<W>,
        options: SessionFileOptions,
    ) -> anyhow::Result<(W, SessionRevision)> {
        let file = PortableFile::for_version(self, expected, options)?;
        file.write(self, expected.session_id(), writer)
    }

    /// Replace exactly the observed destination with a trusted checkpoint.
    /// Version and scope conflicts leave the reader untouched. Supply the
    /// complete file through EOF, then obtain a fresh [Engine::session_version].
    /// The host must validate the saved request identity and scope before use.
    pub fn restore_session_checkpoint_at_version(
        &mut self,
        target: &SessionVersion,
        reader: &mut impl Read,
        options: SessionFileOptions,
    ) -> anyhow::Result<SessionStateFileSummary> {
        let file = PortableFile::for_version(self, target, options)?;
        file.restore(self, target.session_id(), reader)
    }
}
