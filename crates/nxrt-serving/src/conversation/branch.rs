//! Select or restore a committed turn by public name. The registry owns
//! lease acquisition and Engine checks the complete lineage on its worker.
use super::{Runtime, acquire, lease_owner};
use crate::{SessionVersion, driver::LocalSessionPin};
use anyhow::{Context, Result};

/// A caller's observation, without a lease or retained storage. Pair the
/// public name with the stamp from its own receipt or [super::session_version].
#[derive(Clone, Copy)]
pub struct NamedVersion<'a> {
    pub(crate) id: &'a str,
    pub(crate) version: &'a SessionVersion,
}

/// Only a pinned leaf may have advanced or closed since selection.
pub enum Branch<'a> {
    Live(NamedVersion<'a>),
    Pinned(&'a LocalSessionPin),
}

impl<'a> NamedVersion<'a> {
    /// Pair the observed name and stamp. The worker validates them at use.
    pub fn new(id: &'a str, version: &'a SessionVersion) -> Self {
        Self { id, version }
    }

    /// Release just this observed turn. A stale stamp leaves the current
    /// binding intact and reports [crate::SessionVersionConflict]. After a
    /// lost acknowledgement, inspect the binding before retrying.
    pub async fn close(self, runtime: &Runtime) -> Result<()> {
        let (handle, source) = lease_owner(runtime, self.id)?;
        handle
            .engine
            .close_session_at_version(
                runtime.sessions.clone(),
                self.id.to_owned(),
                source,
                self.version.clone(),
            )
            .await
            .with_context(|| format!("close observed session {:?}", self.id))
    }

    /// Keep this exact cut on its worker without holding the live session
    /// busy. Drop the last clone to release it. A pin cannot survive unload.
    pub async fn pin(self, runtime: &Runtime) -> Result<LocalSessionPin> {
        let (handle, source) = lease_owner(runtime, self.id)?;
        handle
            .engine
            .pin_session_at_version(source, self.version.clone())
            .await
            .with_context(|| format!("pin committed session {:?}", self.id))
    }

    /// Restore the original owner if it still matches this observation.
    /// Returns a fresh revision, even when returning to the same tokens.
    pub async fn restore(self, runtime: &Runtime, pin: &LocalSessionPin) -> Result<SessionVersion> {
        let (handle, owner) = lease_owner(runtime, self.id)?;
        pin.restore_at_version(&handle.engine, owner, self.version.clone())
            .await
            .with_context(|| format!("restore session {:?} from its local pin", self.id))
    }

    /// Publish one descendant into this exact parent. Supply every
    /// intermediate in fork order, excluding the endpoints. All live
    /// participants must be idle on the same worker. Only the destination
    /// advances. Reconcile its version after a lost acknowledgement.
    pub async fn promote(
        self,
        runtime: &Runtime,
        intermediates: &[NamedVersion<'_>],
        selected: Branch<'_>,
    ) -> Result<SessionVersion> {
        let (handle, parent) = lease_owner(runtime, self.id)?;
        // Nonblocking acquisition releases the entire partial path on
        // refusal. The worker owns the guards once the command is queued.
        let path = intermediates
            .iter()
            .map(|step| Ok((acquire(runtime, step.id)?, step.version.clone())))
            .collect::<Result<Vec<_>>>()?;
        let driver = &handle.engine;
        let expected = self.version.clone();
        match selected {
            Branch::Live(child) => {
                let lease = acquire(runtime, child.id)?;
                driver
                    .promote_session_path_at_version(
                        parent,
                        expected,
                        path,
                        lease,
                        child.version.clone(),
                    )
                    .await
            }
            Branch::Pinned(pin) => {
                pin.promote_path_at_version(driver, parent, expected, path)
                    .await
            }
        }
        .with_context(|| format!("promote a local fork into session {:?}", self.id))
    }
}
