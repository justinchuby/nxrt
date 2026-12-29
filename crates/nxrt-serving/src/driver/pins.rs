//! Local pins never move the Engine checkpoint off its owning thread.
//! Only a cloneable identity crosses the command queue.
use std::sync::{
    Weak,
    atomic::{AtomicBool, Ordering},
};
use std::task::{Poll, Wake, Waker};
use std::thread;

use nxrt_engine::{SessionCheckpoint, SessionVersion};
use tokio::sync::OwnedSemaphorePermit;

use super::*;

/// An immutable, worker-local version retained without a live session lease.
/// Clones share the same cut. Closing the source is safe. Unloading its
/// worker releases all cuts, even when a caller still holds a handle.
/// For migration or recovery after worker loss use [SessionRecoveryPoint].
#[derive(Clone, Debug)]
pub struct LocalSessionPin(Arc<PinIdentity>);

#[derive(Debug)]
struct PinIdentity {
    version: SessionVersion,
    binding: ModelSessionPlacement,
    signal: Weak<OwnerSignal>,
}

impl LocalSessionPin {
    pub fn version(&self) -> &SessionVersion {
        &self.0.version
    }

    pub(super) fn binding(&self) -> &ModelSessionPlacement {
        &self.0.binding
    }

    /// Publish an independent named child from the retained version. The
    /// original owner can have advanced or closed. A lost reply may follow
    /// publication, so inspect the child name before retrying.
    pub async fn fork(
        &self,
        driver: &EngineDriver,
        registry: SessionRegistry,
        child_id: String,
    ) -> anyhow::Result<()> {
        driver
            .submit_fork(registry, ForkSource::Pinned(self.clone()), child_id)
            .await
    }

    /// Replace a direct parent at the exact fork point. The source may
    /// already be closed. Publication never recreates a name or emits output.
    pub async fn promote_at_version(
        &self,
        driver: &EngineDriver,
        parent: SessionLeaseGuard,
        expected: SessionVersion,
    ) -> anyhow::Result<SessionVersion> {
        self.apply(driver, parent, expected, PinAction::Promote)
            .await
    }

    /// Restore only the original owner in its original reset epoch.
    pub async fn restore_at_version(
        &self,
        driver: &EngineDriver,
        owner: SessionLeaseGuard,
        expected: SessionVersion,
    ) -> anyhow::Result<SessionVersion> {
        self.apply(driver, owner, expected, PinAction::Restore)
            .await
    }

    async fn apply(
        &self,
        driver: &EngineDriver,
        target: SessionLeaseGuard,
        expected: SessionVersion,
        action: PinAction,
    ) -> anyhow::Result<SessionVersion> {
        driver.validate_leased_version(&target, &expected)?;
        let placement = target.placement();
        let origin = self.binding().placement();
        anyhow::ensure!(
            origin.instance() == placement.instance() && origin.worker == placement.worker,
            "local session pin belongs to another worker or model instance, use the original owner or a portable recovery point"
        );
        let (response, reply) = oneshot::channel();
        driver.session_commands(placement)?
            .send(DriverCommand::ApplyPin {
                target,
                expected,
                pin: self.clone(),
                action,
                response,
            })
            .await
            .map_err(|_| {
                anyhow::anyhow!("worker stopped before accepting the local pin, reload from a portable checkpoint")
            })?;
        reply.await.context("worker stopped during local pin publication, reconcile the destination version before retrying")?
    }
}

pub enum PinAction {
    Restore,
    Promote,
}

impl EngineDriver {
    pub(super) fn validate_leased_version(
        &self,
        lease: &SessionLeaseGuard,
        version: &SessionVersion,
    ) -> anyhow::Result<()> {
        self.validate_session_binding(lease.binding())?;
        let session = lease.placement().engine_session_id;
        if version.session_id() != session {
            return Err(nxrt_engine::SessionVersionConflict { session }.into());
        }
        Ok(())
    }

    /// Pin a committed turn without serializing it. A registry admits up to
    /// max_sessions local pins independently of its live name limit. Each
    /// distinct capture occupies one slot until final release or worker exit.
    pub async fn pin_session_at_version(
        &self,
        source: SessionLeaseGuard,
        expected: SessionVersion,
    ) -> anyhow::Result<LocalSessionPin> {
        self.validate_leased_version(&source, &expected)?;
        let (response, reply) = oneshot::channel();
        self.session_commands(source.placement())?
            .send(DriverCommand::PinSession {
                source,
                expected,
                response,
            })
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "worker stopped before pinning the session, recover from a portable checkpoint"
                )
            })?;
        reply
            .await
            .context("worker stopped during local capture, recover from a portable checkpoint")?
    }
}

// A final drop must wake even an idle owner. Sharing an ordinary command
// permit would deadlock a full queue or keep a stopped worker alive.
struct OwnerSignal {
    thread: thread::Thread,
    released: AtomicBool,
}
impl Wake for OwnerSignal {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }
}

impl Drop for PinIdentity {
    fn drop(&mut self) {
        // Chain concurrent drops before the worker scans weak references.
        // Only the first pending release needs to wake the worker.
        if let Some(signal) = self.signal.upgrade()
            && !signal.released.swap(true, Ordering::AcqRel)
        {
            signal.thread.unpark();
        }
    }
}

struct Entry {
    identity: Weak<PinIdentity>,
    cut: SessionCheckpoint,
    slot: OwnedSemaphorePermit,
}

#[derive(Default)]
pub(super) struct LocalPins {
    retained: Vec<Entry>,
    signal: Option<Arc<OwnerSignal>>,
}

impl LocalPins {
    pub(super) fn capture(
        &mut self,
        engine: &mut Engine,
        source: &SessionLeaseGuard,
        expected: &SessionVersion,
    ) -> anyhow::Result<LocalSessionPin> {
        let placement = source.placement();
        engine.require_session_version(placement.engine_session_id, expected)?;
        self.reap();
        let slot = source.local_pin_capacity().clone().try_acquire_owned().context(
            "registry local pin capacity exhausted, release an existing pin or raise max_sessions",
        )?;
        self.retained
            .try_reserve(1)
            .context("reserve a local checkpoint entry, release older pins before retrying")?;
        let cut = engine.checkpoint_session_at_version(expected)?;
        let signal = self.signal.get_or_insert_with(|| {
            Arc::new(OwnerSignal {
                thread: thread::current(),
                released: AtomicBool::new(false),
            })
        });
        let identity = Arc::new(PinIdentity {
            binding: source.binding().clone(),
            version: cut.version(),
            signal: Arc::downgrade(signal),
        });
        self.retained.push(Entry {
            identity: Arc::downgrade(&identity),
            cut,
            slot,
        });
        Ok(LocalSessionPin(identity))
    }

    pub(super) fn checkpoint(
        &self,
        pin: &LocalSessionPin,
        capacity: &Arc<Semaphore>,
    ) -> anyhow::Result<&SessionCheckpoint> {
        let key = Arc::downgrade(&pin.0);
        let entry = self.retained.iter().find(|entry| entry.identity.ptr_eq(&key))
            .context("local checkpoint unavailable, use the original worker or restore a portable checkpoint")?;
        anyhow::ensure!(
            Arc::ptr_eq(entry.slot.semaphore(), capacity),
            "local pin belongs to another session registry, use a lease from the registry that issued it"
        );
        Ok(&entry.cut)
    }

    pub(super) fn reap(&mut self) -> bool {
        if let Some(signal) = &self.signal
            && signal.released.load(Ordering::Acquire)
            && signal.released.swap(false, Ordering::AcqRel)
        {
            self.retained
                .retain(|entry| entry.identity.strong_count() != 0);
            if self.retained.is_empty() {
                self.signal = None;
            }
            return true;
        }
        false
    }

    /// Sleep on either a command or final handle release. A drop between
    /// checking the flag and parking leaves an unpark token for this thread.
    pub(super) fn recv(
        &mut self,
        rx: &mut mpsc::Receiver<DriverCommand>,
        mut refresh: impl FnMut(),
    ) -> Option<DriverCommand> {
        loop {
            if self.reap() {
                refresh();
            }
            if self.retained.is_empty() {
                return rx.blocking_recv();
            }
            let signal = self.signal.as_ref().expect("a retained pin has an owner");
            let waker = Waker::from(signal.clone());
            if let Poll::Ready(command) = rx.poll_recv(&mut std::task::Context::from_waker(&waker))
            {
                self.reap();
                return command;
            }
            if !signal.released.load(Ordering::Acquire) {
                thread::park();
            }
        }
    }
}
