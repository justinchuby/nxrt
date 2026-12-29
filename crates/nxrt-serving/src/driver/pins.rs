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
    ) -> anyhow::Result<SessionPublication> {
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
        self.promote_path_at_version(driver, parent, expected, Vec::new())
            .await
    }

    /// Select this saved descendant into one destination. List each
    /// intermediate lease and observed version in fork order. Only the
    /// pinned leaf may have advanced or closed. Keep this pin for retry
    /// after staging refusal. Reconcile the destination after a lost reply.
    pub async fn promote_path_at_version(
        &self,
        driver: &EngineDriver,
        parent: SessionLeaseGuard,
        expected: SessionVersion,
        intermediates: Vec<(SessionLeaseGuard, SessionVersion)>,
    ) -> anyhow::Result<SessionVersion> {
        let path = driver.lease_path(&parent, intermediates)?;
        self.apply(driver, parent, expected, PinAction::Promote(path))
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
    Promote(LeasedPath),
}

/// Only validated pairs become a path. Keep their guards with the exact
/// slice used by Engine until the worker publishes its completion.
pub struct LeasedPath {
    _leases: Vec<SessionLeaseGuard>,
    versions: Vec<SessionVersion>,
}

impl LeasedPath {
    pub(super) fn versions(&self) -> &[SessionVersion] {
        &self.versions
    }
}

/// Only a weak request enters the queue. Dropping a waiting future releases
/// its pin handles immediately. The owner acquires live leases at dispatch.
pub struct RetentionQuery {
    registry: SessionRegistry,
    live: Vec<(String, ModelSessionPlacement)>,
    saved: Vec<LocalSessionPin>,
    scope: SlotScope<String>,
}

impl RetentionQuery {
    pub(super) fn run(
        &self,
        engine: &Engine,
        pins: &LocalPins,
    ) -> anyhow::Result<StateStorageRetention> {
        use nxrt_engine::managed::WorkflowSlotPin;
        let mut leases = Vec::with_capacity(self.live.len());
        for (id, binding) in &self.live {
            // Check placement again under the registry lock. Never read a
            // replacement session or wait for an active turn on this worker.
            leases.push(self.registry.acquire(binding.clone(), id)?);
        }
        let names: Vec<_> = leases
            .iter()
            .map(|lease| lease.placement().engine_session_id.to_string())
            .collect();
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        let saved = self
            .saved
            .iter()
            .map(|pin| {
                pins.checkpoint(pin, self.registry.local_pin_capacity())
                    .map(WorkflowSlotPin::Session)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        engine.workflow_slot_retention(&names, &saved, self.scope.as_borrowed())
    }
}

impl EngineDriver {
    pub(super) fn validate_path_member(
        &self,
        destination: &SessionLeaseGuard,
        lease: &SessionLeaseGuard,
        version: &SessionVersion,
    ) -> anyhow::Result<()> {
        self.validate_leased_version(lease, version)?;
        anyhow::ensure!(
            destination.shares_registry(lease),
            "session {} belongs to another registry, acquire the entire path from the destination registry",
            version.session_id()
        );
        anyhow::ensure!(
            destination.placement().worker == lease.placement().worker,
            "session promotion requires all sessions on the same worker, select a local fork path"
        );
        Ok(())
    }

    pub(super) fn lease_path(
        &self,
        destination: &SessionLeaseGuard,
        intermediates: Vec<(SessionLeaseGuard, SessionVersion)>,
    ) -> anyhow::Result<LeasedPath> {
        for (lease, version) in &intermediates {
            self.validate_path_member(destination, lease, version)?;
        }
        let (leases, versions) = intermediates.into_iter().unzip();
        Ok(LeasedPath {
            _leases: leases,
            versions,
        })
    }

    /// Compare live managed slots with the union including local pins on one
    /// worker. Supply each client ID and each capture once. Either list may
    /// be empty. Pins remain measurable after the original name closes.
    ///
    /// Measures the committed turns at dispatch. A moved or leased live
    /// session fails the query. No lease or admission budget is reserved
    /// while queued. Additional backing need not be freed on final drop.
    pub async fn workflow_slot_retention(
        &self,
        registry: &SessionRegistry,
        live: &[&str],
        saved: &[LocalSessionPin],
        scope: SlotScope<String>,
    ) -> anyhow::Result<StateStorageRetention> {
        let limit = registry.max_sessions();
        anyhow::ensure!(
            live.len() <= limit && saved.len() <= limit,
            "slot query exceeds registry capacity {limit}, supply each live session and each local pin once"
        );
        let mut selected = Vec::with_capacity(live.len());
        let mut seen = std::collections::HashSet::new();
        for &id in live {
            anyhow::ensure!(
                seen.insert(id),
                "duplicate live session, supply each client ID once"
            );
            let binding = registry.inspect_placement(id)?.context(
                "session is no longer registered, remove closed names and supply any retained local pins")?;
            selected.push((id.to_owned(), binding));
        }
        let mut bindings = selected
            .iter()
            .map(|(_, binding)| binding)
            .chain(saved.iter().map(LocalSessionPin::binding));
        let first = bindings
            .next()
            .context("supply at least one live session or local pin to measure slot storage")?;
        self.validate_session_binding(first)?;
        let worker = first.placement().worker;
        for binding in bindings {
            self.validate_session_binding(binding)?;
            anyhow::ensure!(
                binding.placement().worker == worker,
                "slot storage spans multiple workers, query each owner separately"
            );
        }
        let query = Arc::new(RetentionQuery {
            registry: registry.clone(),
            live: selected,
            saved: saved.to_vec(),
            scope,
        });
        let (response, reply) = oneshot::channel();
        self.workers
            .sender_for(worker)?
            .send(DriverCommand::MeasureSlotRetention {
                query: Arc::downgrade(&query),
                response,
            })
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "worker stopped before measuring slot storage, inspect the current placement"
                )
            })?;
        reply.await.context("worker stopped during slot measurement, check placement and recapture any lost local pins")?
    }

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
    // A weak identity keeps its address unique until this entry is removed.
    // One lookup per requested pin, even for a whole registry of saved turns.
    retained: std::collections::HashMap<*const PinIdentity, Entry>,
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
        self.retained.insert(
            Arc::as_ptr(&identity),
            Entry {
                identity: Arc::downgrade(&identity),
                cut,
                slot,
            },
        );
        Ok(LocalSessionPin(identity))
    }

    pub(super) fn checkpoint(
        &self,
        pin: &LocalSessionPin,
        capacity: &Arc<Semaphore>,
    ) -> anyhow::Result<&SessionCheckpoint> {
        let entry = self.retained.get(&Arc::as_ptr(&pin.0))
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
                .retain(|_, entry| entry.identity.strong_count() != 0);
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
