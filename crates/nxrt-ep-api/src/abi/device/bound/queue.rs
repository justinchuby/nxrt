//! One-shot notification owners for transitions in a certified sequence.
//! Same-stream submissions leave the edge list empty.
use super::*;
use crate::abi::host::check_status;

// The compiled calls and their streams are immutable for the lifetime of
// the fixed plan. Only the notifications are consumed by each submission.
pub(super) struct FixedQueues {
    transitions: Box<[Transition]>,
    edges: Vec<QueueEdge>,
}

#[derive(Clone, Copy)]
struct Transition {
    before: usize,
    first_use: bool,
}

impl FixedQueues {
    pub(super) fn retain(initial: Vec<QueueEdge>) -> Option<Box<Self>> {
        if initial.is_empty() {
            return None;
        }
        let transitions = initial
            .iter()
            .map(|edge| Transition {
                before: edge.before,
                first_use: edge.first_use,
            })
            .collect();
        Some(Box::new(Self {
            transitions,
            edges: initial,
        }))
    }

    pub(super) fn prepare(&mut self, calls: &[BoundCall]) -> Result<Vec<QueueEdge>> {
        // First admission supplied the notifications. Subsequent runs
        // reuse just their storage and renew all edges before launch.
        if self.edges.is_empty() {
            for &Transition { before, first_use } in &self.transitions {
                match QueueEdge::create(
                    before,
                    calls[before - 1].stream(),
                    calls[before].stream(),
                    first_use,
                ) {
                    Ok(edge) => self.edges.push(edge),
                    Err(error) => {
                        self.edges.clear();
                        return Err(error);
                    }
                }
            }
        }
        Ok(std::mem::take(&mut self.edges))
    }

    pub(super) fn recycle(&mut self, edges: Vec<QueueEdge>) {
        debug_assert!(edges.is_empty());
        self.edges = edges;
    }
}

#[cfg(test)]
impl FixedDeviceSequence {
    pub(in crate::abi::device) fn notification_storage(&self) -> *const () {
        let edges = &self.queues.as_ref().unwrap().edges;
        assert!(edges.capacity() >= 2);
        edges.as_ptr().cast()
    }
}

pub(super) struct QueueEdge {
    pub(super) before: usize,
    producer: Rc<InvocationStream>,
    consumer: Rc<InvocationStream>,
    notification: ptr::NonNull<ort::OrtSyncNotificationImpl>,
    release: unsafe extern "C" fn(*mut ort::OrtSyncNotificationImpl),
    first_use: bool,
    wait_attempted: bool,
}

impl Drop for QueueEdge {
    fn drop(&mut self) {
        // SAFETY: both streams and the issuing image are still live. A
        // missing fence quarantines this owner along with both calls.
        unsafe { (self.release)(self.notification.as_ptr()) };
    }
}

impl QueueEdge {
    pub(super) fn prepare(
        before: usize,
        (from, src): (&BoundCall, usize),
        (to, dst): (&BoundCall, usize),
        first_use: bool,
    ) -> Result<Self> {
        let producer = from.stream();
        let consumer = to.stream();
        let runtime = &producer.runtime;
        let decline = || {
            kernel_error(format!(
                "Device sequence call {before} requires a certified queue transition; prepare the calls on one stream or fence them separately"
            ))
        };
        let query = runtime
            .lib
            .extensions()
            .device_queue_edge
            .ok_or_else(decline)?;
        // SAFETY: admission checked both calls against this exact runtime
        // and their respective non-null native streams.
        if src == dst
            || unsafe { query(from.state.shared.info, src, to.state.shared.info, dst) } != 1
        {
            return Err(decline());
        }
        Self::create(before, producer, consumer, first_use)
    }

    fn create(
        before: usize,
        producer: &Rc<InvocationStream>,
        consumer: &Rc<InvocationStream>,
        first_use: bool,
    ) -> Result<Self> {
        // SAFETY: the producer owns a validated plugin stream vtable.
        let create = unsafe { (*producer.raw).CreateNotification }.ok_or_else(|| kernel_error(format!(
            "Device sequence call {before} needs CreateNotification on its producer; use a single stream"
        )))?;
        let mut raw = ptr::null_mut();
        let status = unsafe { create(producer.raw, &mut raw) };
        // Adopt even a partially returned owner before propagating a status.
        let owner = ptr::NonNull::new(raw).and_then(|notification| {
            let release = unsafe { (*raw).Release }?;
            Some(Self {
                before,
                producer: producer.clone(),
                consumer: consumer.clone(),
                notification,
                release,
                first_use,
                wait_attempted: false,
            })
        });
        check_status(&producer.runtime.path, "CreateNotification", status)?;
        let owner = owner.ok_or_else(|| kernel_error(format!(
            "CreateNotification before Device call {before} returned no releasable notification; use a complete stream implementation"
        )))?;
        let table = unsafe { owner.notification.as_ref() };
        if !(23..=ort::ORT_API_VERSION).contains(&table.ort_version_supported)
            || table.Activate.is_none()
            || table.WaitOnDevice.is_none()
        {
            return Err(kernel_error(format!(
                "Device call {before} needs a compatible notification with Activate and WaitOnDevice; use one stream or a complete notification implementation"
            )));
        }
        Ok(owner)
    }

    pub(super) fn enqueue(&mut self) -> Result<()> {
        let raw = self.notification.as_ptr();
        // SAFETY: admission validated both slots. The consumer stream is
        // exposed exactly as in KernelContext_GetSyncStream.
        let activate = unsafe { (*raw).Activate }.expect("checked Activate");
        let wait = unsafe { (*raw).WaitOnDevice }.expect("checked WaitOnDevice");
        let check = |operation, status| {
            check_status(&self.producer.runtime.path, operation, status).map_err(|error| {
                kernel_error(format!(
                    "queue dependency before Device call {} failed: {error}",
                    self.before
                ))
            })
        };
        check("Activate", unsafe { activate(raw) })?;
        // A failed WaitOnDevice may already have queued work.
        self.wait_attempted = true;
        check("WaitOnDevice", unsafe {
            wait(raw, self.consumer.raw.cast())
        })
    }

    pub(super) fn needs_fence(&self) -> bool {
        self.first_use && self.wait_attempted
    }
}
