use super::*;
use crate::DeviceGraphExecutable;
mod feedback;
mod queue;
pub use feedback::{FixedDeviceFeedback, FixedFeedbackRun};
use queue::{FixedQueues, QueueEdge};

/// Caller-owned stream and allocator from one exact compiled Device runtime.
/// This object and its allocations stay on the creating thread.
pub struct PluginDeviceStream {
    stream: Rc<InvocationStream>,
    allocator: Rc<DeviceAllocator>,
    transfers: Rc<SyncTransfers>,
}

/// Completed, exclusive ports for one execution lane. A size miss retires
/// incompatible idle ports rather than accumulating one pool per geometry.
#[derive(Default)]
pub struct PluginDevicePorts {
    idle: Vec<PluginDeviceAllocation>,
    readbacks: Vec<PluginHostReadback>,
    inline: Option<Rc<InlineResources>>,
}

/// A completed, uniquely owned download. Only immutable access is available
/// while a consumer holds it. Reclaiming the port consumes this owner.
pub struct PluginHostReadback(crate::host_output::HostAllocation);

impl PluginHostReadback {
    pub(super) fn completed(value: HostOrtValue) -> Self {
        let HostOrtValueStorage::Output(storage) = value.storage else {
            unreachable!("owned Host port")
        };
        Self(storage)
    }

    /// Provider responsible for releasing this exact allocation.
    pub fn provider(&self) -> &Arc<dyn crate::ExecutionProvider> {
        self.0.provider()
    }

    /// Move the initialized backing and its release authority together.
    /// The caller must return the buffer to this provider after its last use.
    pub fn into_parts(self) -> (Arc<dyn crate::ExecutionProvider>, crate::DeviceBuffer) {
        (self.provider().clone(), self.0.into_buffer())
    }

    pub fn buffer(&self) -> &crate::DeviceBuffer {
        self.0.buffer()
    }
}

impl std::ops::Deref for PluginHostReadback {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.0.as_ref()
    }
}

impl std::fmt::Debug for PluginHostReadback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginHostReadback")
            .field("bytes", &self.len())
            .finish_non_exhaustive()
    }
}

struct InlineResources {
    allocator: Rc<DeviceAllocator>,
    transfers: SyncTransfers,
}

impl PluginDevicePorts {
    /// Return one exact-sized loan. The binding site checks allocator identity.
    pub fn take(&mut self, bytes: usize) -> Option<PluginDeviceAllocation> {
        if let Some(index) = self.idle.iter().rposition(|p| p.byte_len() == bytes) {
            return Some(self.idle.swap_remove(index));
        }
        self.idle.clear();
        None
    }

    /// Retain only a tensor whose last reader has retired.
    pub fn reclaim(&mut self, tensor: PluginDeviceTensor) {
        if let Ok(port) = tensor.try_into_allocation() {
            self.idle.push(port);
        }
    }

    /// Return a private Host mirror after its final synchronous consumer.
    pub fn reclaim_readback(&mut self, port: PluginHostReadback) {
        self.readbacks.push(port);
    }

    fn take_readback(
        &mut self,
        owner: &Arc<dyn crate::ExecutionProvider>,
        len: usize,
    ) -> Result<crate::host_output::HostAllocation> {
        if let Some(index) = self
            .readbacks
            .iter()
            .rposition(|p| p.buffer().len() == len && Arc::ptr_eq(p.0.provider(), owner))
        {
            return Ok(self.readbacks.swap_remove(index).0);
        }
        // As with Device ports, a miss retires incompatible capacities.
        for old in self.readbacks.drain(..) {
            old.0.release()?;
        }
        crate::host_output::HostAllocation::new(owner, len)
    }

    pub(in crate::abi) fn submit_inline<'a>(
        &mut self,
        shared: &Arc<PluginKernelShared>,
        contract: &Partition,
        inputs: Vec<PluginDeviceInput<'_>>,
        public: &HostProvider,
        private: impl Fn(usize) -> Option<&'a HostProvider>,
    ) -> Result<Vec<PluginHostReadback>> {
        let prepare = |ports: &mut Self| {
            contract
                .outputs
                .iter()
                .enumerate()
                .map(|(slot, spec)| {
                    let Some(owner) = private(slot) else {
                        return public.prepare_readback(spec, &shared.host_provider);
                    };
                    spec.value(HostOrtValueStorage::Output(
                        ports.take_readback(owner, spec.len)?,
                    ))
                })
                .collect::<Result<_>>()
        };
        let values = run_inline(shared, contract, inputs, prepare, self, |_| Ok(()))?;
        Ok(values
            .into_iter()
            .map(PluginHostReadback::completed)
            .collect())
    }

    /// Release all idle ports before changing the lane's binding policy.
    pub fn clear(&mut self) {
        self.idle.clear();
        self.readbacks.clear();
        self.inline = None;
    }

    /// Number of idle Device allocations available for subsequent runs.
    pub fn len(&self) -> usize {
        self.idle.len()
    }

    /// Whether this lane holds no idle Device allocations.
    pub fn is_empty(&self) -> bool {
        self.idle.is_empty()
    }
}

/// Exclusive, uninitialized Device backing. Preparing a dispatch consumes
/// the allocation; it cannot alias a published read-only resident tensor.
pub struct PluginDeviceAllocation(pub(super) DeviceBuffer);

impl PluginDeviceAllocation {
    /// Byte capacity available to a compiled Device port or scratch request.
    pub fn byte_len(&self) -> usize {
        self.0.len
    }
}

impl PluginDeviceTensor {
    /// Payload size of this completed allocation, excluding allocator overhead.
    pub fn byte_len(&self) -> usize {
        self.0.byte_len()
    }

    /// Recover exclusive writable backing from a completed tensor. If a
    /// prepared or submitted reader still retains the tensor, return it
    /// unchanged so the caller can finish or release that reader first.
    #[allow(
        clippy::result_large_err,
        reason = "Return the existing tensor directly on a loan conflict, without allocating an error box"
    )]
    pub fn try_into_allocation(self) -> std::result::Result<PluginDeviceAllocation, Self> {
        let HostOrtValue { tensor, storage } = self.0;
        let HostOrtValueStorage::Resident(buffer) = storage else {
            unreachable!("completed tensor has a resident owner");
        };
        Rc::try_unwrap(buffer)
            .map(PluginDeviceAllocation)
            .map_err(|buffer| {
                Self(HostOrtValue {
                    tensor,
                    storage: HostOrtValueStorage::Resident(buffer),
                })
            })
    }
}

/// One Compute call with its state and all ports prepared on the caller's
/// stream. No Device allocation or transfer is done by the host at enqueue.
pub struct PreparedDeviceDispatch {
    call: Option<BoundCall>,
}

/// One input to a prebound Device dispatch sequence.
#[derive(Clone, Copy)]
pub enum DeviceDispatchInput<'a> {
    Resident(&'a PluginDeviceTensor),
    /// An output of a strictly earlier call in the same submission.
    EarlierOutput {
        call: usize,
        output: usize,
    },
}

struct ForwardedInput {
    input: usize,
    call: usize,
    output: usize,
    spec: TensorSpec,
}

struct BoundCall {
    state: State,
    context: HostKernelContext<'static>,
    forwarded: Vec<ForwardedInput>,
}

impl BoundCall {
    fn stream(&self) -> &Rc<InvocationStream> {
        self.context
            .stream
            .as_ref()
            .expect("prebound Device stream")
    }

    fn compute(&mut self) -> Result<()> {
        self.compute_outputs().map(|_| ())
    }

    fn compute_outputs(&mut self) -> Result<&[HostOrtValue]> {
        self.state.compute(&mut self.context)?;
        if let Some(scratch) = self.context.device_scratch() {
            scratch.borrow().require_complete()?;
        }
        self.context.acquired_device_outputs()
    }

    fn record_completion(&self) {
        self.state
            .shared
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn publish(self) -> CompletedDeviceDispatch {
        self.record_completion();
        let Self {
            state, mut context, ..
        } = self;
        drop(state);
        let scratch = context.take_device_scratch();
        let scratch = match scratch.backing {
            ScratchBacking::Borrowed(loans) => loans.loans,
            ScratchBacking::Dynamic(mut dynamic) => {
                // A shorter request list retires the unclaimed suffix at the fence.
                dynamic.loans.truncate(dynamic.next);
                dynamic.loans
            }
            ScratchBacking::Replay(_) => unreachable!("bound dispatch cannot own replay slots"),
        };
        let outputs = context
            .take_device_outputs()
            .into_iter()
            .map(resident_output)
            .collect();
        CompletedDeviceDispatch { outputs, scratch }
    }
}

/// A submitted dispatch whose buffers must remain live until the explicit
/// completion fence. Dropping it without fencing quarantines the runtime.
#[must_use = "finish the submitted Device dispatch before releasing its buffers"]
pub struct PendingDeviceDispatch {
    pending: PendingCalls<[BoundCall; 1]>,
}

struct PendingCalls<C: AsRef<[BoundCall]>> {
    submitted: Option<(C, Result<()>)>,
    edges: Vec<QueueEdge>,
}

struct AdmittedCalls<'a, C = Vec<BoundCall>> {
    calls: C,
    edges: Vec<QueueEdge>,
    reservation: DispatchReservation<'a>,
}

impl<C: AsRef<[BoundCall]> + AsMut<[BoundCall]>> AdmittedCalls<'_, C> {
    fn submit(self) -> PendingCalls<C> {
        PendingCalls::submit(self.calls, self.reservation, self.edges)
    }
}

/// A budgeted invocation on the caller's Device stream. It may
/// allocate scratch and waits for completion; do not run it during capture.
pub struct PreparedBudgetedDispatch(PreparedDeviceDispatch);

/// Completed resident outputs and exclusive scratch allocations in callback
/// request order. No allocation can be reused before the stream is fenced.
pub struct CompletedDeviceDispatch {
    pub outputs: Vec<PluginDeviceTensor>,
    pub scratch: Vec<PluginDeviceAllocation>,
}

/// One-shot recording intent for fixed bindings. The owner chooses when to
/// arm an attempt and may retain its history when rebuilding the bindings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FixedRecording {
    Unrequested,
    Initial,
    Recapture,
    Attempted,
}

impl FixedRecording {
    pub fn pending(self) -> bool {
        matches!(self, Self::Initial | Self::Recapture)
    }
}

/// A certified sequence with fixed, caller-owned Device bindings. Its
/// outputs remain private because subsequent runs overwrite them in place.
/// Readback returns an owned Host snapshot after a successful fence.
pub struct FixedDeviceSequence {
    queues: Option<Box<FixedQueues>>,
    fixed: Option<FixedCalls>,
    stream: PluginDeviceStream,
}

// Only the sequence may lend this address for writing. The mutable borrow
// prevents a replay or a new reader until the refill completes or is dropped.
struct RefillTarget<'a> {
    sequence: &'a mut FixedDeviceSequence,
    index: usize,
    destination: HostOrtValue,
    alignment: usize,
}

/// A completed readback for one exclusive, fixed-address feed. Neither
/// runtime has a stream transaction outstanding on behalf of this refill.
#[must_use = "finish the refill or drop it to keep the old input"]
pub struct StagedDeviceRefill<'a> {
    target: RefillTarget<'a>,
    staging: HostStaging,
}

impl StagedDeviceRefill<'_> {
    /// Upload synchronously without rebinding the input or recapturing.
    pub fn finish(self) -> Result<()> {
        self.target.upload(|_, _| Ok(self.staging))
    }
}

// Move the entire binding set into the pending submission. A missing fence
// retains the executable and every recorded address together. Drop the
// executable before the calls on retirement.
struct FixedCalls {
    executable: Option<FixedGraphExecutable>,
    calls: Vec<BoundCall>,
    completed: bool,
}

impl AsRef<[BoundCall]> for FixedCalls {
    fn as_ref(&self) -> &[BoundCall] {
        &self.calls
    }
}

struct FixedGraphExecutable {
    raw: std::ptr::NonNull<c_void>,
    api: super::super::extensions::NxrtBoundDeviceGraphApiV1,
    runtime: Arc<PluginRuntime>,
}

// V1 has no external revocation. Only FixedCalls can lend this private
// handle for launch while the pending receipt owns its recorded addresses.
impl DeviceGraphExecutable for FixedGraphExecutable {
    fn is_live(&self) -> bool {
        true
    }

    fn segment_count(&self) -> usize {
        1
    }

    fn replay_segment(&self, index: usize) -> Result<()> {
        if index != 0 {
            return Err(kernel_error(format!(
                "fixed Device graph has no segment {index}. Replay its single segment at index 0"
            )));
        }
        let replay = self.api.replay.expect("validated bound Device graph API");
        // SAFETY: the receipt keeps the executable and its fixed bindings
        // on the recording thread until the original stream is fenced.
        let status = unsafe { replay(self.raw.as_ptr()) };
        check_compute_status(&self.runtime.path, index, status)
    }
}

impl Drop for FixedGraphExecutable {
    fn drop(&mut self) {
        let release = self.api.release.expect("validated bound Device graph API");
        // SAFETY: this is the unique handle; the exact factory is pinned.
        unsafe { release(self.raw.as_ptr()) };
    }
}

struct CaptureCalls<'a> {
    calls: &'a mut [BoundCall],
    invoked: bool,
    error: Option<EpError>,
}

unsafe extern "C" fn record_fixed_calls(raw: *mut c_void) -> u8 {
    // SAFETY: the backend invokes this synchronously with the host's live context.
    let capture = unsafe { &mut *raw.cast::<CaptureCalls<'_>>() };
    if std::mem::replace(&mut capture.invoked, true) {
        capture.error = Some(kernel_error(
            "backend invoked the Device recording callback twice",
        ));
        return 0;
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        capture.calls.iter_mut().try_for_each(|call| {
            call.context.reset_bound_device_outputs();
            call.compute()
        })
    }));
    capture.error = match result {
        Ok(result) => result.err(),
        Err(_) => Some(kernel_error("host Device recording callback panicked")),
    };
    u8::from(capture.error.is_none())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SequenceAdmission {
    CallerCertified,
    PluginCertified,
    Fixed,
}

pub(in crate::abi) enum DispatchWorkspace<'a> {
    Loans(&'a mut Vec<PluginDeviceAllocation>),
    Budgeted {
        loans: &'a mut Vec<PluginDeviceAllocation>,
        byte_limit: usize,
    },
}

pub(super) struct DynamicScratch {
    next: usize,
    allocator: Rc<DeviceAllocator>,
    loans: Vec<PluginDeviceAllocation>,
    limit: usize,
    remaining: usize,
    pub(super) refusal: Option<String>,
}

impl DynamicScratch {
    pub(super) fn new(
        allocator: Rc<DeviceAllocator>,
        loans: Vec<PluginDeviceAllocation>,
        limit: usize,
    ) -> Self {
        Self {
            allocator,
            loans,
            next: 0,
            limit,
            remaining: limit,
            refusal: None,
        }
    }

    pub(super) fn note_refusal(&mut self, error: &EpError) {
        if self.refusal.is_none() {
            self.refusal = Some(error.to_string());
        }
    }

    pub(super) fn allocate(
        &mut self,
        info: *const ort::OrtMemoryInfo,
        bytes: usize,
        live: &mut HashSet<*mut c_void>,
    ) -> Result<*mut c_void> {
        if let Some(reason) = &self.refusal {
            return Err(kernel_error(format!(
                "Device dynamic scratch has already failed: {reason}"
            )));
        }
        let result = (|| {
            let remaining = self.remaining.checked_sub(bytes.max(1)).ok_or_else(|| {
                kernel_error(format!(
                    "Device dynamic scratch request for {bytes} bytes exceeds the remaining {} bytes of its {}-byte budget; increase the workspace allowance or select another region",
                    self.remaining, self.limit,
                ))
            })?;
            // Only the unissued suffix belongs to a previous, fenced run.
            // Match exact extents so an oversized loan cannot consume budget
            // needed by a later request. A miss never retries Compute.
            if self
                .loans
                .get(self.next)
                .is_none_or(|loan| loan.byte_len() != bytes.max(1))
            {
                for stale in self.loans.drain(self.next..) {
                    live.remove(&stale.0.token);
                }
                self.loans.push(PluginDeviceAllocation(
                    self.allocator.allocate_scratch(info, bytes, live)?,
                ));
            }
            let token = self.loans[self.next].0.token;
            self.next += 1;
            self.remaining = remaining;
            Ok(token)
        })();
        if let Err(error) = &result {
            self.note_refusal(error);
        }
        result
    }
}

pub(super) struct DispatchScratch {
    loans: Vec<PluginDeviceAllocation>,
    next: usize,
    pub(super) refused: bool,
}

impl DispatchScratch {
    pub(super) fn allocate(&mut self, bytes: usize) -> Result<*mut c_void> {
        let loan = self.loans.get(self.next).map(|loan| &loan.0);
        if self.refused || loan.is_none_or(|loan| bytes.max(1) > loan.len) {
            self.refused = true;
            return Err(kernel_error(format!(
                "Device scratch request {} needs {bytes} bytes but has {} bytes of caller backing; bind a whole allocation for each scratch request in order",
                self.next,
                loan.map_or(0, |loan| loan.len),
            )));
        }
        self.next += 1;
        // A whole allocation preserves the registered allocator's alignment
        // even when its memory descriptor does not specify a numeric alignment.
        Ok(loan.expect("checked Device scratch loan").token)
    }
}

pub(super) struct DispatchReservation<'a>(Option<&'a DeviceBoundary>);

impl DeviceBoundary {
    fn is_quarantined(&self) -> Result<bool> {
        Ok(*self.try_transaction()? == DeviceTransaction::Quarantined)
    }

    pub(in crate::abi) fn ensure_not_quarantined(&self) -> Result<()> {
        if self.is_quarantined()? {
            return Err(kernel_error(
                "Device runtime is Quarantined after an unproven fence. Discard the candidate and restore a checkpoint on a healthy runtime",
            ));
        }
        Ok(())
    }

    fn try_transaction(&self) -> Result<std::sync::MutexGuard<'_, DeviceTransaction>> {
        self.transaction.try_lock().map_err(|error| match error {
            std::sync::TryLockError::WouldBlock => kernel_error(
                "Device transaction is changing state; retry after the active submission returns",
            ),
            std::sync::TryLockError::Poisoned(_) => kernel_error(
                "Device transaction lock is poisoned; recreate the runtime before submitting",
            ),
        })
    }
}

impl<'a> DispatchReservation<'a> {
    pub(super) fn acquire(boundary: &'a DeviceBoundary, phase: DeviceTransaction) -> Result<Self> {
        let mut guard = boundary.try_transaction()?;
        match *guard {
            DeviceTransaction::Idle => {
                *guard = phase;
                Ok(Self(Some(boundary)))
            }
            DeviceTransaction::Quarantined => Err(kernel_error(
                "Device runtime is Quarantined because a previous submission has no completion receipt. Restart the process before retrying",
            )),
            DeviceTransaction::Acquiring => Err(kernel_error(
                "Device invocation is reserved by an external producer; retry after its acquisition completes",
            )),
            DeviceTransaction::PreparingDispatch | DeviceTransaction::PendingDispatch => {
                Err(kernel_error(format!(
                    "Device runtime is {:?}; finish the active submission before retrying",
                    *guard,
                )))
            }
        }
    }

    // The reservation remains exclusive during external acquisition. No
    // transaction guard may cross an allocator, producer, Compute or Flush.
    pub(super) fn acquire_external<T>(&mut self, acquire: impl FnOnce() -> T) -> T {
        let boundary = self.0.expect("active Device reservation");
        let set_phase = |phase| {
            *boundary
                .transaction
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = phase;
        };
        set_phase(DeviceTransaction::Acquiring);
        let result = acquire();
        set_phase(DeviceTransaction::PendingDispatch);
        result
    }

    fn leave_pending(mut self) {
        self.0 = None;
    }

    pub(super) fn quarantine(mut self, owners: impl Sized, error: EpError) -> EpError {
        self.quarantine_active(owners, error)
    }

    pub(super) fn quarantine_active(&mut self, owners: impl Sized, error: EpError) -> EpError {
        let boundary = self.0.take().expect("active Device reservation");
        let mut guard = boundary
            .transaction
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        quarantine_submission(&mut guard, owners, error)
    }
}

impl Drop for DispatchReservation<'_> {
    fn drop(&mut self) {
        if let Some(boundary) = self.0 {
            *boundary
                .transaction
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = DeviceTransaction::Idle;
        }
    }
}

impl InvocationStream {
    fn ordered_handle(&self, shared: &PluginKernelShared) -> Option<usize> {
        if !Arc::ptr_eq(&self.runtime, &shared.runtime)
            || !matches!(shared.resident_geometry(), Ok(DeviceGeometry::Static(_)))
        {
            return None;
        }
        let query = shared.runtime.lib.extensions().ordered_device_compute?;
        // SAFETY: stream creation validates GetHandle. Both the stream and
        // compiled info belong to this exact pinned runtime.
        let get = unsafe { (*self.raw).GetHandle }.expect("validated Device stream");
        let handle = unsafe { get(self.raw) }.addr();
        (handle != 0 && unsafe { query(shared.info, handle) } == 1).then_some(handle)
    }
}

impl PluginDeviceStream {
    pub(in crate::abi) fn try_open(shared: &PluginKernelShared) -> Result<Option<Self>> {
        let runtime = &shared.runtime;
        let boundary = runtime.device.as_ref().expect("prepared Device runtime");
        let _reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        let Some(stream) = InvocationStream::create(runtime, boundary)? else {
            return Ok(None);
        };
        let allocator = DeviceAllocator::create(runtime, boundary.info)?;
        Ok(Some(Self {
            stream,
            allocator,
            transfers: Rc::new(SyncTransfers::new(&shared.host_provider)),
        }))
    }

    pub(super) fn upload_resources(
        &self,
        shared: &PluginKernelShared,
    ) -> Result<UploadResources<'_>> {
        if !Arc::ptr_eq(&self.stream.runtime, &shared.runtime) {
            return Err(kernel_error(
                "cannot upload through a stream from a different Device runtime; open the stream on this invocation",
            ));
        }
        Ok(UploadResources {
            transfers: &self.transfers,
            allocator: Some(&self.allocator),
        })
    }

    pub(in crate::abi) fn certifies_ordered_call(&self, shared: &PluginKernelShared) -> bool {
        self.stream.ordered_handle(shared).is_some()
    }

    /// Reserve exact caller-owned output or scratch storage before enqueue.
    pub fn allocate(&self, bytes: usize) -> Result<PluginDeviceAllocation> {
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err(kernel_error(format!(
                "cannot reserve a {bytes}-byte Device loan; supply a nonempty addressable allocation"
            )));
        }
        let boundary = self.stream.runtime.device.as_ref().expect("Device stream");
        let _reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        let spec = TensorSpec {
            dtype: DataType::Uint8,
            shape: vec![bytes],
            len: bytes,
        };
        self.allocator
            .allocate(&spec, boundary.info, &mut HashSet::new())
            .map(PluginDeviceAllocation)
    }

    /// Submit prebound calls in order on this exact stream, then fence once
    /// before publishing any outputs. A forwarded input must match a prior
    /// call's exact output port. Invalid or busy admission leaves every call
    /// intact; after admission this consumes all calls. A Compute failure
    /// stops further submission, but still requires the fence.
    ///
    /// # Safety
    /// Every compiled Compute must order its work on the supplied stream and
    /// permit a later Compute before the stream is flushed, including on an
    /// error path. Reads of forwarded inputs must be ordered after the
    /// producer's writes, not performed synchronously ahead of queued work.
    /// In-flight uses of private backing must remain valid until the fence,
    /// including when calls share a compiled kernel. Ordinary strict Device
    /// admission alone does not certify this.
    pub unsafe fn run_dispatches(
        &self,
        dispatches: &mut [PreparedDeviceDispatch],
    ) -> Result<Vec<CompletedDeviceDispatch>> {
        self.run_dispatches_impl(dispatches, SequenceAdmission::CallerCertified, || {})
    }

    /// Execute an ordered sequence starting on this stream. Each call must
    /// certify its own stream on this runtime. Switching streams additionally
    /// requires a certified device-side notification for each transition.
    /// Rejected admission leaves every call intact.
    /// The pinned plugin is trusted to honor its certificate.
    pub fn run_certified_dispatches(
        &self,
        dispatches: &mut [PreparedDeviceDispatch],
    ) -> Result<Vec<CompletedDeviceDispatch>> {
        self.run_certified_dispatches_during(dispatches, || {})
    }

    /// Run independent Host work on the calling thread between successful
    /// submission and the completion fence. No results or reusable backing
    /// are exposed until all touched streams complete. Partial submission skips
    /// the callback and still fences every enqueued call.
    pub fn run_certified_dispatches_during(
        &self,
        dispatches: &mut [PreparedDeviceDispatch],
        independent: impl FnOnce(),
    ) -> Result<Vec<CompletedDeviceDispatch>> {
        self.run_dispatches_impl(dispatches, SequenceAdmission::PluginCertified, independent)
    }

    /// Admit one ordered call under the same stream and dependency checks
    /// as a longer sequence. Keep both the pending call and its completion
    /// inline. Rejection leaves the prepared call intact.
    pub fn run_certified_dispatch_during(
        &self,
        dispatch: &mut PreparedDeviceDispatch,
        independent: impl FnOnce(),
    ) -> Result<CompletedDeviceDispatch> {
        let admitted = self.admit_into(
            std::slice::from_mut(dispatch),
            SequenceAdmission::PluginCertified,
            |calls| [calls[0].take_admitted()],
        )?;
        let pending = PendingDeviceDispatch {
            pending: admitted.submit(),
        };
        pending.finish_during(independent)
    }

    /// Retain the certified compiled calls, their state, and their fixed
    /// bindings across runs. Certified queue transitions use new notifications
    /// each run and preclude single-stream graph capture.
    /// Calls must have no scratch loans. Preparation
    /// failures leave the calls intact. The sequence cannot expose resident
    /// outputs that would be overwritten by its next run.
    pub fn prepare_fixed_sequence(
        &self,
        dispatches: &mut [PreparedDeviceDispatch],
    ) -> Result<FixedDeviceSequence> {
        let admitted = self.admit_dispatches(dispatches, SequenceAdmission::Fixed)?;
        Ok(self.fixed_sequence(admitted.calls, admitted.edges))
    }

    fn fixed_sequence(&self, calls: Vec<BoundCall>, edges: Vec<QueueEdge>) -> FixedDeviceSequence {
        FixedDeviceSequence {
            queues: FixedQueues::retain(edges),
            fixed: Some(FixedCalls {
                executable: None,
                calls,
                completed: false,
            }),
            stream: Self {
                stream: self.stream.clone(),
                allocator: self.allocator.clone(),
                transfers: self.transfers.clone(),
            },
        }
    }

    fn run_dispatches_impl(
        &self,
        dispatches: &mut [PreparedDeviceDispatch],
        admission: SequenceAdmission,
        independent: impl FnOnce(),
    ) -> Result<Vec<CompletedDeviceDispatch>> {
        let admitted = self.admit_dispatches(dispatches, admission)?;
        admitted
            .submit()
            .during(independent)
            .finish(|calls, _| calls.into_iter().map(BoundCall::publish).collect())
    }

    fn admit_dispatches(
        &self,
        dispatches: &mut [PreparedDeviceDispatch],
        admission: SequenceAdmission,
    ) -> Result<AdmittedCalls<'_>> {
        self.admit_into(dispatches, admission, |calls| {
            calls
                .iter_mut()
                .map(PreparedDeviceDispatch::take_admitted)
                .collect()
        })
    }

    // Validate the entire batch before moving any calls into their pending
    // storage. Single submissions use the same inline array as enqueue().
    fn admit_into<C: AsMut<[BoundCall]>>(
        &self,
        dispatches: &mut [PreparedDeviceDispatch],
        admission: SequenceAdmission,
        take: impl FnOnce(&mut [PreparedDeviceDispatch]) -> C,
    ) -> Result<AdmittedCalls<'_, C>> {
        if dispatches.is_empty() {
            return Err(kernel_error(
                "Device dispatch sequence is empty; provide at least one prepared call",
            ));
        }
        let runtime = &self.stream.runtime;
        let boundary = runtime.device.as_ref().expect("Device stream");
        let phase = if admission == SequenceAdmission::Fixed {
            DeviceTransaction::PreparingDispatch
        } else {
            DeviceTransaction::PendingDispatch
        };
        let reservation = DispatchReservation::acquire(boundary, phase)?;
        let mut edges = Vec::new();
        let mut previous = None;
        let mut seen = None;
        let mut forwarding = Vec::new();
        for (index, dispatch) in dispatches.iter().enumerate() {
            let call = dispatch.call.as_ref().ok_or_else(|| {
                kernel_error(format!(
                    "Device dispatch sequence call {index} was already enqueued; prepare a new call before submitting the sequence"
                ))
            })?;
            let stream = call.stream();
            if !Rc::ptr_eq(stream, &self.stream)
                && (index == 0
                    || admission == SequenceAdmission::CallerCertified
                    || !Arc::ptr_eq(&stream.runtime, runtime))
            {
                return Err(kernel_error(format!(
                    "Device dispatch sequence call {index} uses a different stream; start on the issuing stream and use one runtime with certified queue transitions"
                )));
            }
            if admission != SequenceAdmission::CallerCertified {
                let handle = stream.ordered_handle(&call.state.shared).ok_or_else(|| kernel_error(format!(
                    "Device dispatch sequence call {index} does not certify ordered execution on this stream; fence the call separately or use a certified compiled region"
                )))?;
                let current = (call, handle);
                if let Some(prior) = previous.replace(current)
                    && !Rc::ptr_eq(prior.0.stream(), stream)
                {
                    let first_use = !Rc::ptr_eq(stream, &self.stream)
                        && seen
                            .get_or_insert_with(HashSet::new)
                            .insert(Rc::as_ptr(stream));
                    edges.push(QueueEdge::prepare(index, prior, current, first_use)?);
                }
            }
            if admission == SequenceAdmission::Fixed
                && !matches!(
                    &call.context.device_scratch().expect("bound scratch").borrow().backing,
                    ScratchBacking::Borrowed(scratch) if scratch.loans.is_empty()
                )
            {
                return Err(kernel_error(format!(
                    "fixed Device sequence call {index} has scratch backing; prepare it with no scratch loans"
                )));
            }
            if call.forwarded.is_empty() {
                continue;
            }
            let scratch = call
                .context
                .device_scratch()
                .expect("bound scratch")
                .borrow();
            let mut forwarded_tokens = HashSet::new();
            for link in &call.forwarded {
                let prefix =
                    || format!("Device dispatch sequence call {index} input {}", link.input);
                let producer = dispatches[..index]
                    .get(link.call)
                    .and_then(|dispatch| dispatch.call.as_ref())
                    .ok_or_else(|| {
                        kernel_error(format!(
                            "{} refers to call {}; select a strictly earlier producer in this sequence",
                            prefix(), link.call,
                        ))
                    })?;
                let output = producer.context.bound_device_output(link.output).ok_or_else(|| {
                    kernel_error(format!(
                        "{} refers to absent output {} on call {}; select one of that producer's bound outputs",
                        prefix(), link.output, link.call,
                    ))
                })?;
                let HostOrtValueStorage::BoundDeviceOutput(buffer) = &output.storage else {
                    unreachable!("bound output owns its Device backing");
                };
                if !matches_device_input(runtime, boundary.info, &link.spec, output, buffer)? {
                    return Err(kernel_error(format!(
                        "{} expects {:?} {:?} ({} bytes); select a matching output on this Device runtime instead of call {} output {}",
                        prefix(),
                        link.spec.dtype,
                        link.spec.shape,
                        link.spec.len,
                        link.call,
                        link.output,
                    )));
                }
                if scratch.live.contains(&buffer.token) || !forwarded_tokens.insert(buffer.token) {
                    return Err(kernel_error(format!(
                        "{} aliases another binding; use distinct Device backing for every port of a call",
                        prefix(),
                    )));
                }
                let input = link
                    .spec
                    .value(HostOrtValueStorage::Resident(buffer.clone()))?;
                forwarding.push((index, link.input, buffer.token, input));
            }
        }
        let mut calls = take(dispatches);
        for (call, slot, token, input) in forwarding {
            let context = &mut calls.as_mut()[call].context;
            context.device_inputs_mut()[slot] = Some(input);
            context
                .device_scratch()
                .expect("bound scratch")
                .borrow_mut()
                .live
                .insert(token);
        }
        Ok(AdmittedCalls {
            calls,
            edges,
            reservation,
        })
    }

    /// Reject a busy or quarantined target before installing a completed
    /// replica. This checks present availability without reserving future work.
    pub fn ensure_idle(&self) -> Result<()> {
        let boundary = self.stream.runtime.device.as_ref().expect("Device stream");
        DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch).map(drop)
    }

    /// Observe a lost fence without submitting work or reserving the stream.
    /// A busy runtime need not be quarantined. A concurrent state transition
    /// can prevent inspection. Always revalidate access at submission.
    pub fn is_quarantined(&self) -> Result<bool> {
        let boundary = self.stream.runtime.device.as_ref().expect("Device stream");
        boundary.is_quarantined()
    }

    /// Check an already fenced result before handing it to its owner.
    /// An unrelated in-flight reader does not invalidate the result, but
    /// losing a later fence quarantines every allocation in this runtime.
    /// This grants no permission to submit, transfer or recycle storage.
    pub fn ensure_not_quarantined(&self) -> Result<()> {
        let boundary = self.stream.runtime.device.as_ref().expect("Device stream");
        boundary.ensure_not_quarantined()
    }

    /// Retire a lane's recordings together. Check exact stream identity
    /// before reserving the runtime or releasing any executable. A refusal
    /// preserves every handle, the fixed bindings and their completed data.
    pub fn retire_captures(&self, sequences: &mut [&mut FixedDeviceSequence]) -> Result<usize> {
        if sequences
            .iter()
            .any(|s| !Rc::ptr_eq(&self.stream, &s.stream.stream))
        {
            return Err(kernel_error(
                "fixed Device sequence belongs to another recording stream. Reset it on its original execution lane",
            ));
        }
        self.retire_fixed(sequences.iter_mut().filter_map(|s| s.fixed.as_mut()))
    }

    // A single sequence and both feedback directions already own their
    // stream. Hold one reservation across every release callback.
    fn retire_fixed<'a>(&self, calls: impl Iterator<Item = &'a mut FixedCalls>) -> Result<usize> {
        let mut recorded = calls.filter(|c| c.executable.is_some()).peekable();
        if recorded.peek().is_none() {
            self.ensure_not_quarantined()?;
            return Ok(0);
        }
        let boundary = self
            .stream
            .runtime
            .device
            .as_ref()
            .expect("fixed Device runtime");
        let _reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        let mut count = 0;
        for fixed in recorded {
            fixed.completed = false;
            fixed.executable = None;
            count += 1;
        }
        Ok(count)
    }

    /// True only for streams backed by the same live plugin runtime.
    /// Matching device names, ordinals and library paths do not confer access.
    pub fn shares_runtime_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.stream.runtime, &other.stream.runtime)
    }

    fn source_buffer<'t>(&self, tensor: &'t PluginDeviceTensor) -> Result<&'t Rc<DeviceBuffer>> {
        let HostOrtValueStorage::Resident(buffer) = &tensor.0.storage else {
            unreachable!("completed tensor has a resident owner");
        };
        let origin = &self.stream.runtime;
        if !Arc::ptr_eq(&buffer.allocator.runtime, origin)
            || buffer.info != origin.device.as_ref().expect("Device stream").info
        {
            return Err(kernel_error(
                "resident handoff needs the tensor's exact source runtime. Pass its issuing stream",
            ));
        }
        Ok(buffer)
    }

    pub(in crate::abi) fn check_input_source(
        &self,
        tensor: &PluginDeviceTensor,
        contract: &Partition,
        slot: usize,
    ) -> Result<()> {
        let spec = upload_spec(contract, slot)?;
        let buffer = self.source_buffer(tensor)?;
        if !matches_port(spec, &tensor.0, buffer)? {
            let actual = bound_tensor_spec(&tensor.0, buffer.len)?;
            return Err(kernel_error(format!(
                "Device input {slot} requires {:?} {:?}, got {:?} {:?}. Supply a matching tensor or convert explicitly",
                spec.dtype, spec.shape, actual.dtype, actual.shape
            )));
        }
        Ok(())
    }

    /// Retain a completed dense tensor with a different concrete shape.
    /// Preserves dtype and linear element order. No transfer or new Device
    /// allocation occurs. The view pins the original buffer against reuse.
    pub fn reshape_resident(
        &self,
        tensor: &PluginDeviceTensor,
        shape: &[usize],
    ) -> Result<PluginDeviceTensor> {
        let buffer = self.source_buffer(tensor)?;
        self.ensure_not_quarantined()?;
        let dtype = bound_dtype(&tensor.0)?;
        // Strict Device ports are dense, byte-aligned and span their buffer.
        if checked_expected_bytes(dtype, shape) != Some(buffer.len) {
            return Err(kernel_error(format!(
                "cannot reshape resident {dtype:?} ({} bytes) to {shape:?}. Supply an addressable shape with the same element count",
                buffer.len
            )));
        }
        Ok(PluginDeviceTensor(HostOrtValue {
            tensor: HostTensorTypeAndShapeInfo::concrete(dtype, shape).map_err(kernel_error)?,
            storage: HostOrtValueStorage::Resident(buffer.clone()),
        }))
    }

    /// Retain a read-only allocation within a runtime, or explicitly bridge
    /// one completed tensor through a bounded Host allocation. Both copies
    /// are synchronous. Set the budget to zero to require direct sharing.
    pub fn import_resident(
        &self,
        source: &Self,
        tensor: &PluginDeviceTensor,
        host_staging_limit: usize,
    ) -> Result<PluginDeviceTensor> {
        let buffer = source.source_buffer(tensor)?;
        let runtime = &self.stream.runtime;
        let boundary = runtime.device.as_ref().expect("Device stream");
        let spec = bound_tensor_spec(&tensor.0, buffer.len)?;
        let reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        if self.shares_runtime_with(source) {
            return Ok(PluginDeviceTensor(
                spec.value(HostOrtValueStorage::Resident(buffer.clone()))?,
            ));
        }
        if spec.len == 0 || spec.len > host_staging_limit {
            return Err(kernel_error(format!(
                "resident handoff needs a nonempty tensor and {} Host staging bytes, limit {host_staging_limit}. Use a compatible runtime or increase the staging limit",
                spec.len
            )));
        }
        let action = "resident handoff upload";
        let transfer = self.transfers.take_upload(runtime, action)?;
        let backing = self
            .allocator
            .allocate(&spec, boundary.info, &mut HashSet::new())?;
        let mut device = spec.value(HostOrtValueStorage::Device(backing))?;
        // The importing stream pays for the bridge, even if the source
        // session uses an independent or ungoverned Host allocator.
        let host = source.readback_region(&tensor.0, None, |spec| {
            StagedReadback.prepare_readback(spec, &self.transfers.host)
        })?;
        if let Err(error) = transfer.copy(0, action, &host, &mut device) {
            return Err(reservation.quarantine((host, device, transfer), error));
        }
        self.transfers.upload.set(Some(transfer));
        Ok(resident_output(device))
    }

    /// Explicit synchronous readback of a completed allocation from this
    /// runtime. It is not part of dispatch or completion.
    pub fn readback(&self, tensor: &PluginDeviceTensor) -> Result<Vec<u8>> {
        self.snapshot(&tensor.0)
    }

    // Keep one-off owned snapshots out of the stream's reusable workspace.
    fn snapshot(&self, value: &HostOrtValue) -> Result<Vec<u8>> {
        Ok(StagedReadback.finish(self.readback_staging(value, StagedReadback)?))
    }

    /// Return the cached Host transfer workspace to its issuing provider.
    /// Reports its payload capacity, or zero if no idle workspace was held.
    /// Active and quarantined transfers keep their backing. The next read
    /// or refill can allocate again against the same Host budget.
    pub fn trim_host_staging(&self) -> Result<usize> {
        let Some(idle) = self.transfers.staging.take() else {
            return Ok(0);
        };
        let bytes = idle.capacity();
        idle.owner.release()?;
        Ok(bytes)
    }

    /// Borrow the completed Host range for the duration of `consume`.
    /// The stream reuses one workspace across synchronous refills and reads.
    /// A failed or pending transfer never exposes its destination.
    pub fn with_readback<T>(
        &self,
        tensor: &PluginDeviceTensor,
        consume: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        self.readback_value(&tensor.0, consume)
    }

    /// Download into an exclusive Host port. Supply a lane for a private
    /// mirror, or None for a fresh result. No port escapes on failure.
    pub fn readback_port(
        &self,
        tensor: &PluginDeviceTensor,
        owner: &Arc<dyn crate::ExecutionProvider>,
        ports: Option<&mut PluginDevicePorts>,
    ) -> Result<PluginHostReadback> {
        self.readback_port_value(&tensor.0, owner, ports)
    }

    fn readback_port_value(
        &self,
        value: &HostOrtValue,
        owner: &Arc<dyn crate::ExecutionProvider>,
        ports: Option<&mut PluginDevicePorts>,
    ) -> Result<PluginHostReadback> {
        // Always transfer the full logical range. The transaction owns the
        // destination through the fence, including runtime quarantine.
        let result = self.readback_region(value, None, |spec| {
            let Some(ports) = ports else {
                return owner.prepare_readback(spec, &self.transfers.host);
            };
            spec.value(HostOrtValueStorage::Output(
                ports.take_readback(owner, spec.len)?,
            ))
        })?;
        Ok(PluginHostReadback::completed(result))
    }

    /// Fund the final Host destination now and return a single-use synchronous
    /// read. Reserve a whole set before issuing any of its transfers. Dropping
    /// an unclaimed destination requests backing release. No stream transaction
    /// spans the reservation. Execution rechecks the runtime and quarantines
    /// both ends on ambiguous completion, just like [Self::readback_port].
    /// Pass `None` for an exact tensor. A prefix reserves the entire
    /// destination up front and returns the untouched suffix as zeroes.
    pub fn reserve_readback_in<'a>(
        &'a self,
        tensor: &'a PluginDeviceTensor,
        owner: &'a Arc<dyn crate::ExecutionProvider>,
        prefix: Option<ReadbackPrefix>,
    ) -> Result<impl FnOnce() -> Result<PluginHostReadback> + 'a> {
        self.ensure_idle()?;
        let buffer = self.source_buffer(tensor)?;
        let destination = if let Some(ReadbackPrefix {
            bytes,
            destination_bytes,
        }) = prefix
        {
            let dtype = bound_dtype(&tensor.0)?;
            check_prefix(dtype, buffer.len, bytes)?;
            if destination_bytes < bytes || !destination_bytes.is_multiple_of(dtype.byte_size()) {
                return Err(kernel_error(format!(
                    "cannot read {bytes} bytes into a {destination_bytes}-byte Host destination. Reserve enough whole {dtype:?} elements for the prefix"
                )));
            }
            let mut staging = HostStaging::allocate(owner, destination_bytes, dtype.byte_size())?;
            staging.len = bytes;
            HostOrtValueStorage::Staging(staging)
        } else {
            HostOrtValueStorage::Output(crate::host_output::HostAllocation::reserve(
                owner, buffer.len,
            )?)
        };
        Ok(move || {
            let host = self.readback_region(&tensor.0, prefix.map(|p| p.bytes), |spec| {
                spec.value(destination)
            })?;
            if prefix.is_some() {
                Ok(PluginHostReadback(HostStaging::reclaim(host).owner))
            } else {
                Ok(owner.finish(host))
            }
        })
    }

    fn readback_value<T>(
        &self,
        value: &HostOrtValue,
        consume: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        let workspace = WorkspaceReadback(&self.transfers);
        let bytes = workspace.finish(self.readback_staging(value, workspace)?);
        // Keep the owner out of the stream during the callback. Reentrant
        // transfers need separate storage, and unwinding drops this loan.
        let result = consume(bytes.as_bytes());
        self.transfers.staging.set(Some(bytes));
        Ok(result)
    }

    // Keep ownership through any subsequent Device upload, including
    // quarantine. No staging pointer escapes into Session code.
    pub(super) fn readback_staging(
        &self,
        value: &HostOrtValue,
        target: impl ReadbackTarget,
    ) -> Result<HostOrtValue> {
        self.readback_region(value, None, |spec| {
            target.prepare_readback(spec, &self.transfers.host)
        })
    }

    pub(super) fn readback_region(
        &self,
        value: &HostOrtValue,
        prefix: Option<usize>,
        prepare: impl FnOnce(&TensorSpec) -> Result<HostOrtValue>,
    ) -> Result<HostOrtValue> {
        let runtime = &self.stream.runtime;
        let boundary = runtime.device.as_ref().expect("Device stream");
        let reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        let (HostOrtValueStorage::Resident(buffer)
        | HostOrtValueStorage::BoundDeviceOutput(buffer)) = &value.storage
        else {
            unreachable!("completed tensor has a resident owner");
        };
        if !Arc::ptr_eq(&buffer.allocator.runtime, runtime) || buffer.info != boundary.info {
            return Err(kernel_error(
                "readback needs a completed tensor from this exact Device runtime; use the tensor's issuing stream",
            ));
        }
        let mut spec = bound_tensor_spec(value, buffer.len)?;
        if let Some(bytes) = prefix {
            check_prefix(spec.dtype, spec.len, bytes)?;
            if bytes < spec.len {
                spec.len = bytes;
                spec.shape.clear();
                spec.shape.push(bytes / spec.dtype.byte_size());
            }
        }
        let mut host = prepare(&spec)?;
        let action = "explicit Device readback";
        let transfer = self.transfers.take_readback(runtime, action)?;
        // Like replay, lend a bounded view while retaining the allocation
        // through completion. Never offset an opaque Device token.
        let source = spec.value(if spec.len == buffer.len {
            HostOrtValueStorage::Resident(buffer.clone())
        } else {
            HostOrtValueStorage::Replay {
                buffer: buffer.clone(),
                len: spec.len,
                writable: false,
            }
        })?;
        if let Err(error) = transfer.copy(0, action, &source, &mut host) {
            return Err(reservation.quarantine((source, host, transfer), error));
        }
        self.transfers.readback.set(Some(transfer));
        Ok(host)
    }
}

fn check_prefix(dtype: DataType, len: usize, bytes: usize) -> Result<()> {
    let element = dtype.byte_size();
    if bytes == 0 || bytes > len || element == 0 || !bytes.is_multiple_of(element) {
        return Err(kernel_error(format!(
            "invalid readback prefix of {bytes} bytes for {dtype:?} ({len} bytes), request a nonempty prefix of whole elements within the completed tensor"
        )));
    }
    Ok(())
}

fn bound_dtype(value: &HostOrtValue) -> Result<DataType> {
    DataType::from_onnx(value.tensor.dtype as _).ok_or_else(|| {
        kernel_error("bound tensor has an unknown dtype; use a compiled numeric Device port")
    })
}

fn bound_tensor_spec(value: &HostOrtValue, len: usize) -> Result<TensorSpec> {
    let dtype = bound_dtype(value)?;
    let shape = value
        .tensor
        .dims
        .as_ref()
        .expect("bound Device tensor has concrete dimensions")
        .iter()
        .map(|&dim| dim as usize)
        .collect();
    Ok(TensorSpec { dtype, shape, len })
}

impl FixedDeviceSequence {
    /// Whether the next run will replay a backend executable. Fixed bindings
    /// alone allow ordinary dispatch without requiring graph capture.
    pub fn is_captured(&self) -> bool {
        self.fixed
            .as_ref()
            .is_some_and(|fixed| fixed.executable.is_some())
    }

    fn calls(&self) -> Option<&[BoundCall]> {
        self.fixed.as_ref().map(AsRef::as_ref)
    }

    /// Execute an uncaptured sequence and attempt to record it. On success
    /// the outputs are ready for readback whether or not recording was admitted.
    pub fn run_with_capture_attempt(&mut self) -> Result<()> {
        let mut recording = FixedRecording::Initial;
        self.run_with_recording_during(&mut recording, || {})
    }

    /// Fence warmup and recording before launching the first replay. Run
    /// independent work only after a successful launch, before its fence.
    /// A clean decline publishes the warmup and skips the callback. The
    /// caller must still schedule any work that did not run.
    /// Preflight refusals preserve the request. A failure after submission
    /// invalidates the bindings and cannot be retried on this sequence.
    pub fn run_with_recording_during(
        &mut self,
        recording: &mut FixedRecording,
        independent: impl FnOnce(),
    ) -> Result<()> {
        if !recording.pending() {
            return self.run_during(independent);
        }
        if self.is_captured() {
            return Err(kernel_error(
                "fixed Device sequence already has an executable; use run to replay it",
            ));
        }
        self.run()?;
        // A clean decline preserves the fenced warmup. Only a successful
        // recording invalidates it and requires replay before publication.
        if self.capture()? {
            self.run_during(independent)?;
        }
        *recording = FixedRecording::Attempted;
        Ok(())
    }

    /// Record a warmed sequence into one backend-owned executable. `false`
    /// means the plugin did not admit capture and the ordinary plan is intact.
    /// On success, subsequent `run` calls replay this exact executable.
    pub fn capture(&mut self) -> Result<bool> {
        let Some(fixed) = self
            .fixed
            .as_mut()
            .filter(|fixed| fixed.executable.is_none() && fixed.completed)
        else {
            return Err(kernel_error(
                "capture requires a successfully warmed, uncaptured fixed Device sequence; run it before recording",
            ));
        };
        // V1 records one native stream. The callback cannot record the
        // other streams or recreate one-shot notifications on graph replay.
        let runtime = &self.stream.stream.runtime;
        let Some(query) = runtime
            .lib
            .extensions()
            .query_bound_device_graph_api
            .filter(|_| self.queues.is_none())
        else {
            self.stream.ensure_not_quarantined()?;
            return Ok(false);
        };
        let boundary = runtime.device.as_ref().expect("fixed Device runtime");
        let reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        let mut api = super::super::extensions::NxrtBoundDeviceGraphApiV1::default();
        let size = api.struct_size;
        // SAFETY: the pinned image populates the initialized table.
        if unsafe { query(&mut api) } != 0
            || api.version != super::super::extensions::EP_EXTENSIONS_VERSION
            || api.struct_size != size
            || api.replay.is_none()
            || api.release.is_none()
        {
            return Err(kernel_error(
                "plugin advertised an incompatible bound Device graph table; update the plugin before capturing",
            ));
        }
        let record = api.record.ok_or_else(|| {
            kernel_error(
                "bound Device graph table omits record; update the plugin before capturing",
            )
        })?;
        let get_handle =
            unsafe { (*self.stream.stream.raw).GetHandle }.expect("validated Device stream");
        // SAFETY: the framework owns the live stream and its callback table.
        let native_stream = unsafe { get_handle(self.stream.stream.raw) };
        if native_stream.is_null() {
            return Ok(false);
        }
        let calls = &mut fixed.calls;
        let infos: Vec<_> = calls
            .iter()
            .map(|call| call.state.shared.info.cast_const())
            .collect();
        let mut capture = CaptureCalls {
            calls,
            invoked: false,
            error: None,
        };
        let mut raw = ptr::null_mut();
        // SAFETY: the exact factory and stream are live. All compile infos,
        // backing and callback state are retained within this synchronous call.
        let status = unsafe {
            record(
                runtime.factory,
                native_stream.addr(),
                infos.as_ptr(),
                infos.len(),
                ptr::from_mut(&mut capture).cast(),
                record_fixed_calls,
                &mut raw,
            )
        };
        let executable = std::ptr::NonNull::new(raw).map(|raw| FixedGraphExecutable {
            raw,
            api,
            runtime: runtime.clone(),
        });
        let result = check_compute_status(&runtime.path, 0, status);
        match (result, capture.invoked, capture.error, executable) {
            (Ok(()), false, None, None) => Ok(false),
            (Ok(()), true, None, Some(executable)) => {
                fixed.completed = false;
                fixed.executable = Some(executable);
                // The plugin has finished recording. Settle the same stream
                // as an ordinary launch before making this handle available.
                let pending = PendingCalls::adopt(
                    self.fixed.take().expect("warmed fixed Device sequence"),
                    reservation,
                    Vec::new(),
                );
                self.fixed = Some(pending.finish(|fixed, _| fixed)?);
                Ok(true)
            }
            (result, _, callback_error, executable) => {
                let error = match (result, callback_error) {
                    (Err(backend), Some(callback)) => kernel_error(format!(
                        "Device recording failed: {callback}; backend: {backend}"
                    )),
                    (Err(error), _) | (_, Some(error)) => error,
                    _ => kernel_error(
                        "plugin returned inconsistent Device capture results; recreate the runtime",
                    ),
                };
                Err(reservation.quarantine((executable, self.fixed.take()), error))
            }
        }
    }

    /// Retire this sequence's executable without releasing its bindings or
    /// affecting another sequence on the same runtime. The next `run` is
    /// ordinary execution and must succeed before recapturing. Returns false
    /// without changing the sequence if there was no executable.
    pub fn retire_capture(&mut self) -> Result<bool> {
        self.stream
            .retire_fixed(self.fixed.iter_mut())
            .map(|count| count != 0)
    }

    /// Synchronously refill a resident input without changing its address or
    /// geometry. Drop every other owner of the input first. If multiple calls
    /// in this sequence read that same allocation, they all see the new data.
    /// Forwarded inputs cannot be refilled. A successful refill invalidates the
    /// previous outputs; an unproven transfer quarantines the sequence.
    pub fn refill_input(&mut self, call: usize, input: usize, bytes: &[u8]) -> Result<()> {
        self.refill_target(call, input, bytes.len(), &[])?
            .write(bytes)
    }

    fn refill_target(
        &mut self,
        call: usize,
        input: usize,
        len: usize,
        idle_companions: &[BoundCall],
    ) -> Result<RefillTarget<'_>> {
        let calls = self.calls().ok_or_else(|| {
            kernel_error("fixed Device sequence no longer owns its prepared calls; prepare a new sequence before refilling")
        })?;
        let bound = calls.get(call).ok_or_else(|| {
            kernel_error(format!("fixed Device sequence has no call {call}; select a prepared call and its resident input"))
        })?;
        if bound.forwarded.iter().any(|link| link.input == input) {
            return Err(kernel_error(format!(
                "fixed Device sequence call {call} input {input} is forwarded; refill the producer's resident inputs instead",
            )));
        }
        let value = bound
            .context
            .device_inputs()
            .get(input)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                kernel_error(format!(
                    "fixed Device sequence call {call} has no input {input}; select one of its prepared resident inputs"
                ))
            })?;
        let HostOrtValueStorage::Resident(buffer) = &value.storage else {
            unreachable!("fixed sequence input owns resident backing")
        };
        let local_readers = calls
            .iter().chain(idle_companions)
            .flat_map(|call| call.context.device_inputs())
            .flatten()
            .filter(|value| {
                matches!(&value.storage, HostOrtValueStorage::Resident(other) if Rc::ptr_eq(other, buffer))
            })
            .count();
        if Rc::strong_count(buffer) != local_readers {
            return Err(kernel_error(format!(
                "fixed Device sequence call {call} input {input} is still owned outside the sequence; drop the original resident tensor and finish or drop other prepared readers before refilling",
            )));
        }
        let dtype = DataType::from_onnx(value.tensor.dtype as _).ok_or_else(|| {
            kernel_error("fixed Device refill requires a compiled numeric input dtype")
        })?;
        if len == 0 || len != buffer.len {
            return Err(kernel_error(format!(
                "fixed Device sequence call {call} input {input} ({dtype:?} {:?}) requires {} nonempty native-endian bytes, got {len}; supply the complete input",
                value.tensor.dims.as_deref(),
                buffer.len,
            )));
        }
        Ok(RefillTarget {
            index: bound.state.shared.index,
            destination: HostOrtValue {
                tensor: value.tensor.clone(),
                storage: HostOrtValueStorage::BoundDeviceOutput(buffer.clone()),
            },
            alignment: dtype.byte_size(),
            sequence: self,
        })
    }
}

impl RefillTarget<'_> {
    const ACTION: &'static str = "fixed Device input refill";

    fn write(self, bytes: &[u8]) -> Result<()> {
        self.upload(|transfers, alignment| {
            HostStaging::refill(&transfers.host, transfers.staging.take(), bytes, alignment)
        })
    }

    fn upload(
        self,
        prepare: impl FnOnce(&SyncTransfers, usize) -> Result<HostStaging>,
    ) -> Result<()> {
        let runtime = Arc::clone(&self.sequence.stream.stream.runtime);
        let boundary = runtime.device.as_ref().expect("Device stream");
        let reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        let transfers = &self.sequence.stream.transfers;
        let transfer = transfers.take_upload(&runtime, Self::ACTION)?;
        let source = HostOrtValue {
            tensor: self.destination.tensor.clone(),
            storage: HostOrtValueStorage::Staging(prepare(transfers, self.alignment)?),
        };
        self.submit(reservation, transfer, source)
    }

    fn try_copy_local(
        self,
        source: &PluginDeviceStream,
        tensor: &PluginDeviceTensor,
    ) -> Result<bool> {
        let stream = &self.sequence.stream;
        if !stream.shares_runtime_with(source) {
            source.ensure_not_quarantined()?;
            stream.ensure_not_quarantined()?;
            return Ok(false);
        }
        let runtime = Arc::clone(&stream.stream.runtime);
        let boundary = runtime.device.as_ref().expect("Device stream");
        let reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        let Some(transfer) = stream.transfers.take_local(&runtime, Self::ACTION)? else {
            return Ok(false);
        };
        // Retain an independent reader through completion or quarantine.
        let value = HostOrtValue {
            tensor: tensor.0.tensor.clone(),
            storage: HostOrtValueStorage::Resident(source.source_buffer(tensor)?.clone()),
        };
        self.submit(reservation, transfer, value)?;
        Ok(true)
    }

    fn submit(
        self,
        reservation: DispatchReservation<'_>,
        transfer: Transfer,
        source: HostOrtValue,
    ) -> Result<()> {
        let Self {
            sequence,
            index,
            mut destination,
            ..
        } = self;
        let transfers = &sequence.stream.transfers;
        sequence
            .fixed
            .as_mut()
            .expect("reserved refill target")
            .completed = false;
        let local = matches!(source.storage, HostOrtValueStorage::Resident(_));
        let result = if local {
            transfer.copy_local(index, Self::ACTION, &source, &mut destination)
        } else {
            transfer.copy(index, Self::ACTION, &source, &mut destination)
        };
        if let Err(error) = result {
            return Err(reservation.quarantine(
                (sequence.fixed.take(), source, destination, transfer),
                error,
            ));
        }
        if local {
            transfers.local.set(Some(transfer));
        } else {
            transfers.recycle_upload(source, transfer);
        }
        Ok(())
    }
}

impl FixedDeviceSequence {
    /// Run in order on the retained stream and fence once. A submitted
    /// failure invalidates the sequence, including any previous outputs.
    pub fn run(&mut self) -> Result<()> {
        self.run_during(|| {})
    }

    /// Run independent work after dispatch or graph launch, before waiting
    /// on all touched streams. The callback cannot borrow this sequence.
    pub fn run_during(&mut self, independent: impl FnOnce()) -> Result<()> {
        let fixed = self.fixed.as_ref().ok_or_else(|| kernel_error(
            "fixed Device sequence no longer owns its prepared calls; prepare a new sequence before running again",
        ))?;
        let boundary = self
            .stream
            .stream
            .runtime
            .device
            .as_ref()
            .expect("Device stream");
        let reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PendingDispatch)?;
        // Finish notification preflight before invalidating a fenced run or
        // consuming its bindings. Failed renewal is safe to retry.
        let edges = match &mut self.queues {
            Some(queues) => queues.prepare(&fixed.calls)?,
            None => Vec::new(),
        };
        let fixed = self.fixed.take().expect("validated fixed Device sequence");
        let pending = PendingCalls::launch(fixed, reservation, edges, |fixed, edges| {
            if let Some(graph) = &fixed.executable {
                return graph.replay_segment(0);
            }
            for call in &mut fixed.calls {
                call.context.reset_bound_device_outputs();
            }
            submit_calls(&mut fixed.calls, edges)
        });
        self.fixed = Some(pending.during(independent).finish(|mut fixed, edges| {
            if let Some(queues) = &mut self.queues {
                queues.recycle(edges);
            }
            if fixed.executable.is_none() {
                for call in &fixed.calls {
                    call.record_completion();
                }
            }
            fixed.completed = true;
            fixed
        })?);
        Ok(())
    }

    /// Read an owned snapshot of one output after a successful run. No
    /// reference to the writable backing escapes the sequence.
    pub fn readback(&self, call: usize, output: usize) -> Result<Vec<u8>> {
        self.stream.snapshot(self.completed_output(call, output)?)
    }

    /// Borrow a Host snapshot after completion. Only the transfer destination
    /// is visible to the callback. The writable Device allocation stays private.
    pub fn with_readback<T>(
        &self,
        call: usize,
        output: usize,
        consume: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        self.stream
            .readback_value(self.completed_output(call, output)?, consume)
    }

    /// Download a fenced fixed-sequence output. Only private mirrors
    /// can borrow a port from the supplied lane.
    pub fn readback_port(
        &self,
        call: usize,
        output: usize,
        owner: &Arc<dyn crate::ExecutionProvider>,
        ports: Option<&mut PluginDevicePorts>,
    ) -> Result<PluginHostReadback> {
        self.stream
            .readback_port_value(self.completed_output(call, output)?, owner, ports)
    }

    fn completed_output(&self, call: usize, output: usize) -> Result<&HostOrtValue> {
        let fixed = self.fixed.as_ref().filter(|fixed| fixed.completed).ok_or_else(|| kernel_error(
                "fixed Device sequence has no successfully fenced outputs; complete a run before reading it",
        ))?;
        let value = fixed.calls.get(call)
            .and_then(|call| call.context.bound_device_output(output))
            .ok_or_else(|| {
                kernel_error(format!(
                    "fixed Device sequence has no output {output} for call {call}; select a prepared call and its bound output slot"
                ))
            })?;
        Ok(value)
    }
}

// Synchronous factories have no queue fence. Bind the same exclusive
// ports as streamed dispatch, but keep every Device view private until
// Compute and the complete set of Host downloads have returned.
pub(super) fn run_inline(
    shared: &Arc<PluginKernelShared>,
    contract: &Partition,
    inputs: Vec<PluginDeviceInput<'_>>,
    prepare: impl FnOnce(&mut PluginDevicePorts) -> Result<Vec<HostOrtValue>>,
    ports: &mut PluginDevicePorts,
    before_readback: impl FnOnce(&mut [HostOrtValue]) -> Result<()>,
) -> Result<Vec<HostOrtValue>> {
    let runtime = &shared.runtime;
    let boundary = runtime.device.as_ref().expect("Device boundary");
    let mut reservation =
        DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
    validate_device_inputs(contract, &inputs, true)?;
    // A poisoned runtime must reject retries before borrowing or allocating
    // any new Host destination.
    let mut readbacks = prepare(ports)?;
    let resources = match &ports.inline {
        Some(owner) if Arc::ptr_eq(&owner.allocator.runtime, runtime) => owner.clone(),
        Some(_) => {
            return Err(kernel_error(
                "synchronous ports belong to a different Device runtime; use the original lane or clear its idle ports",
            ));
        }
        None => ports
            .inline
            .insert(Rc::new(InlineResources {
                allocator: DeviceAllocator::create(runtime, boundary.info)?,
                transfers: SyncTransfers::new(&shared.host_provider),
            }))
            .clone(),
    };
    let mut allocate = |spec: &TensorSpec| -> Result<PluginDeviceAllocation> {
        match ports.take(spec.len) {
            Some(loan) => {
                loan.0.validate_binding(runtime, spec)?;
                Ok(loan)
            }
            None => resources
                .allocator
                .allocate(spec, boundary.info, &mut HashSet::new())
                .map(PluginDeviceAllocation),
        }
    };
    let loans = contract
        .inputs
        .iter()
        .map(&mut allocate)
        .collect::<Result<Vec<_>>>()?;
    let mut outputs = contract
        .outputs
        .iter()
        .map(allocate)
        .collect::<Result<Vec<_>>>()?;
    let action = "device-to-Host readback";
    let transfer = resources.transfers.take_readback(runtime, action)?;
    let mut resident = Vec::with_capacity(inputs.len());
    for (index, (input, port)) in inputs.into_iter().zip(loans).enumerate() {
        let PluginDeviceInput::Host(bytes) = input else {
            unreachable!()
        };
        let spec = &contract.inputs[index];
        resident.push(upload_reserved(
            &mut reservation,
            shared,
            spec,
            index,
            ResidentUploadStorage::Caller(&mut Some(port)),
            UploadResources {
                transfers: &resources.transfers,
                allocator: Some(&resources.allocator),
            },
            UploadSource::Borrowed(bytes),
        )?);
    }
    let mut call = prepare_call(
        shared,
        contract,
        resident.iter().map(DeviceDispatchInput::Resident),
        &mut outputs,
        None,
    )?;
    let written = match call.compute_outputs() {
        Ok(written) => written,
        Err(error) => return Err(reservation.quarantine(call, error)),
    };
    if let Err(error) = before_readback(&mut readbacks) {
        return Err(reservation.quarantine((call, transfer, readbacks), error));
    }
    for (src, dst) in written.iter().zip(&mut readbacks) {
        if let Err(error) = transfer.copy(shared.index, action, src, dst) {
            return Err(reservation.quarantine((call, transfer, readbacks), error));
        }
    }
    resources.transfers.readback.set(Some(transfer));
    call.record_completion();
    drop(call.state);
    for output in call.context.take_device_outputs() {
        ports.reclaim(resident_output(output));
    }
    for input in resident {
        ports.reclaim(input);
    }
    drop(reservation);
    Ok(readbacks)
}

pub(in crate::abi) fn prepare_dispatch<'a>(
    shared: &Arc<PluginKernelShared>,
    partition: &Partition,
    stream: &PluginDeviceStream,
    inputs: impl ExactSizeIterator<Item = DeviceDispatchInput<'a>>,
    outputs: &mut Vec<PluginDeviceAllocation>,
    workspace: DispatchWorkspace<'_>,
) -> Result<PreparedDeviceDispatch> {
    if !Arc::ptr_eq(&stream.stream.runtime, &shared.runtime) {
        return Err(kernel_error(
            "dispatch stream belongs to a different Device runtime; use a stream opened by the compiled invocation",
        ));
    }
    let boundary = shared
        .runtime
        .device
        .as_ref()
        .expect("prepared Device runtime");
    let _reservation =
        DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
    let call = prepare_call(
        shared,
        partition,
        inputs,
        outputs,
        Some((stream, workspace)),
    )?;
    Ok(PreparedDeviceDispatch { call: Some(call) })
}

// The reservation covers all binding and state creation. Inline execution
// has neither a native stream nor the stream-backed scratch extension.
fn prepare_call<'a>(
    shared: &Arc<PluginKernelShared>,
    partition: &Partition,
    inputs: impl ExactSizeIterator<Item = DeviceDispatchInput<'a>>,
    outputs: &mut Vec<PluginDeviceAllocation>,
    queued: Option<(&PluginDeviceStream, DispatchWorkspace<'_>)>,
) -> Result<BoundCall> {
    let runtime = &shared.runtime;
    let boundary = runtime.device.as_ref().expect("prepared Device runtime");
    if inputs.len() != partition.inputs.len() || outputs.len() != partition.outputs.len() {
        return Err(kernel_error(format!(
            "Device dispatch expects {} inputs and {} outputs, got {} and {}; bind all compiled ports in order",
            partition.inputs.len(),
            partition.outputs.len(),
            inputs.len(),
            outputs.len(),
        )));
    }
    let mut live = HashSet::new();
    let mut forwarded = Vec::new();
    let inputs = partition
        .inputs
        .iter()
        .zip(inputs)
        .enumerate()
        .map(|(slot, (spec, input))| match input {
            DeviceDispatchInput::Resident(input) => {
                let buffer =
                    check_resident_input(runtime, boundary.info, spec, &input.0, &mut live)?;
                spec.value(HostOrtValueStorage::Resident(buffer.clone()))
                    .map(Some)
            }
            DeviceDispatchInput::EarlierOutput { call, output } => {
                forwarded.push(ForwardedInput {
                    input: slot,
                    call,
                    output,
                    spec: spec.clone(),
                });
                Ok(None)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let mut check_allocation = |allocation: &PluginDeviceAllocation| {
        let buffer = &allocation.0;
        if !Arc::ptr_eq(&buffer.allocator.runtime, runtime)
            || buffer.info != boundary.info
            || !live.insert(buffer.token)
        {
            return Err(kernel_error(
                "caller output and scratch must be distinct allocations from this exact Device runtime; bind separate writable storage",
            ));
        }
        Ok(())
    };
    for (spec, output) in partition.outputs.iter().zip(outputs.iter()) {
        check_allocation(output)?;
        if output.0.len != spec.len {
            return Err(kernel_error(format!(
                "Device output requires {} bytes, got {}; allocate the exact compiled output size",
                spec.len, output.0.len,
            )));
        }
    }
    let (loans, mut remaining) = match &queued {
        Some((_, DispatchWorkspace::Loans(loans))) => (loans.as_slice(), None),
        Some((_, DispatchWorkspace::Budgeted { loans, byte_limit })) => {
            (loans.as_slice(), Some(*byte_limit))
        }
        None => (&[][..], None),
    };
    for allocation in loans {
        check_allocation(allocation)?;
        if let Some(bytes) = &mut remaining {
            *bytes = bytes.checked_sub(allocation.byte_len()).ok_or_else(|| kernel_error(
                "retained Device scratch exceeds the current byte budget; release excess loans before preparing this dispatch"
            ))?;
        }
    }
    let state = State::create(shared)?;
    let outputs = partition
        .outputs
        .iter()
        // Move the loans into the bound call but leave the empty port
        // table available for the next region, even before this one fences.
        .zip(outputs.drain(..))
        .map(|(spec, output)| spec.value(HostOrtValueStorage::BoundDeviceOutput(Rc::new(output.0))))
        .collect::<Result<_>>()?;
    Ok(bind_call(state, inputs, outputs, live, queued, forwarded))
}

fn bind_call(
    state: State,
    inputs: Vec<Option<HostOrtValue>>,
    outputs: Vec<HostOrtValue>,
    live: HashSet<*mut c_void>,
    queued: Option<(&PluginDeviceStream, DispatchWorkspace<'_>)>,
    forwarded: Vec<ForwardedInput>,
) -> BoundCall {
    let stream = queued.as_ref().map(|(s, _)| s.stream.clone());
    let scratch = queued.map(|(stream, workspace)| DeviceScratch {
        info: state
            .shared
            .runtime
            .device
            .as_ref()
            .expect("Device boundary")
            .info,
        live,
        backing: match workspace {
            DispatchWorkspace::Loans(scratch) => ScratchBacking::Borrowed(DispatchScratch {
                loans: std::mem::take(scratch),
                next: 0,
                refused: false,
            }),
            DispatchWorkspace::Budgeted { loans, byte_limit } => ScratchBacking::Dynamic(
                DynamicScratch::new(stream.allocator.clone(), std::mem::take(loans), byte_limit),
            ),
        },
    });
    let mut context = state.context(inputs, outputs, scratch);
    context.stream = stream;
    BoundCall {
        state,
        context,
        forwarded,
    }
}

impl PreparedDeviceDispatch {
    fn take_admitted(&mut self) -> BoundCall {
        self.call.take().expect("checked Device dispatch")
    }

    /// Call the compiled Compute using the bound stream. This bridge does not
    /// flush it. A Compute error still needs an explicit completion fence.
    /// A busy runtime leaves this preparation intact for a later enqueue.
    pub fn enqueue(&mut self) -> Result<PendingDeviceDispatch> {
        let call = self.call.as_ref().ok_or_else(|| {
            kernel_error("this Device dispatch was already enqueued; prepare another dispatch before submitting again")
        })?;
        if !call.forwarded.is_empty() {
            return Err(kernel_error(
                "this Device dispatch reads an unpublished output; submit it with its producer using run_dispatches",
            ));
        }
        let shared = call.state.shared.clone();
        let runtime = &shared.runtime;
        let boundary = runtime.device.as_ref().expect("prepared Device runtime");
        let reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PendingDispatch)?;
        Ok(PendingDeviceDispatch {
            pending: PendingCalls::submit([self.take_admitted()], reservation, Vec::new()),
        })
    }
}

impl PreparedBudgetedDispatch {
    pub(in crate::abi) fn new(dispatch: PreparedDeviceDispatch) -> Self {
        Self(dispatch)
    }

    /// Run once and explicitly fence. The returned loans are those actually
    /// requested at this geometry, not a certificate for other inputs or runs.
    pub fn run(&mut self) -> Result<CompletedDeviceDispatch> {
        self.run_during(|| {})
    }

    /// Run independent Host work after successful Compute and before Flush.
    /// The stream remains exclusively reserved and owns all requested scratch
    /// until completion. A failed submission skips the callback. Unwinding
    /// still drains the stream or quarantines the pending owners.
    pub fn run_during(&mut self, independent: impl FnOnce()) -> Result<CompletedDeviceDispatch> {
        self.0.enqueue()?.finish_during(independent)
    }
}

impl PendingDeviceDispatch {
    /// Explicitly fence this dispatch's stream. Publish completed residents
    /// only after both Compute and the fence succeed.
    pub fn finish(self) -> Result<Vec<PluginDeviceTensor>> {
        Ok(self.finish_with_scratch()?.outputs)
    }

    /// Fence this dispatch and return its completed outputs and scratch loans.
    /// Loans remain exclusive and can be bound again, without allocating new
    /// backing, after the fence proves completion.
    pub fn finish_with_scratch(self) -> Result<CompletedDeviceDispatch> {
        self.finish_during(|| {})
    }

    fn finish_during(self, independent: impl FnOnce()) -> Result<CompletedDeviceDispatch> {
        self.pending
            .during(independent)
            .finish(|[call], _| call.publish())
    }
}

fn submit_calls(calls: &mut [BoundCall], edges: &mut [QueueEdge]) -> Result<()> {
    let mut edges = edges.iter_mut().peekable();
    let sequence = calls.len() > 1;
    calls.iter_mut().enumerate().try_for_each(|(index, call)| {
        if let Some(edge) = edges.next_if(|edge| edge.before == index) {
            edge.enqueue()?;
        }
        call.compute().map_err(|error| {
            if sequence {
                kernel_error(format!(
                    "Device dispatch sequence call {index} failed: {error}"
                ))
            } else {
                error
            }
        })
    })
}

impl<C: AsRef<[BoundCall]>> PendingCalls<C> {
    fn submit(calls: C, reservation: DispatchReservation<'_>, edges: Vec<QueueEdge>) -> Self
    where
        C: AsMut<[BoundCall]>,
    {
        Self::launch(calls, reservation, edges, |calls, edges| {
            submit_calls(calls.as_mut(), edges)
        })
    }

    fn adopt(calls: C, reservation: DispatchReservation<'_>, edges: Vec<QueueEdge>) -> Self {
        reservation.leave_pending();
        Self {
            submitted: Some((calls, Ok(()))),
            edges,
        }
    }

    fn launch(
        calls: C,
        reservation: DispatchReservation<'_>,
        edges: Vec<QueueEdge>,
        launch: impl FnOnce(&mut C, &mut [QueueEdge]) -> Result<()>,
    ) -> Self {
        let mut pending = Self::adopt(calls, reservation, edges);
        let (calls, result) = pending.submitted.as_mut().expect("pending Device calls");
        *result = launch(calls, &mut pending.edges);
        pending
    }

    fn during(self, independent: impl FnOnce()) -> Self {
        if matches!(self.submitted, Some((_, Ok(())))) {
            // A panicking Host consumer must not strand a healthy stream.
            // Finish without publication, retaining owners on an unknown fence.
            if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(independent))
            {
                if let Err(error) = self.finish(|_, _| ()) {
                    eprintln!("Device fence failed while unwinding independent Host work: {error}");
                }
                std::panic::resume_unwind(panic);
            }
        }
        self
    }

    fn finish<T>(mut self, publish: impl FnOnce(C, Vec<QueueEdge>) -> T) -> Result<T> {
        let (calls, _) = self.submitted.as_ref().expect("pending Device calls");
        let first = &calls.as_ref()[0];
        let shared = first.state.shared.clone();
        let boundary = shared
            .runtime
            .device
            .as_ref()
            .expect("prepared Device runtime");
        // Flush each touched queue once, including a consumer whose wait
        // failed. Keep draining the others if any completion is uncertain.
        let mut fence = first.stream().flush(shared.index);
        for edge in self.edges.iter().filter(|edge| edge.needs_fence()) {
            let call = &calls.as_ref()[edge.before];
            if let Err(error) = call.stream().flush(call.state.shared.index) {
                let index = edge.before;
                fence = Err(match fence {
                    Ok(()) => kernel_error(format!(
                        "fencing the queue for call {index} failed: {error}"
                    )),
                    Err(previous) => kernel_error(format!(
                        "{previous}; fencing the queue for call {index} also failed: {error}"
                    )),
                });
            }
        }
        let (calls, submitted) = self.submitted.take().expect("fenced Device calls");
        let reservation = DispatchReservation(Some(boundary));
        let mut edges = std::mem::take(&mut self.edges);
        if let Err(failure) = after_fence(submitted, fence) {
            return Err(failure.resolve(reservation, (edges, calls)));
        }
        // Notifications are one-shot. Only empty storage can be reused.
        edges.clear();
        Ok(publish(calls, edges))
    }
}

impl<C: AsRef<[BoundCall]>> Drop for PendingCalls<C> {
    fn drop(&mut self) {
        if let Some((calls, submitted)) = self.submitted.take() {
            let runtime = calls.as_ref()[0].state.shared.runtime.clone();
            let boundary = runtime.device.as_ref().expect("prepared Device runtime");
            let error = submitted.err().unwrap_or_else(|| {
                kernel_error(
                    "pending Device dispatch was dropped without an explicit completion fence",
                )
            });
            let error = DispatchReservation(Some(boundary))
                .quarantine((std::mem::take(&mut self.edges), calls), error);
            eprintln!("{error}");
        }
    }
}

#[test]
fn readback_ports_require_exclusive_matching_host_storage() {
    let a = staging_provider();
    let b = staging_provider();
    let mut ports = PluginDevicePorts::default();
    let first = ports.take_readback(&a, 16).unwrap();
    let second = ports.take_readback(&a, 16).unwrap();
    let ptr = first.buffer().as_ptr();
    assert_ne!(ptr, second.buffer().as_ptr());
    ports.reclaim_readback(PluginHostReadback(first));
    let reused = ports.take_readback(&a, 16).unwrap();
    assert_eq!(ptr, reused.buffer().as_ptr());
    assert!(ports.readbacks.is_empty());
    ports.reclaim_readback(PluginHostReadback(second));
    ports.reclaim_readback(PluginHostReadback(reused));
    let foreign = ports.take_readback(&b, 16).unwrap();
    assert!(Arc::ptr_eq(foreign.provider(), &b));
    assert!(ports.readbacks.is_empty());
    ports.reclaim_readback(PluginHostReadback(foreign));
    let shorter = ports.take_readback(&b, 8).unwrap();
    assert_eq!(shorter.buffer().len(), 8);
    assert!(ports.readbacks.is_empty());
    let longer = ports.take_readback(&b, 16).unwrap();
    let (small, large) = (shorter.buffer().as_ptr(), longer.buffer().as_ptr());
    ports.reclaim_readback(PluginHostReadback(shorter));
    ports.reclaim_readback(PluginHostReadback(longer));
    let shorter = ports.take_readback(&b, 8).unwrap();
    let longer = ports.take_readback(&b, 16).unwrap();
    assert_eq!(shorter.buffer().as_ptr(), small);
    assert_eq!(longer.buffer().as_ptr(), large);
    ports.reclaim_readback(PluginHostReadback(shorter));
    ports.reclaim_readback(PluginHostReadback(longer));
    ports.clear();
    assert!(ports.readbacks.is_empty());
}

#[test]
fn host_completion_and_reentrant_allocation_cannot_retire_device_loans() {
    use crate::abi::host;
    let descriptor = memory_info::host_cpu_memory_info();
    let owner = DeviceScratch {
        info: descriptor,
        live: HashSet::new(),
        backing: ScratchBacking::Borrowed(DispatchScratch {
            loans: vec![],
            next: 0,
            refused: false,
        }),
    };
    let mut context = HostKernelContext::device(vec![], vec![], Some(owner));
    let error = context.finish_scratch(true).unwrap_err();
    assert!(error.to_string().contains("Device submission"));
    {
        let scratch = context.device_scratch().unwrap().borrow_mut();
        let api = unsafe { &*host::ort_api() };
        let mut out = ptr::dangling_mut::<c_void>();
        let status = unsafe {
            api.KernelContext_GetScratchBuffer.unwrap()(
                ptr::from_ref(&context).cast(),
                descriptor,
                4,
                &mut out,
            )
        };
        assert!(!status.is_null());
        host::release_status(status);
        assert!(out.is_null());
        assert!(
            matches!(&scratch.backing,ScratchBacking::Borrowed(loans) if !loans.refused && loans.next == 0)
        );
    }
    let owner = context.take_device_scratch();
    assert!(matches!(owner.backing, ScratchBacking::Borrowed(_)));
    assert!(context.device_scratch().is_none());
}
