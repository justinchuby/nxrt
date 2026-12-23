use super::*;
use std::cell::RefCell;

/// Caller-owned stream and allocator from one exact compiled Device runtime.
/// This object and its allocations stay on the creating thread.
pub struct PluginDeviceStream {
    stream: Rc<InvocationStream>,
    allocator: Rc<DeviceAllocator>,
}

/// Exclusive, uninitialized Device backing. Preparing a dispatch consumes
/// the allocation; it cannot alias a published read-only resident tensor.
pub struct PluginDeviceAllocation(DeviceBuffer);

/// One Compute call with its state and all ports prepared on the caller's
/// stream. No Device allocation or transfer is done by the host at enqueue.
pub struct PreparedDeviceDispatch {
    call: Option<BoundCall>,
}

struct BoundCall {
    state: State,
    context: HostKernelContext<'static>,
}

/// A submitted dispatch whose buffers must remain live until the explicit
/// completion fence. Dropping it without fencing quarantines the runtime.
#[must_use = "finish the submitted Device dispatch before releasing its buffers"]
pub struct PendingDeviceDispatch {
    submitted: Option<(BoundCall, Result<()>)>,
}

pub(super) struct DispatchScratch {
    loans: Vec<PluginDeviceAllocation>,
    next: usize,
    refused: bool,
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

struct DispatchReservation<'a>(Option<&'a DeviceBoundary>);

impl<'a> DispatchReservation<'a> {
    fn acquire(boundary: &'a DeviceBoundary, phase: DeviceTransaction) -> Result<Self> {
        let mut guard = boundary.transaction.try_lock().map_err(|error| match error {
            std::sync::TryLockError::WouldBlock => kernel_error(
                "Device transaction is inside another callback; retry after that invocation returns",
            ),
            std::sync::TryLockError::Poisoned(_) => kernel_error(
                "Device transaction lock is poisoned; recreate the runtime before submitting",
            ),
        })?;
        if *guard != DeviceTransaction::Idle {
            return Err(kernel_error(format!(
                "Device runtime is {:?}; finish any active submission or restart after quarantine before using the stream",
                *guard,
            )));
        }
        *guard = phase;
        Ok(Self(Some(boundary)))
    }

    fn leave_pending(mut self) {
        self.0 = None;
    }

    fn quarantine(mut self, owners: impl Sized, error: EpError) -> EpError {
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

impl PluginDeviceStream {
    pub(in crate::abi) fn new(shared: &PluginKernelShared) -> Result<Self> {
        let runtime = &shared.runtime;
        let boundary = runtime.device.as_ref().expect("prepared Device runtime");
        let _reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        let stream = InvocationStream::create(runtime, boundary)?.ok_or_else(|| {
            kernel_error("prebound dispatch requires a stream-aware Device plugin with Flush")
        })?;
        let allocator = DeviceAllocator::create(runtime, boundary.info)?;
        Ok(Self {
            stream: Rc::new(stream),
            allocator,
        })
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

    /// Explicit synchronous readback of a completed allocation from this
    /// runtime. It is not part of dispatch or completion.
    pub fn readback(&self, tensor: &PluginDeviceTensor) -> Result<Vec<u8>> {
        let runtime = &self.stream.runtime;
        let boundary = runtime.device.as_ref().expect("Device stream");
        let reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
        let HostOrtValueStorage::Resident(buffer) = &tensor.0.storage else {
            unreachable!("completed tensor has a resident owner");
        };
        if !Arc::ptr_eq(&buffer.allocator.runtime, runtime) || buffer.info != boundary.info {
            return Err(kernel_error(
                "readback needs a completed tensor from this exact Device runtime; use the tensor's issuing stream",
            ));
        }
        let dtype = DataType::from_onnx(tensor.0.tensor.dtype as _).ok_or_else(|| {
            kernel_error("resident readback received an unknown tensor dtype; bind an output from a compiled numeric Device port")
        })?;
        let shape = tensor
            .0
            .tensor
            .dims
            .as_ref()
            .expect("resident tensor has concrete dimensions")
            .iter()
            .map(|&dim| dim as usize)
            .collect();
        let spec = TensorSpec {
            dtype,
            shape,
            len: buffer.len,
        };
        let mut host = spec.value(HostOrtValueStorage::Staging(HostStaging::new(&spec)?))?;
        let transfer = Transfer::create(runtime)?;
        let action = "explicit Device readback";
        transfer.check_pair(
            action,
            boundary.info.cast(),
            memory_info::host_cpu_memory_info().cast(),
        )?;
        let source = spec.value(HostOrtValueStorage::Resident(buffer.clone()))?;
        if let Err(error) = transfer.copy(0, action, &source, &mut host) {
            return Err(reservation.quarantine((source, host, transfer), error));
        }
        let HostOrtValueStorage::Staging(bytes) = host.storage else {
            unreachable!("explicit Host staging");
        };
        // SAFETY: the Native Device copy without a stream completes before
        // returning; HostStaging owns this initialized range.
        Ok(unsafe { std::slice::from_raw_parts(bytes.ptr(), bytes.len()) }.to_vec())
    }
}

pub(in crate::abi) fn prepare_dispatch(
    shared: &Arc<PluginKernelShared>,
    partition: &Partition,
    stream: &PluginDeviceStream,
    inputs: &[&PluginDeviceTensor],
    outputs: &mut Vec<PluginDeviceAllocation>,
    scratch: &mut Vec<PluginDeviceAllocation>,
) -> Result<PreparedDeviceDispatch> {
    let runtime = &shared.runtime;
    let boundary = runtime.device.as_ref().expect("prepared Device runtime");
    if !Arc::ptr_eq(&stream.stream.runtime, runtime) {
        return Err(kernel_error(
            "dispatch stream belongs to a different Device runtime; use a stream opened by the compiled invocation",
        ));
    }
    if inputs.len() != partition.inputs.len() || outputs.len() != partition.outputs.len() {
        return Err(kernel_error(format!(
            "Device dispatch expects {} inputs and {} outputs, got {} and {}; bind all compiled ports in order",
            partition.inputs.len(),
            partition.outputs.len(),
            inputs.len(),
            outputs.len(),
        )));
    }
    let _reservation =
        DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
    let mut live = HashSet::new();
    let inputs = partition
        .inputs
        .iter()
        .zip(inputs)
        .map(|(spec, input)| {
            let buffer = check_resident_input(runtime, boundary.info, spec, &input.0, &mut live)?;
            spec.value(HostOrtValueStorage::Resident(buffer.clone()))
                .map(Some)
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
    for allocation in scratch.iter() {
        check_allocation(allocation)?;
    }
    let state = State::create(shared)?;
    let outputs = partition
        .outputs
        .iter()
        .zip(std::mem::take(outputs))
        .map(|(spec, output)| output.0.bind(runtime, spec))
        .collect::<Result<_>>()?;
    let mut context = HostKernelContext::device(inputs, outputs);
    context.stream = Some(ComputeStream::Shared(stream.stream.clone()));
    context.device_scratch = Some(RefCell::new(DeviceScratch {
        info: boundary.info,
        live,
        backing: ScratchBacking::Borrowed(DispatchScratch {
            loans: std::mem::take(scratch),
            next: 0,
            refused: false,
        }),
    }));
    Ok(PreparedDeviceDispatch {
        call: Some(BoundCall { state, context }),
    })
}

impl PreparedDeviceDispatch {
    /// Call the compiled Compute using the bound stream. This bridge does not
    /// flush it. A Compute error still needs an explicit completion fence.
    /// A busy runtime leaves this preparation intact for a later enqueue.
    pub fn enqueue(&mut self) -> Result<PendingDeviceDispatch> {
        let shared = self.call.as_ref().ok_or_else(|| {
            kernel_error("this Device dispatch was already enqueued; prepare another dispatch before submitting again")
        })?.state.shared.clone();
        let runtime = &shared.runtime;
        let boundary = runtime.device.as_ref().expect("prepared Device runtime");
        let reservation =
            DispatchReservation::acquire(boundary, DeviceTransaction::PendingDispatch)?;
        let mut pending = PendingDeviceDispatch {
            submitted: Some((self.call.take().expect("checked Device dispatch"), Ok(()))),
        };
        reservation.leave_pending();
        let (dispatch, result) = pending.submitted.as_mut().expect("pending Device call");
        *result = invoke_device_compute(
            &mut dispatch.context,
            runtime,
            shared.index,
            |context| unsafe { (shared.compute)(shared.info, dispatch.state.raw, context) },
        );
        Ok(pending)
    }
}

impl PendingDeviceDispatch {
    /// Explicitly fence this dispatch's stream. Publish completed residents
    /// only after both Compute and the fence succeed.
    pub fn finish(mut self) -> Result<Vec<PluginDeviceTensor>> {
        let (dispatch, _) = self.submitted.as_ref().expect("pending Device dispatch");
        let shared = dispatch.state.shared.clone();
        let boundary = shared
            .runtime
            .device
            .as_ref()
            .expect("prepared Device runtime");
        let stream = dispatch
            .context
            .stream
            .as_ref()
            .expect("bound Device stream");
        let fence = stream.flush(shared.index);
        let (dispatch, submitted) = self.submitted.take().expect("fenced Device dispatch");
        let reservation = DispatchReservation(Some(boundary));
        if let Err(fence) = fence {
            let error = match submitted {
                Err(error) => kernel_error(format!(
                    "{error}; fencing the failed Device dispatch also failed: {fence}"
                )),
                Ok(()) => fence,
            };
            return Err(reservation.quarantine(dispatch, error));
        }
        let published = submitted.and_then(|()| {
            let scratch = dispatch.context.device_scratch.as_ref().expect("bound scratch").borrow();
            if matches!(&scratch.backing, ScratchBacking::Borrowed(loans) if loans.refused) {
                return Err(kernel_error("Device Compute did not propagate a refused scratch request; withhold the outputs and correct the scratch bindings"));
            }
            dispatch.context.acquired_device_outputs().map(|_| ())
        });
        if let Err(error) = published {
            drop(dispatch);
            return Err(error);
        }
        shared
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let BoundCall { state, context } = dispatch;
        drop(state);
        Ok(context
            .take_device_outputs()
            .into_iter()
            .map(resident_output)
            .collect())
    }
}

impl Drop for PendingDeviceDispatch {
    fn drop(&mut self) {
        if let Some((dispatch, submitted)) = self.submitted.take() {
            let runtime = dispatch.state.shared.runtime.clone();
            let boundary = runtime.device.as_ref().expect("prepared Device runtime");
            let error = submitted.err().unwrap_or_else(|| {
                kernel_error(
                    "pending Device dispatch was dropped without an explicit completion fence",
                )
            });
            let error = DispatchReservation(Some(boundary)).quarantine(dispatch, error);
            eprintln!("{error}");
        }
    }
}
