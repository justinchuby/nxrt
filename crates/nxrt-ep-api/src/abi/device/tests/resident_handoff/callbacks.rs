use super::*;

pub(super) unsafe extern "C" fn certify_mock_compute(
    info: *const ort::OrtNodeComputeInfo,
    stream: usize,
) -> u8 {
    u8::from(
        info.addr() == 6
            && stream != 0
            && (CERTIFIED_STREAM.get() == stream || OTHER_QUEUE.get() == stream),
    )
}

pub(super) fn run_reentry_hook() {
    if let Some(hook) = BOUND_REENTRY.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

// Verify both callbacks without a blocking lock or a panic across FFI.
// A nested stream request must see the reservation, even if the
// caller runs a direct invocation or retains the same replay stream.
pub(super) fn probe_callbacks(shared: &Arc<PluginKernelShared>) -> Rc<Cell<usize>> {
    fn arm(shared: Arc<PluginKernelShared>, hits: Rc<Cell<usize>>) {
        BOUND_REENTRY.with(|slot| {
            slot.replace(Some(Box::new(move || {
                let boundary = shared.runtime.device.as_ref().unwrap();
                if !boundary
                    .transaction
                    .try_lock()
                    .is_ok_and(|phase| *phase == DeviceTransaction::PendingDispatch)
                {
                    return;
                }
                if !bound::PluginDeviceStream::try_open(&shared)
                    .is_err_and(|e| e.to_string().contains("PendingDispatch"))
                {
                    return;
                }
                hits.set(hits.get() + 1);
                if hits.get() == 1 {
                    arm(shared, hits);
                }
            })));
        });
    }
    let hits = Rc::new(Cell::new(0));
    arm(shared.clone(), hits.clone());
    hits
}

pub(super) unsafe extern "C" fn alloc(_: *mut ort::OrtAllocator, bytes: usize) -> *mut c_void {
    if bytes > size_of::<MockAllocation>() {
        return ptr::null_mut();
    }
    DEVICE_ALLOCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if DUPLICATE_NEXT.with(|flag| flag.replace(false)) {
        return LAST_ALLOCATION.with(Cell::get);
    }
    let fill = FIXED_POISON.with(|poison| if poison.get() { 0x7e00_7e00 } else { 0 });
    let token = Box::into_raw(Box::new([fill; 4])).cast();
    LAST_ALLOCATION.with(|last| last.set(token));
    token
}

pub(super) unsafe extern "C" fn free(_: *mut ort::OrtAllocator, data: *mut c_void) {
    if let Some(handoff) = FREE_HANDOFF.with(|slot| slot.borrow_mut().take()) {
        handoff(data);
        return;
    }
    let value = unsafe { Box::from_raw(data.cast::<MockAllocation>()) };
    DEVICE_FREES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if value[0] == SCRATCH_MARKER {
        SCRATCH_FREES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(super) unsafe extern "C" fn info(a: *const ort::OrtAllocator) -> *const ort::OrtMemoryInfo {
    unsafe { (*a.cast::<Allocator>()).info }
}

pub(super) unsafe extern "C" fn create_allocator(
    _: *mut ort::OrtEpFactory,
    info_ptr: *const ort::OrtMemoryInfo,
    _: *const ort::OrtKeyValuePairs,
    out: *mut *mut ort::OrtAllocator,
) -> ort::OrtStatusPtr {
    ALLOCATORS_CREATED.with(|count| count.set(count.get() + 1));
    unsafe {
        *out = Box::into_raw(Box::new(Allocator {
            api: ort::OrtAllocator {
                Alloc: Some(alloc),
                Free: Some(free),
                Info: Some(info),
                ..Default::default()
            },
            info: info_ptr,
        }))
        .cast();
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn release_allocator(
    _: *mut ort::OrtEpFactory,
    raw: *mut ort::OrtAllocator,
) {
    drop(unsafe { Box::from_raw(raw.cast::<Allocator>()) });
}

pub(super) unsafe extern "C" fn handle(raw: *mut ort::OrtSyncStreamImpl) -> *mut c_void {
    raw.cast()
}

pub(super) unsafe extern "C" fn flush(raw: *mut ort::OrtSyncStreamImpl) -> ort::OrtStatusPtr {
    run_reentry_hook();
    FLUSHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if FAIL_FLUSH.load(std::sync::atomic::Ordering::Relaxed) {
        return status_error("fake flush could not prove completion");
    }
    // SAFETY: this mock callback owns exclusive access to its stream.
    let stream = unsafe { &mut *raw.cast::<Stream>() };
    if stream.forwarded && stream.work.pending[0].is_null() && stream.queued.is_empty() {
        stream.forwarded = false;
        return ptr::null_mut();
    }
    let producer = stream.producer;
    if !producer.is_null() {
        if unsafe { *producer } != 42 {
            return status_error("external producer was not retained through flush");
        }
        if stream.work.pending[0].is_null() && stream.queued.is_empty() {
            return ptr::null_mut();
        }
    }
    for work in stream
        .queued
        .drain(..)
        .chain([std::mem::take(&mut stream.work)])
    {
        if !work.rejected_before_scratch
            && (work.scratch.is_null() || unsafe { *work.scratch } != SCRATCH_MARKER)
        {
            return status_error("fake compute scratch was not retained through flush");
        }
        if work.pending[0].is_null() {
            return status_error("fake compute did not submit to this stream");
        }
        if work.recording.is_null() || unsafe { *work.recording } != STATE_MARKER {
            return status_error("fake submitted graph state was not retained through flush");
        }
        for (index, value) in work.pending.into_iter().enumerate() {
            if !value.is_null() {
                unsafe {
                    if !work.source.is_null() {
                        *value = *work.source + index as u32 * 10;
                    }
                    *value += 1;
                };
            }
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn certify_edge(
    from: *const ort::OrtNodeComputeInfo,
    src: usize,
    to: *const ort::OrtNodeComputeInfo,
    dst: usize,
) -> u8 {
    u8::from(
        QUEUE_FAULT.get() != QueueFault::Decline
            && from.addr() == 6
            && to.addr() == 6
            && ((src, dst) == (CERTIFIED_STREAM.get(), OTHER_QUEUE.get())
                || (src, dst) == (OTHER_QUEUE.get(), CERTIFIED_STREAM.get())),
    )
}

pub(super) unsafe extern "C" fn create_notification(
    stream: *mut ort::OrtSyncStreamImpl,
    out: *mut *mut ort::OrtSyncNotificationImpl,
) -> ort::OrtStatusPtr {
    let notification = Box::new(Notification {
        table: ort::OrtSyncNotificationImpl {
            ort_version_supported: ort::ORT_API_VERSION,
            Release: Some(release_notification),
            Activate: Some(activate),
            WaitOnDevice: if QUEUE_FAULT.get() == QueueFault::Incomplete
                && stream.addr() == OTHER_QUEUE.get()
            {
                None
            } else {
                Some(wait)
            },
            WaitOnHost: None,
        },
        source: stream.cast(),
        active: false,
    });
    NOTIFICATIONS.set(NOTIFICATIONS.get() + 1);
    unsafe { *out = Box::into_raw(notification).cast() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn release_notification(raw: *mut ort::OrtSyncNotificationImpl) {
    NOTIFICATIONS.set(NOTIFICATIONS.get() - 1);
    drop(unsafe { Box::from_raw(raw.cast::<Notification>()) });
}

pub(super) unsafe extern "C" fn activate(
    raw: *mut ort::OrtSyncNotificationImpl,
) -> ort::OrtStatusPtr {
    if QUEUE_FAULT.get() == QueueFault::Activate {
        return status_error("failed producer notification");
    }
    unsafe { (*raw.cast::<Notification>()).active = true };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn wait(
    raw: *mut ort::OrtSyncNotificationImpl,
    target: *mut ort::OrtSyncStream,
) -> ort::OrtStatusPtr {
    let event = unsafe { &mut *raw.cast::<Notification>() };
    if !event.active || target.is_null() || target.cast() == event.source {
        return status_error("expected activated producer and distinct consumer");
    }
    // Move deferred work into the waiting queue. No value becomes
    // readable until Flush, including on a return to the first queue.
    let src = unsafe { &mut *event.source };
    let dst = unsafe { &mut *target.cast::<Stream>() };
    if src.work.pending[0].is_null() || !dst.work.pending[0].is_null() {
        return status_error("unexpected queue handoff order");
    }
    dst.queued.append(&mut src.queued);
    dst.work = std::mem::take(&mut src.work);
    src.forwarded = true;
    WAITS.set(WAITS.get() + 1);
    if QUEUE_FAULT.get() == QueueFault::Wait {
        return status_error("failed after enqueueing wait");
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn release_stream(raw: *mut ort::OrtSyncStreamImpl) {
    drop(unsafe { Box::from_raw(raw.cast::<Stream>()) });
}

pub(super) unsafe extern "C" fn create_stream(
    _: *mut ort::OrtEpFactory,
    _: *const ort::OrtMemoryDevice,
    _: *const ort::OrtKeyValuePairs,
    out: *mut *mut ort::OrtSyncStreamImpl,
) -> ort::OrtStatusPtr {
    let raw = Box::into_raw(Box::new(Stream {
        api: ort::OrtSyncStreamImpl {
            ort_version_supported: ort::ORT_API_VERSION,
            GetHandle: Some(handle),
            Flush: Some(flush),
            Release: Some(release_stream),
            CreateNotification: Some(create_notification),
            ..Default::default()
        },
        work: MockSubmission::default(),
        queued: Vec::new(),
        forwarded: false,
        producer: ptr::null_mut(),
    }))
    .cast::<ort::OrtSyncStreamImpl>();
    LAST_STREAM.with(|last| last.set(raw.addr()));
    unsafe { *out = raw };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn stream_aware(_: *const ort::OrtEpFactory) -> bool {
    true
}

pub(super) unsafe extern "C" fn can_copy(
    _: *const ort::OrtDataTransferImpl,
    src: *const ort::OrtMemoryDevice,
    dst: *const ort::OrtMemoryDevice,
) -> bool {
    let (src, dst) = (
        memory_info::memory_device(src),
        memory_info::memory_device(dst),
    );
    let cpu = Some(memory_info::host_cpu_memory_device());
    (src == cpu && dst.is_some_and(|d| d.vendor == 42))
        || (dst == cpu && src.is_some_and(|d| d.vendor == 42))
}

pub(super) unsafe extern "C" fn copy(
    _: *mut ort::OrtDataTransferImpl,
    src: *mut *const ort::OrtValue,
    dst: *mut *mut ort::OrtValue,
    streams: *mut *mut ort::OrtSyncStream,
    count: usize,
) -> ort::OrtStatusPtr {
    if count != 1 || (!streams.is_null() && unsafe { (*streams).is_null() }) {
        return status_error("fake transfer requires one tensor and a live stream if supplied");
    }
    if streams.is_null() && FAIL_READBACK.load(std::sync::atomic::Ordering::Relaxed) {
        return status_error("fake readback failure");
    }
    let api = unsafe { &*host::ort_api() };
    let (mut src_data, mut dst_data) = (ptr::null(), ptr::null_mut());
    unsafe {
        let status = api.GetTensorData.unwrap()(*src, &mut src_data);
        if !status.is_null() {
            return status;
        }
        let status = api.GetTensorMutableData.unwrap()(*dst, &mut dst_data);
        if !status.is_null() {
            return status;
        }
        let source = super::super::super::super::ffi_helpers::ort_value_from_ptr(*src);
        let destination = super::super::super::super::ffi_helpers::ort_value_from_ptr(*dst);
        if source.byte_len() != destination.byte_len()
            || source.byte_len() > size_of::<MockAllocation>()
        {
            return status_error(
                "fake transfer needs equal logical views within the mock allocation",
            );
        }
        ptr::copy_nonoverlapping(
            src_data.cast::<u8>(),
            dst_data.cast::<u8>(),
            source.byte_len(),
        );
        if streams.is_null() {
            REFILL_SOURCE.with(|source| source.set(src_data.addr()));
            LAST_SYNC_DESTINATION.with(|destination| destination.set(dst_data.addr()));
        }
        if !streams.is_null() && source.tensor.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 {
            FIXED_UPLOAD.with_borrow_mut(|upload| {
                *upload = Some((
                    src_data.addr(),
                    dst_data.addr(),
                    std::slice::from_raw_parts(src_data.cast::<u8>(), source.byte_len()).to_vec(),
                ));
            });
        }
    }
    let counter = if streams.is_null() {
        &SYNCHRONOUS_COPIES
    } else {
        &UPLOADS
    };
    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn release_transfer(raw: *mut ort::OrtDataTransferImpl) {
    drop(unsafe { Box::from_raw(raw) });
}

pub(super) unsafe extern "C" fn create_transfer(
    _: *mut ort::OrtEpFactory,
    out: *mut *mut ort::OrtDataTransferImpl,
) -> ort::OrtStatusPtr {
    unsafe {
        TRANSFERS_CREATED.with(|count| count.set(count.get() + 1));
        *out = Box::into_raw(Box::new(ort::OrtDataTransferImpl {
            ort_version_supported: ort::ORT_API_VERSION,
            CanCopy: Some(can_copy),
            CopyTensors: Some(copy),
            Release: Some(release_transfer),
        }))
    };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn create_state(
    _: *mut ort::OrtNodeComputeInfo,
    _: *mut ort::OrtNodeComputeContext,
    state: *mut *mut c_void,
) -> ort::OrtStatusPtr {
    unsafe { *state = Box::into_raw(Box::new(STATE_MARKER)).cast() };
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn release_state(_: *mut ort::OrtNodeComputeInfo, state: *mut c_void) {
    drop(unsafe { Box::from_raw(state.cast::<u32>()) });
    STATE_RELEASES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(super) unsafe extern "C" fn compute(
    info: *mut ort::OrtNodeComputeInfo,
    state: *mut c_void,
    ctx: *mut ort::OrtKernelContext,
) -> ort::OrtStatusPtr {
    COMPUTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    run_reentry_hook();
    let api = unsafe { &*host::ort_api() };
    let (mut input, mut output, mut src, mut dst, mut stream) = (
        ptr::null(),
        ptr::null_mut(),
        ptr::null(),
        ptr::null_mut(),
        ptr::null_mut(),
    );
    unsafe {
        for status in [
            api.KernelContext_GetInput.unwrap()(ctx, 0, &mut input),
            api.KernelContext_GetOutput.unwrap()(ctx, 0, [1_i64].as_ptr(), 1, &mut output),
            api.GetTensorData.unwrap()(input, &mut src),
            api.GetTensorMutableData.unwrap()(output, &mut dst),
            api.KernelContext_GetGPUComputeStream.unwrap()(ctx, &mut stream),
        ] {
            if !status.is_null() {
                return status;
            }
            let certified =
                super::super::super::super::device_submission::certified_stream(api, ctx);
            if certified.ok().map(std::num::NonZeroUsize::get) != Some(stream.addr()) {
                return status_error("fake Device submission did not certify the exact stream");
            }
        }
        (*stream.cast::<Stream>()).start(state);
        if matches!(
            super::super::super::super::ffi_helpers::ort_value_from_ptr(input).storage,
            HostOrtValueStorage::Resident(_) | HostOrtValueStorage::ExternalDevice { .. }
        ) {
            let mut writable = ptr::null_mut();
            let status = api.GetTensorMutableData.unwrap()(input.cast_mut(), &mut writable);
            if status.is_null() || !writable.is_null() {
                return status_error("fake resident input was writable");
            }
            api.ReleaseStatus.unwrap()(status);
        }
        (*stream.cast::<Stream>()).work.source = src.cast();
        (*stream.cast::<Stream>()).work.pending[0] = dst.cast();
        if info.addr() == 6 {
            // Scratch-free Compute used by the fixed-sequence fixture.
            (*stream.cast::<Stream>()).work.rejected_before_scratch = true;
            return ptr::null_mut();
        }
        let mut descriptor = ptr::null();
        let status = api.GetTensorMemoryInfo.unwrap()(output, &mut descriptor);
        if !status.is_null() {
            return status;
        }
        let mut scratch = ptr::null_mut();
        let status = api.KernelContext_GetScratchBuffer.unwrap()(
            ctx,
            descriptor,
            size_of::<u32>(),
            &mut scratch,
        );
        if !status.is_null() {
            (*stream.cast::<Stream>()).work.rejected_before_scratch = true;
            return status;
        }
        if scratch.is_null() || scratch == dst {
            return status_error("fake scratch must have distinct storage");
        }
        *scratch.cast::<u32>() = SCRATCH_MARKER;
        (*stream.cast::<Stream>()).work.scratch = scratch.cast();
        FIRST_SCRATCH.with(|slot| slot.set(scratch.addr()));
        if let Some(bytes) = EXTRA_SCRATCH.with(Cell::get) {
            let mut extra = ptr::null_mut();
            let status =
                api.KernelContext_GetScratchBuffer.unwrap()(ctx, descriptor, bytes, &mut extra);
            if !status.is_null() {
                return status;
            }
            if extra.is_null() || extra == scratch || extra == dst {
                return status_error("extra scratch must have distinct storage");
            }
        }
        if info.addr() == 5 {
            // This fixture intentionally ignores the failure after
            // the first successful workspace allocation.
            // The budgeted path rejects 5 bytes after its first loan.
            // The ordinary path reaches the mock allocator's 16-byte limit.
            for bytes in [5, 4, 17] {
                let status = api.KernelContext_GetScratchBuffer.unwrap()(
                    ctx,
                    descriptor,
                    bytes,
                    &mut scratch,
                );
                if !status.is_null() {
                    api.ReleaseStatus.unwrap()(status);
                }
            }
        }
        let mut count = 0;
        let status = api.KernelContext_GetOutputCount.unwrap()(ctx, &mut count);
        if !status.is_null() {
            return status;
        }
        if info.addr() == 4 {
            return status_error("fake Compute failed with unproven completion");
        }
        if count == 2 && info.addr() != 2 {
            let mut second = ptr::null_mut();
            let extent = [if info.addr() == 3 { 2_i64 } else { 1 }];
            let status = api.KernelContext_GetOutput.unwrap()(
                ctx,
                1,
                extent.as_ptr(),
                extent.len(),
                &mut second,
            );
            if !status.is_null() {
                return status;
            }
            let mut second_data = ptr::null_mut();
            let status = api.GetTensorMutableData.unwrap()(second, &mut second_data);
            if !status.is_null() {
                return status;
            }
            if second_data == dst {
                return status_error("fake outputs alias");
            }
            (*stream.cast::<Stream>()).work.pending[1] = second_data.cast();
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn compute_replay(
    info: *mut ort::OrtNodeComputeInfo,
    state: *mut c_void,
    ctx: *mut ort::OrtKernelContext,
) -> ort::OrtStatusPtr {
    run_reentry_hook();
    let api = unsafe { &*host::ort_api() };
    let Ok(Some(binding)) =
        (unsafe { super::super::super::super::device_submission::certified_replay(api, ctx) })
    else {
        return status_error("mock replay requires the live retained context");
    };
    if binding.plan != info.addr() {
        return status_error("mock replay received another compiled plan");
    }
    let mut stream = ptr::null_mut();
    let status = unsafe { api.KernelContext_GetGPUComputeStream.unwrap()(ctx, &mut stream) };
    if !status.is_null() {
        return status;
    }
    if stream.addr() != binding.stream {
        return status_error("mock replay token does not identify the exact stream");
    }
    let stream = stream.cast::<Stream>();
    let (mut seed, mut prior, mut host_output, mut successor) =
        (ptr::null(), ptr::null(), ptr::null_mut(), ptr::null_mut());
    let (mut seed_data, mut prior_data, mut host_data, mut successor_data) =
        (ptr::null(), ptr::null(), ptr::null_mut(), ptr::null_mut());
    unsafe {
        for status in [
            api.KernelContext_GetInput.unwrap()(ctx, 0, &mut seed),
            api.KernelContext_GetInput.unwrap()(ctx, 1, &mut prior),
            api.GetTensorData.unwrap()(seed, &mut seed_data),
            api.GetTensorData.unwrap()(prior, &mut prior_data),
            api.KernelContext_GetOutput.unwrap()(ctx, 0, [1_i64].as_ptr(), 1, &mut host_output),
            api.GetTensorMutableData.unwrap()(host_output, &mut host_data),
        ] {
            if !status.is_null() {
                return status;
            }
        }
        let mut descriptor = ptr::null();
        let status = api.GetTensorMemoryInfo.unwrap()(host_output, &mut descriptor);
        if !status.is_null() {
            return status;
        }
        let token = *seed_data.cast::<u32>();
        *host_data.cast::<u32>() = token;
        (*stream).start(state);
        (*stream).work.pending = [host_data.cast(), ptr::null_mut()];
        (*stream).work.rejected_before_scratch = token == 92;
        let scratch =
            match super::super::super::super::device_submission::ReplayScratchAllocator::discover(
                api, ctx,
            ) {
                Ok(allocator) => allocator,
                Err(error) => return status_error(&error),
            };
        let seal = crate::device_recording::ReplayIndexSeal {
            input: 0,
            onnx_dtype: DataType::Int32.to_onnx(),
            rows: 128,
        };
        if !scratch.verify_index(seal, seed_data.addr())
            || scratch.verify_index(seal, prior_data.addr())
            || scratch.verify_index(
                crate::device_recording::ReplayIndexSeal { rows: 129, ..seal },
                seed_data.addr(),
            )
            || scratch.verify_index(
                crate::device_recording::ReplayIndexSeal { input: 1, ..seal },
                seed_data.addr(),
            )
        {
            return status_error(
                "mock retained index seal did not distinguish exact port, address and table bound",
            );
        }
        if token == 92 {
            return match scratch.allocate(descriptor, 1, DataType::Uint8.to_onnx(), 1) {
                Ok(_) => status_error("mock unexpectedly accepted swapped scratch"),
                Err(error) => status_error(&error),
            };
        }
        let first = match scratch.allocate(descriptor, 0, DataType::Uint32.to_onnx(), 4) {
            Ok(ptr) => ptr,
            Err(error) => return status_error(&error),
        };
        *first.cast::<u32>() = SCRATCH_MARKER;
        (*stream).work.scratch = first.cast();
        if token == 99 {
            return status_error("fake retained Compute failed after partial recording");
        }
        if token != 90 {
            let (slot, dtype, bytes) = match token {
                91 => (0, DataType::Uint32, 4),
                93 => (1, DataType::Uint8, 2),
                94 => (1, DataType::Bool, 1),
                _ => (1, DataType::Uint8, 1),
            };
            match scratch.allocate(descriptor, slot, dtype.to_onnx(), bytes) {
                Ok(second) if second != first => {}
                Ok(_) => return status_error("mock typed scratch ports alias"),
                Err(error) => return status_error(&error),
            }
        }
        if token == 98 {
            // Report success and fence normally, but never acquire a successor.
            return ptr::null_mut();
        }
        let len = super::super::super::super::ffi_helpers::ort_value_from_ptr(prior).byte_len();
        let status = api.KernelContext_GetOutput.unwrap()(
            ctx,
            1,
            [(len + 1) as i64].as_ptr(),
            1,
            &mut successor,
        );
        if !status.is_null() {
            return status;
        }
        let status = api.GetTensorMutableData.unwrap()(successor, &mut successor_data);
        if !status.is_null() {
            return status;
        }
        ptr::copy_nonoverlapping(prior_data.cast::<u8>(), successor_data.cast::<u8>(), len);
        *successor_data.cast::<u8>().add(len) = token as u8;
        if token == 96 {
            // Typed requests past the compiled list cannot be ignored either.
            if scratch
                .allocate(descriptor, 2, DataType::Uint8.to_onnx(), 1)
                .is_ok()
            {
                return status_error("extra typed scratch unexpectedly succeeded");
            }
            return ptr::null_mut();
        }
        if token == 95 {
            // All compiled scratch slots and outputs are present.
            // A broken EP ignores a further, untyped refusal.
            let mut rejected = ptr::dangling_mut::<c_void>();
            let status =
                api.KernelContext_GetScratchBuffer.unwrap()(ctx, descriptor, 4, &mut rejected);
            if status.is_null() || !rejected.is_null() {
                return status_error("untyped scratch unexpectedly succeeded on replay");
            }
            api.ReleaseStatus.unwrap()(status);
            return ptr::null_mut();
        }
    }
    REPLAY_CALLS.with_borrow_mut(|calls| {
        calls.push((
            binding,
            prior_data.addr(),
            successor_data.addr(),
            state.addr(),
        ))
    });
    ptr::null_mut()
}

pub(super) unsafe extern "C" fn compute_fixed_pair(
    info: *mut ort::OrtNodeComputeInfo,
    state: *mut c_void,
    ctx: *mut ort::OrtKernelContext,
) -> ort::OrtStatusPtr {
    FIXED_COMPUTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: all ABI objects are confined to this mock Compute call.
    unsafe {
        let api = &*host::ort_api();
        let Ok(Some(binding)) =
            super::super::super::super::device_submission::certified_replay(api, ctx)
        else {
            return status_error("fixed fixture requires the retained context");
        };
        let mut stream = ptr::null_mut();
        let status = api.KernelContext_GetGPUComputeStream.unwrap()(ctx, &mut stream);
        if !status.is_null() {
            return status;
        }
        if binding.plan != info.addr() || binding.stream != stream.addr() {
            return status_error("fixed fixture received a foreign plan or stream");
        }
        let mut sources = [ptr::null(); 6];
        let mut data = [ptr::null(); 6];
        for (port, (value, address)) in sources.iter_mut().zip(&mut data).enumerate() {
            let status = api.KernelContext_GetInput.unwrap()(ctx, port, value);
            if !status.is_null() {
                return status;
            }
            let status = api.GetTensorData.unwrap()(*value, address);
            if !status.is_null() {
                return status;
            }
        }
        let positions_value =
            super::super::super::super::ffi_helpers::ort_value_from_ptr(sources[5]);
        let positions =
            std::slice::from_raw_parts(data[5].cast::<u8>(), positions_value.byte_len());
        if !FIXED_UPLOAD.with_borrow(|upload| {
            upload.as_ref().is_some_and(|(_, destination, copied)| {
                *destination == data[5].addr() && copied.as_slice() == positions
            })
        }) {
            return status_error("fixed recorder did not receive the exact staged position bytes");
        }
        let query = positions.len() / 8;
        let start = i64::from_ne_bytes(positions[..8].try_into().unwrap()) as usize;
        let end = start + query;
        let fault = *data[4].cast::<f32>();
        let writer =
            |output, shape: &[i64]| -> std::result::Result<*mut c_void, ort::OrtStatusPtr> {
                let mut value = ptr::null_mut();
                let status = api.KernelContext_GetOutput.unwrap()(
                    ctx,
                    output,
                    shape.as_ptr(),
                    shape.len(),
                    &mut value,
                );
                if !status.is_null() {
                    return Err(status);
                }
                let mut dst = ptr::null_mut();
                let status = api.GetTensorMutableData.unwrap()(value, &mut dst);
                if !status.is_null() {
                    return Err(status);
                }
                Ok(dst)
            };
        let y = match writer(2, &[1, 1, query as i64, 1]) {
            Ok(y) => y.cast::<u32>(),
            Err(status) => return status,
        };
        *y = 0;
        let stream = stream.cast::<Stream>();
        (*stream).start(state);
        (*stream).work.pending = [y, ptr::null_mut()];
        (*stream).work.rejected_before_scratch = true; // No scratch required by this recorder.
        for operand in [sources[0], sources[1], sources[5]] {
            let mut write = ptr::null_mut();
            let status = api.GetTensorMutableData.unwrap()(operand.cast_mut(), &mut write);
            if status.is_null() || !write.is_null() {
                return status_error("fixed recorder received writable carry or positions");
            }
            if fault == -2.0 && operand == sources[5] {
                return status;
            }
            api.ReleaseStatus.unwrap()(status);
        }
        let mut sum = 0;
        for side in 0..2 {
            let dst = match writer(side, &[1, 1, 6, 1]) {
                Ok(dst) => dst.cast::<u16>(),
                Err(status) => return status,
            };
            let append = APPEND_AUDIT.with_borrow(Option::is_some);
            if append {
                if data[side] != dst.cast::<c_void>().cast_const() {
                    return status_error("append writer lost the original cache");
                }
            } else {
                if data.contains(&dst.cast::<c_void>().cast_const()) {
                    return status_error("fixed successor aliases a recorder input");
                }
                ptr::copy_nonoverlapping(data[side].cast::<u16>(), dst, start);
            }
            ptr::copy_nonoverlapping(data[side + 2].cast::<u16>(), dst.add(start), query);
            if append {
                // The test allocator filled all six cells with sentinels.
                APPEND_AUDIT.with_borrow_mut(|audit| {
                    audit.as_mut().unwrap()[side]
                        .copy_from_slice(std::slice::from_raw_parts(dst, 6))
                });
            }
            sum += std::slice::from_raw_parts(dst, end)
                .iter()
                .copied()
                .map(u32::from)
                .sum::<u32>();
            if side == 0 && fault == -1.0 {
                return status_error("fixed Compute failed after writing K only");
            }
            if side == 0 && fault == -3.0 {
                return ptr::null_mut(); // Missing V is detected after Flush.
            }
        }
        // The mock Flush increments the first Host output word.
        *y = sum;
        for row in 1..query {
            *y.add(row) = sum;
        }
        ptr::null_mut()
    }
}
