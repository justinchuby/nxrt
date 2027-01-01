mod callbacks;
use super::*;
use callbacks::*;

use std::cell::Cell;

type MockAllocation = [u32; 4];
type ReentryHook = Box<dyn FnOnce()>;
type FreeHandoff = Box<dyn FnOnce(*mut c_void)>;
thread_local! {
    static BOUND_REENTRY: RefCell<Option<ReentryHook>> = const { RefCell::new(None) };
    static FREE_HANDOFF: RefCell<Option<FreeHandoff>> = const { RefCell::new(None) };
    static LAST_ALLOCATION: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
    static DUPLICATE_NEXT: Cell<bool> = const { Cell::new(false) };
    static LAST_STREAM: Cell<usize> = const { Cell::new(0) };
    static CERTIFIED_STREAM: Cell<usize> = const { Cell::new(0) };
    static OTHER_QUEUE: Cell<usize> = const { Cell::new(0) };
    static QUEUE_FAULT: Cell<QueueFault> = const { Cell::new(QueueFault::None) };
    static NOTIFICATIONS: Cell<usize> = const { Cell::new(0) };
    static WAITS: Cell<usize> = const { Cell::new(0) };
    static REFILL_SOURCE: Cell<usize> = const { Cell::new(0) };
    static TRANSFERS_CREATED: Cell<usize> = const { Cell::new(0) };
    static ALLOCATORS_CREATED: Cell<usize> = const { Cell::new(0) };
    static EXTRA_SCRATCH: Cell<Option<usize>> = const {Cell::new(None)};
    static FIRST_SCRATCH: Cell<usize> = const {Cell::new(0)};
    static LAST_SYNC_DESTINATION: Cell<usize> = const { Cell::new(0) };
}

#[repr(C)]
struct Allocator {
    api: ort::OrtAllocator,
    info: *const ort::OrtMemoryInfo,
}

#[repr(C)]
struct Stream {
    api: ort::OrtSyncStreamImpl,
    work: MockSubmission,
    queued: Vec<MockSubmission>,
    forwarded: bool,
    producer: *mut u32,
}
#[derive(Default)]
struct MockSubmission {
    source: *const u32,
    pending: [*mut u32; 2],
    scratch: *mut u32,
    recording: *const u32,
    rejected_before_scratch: bool,
}
impl Stream {
    fn start(&mut self, state: *mut c_void) {
        if !self.work.pending[0].is_null() {
            self.queued.push(std::mem::take(&mut self.work));
        }
        self.work.recording = state.cast();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QueueFault {
    None,
    Decline,
    Incomplete,
    Activate,
    Wait,
    Fence,
}

#[repr(C)]
struct Notification {
    table: ort::OrtSyncNotificationImpl,
    source: *mut Stream,
    active: bool,
}

static UPLOADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const SCRATCH_MARKER: u32 = 0x9fa0_1234;
const STATE_MARKER: u32 = 0x4c1a_7979;
static STATE_RELEASES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SCRATCH_FREES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static DEVICE_FREES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static DEVICE_ALLOCS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static COMPUTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FLUSHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FAIL_FLUSH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static FAIL_READBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SYNCHRONOUS_COPIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static REPLAY_CALLS: std::cell::RefCell<Vec<(crate::device_recording::ReplaySubmission, usize, usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static FIXED_UPLOAD: RefCell<Option<(usize, usize, Vec<u8>)>> =
        const { RefCell::new(None) };
    static FIXED_POISON: Cell<bool> = const { Cell::new(false) };
    static APPEND_AUDIT: RefCell<Option<[[u16; 6]; 2]>> = const { RefCell::new(None) };
}

static FIXED_COMPUTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// A single transaction exercises the same device owner through failure,
// rollback and teardown. Keep callbacks separate from the ordered assertions.
#[test]
#[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
fn resident_handoff_and_legacy_readback_use_distinct_transfer_modes() {
    let mut memory = ptr::null_mut();
    assert!(
        unsafe {
            memory_info::create(
                c"Fake".as_ptr(),
                ort::OrtMemoryInfoDeviceType_GPU,
                42,
                0,
                ort::OrtDeviceMemoryType_DEFAULT,
                4,
                ort::OrtDeviceAllocator,
                &mut memory,
            )
        }
        .is_null()
    );
    let mut factory = ort::OrtEpFactory {
        IsStreamAware: Some(stream_aware),
        CreateSyncStreamForDevice: Some(create_stream),
        CreateAllocator: Some(create_allocator),
        ReleaseAllocator: Some(release_allocator),
        CreateDataTransfer: Some(create_transfer),
        ..Default::default()
    };
    let mut ep = ort::OrtEp::default();
    let image = super::super::super::code::NativeCodeImage::current_process();
    let runtime = |factory, ep, device| PluginRuntime {
        initializer_owners: vec![],
        path: "fake-resident".into(),
        lib: image.clone(),
        factory,
        ep,
        release_factory: None,
        compute_infos: vec![],
        registered_device: None,
        device,
    };
    let shared = |runtime, mode| {
        let spec = TensorSpec {
            dtype: DataType::Uint32,
            shape: vec![1],
            len: 4,
        };
        Arc::new(PluginKernelShared {
            runtime,
            info: ptr::without_provenance_mut(mode),
            semantic_state: super::super::super::semantic_state::Declaration::Stateless,
            compute_context: super::super::super::host::HostNodeComputeContext(c"fake".to_owned()),
            create_state,
            compute,
            release_state: Some(release_state),
            states: Mutex::new(HashMap::new()),
            index: 0,
            calls: Default::default(),
            device_label: "fake".into(),
            host_provider: staging_provider(),
            resource_domain: None,
            bound_resources: None,
            scratch_peak: Default::default(),
            input_bindings: super::super::super::host::CompiledInputBindings::default(),
            context_scratch: Mutex::new(Vec::new()),
            ports: super::super::super::CompiledPorts::Device(DeviceGeometry::Static(Partition {
                inputs: vec![TensorSpec {
                    dtype: DataType::Uint32,
                    shape: vec![1],
                    len: 4,
                }],
                outputs: vec![spec; if matches!(mode, 0 | 6) { 1 } else { 2 }],
            })),
        })
    };
    for stream_aware in [false, true] {
        let device = DeviceBoundary::new(memory, stream_aware, DeviceAccess::Resident);
        let owner = Arc::new(runtime(&mut factory, &mut ep, Some(device)));
        check_readback_admission(&shared(owner, 0));
    }
    let boundary = || Some(DeviceBoundary::new(memory, true, DeviceAccess::Resident));
    let owner = Arc::new(runtime(&mut factory, &mut ep, boundary()));
    let kernel = super::super::super::PluginCompiledKernel {
        shared: shared(owner.clone(), 0),
    };
    let resident_only = [PluginOutputDisposition::Resident; 2];
    let invocation = kernel
        .prepare_device_invocation(&resident_only[..1])
        .unwrap();
    let run_single = |input| {
        let mut outputs = invocation.run(vec![input], None)?;
        assert_eq!(outputs.len(), 1);
        let Some(PluginDeviceOutput::Resident(output)) = outputs.pop() else {
            panic!("expected a resident output");
        };
        Ok::<_, EpError>(output)
    };
    let seed = 42_u32.to_ne_bytes();
    let hits = probe_callbacks(&kernel.shared);
    let first = run_single(PluginDeviceInput::Host(&seed)).unwrap();
    assert_eq!(
        hits.get(),
        2,
        "direct Compute and Flush must reject reentry"
    );
    assert_eq!(SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed), 1);
    for _ in 0..2 {
        let second = run_single(PluginDeviceInput::Resident(&first)).unwrap();
        let HostOrtValueStorage::Resident(buffer) = &second.0.storage else {
            unreachable!()
        };
        assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 44);
    }
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(
        SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    let input = 80_u32;
    let mut output = 0_u32;
    let input = TensorView::new(
        crate::tensor::DevicePtr(ptr::from_ref(&input).cast()),
        DataType::Uint32,
        &[1],
        &[1],
        DeviceId::cpu(),
    );
    let out = TensorMut::new(
        crate::tensor::DevicePtrMut(ptr::from_mut(&mut output).cast()),
        DataType::Uint32,
        &[1],
        &[1],
        DeviceId::cpu(),
    );
    let hits = probe_callbacks(&kernel.shared);
    execute(
        &kernel.shared,
        kernel
            .shared
            .ports
            .device()
            .unwrap()
            .static_partition()
            .unwrap(),
        &[input],
        &mut [out],
    )
    .unwrap();
    assert_eq!(
        hits.get(),
        2,
        "staged Compute and Flush must reject reentry"
    );
    assert_eq!(output, 81);
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(
        SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
        2
    );
    {
        use std::sync::atomic::Ordering::Relaxed;
        let stream = Rc::new(invocation.open_device_stream().unwrap());
        let second_stream = invocation.open_device_stream().unwrap();
        let loan = stream.allocate(4).unwrap();
        let frees = DEVICE_FREES.load(Relaxed);
        DUPLICATE_NEXT.with(|flag| flag.set(true));
        let error = second_stream.allocate(4).err().unwrap().to_string();
        assert!(error.contains("same live token twice"), "{error}");
        assert_eq!(
            DEVICE_FREES.load(Relaxed),
            frees,
            "a duplicate token is not a second owner"
        );
        drop(loan);
        assert_eq!(DEVICE_FREES.load(Relaxed), frees + 1);
        let HostOrtValueStorage::Resident(prior) = &first.0.storage else {
            panic!("expected resident input from the legacy invocation");
        };
        LAST_ALLOCATION.with(|last| last.set(prior.token));
        DUPLICATE_NEXT.with(|flag| flag.set(true));
        let error = second_stream.allocate(4).err().unwrap().to_string();
        assert!(error.contains("same live token twice"), "{error}");
        assert_eq!(DEVICE_FREES.load(Relaxed), frees + 1);
        let reusable = stream.allocate(4).unwrap();
        let replacement = Rc::new(RefCell::new(None));
        let issued = replacement.clone();
        FREE_HANDOFF.with(|slot| {
            slot.replace(Some(Box::new(move |released| {
                LAST_ALLOCATION.with(|last| last.set(released));
                DUPLICATE_NEXT.with(|flag| flag.set(true));
                *issued.borrow_mut() = Some(second_stream.allocate(4).unwrap());
            })));
        });
        drop(reusable);
        drop(
            replacement
                .borrow_mut()
                .take()
                .expect("allocator reused its released token"),
        );
        let resolved = invocation.resolve_resident(None).unwrap();
        let prepare = |scratch_bytes| {
            resolved
                .prepare_dispatch(
                    &stream,
                    [Ok(&first)],
                    &mut vec![stream.allocate(4).unwrap()],
                    &mut vec![stream.allocate(scratch_bytes).unwrap()],
                )
                .unwrap()
        };
        let mut output = vec![stream.allocate(4).unwrap()];
        let slots = output.as_ptr();
        let mut scratch = vec![stream.allocate(4).unwrap()];
        for (inputs, cause) in [
            (vec![], "missing input 0"),
            (vec![Ok(&first), Ok(&first)], "remove extra bindings"),
            (
                vec![Err(kernel_error("missing resident feed"))],
                "missing resident feed",
            ),
        ] {
            let error = resolved
                .prepare_dispatch(&stream, inputs, &mut output, &mut scratch)
                .err()
                .unwrap();
            assert!(error.to_string().contains(cause), "{error}");
            assert_eq!((output.len(), scratch.len()), (1, 1));
            assert_eq!(output.as_ptr(), slots);
        }
        drop(scratch);
        let allocations = DEVICE_ALLOCS.load(Relaxed);
        let error = resolved
            .prepare_budgeted_dispatch(&stream, [Ok(&first)], &mut output, &mut Vec::new(), 3)
            .unwrap()
            .run()
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("3-byte budget"), "{error}");
        assert!(output.is_empty());
        assert_eq!(
            output.as_ptr(),
            slots,
            "the empty table stays with its caller"
        );
        assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
        // The Host callback runs with all Device owners still live.
        // Even a panic must fence before dropping the output and scratch.
        let mut interrupted = resolved
            .prepare_budgeted_dispatch(
                &stream,
                [Ok(&first)],
                &mut vec![stream.allocate(4).unwrap()],
                &mut Vec::new(),
                4,
            )
            .unwrap();
        let flushes = FLUSHES.load(Relaxed);
        let frees = DEVICE_FREES.load(Relaxed);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            interrupted
                .run_during(|| {
                    assert_eq!(FLUSHES.load(Relaxed), flushes);
                    assert_eq!(DEVICE_FREES.load(Relaxed), frees);
                    let error = stream.allocate(4).err().unwrap().to_string();
                    assert!(error.contains("PendingDispatch"), "{error}");
                    panic!("independent Host work failed");
                })
                .unwrap();
        }))
        .unwrap_err();
        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"independent Host work failed")
        );
        assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
        assert_eq!(DEVICE_FREES.load(Relaxed), frees + 2);
        let mut output = vec![stream.allocate(4).unwrap()];
        let allocations = DEVICE_ALLOCS.load(Relaxed);
        let mut warm = resolved
            .prepare_budgeted_dispatch(&stream, [Ok(&first)], &mut output, &mut Vec::new(), 4)
            .unwrap()
            .run()
            .unwrap();
        assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations + 1);
        assert_eq!(warm.outputs.len(), 1);
        assert_eq!(warm.scratch.len(), 1);
        assert_eq!(warm.scratch[0].byte_len(), 4);
        let address = FIRST_SCRATCH.with(Cell::get);
        assert_ne!(address, 0);
        let mut output = vec![
            warm.outputs
                .pop()
                .unwrap()
                .try_into_allocation()
                .ok()
                .unwrap(),
        ];
        let error = resolved
            .prepare_budgeted_dispatch(&stream, [Ok(&first)], &mut output, &mut warm.scratch, 3)
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("exceeds the current byte budget")
        );
        assert_eq!((output.len(), warm.scratch.len()), (1, 1));

        // Each iteration reuses the same exclusive output. Count only
        // Device allocation misses for the actual scratch requests.
        for (extra, misses, retired) in [
            (None, 0, 0),
            (Some(3), 1, 0),
            (Some(3), 0, 0),
            (Some(5), 1, 1),
            (Some(0), 1, 1),
            (None, 0, 1),
        ] {
            let allocs = DEVICE_ALLOCS.load(Relaxed);
            let frees = DEVICE_FREES.load(Relaxed);
            let computes = COMPUTES.load(Relaxed);
            EXTRA_SCRATCH.with(|slot| slot.set(extra));
            warm = resolved
                .prepare_budgeted_dispatch(&stream, [Ok(&first)], &mut output, &mut warm.scratch, 9)
                .unwrap()
                .run()
                .unwrap();
            assert_eq!(FIRST_SCRATCH.with(Cell::get), address);
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocs + misses);
            assert_eq!(DEVICE_FREES.load(Relaxed), frees + retired);
            assert_eq!(COMPUTES.load(Relaxed), computes + 1);
            assert_eq!(warm.scratch.len(), 1 + usize::from(extra.is_some()));
            if let Some(size) = extra {
                assert_eq!(warm.scratch[1].byte_len(), size.max(1));
            }
            let HostOrtValueStorage::Resident(buffer) = &warm.outputs[0].0.storage else {
                panic!("expected a resident output");
            };
            // SAFETY: the fixture uses a live, fenced u32 allocation.
            assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 44);
            output.push(
                warm.outputs
                    .pop()
                    .unwrap()
                    .try_into_allocation()
                    .ok()
                    .unwrap(),
            );
        }
        drop(output);
        let mut first_call = resolved
            .prepare_dispatch(
                &stream,
                [Ok(&first)],
                &mut vec![stream.allocate(4).unwrap()],
                &mut warm.scratch,
            )
            .unwrap();
        assert!(warm.scratch.is_empty());
        let mut blocked_call = prepare(3);
        let mut held_outputs = vec![stream.allocate(4).unwrap()];
        let mut held_scratch = vec![stream.allocate(4).unwrap()];
        let check_reentry = || {
            let stream = stream.clone();
            let runtime = owner.clone();
            BOUND_REENTRY.with(|slot| {
                slot.replace(Some(Box::new(move || {
                    let boundary = runtime.device.as_ref().unwrap();
                    assert_eq!(
                        *boundary.transaction.try_lock().unwrap(),
                        DeviceTransaction::PendingDispatch
                    );
                    let error = stream.allocate(4).err().unwrap().to_string();
                    assert!(error.contains("PendingDispatch"), "{error}");
                })))
            });
        };
        let allocations = DEVICE_ALLOCS.load(Relaxed);
        let flushes = FLUSHES.load(Relaxed);
        let copies = SYNCHRONOUS_COPIES.load(Relaxed);
        check_reentry();
        let pending = first_call.enqueue().unwrap();
        assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
        assert_eq!(FLUSHES.load(Relaxed), flushes);
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
        let error = stream
            .with_readback(&first, |_| panic!("pending bytes escaped"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("PendingDispatch"), "{error}");
        let frees = DEVICE_FREES.load(Relaxed);
        let error = blocked_call.enqueue().err().unwrap().to_string();
        assert!(error.contains("PendingDispatch"), "{error}");
        assert_eq!(
            DEVICE_FREES.load(Relaxed),
            frees,
            "busy enqueue keeps the prepared loans"
        );
        let error = resolved
            .prepare_dispatch(&stream, [Ok(&first)], &mut held_outputs, &mut held_scratch)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("PendingDispatch"), "{error}");
        assert_eq!(held_outputs.len(), 1);
        assert_eq!(held_scratch.len(), 1);
        assert_eq!(
            DEVICE_FREES.load(Relaxed),
            frees,
            "busy prepare leaves caller loans untouched"
        );
        check_reentry();
        let result = pending.finish_with_scratch().unwrap();
        assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
        let HostOrtValueStorage::Resident(buffer) = &result.outputs[0].0.storage else {
            panic!("expected a completed resident output");
        };
        assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 44);
        assert_eq!(result.scratch.len(), 1);
        assert_eq!(result.scratch[0].byte_len(), 4);
        let error = blocked_call
            .enqueue()
            .unwrap()
            .finish()
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("needs 4 bytes but has 3"), "{error}");
        assert_eq!(FLUSHES.load(Relaxed), flushes + 2);
        assert_eq!(
            DEVICE_ALLOCS.load(Relaxed),
            allocations,
            "scratch shortage must not allocate"
        );
        assert_eq!(
            *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
            DeviceTransaction::Idle
        );
        check_reentry();
        run_single(PluginDeviceInput::Resident(&first)).unwrap();
    }
    let other = super::super::super::PluginCompiledKernel {
        shared: shared(Arc::new(runtime(&mut factory, &mut ep, boundary())), 0),
    };
    assert!(
        other
            .prepare_device_invocation(&resident_only[..1])
            .unwrap()
            .run(vec![PluginDeviceInput::Resident(&first)], None)
            .err()
            .unwrap()
            .to_string()
            .contains("this exact runtime")
    );
    let multi = super::super::super::PluginCompiledKernel {
        shared: shared(owner.clone(), 1),
    };
    let seed = 7_u32.to_ne_bytes();
    assert!(
        multi
            .prepare_device_invocation(&resident_only[..1])
            .err()
            .unwrap()
            .to_string()
            .contains("expected 2 output dispositions")
    );
    let flushes = FLUSHES.load(std::sync::atomic::Ordering::Relaxed);
    let resident = multi
        .prepare_device_invocation(&resident_only)
        .unwrap()
        .run(vec![PluginDeviceInput::Host(&seed)], None)
        .unwrap();
    let contents: Vec<_> = resident
        .iter()
        .map(|output| {
            let PluginDeviceOutput::Resident(value) = output else {
                panic!("expected a resident output");
            };
            let HostOrtValueStorage::Resident(buffer) = &value.0.storage else {
                unreachable!()
            };
            unsafe { *buffer.token.cast::<u32>() }
        })
        .collect();
    assert_eq!(contents, [8, 18]);
    assert_eq!(
        FLUSHES.load(std::sync::atomic::Ordering::Relaxed),
        flushes + 1
    );
    assert_eq!(
        SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
        2
    );
    drop(resident);
    {
        use std::sync::atomic::Ordering::Relaxed;
        // Mix a staged port and a completed tensor in either order. The
        // Compute fixture returns the first input plus one.
        let mut mixed = shared(owner.clone(), 0);
        let super::super::super::CompiledPorts::Device(DeviceGeometry::Static(partition)) =
            &mut Arc::get_mut(&mut mixed).unwrap().ports
        else {
            panic!("expected a static mock partition");
        };
        partition.inputs.push(partition.inputs[0].clone());
        let mixed = super::super::super::PluginCompiledKernel { shared: mixed }
            .prepare_device_invocation(&[PluginOutputDisposition::Host])
            .unwrap();
        let copies = SYNCHRONOUS_COPIES.load(Relaxed);
        let uploads = UPLOADS.load(Relaxed);
        let computes = COMPUTES.load(Relaxed);
        let resident = || PluginDeviceInput::Resident(&first);
        let error = mixed.run(vec![resident(), resident()], None).err().unwrap();
        assert!(error.to_string().contains("distinct completed"));
        assert_eq!(COMPUTES.load(Relaxed), computes);
        let host = || PluginDeviceInput::Host(&seed);
        for (inputs, expected) in [
            (vec![resident(), host()], 44_u32),
            (vec![host(), resident()], 8),
        ] {
            let outputs = mixed.run(inputs, None).unwrap();
            let [PluginDeviceOutput::Host(bytes)] = outputs.as_slice() else {
                panic!("expected one completed Host output");
            };
            assert_eq!(bytes, &expected.to_ne_bytes());
        }
        assert_eq!(UPLOADS.load(Relaxed), uploads + 2);
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 2);
        assert_eq!(COMPUTES.load(Relaxed), computes + 2);
    }
    let dispositions = [
        PluginOutputDisposition::Resident,
        PluginOutputDisposition::Host,
    ];
    let flushes = FLUSHES.load(std::sync::atomic::Ordering::Relaxed);
    let copies = SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed);
    let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
    let mixed_plan = multi.prepare_device_invocation(&dispositions).unwrap();
    let mixed = mixed_plan
        .run(vec![PluginDeviceInput::Host(&seed)], None)
        .unwrap();
    let [
        PluginDeviceOutput::Resident(retained),
        PluginDeviceOutput::Host(logits),
    ] = mixed.as_slice()
    else {
        panic!("mixed outputs must follow the compiled port order");
    };
    assert_eq!(logits, &18_u32.to_ne_bytes());
    assert_eq!(
        FLUSHES.load(std::sync::atomic::Ordering::Relaxed),
        flushes + 1
    );
    assert_eq!(
        SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
        copies + 1
    );
    let next = mixed_plan
        .run(vec![PluginDeviceInput::Resident(retained)], None)
        .unwrap();
    assert!(matches!(&next[1], PluginDeviceOutput::Host(bytes) if bytes == &19_u32.to_ne_bytes()));
    assert_eq!(
        UPLOADS.load(std::sync::atomic::Ordering::Relaxed),
        uploads + 1
    );
    assert_eq!(
        SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
        copies + 2
    );
    let copies = SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed);
    let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
    assert!(invocation.upload_input(1, &seed, None).is_err());
    assert!(invocation.upload_input(0, &seed[..3], None).is_err());
    assert!(
        invocation
            .upload_retained_input(0, seed[..3].to_vec().into(), None)
            .is_err()
    );
    #[repr(align(4))]
    struct Unaligned([u8; 5]);
    impl AsRef<[u8]> for Unaligned {
        fn as_ref(&self) -> &[u8] {
            &self.0[1..]
        }
    }
    let odd = crate::HostOutputBytes::retain(Unaligned([0; 5]));
    let error = invocation
        .upload_retained_input(0, odd, None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("alignment"), "{error}");
    assert!(
        invocation
            .upload_input_with(1, None, DeviceInputSeed::Zeroed, |_| unreachable!())
            .is_err()
    );
    assert!(
        invocation
            .upload_input_with(0, None, DeviceInputSeed::Zeroed, |bytes| {
                assert_eq!(bytes, &[0; 4]);
                bytes[0] = 42;
                Err(kernel_error("injected Host fill failure"))
            })
            .is_err()
    );
    assert_eq!(
        SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
        copies
    );
    let prepared = invocation
        .upload_input_with(0, None, DeviceInputSeed::Zeroed, |bytes| {
            assert_eq!(bytes, &[0; 4]);
            bytes.copy_from_slice(&seed);
            Ok(())
        })
        .unwrap();
    for _ in 0..2 {
        let result = run_single(PluginDeviceInput::Resident(&prepared)).unwrap();
        let HostOrtValueStorage::Resident(buffer) = &result.0.storage else {
            unreachable!()
        };
        assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 8);
    }
    assert_eq!(
        SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
        copies + 1,
    );
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
    assert!(
        other
            .prepare_device_invocation(&resident_only[..1])
            .unwrap()
            .run(vec![PluginDeviceInput::Resident(&prepared)], None)
            .is_err()
    );
    {
        use std::sync::atomic::Ordering::Relaxed;
        let token_of = |value: &PluginDeviceTensor| match &value.0.storage {
            HostOrtValueStorage::Resident(buffer) => buffer.token,
            _ => panic!("expected resident Device backing"),
        };
        let input_token = token_of(&prepared);
        let stream = invocation.open_device_stream().unwrap();
        let provider = staging_provider();
        let before = (
            SYNCHRONOUS_COPIES.load(Relaxed),
            STAGING_ALLOCS.with(Cell::get),
        );
        for (bytes, destination_bytes) in [(0, 8), (3, 8), (8, 8), (4, 2), (4, 7)] {
            let error = stream
                .reserve_readback_in(
                    &prepared,
                    &provider,
                    Some(ReadbackPrefix {
                        bytes,
                        destination_bytes,
                    }),
                )
                .err()
                .unwrap();
            assert!(error.to_string().contains("prefix"), "{error}");
        }
        assert_eq!(
            before,
            (
                SYNCHRONOUS_COPIES.load(Relaxed),
                STAGING_ALLOCS.with(Cell::get)
            )
        );
        let read = stream
            .reserve_readback_in(
                &prepared,
                &provider,
                Some(ReadbackPrefix {
                    bytes: 4,
                    destination_bytes: 16,
                }),
            )
            .unwrap();
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), before.0);
        let (expanded, counters) = PluginDeviceIo::measure(|| read().unwrap());
        assert_eq!(counters.readback.bytes, 4);
        assert_eq!(counters.readback.calls, 1);
        assert_eq!(counters.flush.calls, 0);
        assert_eq!(&expanded[..4], &seed);
        assert_eq!(&expanded[4..], &[0; 12]);
        let address = expanded.as_ptr();
        let (allocator, buffer) = expanded.into_parts();
        assert!(Arc::ptr_eq(&allocator, &provider));
        assert_eq!(address, buffer.as_ptr().cast::<u8>());
        assert_eq!(buffer.len(), 16);
        allocator.deallocate(buffer).unwrap();
        let foreign = other
            .prepare_device_invocation(&resident_only[..1])
            .unwrap()
            .open_device_stream()
            .unwrap();
        let copies = SYNCHRONOUS_COPIES.load(Relaxed);
        let staged = invocation
            .stage_input(0, None, DeviceInputSeed::Zeroed, None)
            .unwrap();
        let mut destination = Some(stream.allocate(4).unwrap());
        let reason = staged
            .upload(Some(&foreign), &mut destination)
            .err()
            .unwrap();
        assert!(
            reason.to_string().contains("different Device runtime"),
            "{reason}"
        );
        assert!(destination.is_some());
        let mut wrong = Some(foreign.allocate(4).unwrap());
        let staged = invocation
            .stage_input(0, None, DeviceInputSeed::Zeroed, None)
            .unwrap();
        let reason = staged.upload(Some(&stream), &mut wrong).err().unwrap();
        assert!(
            reason.to_string().contains("registered device allocator"),
            "{reason}"
        );
        assert!(wrong.is_some());
        drop(wrong);
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
        let staging = STAGING_ALLOCS.with(Cell::get);
        for bytes in [0, 3, 8, usize::MAX] {
            let error = invocation
                .upload_input_with(
                    0,
                    None,
                    DeviceInputSeed::Readback(&stream, &prepared, bytes),
                    |_| unreachable!(),
                )
                .err()
                .unwrap();
            assert!(error.to_string().contains("prefix"), "{error}");
        }
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
        let seeded = invocation
            .upload_input_with(
                0,
                None,
                DeviceInputSeed::Readback(&stream, &prepared, prepared.byte_len()),
                |out| {
                    stream.ensure_idle()?;
                    assert_eq!(out, seed);
                    out.copy_from_slice(&42_u32.to_ne_bytes());
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 2);
        assert_eq!(stream.readback(&seeded).unwrap(), 42_u32.to_ne_bytes());
        drop(seeded);
        let copies = SYNCHRONOUS_COPIES.load(Relaxed);
        assert!(
            invocation
                .upload_input_with(
                    0,
                    None,
                    DeviceInputSeed::Readback(&stream, &prepared, prepared.byte_len()),
                    |_| { Err(kernel_error("injected fill failure after readback")) }
                )
                .is_err()
        );
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 1);
        stream.ensure_idle().unwrap();
        // Repacking is outside the stream transaction. A rejected fill
        // must not reach the second callback or issue an upload.
        let copies = SYNCHRONOUS_COPIES.load(Relaxed);
        let err = invocation
            .upload_input_with(
                0,
                None,
                DeviceInputSeed::Repack {
                    stream: &stream,
                    tensor: &prepared,
                    bytes: prepared.byte_len(),
                    repack: &mut |data| {
                        stream.ensure_idle()?;
                        assert_eq!(data, seed);
                        Err(kernel_error("repack rejected"))
                    },
                },
                |_| unreachable!(),
            )
            .err()
            .unwrap();
        assert!(err.to_string().contains("repack rejected"), "{err}");
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 1);
        stream.ensure_idle().unwrap();
        // An explicit migration buffer must not become the stream's
        // idle workspace. A normal borrowed refill then caches its own.
        let error = invocation
            .stage_input(0, None, DeviceInputSeed::Host(&[1]), None)
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("expected 4 native-endian bytes"),
            "{error}"
        );
        let workspace = invocation.reserve_input_workspace(32).unwrap();
        let mut staged = invocation
            .stage_input(0, None, DeviceInputSeed::Zeroed, Some(workspace))
            .unwrap();
        assert_eq!(staged.bytes_mut(), &[0; 4]);
        let address = staged.bytes_mut().as_ptr();
        staged.bytes_mut().copy_from_slice(&seed);
        let staging = STAGING_ALLOCS.with(Cell::get);
        let token = destination.as_ref().unwrap().0.token;
        let (uploaded, workspace) = staged
            .upload_reusing(Some(&stream), &mut destination)
            .unwrap();
        let mut next = invocation
            .stage_input(0, None, DeviceInputSeed::Zeroed, Some(workspace))
            .unwrap();
        assert_eq!(next.bytes_mut().as_ptr(), address);
        assert_eq!(next.bytes_mut(), &[0; 4]);
        assert_eq!(STAGING_ALLOCS.with(Cell::get), staging);
        drop(next);
        assert!(destination.is_none());
        assert_eq!(token_of(&uploaded), token);
        drop(uploaded);
        let resident = invocation.resolve_resident(None).unwrap();
        for _ in 0..2 {
            drop(resident.upload_input(&stream, 0, &seed, &mut None).unwrap());
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
        }
        let output = stream.allocate(4).unwrap();
        let output_token = output.0.token;
        let mut reader = resident
            .prepare_dispatch(
                &stream,
                [Ok(&prepared)],
                &mut vec![output],
                &mut vec![stream.allocate(4).unwrap()],
            )
            .unwrap();
        let allocations = DEVICE_ALLOCS.load(Relaxed);
        let prepared = prepared.try_into_allocation().err().unwrap();
        let pending = reader.enqueue().unwrap();
        let prepared = prepared.try_into_allocation().err().unwrap();
        assert_eq!(token_of(&prepared), input_token);
        let mut completed = pending.finish_with_scratch().unwrap();
        let mut input_loan = prepared.try_into_allocation().ok();
        let error = other
            .prepare_device_invocation(&resident_only[..1])
            .unwrap()
            .upload_input_into(0, &seed, &mut input_loan, None)
            .err()
            .unwrap();
        assert!(error.to_string().contains("registered device allocator"));
        assert_eq!(input_loan.as_ref().unwrap().0.token, input_token);
        let input = invocation
            .upload_input_into(0, &11_u32.to_ne_bytes(), &mut input_loan, None)
            .unwrap();
        assert!(input_loan.is_none());
        assert_eq!(token_of(&input), input_token);
        let output = completed
            .outputs
            .pop()
            .unwrap()
            .try_into_allocation()
            .ok()
            .unwrap();
        let mut result = resident
            .prepare_dispatch(
                &stream,
                [Ok(&input)],
                &mut vec![output],
                &mut completed.scratch,
            )
            .unwrap()
            .enqueue()
            .unwrap()
            .finish()
            .unwrap();
        let result = result.pop().unwrap();
        assert_eq!(token_of(&result), output_token);
        let copies = SYNCHRONOUS_COPIES.load(Relaxed);
        let staging = STAGING_ALLOCS.with(Cell::get);
        let word = stream
            .with_readback(&result, |bytes| {
                u32::from_ne_bytes(bytes.try_into().unwrap())
            })
            .unwrap();
        assert_eq!(word, 12);
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 1);
        assert_eq!(STAGING_ALLOCS.with(Cell::get), staging);
        // A nested read cannot borrow the outer callback's workspace.
        stream
            .with_readback(&result, |outer| {
                stream
                    .with_readback(&input, |inner| {
                        assert_eq!(inner, 11_u32.to_ne_bytes());
                        assert_eq!(outer, 12_u32.to_ne_bytes());
                    })
                    .unwrap();
            })
            .unwrap();
        assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
        stream
            .with_readback(&result, |bytes| assert_eq!(bytes, 12_u32.to_ne_bytes()))
            .unwrap();
        assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
        assert_eq!(stream.readback(&result).unwrap(), 12_u32.to_ne_bytes());
        assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
        let prepare = |stream: &PluginDeviceStream, input, scratch_bytes| {
            resident
                .prepare_dispatch(
                    stream,
                    [Ok(input)],
                    &mut vec![stream.allocate(4).unwrap()],
                    &mut vec![stream.allocate(scratch_bytes).unwrap()],
                )
                .unwrap()
        };
        let alternate_stream = invocation.open_device_stream().unwrap();
        let mut calls = [
            prepare(&stream, &first, 4),
            prepare(&alternate_stream, &input, 4),
        ];
        let flushes = FLUSHES.load(Relaxed);
        let computes = COMPUTES.load(Relaxed);
        // SAFETY: the mock records all deferred work on the supplied stream.
        let error = unsafe { stream.run_dispatches(&mut calls) }.err().unwrap();
        assert!(error.to_string().contains("call 1 uses a different stream"));
        assert_eq!(FLUSHES.load(Relaxed), flushes);
        assert_eq!(COMPUTES.load(Relaxed), computes);
        // Both preparations survive the preflight failure.
        let [mut left, mut right] = calls;
        left.enqueue().unwrap().finish().unwrap();
        right.enqueue().unwrap().finish().unwrap();

        let mut calls = [prepare(&stream, &first, 4), prepare(&stream, &input, 4)];
        let allocations = DEVICE_ALLOCS.load(Relaxed);
        let copies = SYNCHRONOUS_COPIES.load(Relaxed);
        let flushes = FLUSHES.load(Relaxed);
        let computes = COMPUTES.load(Relaxed);
        let error = stream.run_certified_dispatches(&mut calls).err().unwrap();
        assert!(error.to_string().contains("call 0 does not certify"));
        assert_eq!(COMPUTES.load(Relaxed), computes);
        assert_eq!(FLUSHES.load(Relaxed), flushes);
        // SAFETY: the mock records all deferred work on the supplied stream.
        let mut completed = unsafe { stream.run_dispatches(&mut calls) }
            .unwrap()
            .into_iter();
        for expected in [44_u32, 12] {
            let result = completed.next().unwrap();
            let token = token_of(&result.outputs[0]);
            // SAFETY: the mock token owns one initialized Host u32 after
            // the stream fence. Production Device pointers are opaque.
            assert_eq!(unsafe { *token.cast::<u32>() }, expected);
            assert_eq!(result.scratch.len(), 1);
        }
        assert!(completed.next().is_none());
        assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
        assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);

        let prepare_consumer = |invocation: &super::super::super::PreparedDeviceInvocation| {
            invocation
                .resolve_resident(None)
                .unwrap()
                .prepare_dispatch(
                    &stream,
                    [DeviceDispatchInput::EarlierOutput { call: 0, output: 0 }].map(Ok),
                    &mut vec![stream.allocate(4).unwrap()],
                    &mut vec![stream.allocate(4).unwrap()],
                )
                .unwrap()
        };
        let mut consumer = prepare_consumer(&invocation);
        let error = consumer.enqueue().err().unwrap();
        assert!(error.to_string().contains("submit it with its producer"));
        let mut linked = [consumer, prepare(&stream, &first, 4)];
        let computes = COMPUTES.load(Relaxed);
        let flushes = FLUSHES.load(Relaxed);
        // SAFETY: the mock defers reading inputs and writing outputs until
        // Flush, where it executes the queued work in submission order.
        let error = unsafe { stream.run_dispatches(&mut linked) }.err().unwrap();
        assert!(
            error
                .to_string()
                .contains("select a strictly earlier producer")
        );
        assert_eq!(COMPUTES.load(Relaxed), computes);
        assert_eq!(FLUSHES.load(Relaxed), flushes);

        linked.swap(0, 1);
        let allocations = DEVICE_ALLOCS.load(Relaxed);
        let copies = SYNCHRONOUS_COPIES.load(Relaxed);
        // SAFETY: the mock executes all queued reads and writes in order
        // at Flush, including the consumer's read of the producer output.
        let mut results = unsafe { stream.run_dispatches(&mut linked) }.unwrap();
        assert_eq!(results.len(), 2);
        for (result, expected) in results.iter().zip([44_u32, 45]) {
            // SAFETY: the mock token owns one initialized Host u32 after Flush.
            assert_eq!(
                unsafe { *token_of(&result.outputs[0]).cast::<u32>() },
                expected
            );
        }
        assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
        assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
        let producer = results[0].outputs.pop().unwrap();
        let token = token_of(&producer);
        let reclaimed = producer
            .try_into_allocation()
            .unwrap_or_else(|_| panic!("the fence released the consumer's read-only loan"));
        assert_eq!(reclaimed.0.token, token);

        let mut different = shared(owner.clone(), 0);
        let super::super::super::CompiledPorts::Device(DeviceGeometry::Static(partition)) =
            &mut Arc::get_mut(&mut different).unwrap().ports
        else {
            panic!("expected a static mock partition");
        };
        partition.inputs[0].dtype = DataType::Int32;
        let different = super::super::super::PluginCompiledKernel { shared: different }
            .prepare_device_invocation(&resident_only[..1])
            .unwrap();
        let mut linked = [prepare(&stream, &first, 4), prepare_consumer(&different)];
        let computes = COMPUTES.load(Relaxed);
        let flushes = FLUSHES.load(Relaxed);
        // SAFETY: the mock executes deferred work in stream submission order.
        let error = unsafe { stream.run_dispatches(&mut linked) }.err().unwrap();
        assert!(error.to_string().contains("call 1 input 0 expects Int32"));
        assert_eq!(COMPUTES.load(Relaxed), computes);
        assert_eq!(FLUSHES.load(Relaxed), flushes);

        let incomplete = super::super::super::PluginCompiledKernel {
            shared: shared(owner.clone(), 2),
        }
        .prepare_device_invocation(&resident_only)
        .unwrap()
        .resolve_resident(None)
        .unwrap()
        .prepare_dispatch(
            &stream,
            [Ok(&first)],
            &mut vec![stream.allocate(4).unwrap(), stream.allocate(4).unwrap()],
            &mut vec![stream.allocate(4).unwrap()],
        )
        .unwrap();
        let mut linked = [incomplete, prepare_consumer(&invocation)];
        let computes = COMPUTES.load(Relaxed);
        let flushes = FLUSHES.load(Relaxed);
        // SAFETY: the mock executes deferred work in stream submission order.
        let error = unsafe { stream.run_dispatches(&mut linked) }.err().unwrap();
        assert!(error.to_string().contains("did not acquire output 1"));
        assert_eq!(COMPUTES.load(Relaxed), computes + 1);
        assert_eq!(FLUSHES.load(Relaxed), flushes + 1);

        let mut calls = [
            prepare(&stream, &first, 4),
            prepare(&stream, &input, 3),
            prepare(&stream, &first, 4),
        ];
        let computes = COMPUTES.load(Relaxed);
        let flushes = FLUSHES.load(Relaxed);
        let published = kernel.shared.calls.load(Relaxed);
        // SAFETY: the mock records all deferred work on the supplied stream.
        let error = unsafe { stream.run_dispatches(&mut calls) }.err().unwrap();
        let error = error.to_string();
        assert!(error.contains("sequence call 1 failed"));
        assert!(error.contains("needs 4 bytes but has 3"));
        assert_eq!(COMPUTES.load(Relaxed), computes + 2);
        assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
        assert_eq!(kernel.shared.calls.load(Relaxed), published);
        assert_eq!(
            *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
            DeviceTransaction::Idle
        );
    }
    {
        use std::sync::atomic::Ordering::Relaxed;
        let image = super::super::super::code::NativeCodeImage::current_process_with_extensions(
            super::super::super::extensions::ResolvedPluginExtensions {
                capabilities: super::super::super::extensions::CAP_ORDERED_DEVICE_COMPUTE_V1
                    | super::super::super::extensions::CAP_DEVICE_QUEUE_EDGE_V1,
                ordered_device_compute: Some(certify_mock_compute),
                device_queue_edge: Some(certify_edge),
                ..Default::default()
            },
        );
        let new_invocation = |factory, ep| {
            let mut certified = runtime(factory, ep, boundary());
            certified.lib = image.clone();
            super::super::super::PluginCompiledKernel {
                shared: shared(Arc::new(certified), 6),
            }
            .prepare_device_invocation(&resident_only[..1])
            .unwrap()
        };
        let invocation = new_invocation(&mut factory, &mut ep);
        let stream = invocation.open_device_stream().unwrap();
        assert!(!invocation.supports_ordered_dispatch_on(&stream));
        let resolved = invocation.resolve_resident(None).unwrap();
        let transfers = TRANSFERS_CREATED.with(Cell::get);
        let allocators = ALLOCATORS_CREATED.with(Cell::get);
        let staging = STAGING_ALLOCS.with(Cell::get);
        let first = resolved
            .upload_input(&stream, 0, &5_u32.to_ne_bytes(), &mut None)
            .unwrap();
        let seed_source = REFILL_SOURCE.with(Cell::get);
        // Retained uploads use the original bytes and leave the
        // borrowed-input staging buffer available for the next seed.
        #[repr(C, align(4))]
        struct Seed([u8; 4], Arc<()>);
        impl AsRef<[u8]> for Seed {
            fn as_ref(&self) -> &[u8] {
                &self.0
            }
        }
        let owner = Arc::new(());
        let mut destination = None;
        for value in [11_u32, 13] {
            let bytes = crate::HostOutputBytes::retain(Seed(value.to_ne_bytes(), owner.clone()));
            let ptr = bytes.as_ptr().addr();
            let uploaded = resolved
                .upload_retained_input(&stream, 0, bytes, &mut destination)
                .unwrap();
            assert!(destination.is_none());
            assert_eq!(REFILL_SOURCE.with(Cell::get), ptr);
            assert_eq!(Arc::strong_count(&owner), 1);
            assert_eq!(uploaded.byte_len(), 4);
            destination = Some(uploaded.try_into_allocation().ok().unwrap());
        }
        drop(destination);
        let mut loan = Some(first.try_into_allocation().ok().unwrap());
        let seed = resolved
            .upload_input(&stream, 0, &7_u32.to_ne_bytes(), &mut loan)
            .unwrap();
        assert!(loan.is_none());
        assert_eq!(REFILL_SOURCE.with(Cell::get), seed_source);
        assert_eq!(ALLOCATORS_CREATED.with(Cell::get) - allocators, 0);
        assert_eq!(TRANSFERS_CREATED.with(Cell::get), transfers + 1);
        assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
        let prepare = |seed: &PluginDeviceTensor, mut scratch| {
            resolved
                .prepare_dispatch(
                    &stream,
                    [Ok(seed)],
                    &mut vec![stream.allocate(4).unwrap()],
                    &mut scratch,
                )
                .unwrap()
        };
        let mut calls = [
            prepare(&seed, vec![]),
            resolved
                .prepare_dispatch(
                    &stream,
                    [DeviceDispatchInput::EarlierOutput { call: 0, output: 0 }].map(Ok),
                    &mut vec![stream.allocate(4).unwrap()],
                    &mut vec![],
                )
                .unwrap(),
            prepare(&seed, vec![]),
        ];
        let rejected = stream.prepare_fixed_sequence(&mut calls).err().unwrap();
        assert!(rejected.to_string().contains("does not certify"));
        let mut single = prepare(&seed, vec![]);
        let before = (COMPUTES.load(Relaxed), FLUSHES.load(Relaxed));
        let rejected = stream
            .run_certified_dispatch_during(&mut single, || panic!("not admitted"))
            .err()
            .unwrap();
        assert!(rejected.to_string().contains("does not certify"));
        assert_eq!((COMPUTES.load(Relaxed), FLUSHES.load(Relaxed)), before);
        CERTIFIED_STREAM.with(|expected| expected.set(LAST_STREAM.with(Cell::get)));
        {
            let linked = |call| {
                resolved
                    .prepare_dispatch(
                        &stream,
                        [DeviceDispatchInput::EarlierOutput { call, output: 0 }].map(Ok),
                        &mut vec![stream.allocate(4).unwrap()],
                        &mut vec![],
                    )
                    .unwrap()
            };
            let computes = COMPUTES.load(Relaxed);
            let flushes = FLUSHES.load(Relaxed);
            let rejected = stream
                .run_certified_dispatch_during(&mut calls[1], || panic!("unbound predecessor"))
                .err()
                .unwrap();
            assert!(rejected.to_string().contains("strictly earlier producer"));
            let mut invalid = [prepare(&seed, vec![]), linked(0), linked(2)];
            let error = stream.run_certified_dispatches(&mut invalid).err().unwrap();
            assert!(error.to_string().contains("strictly earlier producer"));
            assert_eq!(COMPUTES.load(Relaxed), computes);
            assert_eq!(FLUSHES.load(Relaxed), flushes);

            let completed_calls = || invocation.kernel().shared.calls.load(Relaxed);
            let before = completed_calls();
            // Fan out the first output to a non-adjacent consumer.
            let mut sequence = [prepare(&seed, vec![]), linked(0), linked(1), linked(0)];
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let copies = SYNCHRONOUS_COPIES.load(Relaxed);
            let mut ran = false;
            let completed = stream
                .run_certified_dispatches_during(&mut sequence, || {
                    assert_eq!(completed_calls(), before);
                    assert_eq!(COMPUTES.load(Relaxed), computes + 4);
                    assert_eq!(FLUSHES.load(Relaxed), flushes);
                    assert!(
                        stream
                            .allocate(4)
                            .err()
                            .unwrap()
                            .to_string()
                            .contains("PendingDispatch")
                    );
                    ran = true;
                })
                .unwrap();
            assert!(ran);
            assert_eq!(COMPUTES.load(Relaxed), computes + 4);
            assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies);
            assert_eq!(completed_calls(), before + 4);
            assert_eq!(completed.len(), 4);
            for (call, expected) in completed.iter().zip([8_u32, 9, 10, 9]) {
                assert_eq!(
                    stream.readback(&call.outputs[0]).unwrap(),
                    expected.to_ne_bytes()
                );
            }

            let flushes = FLUSHES.load(Relaxed);
            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut calls = [prepare(&seed, vec![])];
                let _ =
                    stream.run_certified_dispatches_during(&mut calls, || panic!("Host unwind"));
            }));
            assert!(unwind.is_err());
            assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
            assert_eq!(completed_calls(), before + 4, "unwind must not publish");
            // Admission failures preserved both the singleton and the
            // forwarded input used in the fixed sequence below.
            let mut ran = false;
            let result = stream
                .run_certified_dispatch_during(&mut single, || {
                    ran = true;
                    assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
                })
                .unwrap();
            assert!(ran);
            assert_eq!(FLUSHES.load(Relaxed), flushes + 2);
            assert_eq!(
                stream.readback(&result.outputs[0]).unwrap(),
                8_u32.to_ne_bytes()
            );
            assert_eq!(completed_calls(), before + 5);
            let rejected = stream
                .run_certified_dispatch_during(&mut single, || panic!("duplicate Compute"))
                .err()
                .unwrap();
            assert!(rejected.to_string().contains("already enqueued"));
        }
        let mut scratch_bound = [prepare(&seed, vec![stream.allocate(4).unwrap()])];
        let rejected = stream
            .prepare_fixed_sequence(&mut scratch_bound)
            .err()
            .unwrap();
        assert!(rejected.to_string().contains("no scratch loans"));
        let mut fixed = stream.prepare_fixed_sequence(&mut calls).unwrap();
        assert!(
            fixed
                .with_readback(1, 0, |_| panic!("unpublished output"))
                .is_err()
        );
        let computes = COMPUTES.load(Relaxed);
        let flushes = FLUSHES.load(Relaxed);
        let allocations = DEVICE_ALLOCS.load(Relaxed);
        let releases = STATE_RELEASES.load(Relaxed);
        // The image certifies ordered Compute but has no graph API.
        // A decline must publish the warmup without a second submission.
        let mut recording = FixedRecording::Initial;
        fixed
            .run_with_recording_during(&mut recording, || panic!("declined capture has no replay"))
            .unwrap();
        assert_eq!(recording, FixedRecording::Attempted);
        assert!(!fixed.is_captured());
        assert_eq!(fixed.readback(2, 0).unwrap(), 8_u32.to_ne_bytes());
        assert_eq!(COMPUTES.load(Relaxed), computes + 3);
        assert_eq!(FLUSHES.load(Relaxed), flushes + 1);
        assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
        for turn in 0..2 {
            let mut ran = false;
            fixed
                .run_during(|| {
                    assert_eq!(FLUSHES.load(Relaxed), flushes + 1 + turn);
                    ran = true;
                })
                .unwrap();
            assert!(ran);
            assert_eq!(fixed.readback(0, 0).unwrap(), 8_u32.to_ne_bytes());
            let staging = STAGING_ALLOCS.with(Cell::get);
            let word = fixed
                .with_readback(1, 0, |bytes| u32::from_ne_bytes(bytes.try_into().unwrap()))
                .unwrap();
            assert_eq!(word, 9);
            assert_eq!(STAGING_ALLOCS.with(Cell::get), staging);
        }
        assert_eq!(COMPUTES.load(Relaxed), computes + 9);
        assert_eq!(FLUSHES.load(Relaxed), flushes + 3);
        assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
        assert_eq!(STATE_RELEASES.load(Relaxed), releases);
        let pending = scratch_bound[0].enqueue().unwrap();
        let mut retry = FixedRecording::Recapture;
        let busy = fixed
            .run_with_recording_during(&mut retry, || unreachable!())
            .unwrap_err();
        assert!(busy.to_string().contains("PendingDispatch"));
        assert_eq!(retry, FixedRecording::Recapture);
        assert!(!fixed.retire_capture().unwrap());
        pending.finish().unwrap();
        assert_eq!(fixed.readback(1, 0).unwrap(), 9_u32.to_ne_bytes());

        let snapshot = fixed.readback(2, 0).unwrap();
        let changed = 11_u32.to_ne_bytes();
        let error = fixed.refill_input(1, 0, &changed).unwrap_err();
        assert!(error.to_string().contains("is forwarded"));
        let error = fixed.refill_input(0, 0, &changed).unwrap_err();
        assert!(error.to_string().contains("still owned outside"));
        let other_reader = prepare(&seed, vec![]);
        let HostOrtValueStorage::Resident(buffer) = &seed.0.storage else {
            panic!("expected resident input backing");
        };
        let input_address = buffer.token.addr();
        drop(seed);
        let error = fixed.refill_input(0, 0, &changed).unwrap_err();
        assert!(error.to_string().contains("still owned outside"));
        drop(other_reader);
        let invalid = fixed.refill_input(0, 0, &changed[..2]).unwrap_err();
        assert!(invalid.to_string().contains("requires 4 nonempty"));
        assert_eq!(fixed.readback(2, 0).unwrap(), snapshot);
        let allocations = DEVICE_ALLOCS.load(Relaxed);
        let copies = SYNCHRONOUS_COPIES.load(Relaxed);
        let transfers = TRANSFERS_CREATED.with(Cell::get);
        let staging = STAGING_ALLOCS.with(Cell::get);
        fixed.refill_input(0, 0, &13_u32.to_ne_bytes()).unwrap();
        let source = REFILL_SOURCE.with(Cell::get);
        assert_eq!(source, seed_source);
        fixed.run().unwrap();
        // A later refill must use the same workspace and the new bytes.
        fixed.refill_input(0, 0, &changed).unwrap();
        assert_eq!(REFILL_SOURCE.with(Cell::get), source);
        assert_eq!(TRANSFERS_CREATED.with(Cell::get), transfers);
        assert_eq!(STAGING_ALLOCS.with(Cell::get), staging);
        assert_eq!(SYNCHRONOUS_COPIES.load(Relaxed), copies + 2);
        assert_eq!(LAST_SYNC_DESTINATION.with(Cell::get), input_address);
        assert!(fixed.readback(2, 0).is_err());
        fixed.run().unwrap();
        assert_eq!(fixed.readback(0, 0).unwrap(), 12_u32.to_ne_bytes());
        assert_eq!(fixed.readback(1, 0).unwrap(), 13_u32.to_ne_bytes());
        assert_eq!(fixed.readback(2, 0).unwrap(), 12_u32.to_ne_bytes());
        // These three readbacks reuse the checked reverse transfer while
        // still returning independently owned snapshots.
        assert_eq!(TRANSFERS_CREATED.with(Cell::get), transfers);
        assert_eq!(snapshot, 8_u32.to_ne_bytes());
        assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
        let releases = STATE_RELEASES.load(Relaxed);
        drop(fixed);
        assert_eq!(STATE_RELEASES.load(Relaxed), releases + 3);

        let seed = invocation.upload_input(0, &changed, None).unwrap();
        let mut failed = stream
            .prepare_fixed_sequence(&mut [prepare(&seed, vec![])])
            .unwrap();
        let mut warmed = stream
            .prepare_fixed_sequence(&mut [prepare(&seed, vec![])])
            .unwrap();
        warmed.run().unwrap();
        let releases = STATE_RELEASES.load(Relaxed);
        let frees = DEVICE_FREES.load(Relaxed);
        FAIL_FLUSH.store(true, Relaxed);
        let error = failed.run().unwrap_err();
        FAIL_FLUSH.store(false, Relaxed);
        assert!(error.to_string().contains("quarantined"));
        assert!(failed.readback(0, 0).is_err());
        for error in [
            warmed.capture().unwrap_err(),
            warmed.retire_capture().unwrap_err(),
        ] {
            assert!(error.to_string().contains("Quarantined"), "{error}");
        }
        assert!(
            failed
                .run()
                .unwrap_err()
                .to_string()
                .contains("no longer owns")
        );
        assert_eq!(STATE_RELEASES.load(Relaxed), releases);
        assert_eq!(DEVICE_FREES.load(Relaxed), frees);

        let next_invocation = new_invocation(&mut factory, &mut ep);
        let next_stream = next_invocation.open_device_stream().unwrap();
        CERTIFIED_STREAM.with(|expected| expected.set(LAST_STREAM.with(Cell::get)));
        let error = resolved
            .upload_input(&next_stream, 0, &changed, &mut None)
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("different Device runtime"),
            "{error}"
        );
        let bytes = crate::HostOutputBytes::retain(Seed(changed, owner.clone()));
        let error = resolved
            .upload_retained_input(&next_stream, 0, bytes, &mut None)
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("different Device runtime"),
            "{error}"
        );
        assert_eq!(Arc::strong_count(&owner), 1);
        let next_seed = next_invocation.upload_input(0, &changed, None).unwrap();
        let next_call = next_invocation
            .resolve_resident(None)
            .unwrap()
            .prepare_dispatch(
                &next_stream,
                [Ok(&next_seed)],
                &mut vec![next_stream.allocate(4).unwrap()],
                &mut vec![],
            )
            .unwrap();
        let mut failed_refill = next_stream
            .prepare_fixed_sequence(&mut [next_call])
            .unwrap();
        drop(next_seed);
        failed_refill.refill_input(0, 0, &changed).unwrap();
        let transfers = TRANSFERS_CREATED.with(Cell::get);
        let releases = STATE_RELEASES.load(Relaxed);
        let frees = DEVICE_FREES.load(Relaxed);
        FAIL_READBACK.store(true, Relaxed);
        let error = failed_refill.refill_input(0, 0, &changed).unwrap_err();
        FAIL_READBACK.store(false, Relaxed);
        assert!(error.to_string().contains("quarantined"));
        assert_eq!(TRANSFERS_CREATED.with(Cell::get), transfers);
        assert!(failed_refill.readback(0, 0).is_err());
        assert!(
            failed_refill
                .run()
                .unwrap_err()
                .to_string()
                .contains("no longer owns")
        );
        assert_eq!(STATE_RELEASES.load(Relaxed), releases);
        assert_eq!(DEVICE_FREES.load(Relaxed), frees);
        // Every queue transition must be authorized, even when returning
        // to the original queue. Check failure before and after enqueue.
        for fault in [
            QueueFault::Decline,
            QueueFault::Incomplete,
            QueueFault::Activate,
            QueueFault::Wait,
            QueueFault::None,
            QueueFault::Fence,
        ] {
            let invocation = new_invocation(&mut factory, &mut ep);
            let a = invocation.open_device_stream().unwrap();
            CERTIFIED_STREAM.set(LAST_STREAM.get());
            let b = invocation.open_device_stream().unwrap();
            OTHER_QUEUE.set(LAST_STREAM.get());
            let seed = invocation
                .upload_input(0, &7u32.to_ne_bytes(), None)
                .unwrap();
            let prepare = |stream: &PluginDeviceStream, input| {
                invocation
                    .resolve_resident(None)
                    .unwrap()
                    .prepare_dispatch(
                        stream,
                        [Ok(input)],
                        &mut vec![stream.allocate(4).unwrap()],
                        &mut vec![],
                    )
                    .unwrap()
            };
            let prepare_sequence = || {
                [
                    prepare(&a, DeviceDispatchInput::Resident(&seed)),
                    prepare(
                        &b,
                        DeviceDispatchInput::EarlierOutput { call: 0, output: 0 },
                    ),
                    prepare(
                        &a,
                        DeviceDispatchInput::EarlierOutput { call: 1, output: 0 },
                    ),
                ]
            };
            let mut sequence = prepare_sequence();
            // No implicit stream switch, even for a certified pair.
            assert!(b.prepare_fixed_sequence(&mut sequence).is_err());
            if matches!(fault, QueueFault::Decline | QueueFault::Incomplete) {
                QUEUE_FAULT.set(fault);
                assert!(a.prepare_fixed_sequence(&mut sequence).is_err());
                assert_eq!(NOTIFICATIONS.get(), 0);
                QUEUE_FAULT.set(QueueFault::None);
            }
            if fault == QueueFault::None {
                let mut fixed = a.prepare_fixed_sequence(&mut prepare_sequence()).unwrap();
                let completed_calls = || invocation.kernel().shared.calls.load(Relaxed);
                let before = completed_calls();
                let storage = fixed.notification_storage();
                let allocations = DEVICE_ALLOCS.load(Relaxed);
                let flushes = FLUSHES.load(Relaxed);
                WAITS.set(0);
                let mut recording = FixedRecording::Initial;
                fixed
                    .run_with_recording_during(&mut recording, || panic!("multi-queue replay"))
                    .unwrap();
                assert_eq!(recording, FixedRecording::Attempted);
                assert!(!fixed.is_captured());
                assert_eq!(fixed.readback(2, 0).unwrap(), 10u32.to_ne_bytes());
                assert_eq!(NOTIFICATIONS.get(), 0);
                assert_eq!(WAITS.get(), 2);
                assert_eq!(FLUSHES.load(Relaxed), flushes + 2);
                assert_eq!(fixed.notification_storage(), storage);
                // Fail the return edge while renewing notifications.
                // No work may be issued and the bindings remain reusable.
                let computes = COMPUTES.load(Relaxed);
                QUEUE_FAULT.set(QueueFault::Incomplete);
                let error = fixed.run().unwrap_err().to_string();
                QUEUE_FAULT.set(QueueFault::None);
                assert!(error.contains("WaitOnDevice"), "{error}");
                assert_eq!(COMPUTES.load(Relaxed), computes);
                assert_eq!(NOTIFICATIONS.get(), 0);
                assert_eq!(fixed.notification_storage(), storage);
                assert_eq!(fixed.readback(2, 0).unwrap(), 10u32.to_ne_bytes());

                fixed
                    .run_during(|| {
                        assert_eq!(NOTIFICATIONS.get(), 2);
                        assert_eq!(completed_calls(), before + 3);
                        assert_eq!(WAITS.get(), 4);
                        assert_eq!(FLUSHES.load(Relaxed), flushes + 2);
                    })
                    .unwrap();
                assert_eq!(fixed.readback(2, 0).unwrap(), 10u32.to_ne_bytes());
                assert_eq!(FLUSHES.load(Relaxed), flushes + 4);
                assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
                assert_eq!(NOTIFICATIONS.get(), 0);
                assert_eq!(fixed.notification_storage(), storage);
                QUEUE_FAULT.set(QueueFault::Wait);
                let error = fixed.run().unwrap_err().to_string();
                QUEUE_FAULT.set(QueueFault::None);
                assert!(error.contains("failed after enqueueing wait"), "{error}");
                assert_eq!(FLUSHES.load(Relaxed), flushes + 6);
                assert_eq!(NOTIFICATIONS.get(), 0);
                assert_eq!(completed_calls(), before + 6, "failed wait cannot publish");
                assert!(fixed.readback(2, 0).is_err());
                assert!(fixed.run().is_err());
                a.ensure_idle().unwrap();
            }
            let computes = COMPUTES.load(Relaxed);
            let flushes = FLUSHES.load(Relaxed);
            let allocations = DEVICE_ALLOCS.load(Relaxed);
            let released = STATE_RELEASES.load(Relaxed);
            QUEUE_FAULT.set(fault);
            WAITS.set(0);
            FAIL_FLUSH.store(fault == QueueFault::Fence, Relaxed);
            let mut ran = false;
            let result = a.run_certified_dispatches_during(&mut sequence, || {
                ran = true;
                assert_eq!(NOTIFICATIONS.get(), 2);
                assert_eq!(WAITS.get(), 2);
                assert_eq!(FLUSHES.load(Relaxed), flushes);
                assert_eq!(STATE_RELEASES.load(Relaxed), released);
            });
            FAIL_FLUSH.store(false, Relaxed);
            QUEUE_FAULT.set(QueueFault::None);
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), allocations);
            assert_eq!(ran, matches!(fault, QueueFault::None | QueueFault::Fence));
            let (issued, fenced, expected) = match fault {
                QueueFault::Decline => (0, 0, "certified queue transition"),
                QueueFault::Incomplete => (0, 0, "WaitOnDevice"),
                QueueFault::Activate => (1, 1, "failed producer notification"),
                QueueFault::Wait => (1, 2, "failed after enqueueing wait"),
                QueueFault::None => (3, 2, ""),
                QueueFault::Fence => (3, 2, "quarantined"),
            };
            assert_eq!(COMPUTES.load(Relaxed), computes + issued);
            assert_eq!(FLUSHES.load(Relaxed), flushes + fenced);
            assert_eq!(
                NOTIFICATIONS.get(),
                if fault == QueueFault::Fence { 2 } else { 0 }
            );
            if fault == QueueFault::None {
                for (call, value) in result.unwrap().iter().zip([8u32, 9, 10]) {
                    assert_eq!(a.readback(&call.outputs[0]).unwrap(), value.to_ne_bytes());
                }
            } else {
                let msg = result.err().unwrap().to_string();
                assert!(msg.contains(expected), "{msg}");
            }
            if issued == 0 {
                assert!(sequence[0].enqueue().unwrap().finish().is_ok());
            }
            assert_eq!(a.ensure_idle().is_err(), fault == QueueFault::Fence);
            if fault == QueueFault::Fence {
                assert_eq!(STATE_RELEASES.load(Relaxed), released);
            }
        }
        OTHER_QUEUE.set(0);
        CERTIFIED_STREAM.with(|expected| expected.set(0));
    }
    check_dense_readback(super::super::super::PluginCompiledKernel {
        shared: shared(Arc::new(runtime(&mut factory, &mut ep, boundary())), 1),
    });
    let failed_runtime = Arc::new(runtime(&mut factory, &mut ep, boundary()));
    let failed = super::super::super::PluginCompiledKernel {
        shared: shared(failed_runtime.clone(), 1),
    };
    FAIL_READBACK.store(true, std::sync::atomic::Ordering::Relaxed);
    let error = failed
        .prepare_device_invocation(&dispositions)
        .unwrap()
        .run(vec![PluginDeviceInput::Host(&seed)], None)
        .err()
        .unwrap()
        .to_string();
    FAIL_READBACK.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(error.contains("fake readback failure"), "{error}");
    assert_eq!(
        *failed_runtime
            .device
            .as_ref()
            .unwrap()
            .transaction
            .lock()
            .unwrap(),
        DeviceTransaction::Quarantined,
    );
    assert_eq!(
        failed
            .shared
            .calls
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    let failed_upload = other
        .prepare_device_invocation(&resident_only[..1])
        .unwrap();
    let failed_stream = failed_upload.open_device_stream().unwrap();
    let mut loan = Some(failed_stream.allocate(4).unwrap());
    let frees = DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed);
    FAIL_READBACK.store(true, std::sync::atomic::Ordering::Relaxed);
    let error = failed_upload
        .upload_input_into(0, &seed, &mut loan, None)
        .err()
        .unwrap();
    FAIL_READBACK.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(error.to_string().contains("fake readback failure"));
    assert!(loan.is_none(), "failed transfer must retain the backing");
    assert_eq!(
        DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed),
        frees
    );
    assert!(
        failed_stream
            .allocate(4)
            .err()
            .unwrap()
            .to_string()
            .contains("Quarantined")
    );
    {
        use std::sync::atomic::Ordering::Relaxed;
        let runtime = Arc::new(runtime(&mut factory, &mut ep, boundary()));
        let kernel = super::super::super::PluginCompiledKernel {
            shared: shared(runtime.clone(), 0),
        };
        let invocation = kernel
            .prepare_device_invocation(&resident_only[..1])
            .unwrap();
        let stream = invocation.open_device_stream().unwrap();
        let input = invocation.upload_input(0, &seed, None).unwrap();
        let mut calls = [(); 2].map(|()| {
            invocation
                .resolve_resident(None)
                .unwrap()
                .prepare_dispatch(
                    &stream,
                    [Ok(&input)],
                    &mut vec![stream.allocate(4).unwrap()],
                    &mut vec![stream.allocate(4).unwrap()],
                )
                .unwrap()
        });
        let frees = DEVICE_FREES.load(Relaxed);
        let releases = STATE_RELEASES.load(Relaxed);
        FAIL_FLUSH.store(true, Relaxed);
        // SAFETY: the mock records all deferred work on the supplied stream.
        let error = unsafe { stream.run_dispatches(&mut calls) }.err().unwrap();
        FAIL_FLUSH.store(false, Relaxed);
        assert!(error.to_string().contains("withheld the output"));
        assert_eq!(DEVICE_FREES.load(Relaxed), frees);
        assert_eq!(STATE_RELEASES.load(Relaxed), releases);
        assert_eq!(kernel.shared.calls.load(Relaxed), 0);
        assert_eq!(
            *runtime.device.as_ref().unwrap().transaction.lock().unwrap(),
            DeviceTransaction::Quarantined
        );
    }
    for (mode, expected, transaction) in [
        (
            2,
            "did not acquire output 1",
            DeviceTransaction::Quarantined,
        ),
        (3, "requested shape differs", DeviceTransaction::Idle),
        (4, "unproven completion", DeviceTransaction::Quarantined),
    ] {
        let runtime = Arc::new(runtime(&mut factory, &mut ep, boundary()));
        let kernel = super::super::super::PluginCompiledKernel {
            shared: shared(runtime.clone(), mode),
        };
        let error = kernel
            .prepare_device_invocation(&resident_only)
            .unwrap()
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(expected), "{error}");
        assert_eq!(
            *runtime.device.as_ref().unwrap().transaction.lock().unwrap(),
            transaction
        );
        assert_eq!(
            kernel
                .shared
                .calls
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
    }
    let HostOrtValueStorage::Resident(buffer) = &first.0.storage else {
        unreachable!()
    };
    let weak = Rc::downgrade(buffer);
    assert_eq!(weak.strong_count(), 1, "successful reuse releases its loan");
    let scratch_frees = SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed);
    let state_releases = STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        state_releases > 0,
        "completed runs must release graph state"
    );
    FAIL_FLUSH.store(true, std::sync::atomic::Ordering::Relaxed);
    let error = invocation
        .run(vec![PluginDeviceInput::Resident(&first)], None)
        .err()
        .unwrap()
        .to_string();
    FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed),
        scratch_frees,
        "quarantine must retain unfenced scratch"
    );
    assert_eq!(
        STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
        state_releases,
        "quarantine must retain state owning the submitted graph and command modules"
    );
    assert!(
        error.contains("fake flush could not prove completion"),
        "{error}"
    );
    assert_eq!(
        *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
        DeviceTransaction::Quarantined
    );
    drop(first);
    assert_eq!(weak.strong_count(), 1, "quarantine retains the allocation");
    drop((multi, kernel, other, owner));
    let past = SymbolId(0);
    let present = SymbolId(1);
    let shape = |name, dtype, dims| TensorShape {
        name: Some(name),
        dtype,
        dims,
    };
    let scalar = shape("token".into(), DataType::Int32, vec![1.into()]);
    let replay_contract = DeviceGeometry::Explicit(PartitionTemplate {
        inputs: vec![
            scalar.clone(),
            shape("past".into(), DataType::Uint8, vec![Dim::Symbolic(past)]),
            shape("mask".into(), DataType::Uint8, vec![3.into()]),
        ],
        outputs: vec![
            scalar,
            shape(
                "present".into(),
                DataType::Uint8,
                vec![Dim::Symbolic(present)],
            ),
        ],
    });
    let make_replay = |runtime| {
        let mut compiled = shared(runtime, 1);
        let inner = Arc::get_mut(&mut compiled).unwrap();
        inner.compute = compute_replay;
        inner.ports = super::super::super::CompiledPorts::Device(replay_contract.clone());
        compiled
    };
    let compiled = make_replay(Arc::new(runtime(&mut factory, &mut ep, boundary())));
    let bindings = |p, t| HashMap::from([(past, p), (present, t)]);
    let capacity = bindings(3, 4);
    let error = prepare_replay(&compiled, &[0, 1], &capacity, &[(1, 1)], ReplayMode::Step)
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("does not authorize retained replay"),
        "{error}"
    );
    let scratch = [
        crate::device_recording::ReplayScratchSpec {
            slot: 0,
            source_input: 0,
            onnx_dtype: DataType::Uint32.to_onnx(),
            trailing_width: 0,
        },
        crate::device_recording::ReplayScratchSpec {
            slot: 1,
            source_input: 0,
            onnx_dtype: DataType::Uint8.to_onnx(),
            trailing_width: 0,
        },
    ];
    let indices = [crate::device_recording::ReplayIndexSpec::fixed(
        crate::device_recording::ReplayIndexSeal {
            input: 0,
            onnx_dtype: DataType::Int32.to_onnx(),
            rows: 128,
        },
    )];
    let mut replay = replay::prepare_authorized(
        &compiled,
        &[0, 1],
        &capacity,
        &[(1, 1)],
        &scratch,
        &indices,
        ReplayMode::Step,
    )
    .unwrap();
    assert!(
        replay.begin_turn().is_err(),
        "two-bank replay cannot pin a turn baseline"
    );
    let input = |value: u32| value.to_ne_bytes();
    let mask = Some(&[1u8, 2, 3][..]);
    assert!(
        replay
            .run(&[Some(&input(9)), None, mask], &bindings(1, 2))
            .is_err()
    );
    assert!(
        replay
            .run(&[Some(&input(9)), Some(&[]), mask], &bindings(0, 1))
            .is_err()
    );
    REPLAY_CALLS.with_borrow(|calls| assert!(calls.is_empty()));
    let invalid = 128i32.to_ne_bytes();
    let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
    assert!(matches!(
        replay.run(&[Some(&invalid), None, mask], &bindings(0, 1)),
        Err(EpError::InvalidTensorData { .. })
    ));
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
    REPLAY_CALLS.with_borrow(|calls| assert!(calls.is_empty()));
    for p in 0..3 {
        if p == 1 {
            for (mode, reason) in [
                (95, "compiled slot and dtype"),
                (96, "next compiled slot is 2"),
            ] {
                let failure = replay
                    .run(&[Some(&input(mode)), None, mask], &bindings(p, p + 1))
                    .expect_err("a refused scratch request must withhold the successor");
                assert!(failure.to_string().contains(reason), "{mode}: {failure}");
                assert_eq!(compiled.calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            }
        }
        let before = STAGING_ALLOCS.with(Cell::get);
        let bytes = input(p as u32 + 1);
        let hits = probe_callbacks(&compiled);
        let result = replay
            .run(&[Some(&bytes), None, mask], &bindings(p, p + 1))
            .unwrap();
        assert_eq!(
            hits.get(),
            2,
            "replayed Compute and Flush must reject reentry"
        );
        assert_eq!(result[1].as_deref().unwrap(), &([1, 2, 3][..p + 1]));
        // Two independent readbacks each time. The first valid step adds
        // only the mask, reusing even the rejected index's staging.
        assert_eq!(
            STAGING_ALLOCS.with(Cell::get) - before,
            2 + usize::from(p == 0)
        );
    }
    REPLAY_CALLS.with_borrow(|calls| {
        let [
            (first, old0, new0, state0),
            (second, old1, new1, _),
            (third, old2, new2, state2),
        ] = calls.as_slice()
        else {
            panic!("three replay calls");
        };
        assert_eq!(first.stream, second.stream);
        assert_eq!(first.stream, third.stream);
        assert_ne!(first.slot, second.slot);
        assert_eq!(
            (first.slot, old0, new0, state0),
            (third.slot, old2, new2, state2)
        );
        assert_eq!((old0, new0), (new1, old1));
        assert!(first.generation < second.generation && second.generation < third.generation);
    });
    for (mode, expected) in [
        (90, "only 1 of 2 compiled scratch slots"),
        (91, "next compiled slot is 1"),
        (92, "next compiled slot is 0"),
        (93, "1 logical bytes"),
        (94, "expected Uint8"),
    ] {
        let error = replay
            .run(&[Some(&input(mode)), None, mask], &bindings(3, 4))
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{mode}: {error}");
        assert_eq!(compiled.calls.load(std::sync::atomic::Ordering::Relaxed), 3);
    }
    let releases = STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed);
    let rejected = replay
        .run(&[Some(&input(99)), None, mask], &bindings(3, 4))
        .unwrap_err();
    assert!(
        rejected
            .to_string()
            .contains("fake retained Compute failed")
    );
    assert_eq!(
        STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
        releases + 1,
        "a successfully fenced error retires only the failed slot"
    );
    let releases = releases + 1;
    let frees = SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed);
    let device_frees = DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed);
    FAIL_FLUSH.store(true, std::sync::atomic::Ordering::Relaxed);
    let failed = replay.run(&[Some(&input(99)), None, mask], &bindings(3, 4));
    FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(failed.unwrap_err().to_string().contains("quarantined"));
    assert!(
        replay
            .run(&[Some(&input(4)), None, mask], &bindings(3, 4))
            .unwrap_err()
            .to_string()
            .contains("quarantined")
    );
    assert_eq!(compiled.calls.load(std::sync::atomic::Ordering::Relaxed), 3);
    drop(replay);
    assert_eq!(
        STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
        releases,
        "both recording states stay pinned on unknown completion"
    );
    assert_eq!(
        SCRATCH_FREES.load(std::sync::atomic::Ordering::Relaxed),
        frees,
        "both scratch banks stay pinned on unknown completion"
    );
    assert_eq!(
        DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed),
        device_frees,
        "none of the two-bank backing is freed without a fence"
    );

    REPLAY_CALLS.with_borrow_mut(Vec::clear);
    let compiled = make_replay(Arc::new(runtime(&mut factory, &mut ep, boundary())));
    let prepare_turns = |backing_limit| {
        replay::prepare_authorized(
            &compiled,
            &[0, 1],
            &bindings(10, 11),
            &[(1, 1)],
            &scratch,
            &indices,
            ReplayMode::Turn { backing_limit },
        )
    };
    let allocations = DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed);
    // Shared scalar and mask (7), three banks of scalar, present and
    // two typed scratch slots (4 + 11 + 4 + 1 each).
    let error = prepare_turns(66).err().unwrap().to_string();
    assert!(error.contains("needs 67 Device backing bytes"), "{error}");
    assert_eq!(
        DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed),
        allocations
    );
    let mut replay = prepare_turns(67).unwrap();
    assert_eq!(
        DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed),
        allocations + 14
    );
    assert!(
        replay
            .run(&[Some(&input(1)), None, mask], &bindings(0, 1))
            .is_err()
    );
    assert!(replay.begin_turn().unwrap().commit().is_err());
    let turns = DeviceReplayTurnOwner::new(replay).unwrap();
    let run = |turn: &mut OwnedPreparedDeviceReplayTurn, token, p| {
        turn.run(&[Some(&input(token)), None, mask], &bindings(p, p + 1))
            .map(|outputs| outputs[1].clone().unwrap())
    };
    let mut seed = turns.begin().unwrap();
    assert!(
        turns
            .begin()
            .err()
            .unwrap()
            .to_string()
            .contains("already owns this plan")
    );
    assert_eq!(run(&mut seed, 1, 0).unwrap(), [1]);
    assert_eq!(run(&mut seed, 2, 1).unwrap(), [1, 2]);
    seed.commit().unwrap();

    // A committed predecessor is available for the first forward, but
    // cannot itself authorize a second publication.
    assert!(turns.begin().unwrap().commit().is_err());
    let mut candidate = turns.begin().unwrap();
    assert_eq!(run(&mut candidate, 31, 2).unwrap(), [1, 2, 31]);
    assert_eq!(run(&mut candidate, 32, 3).unwrap(), [1, 2, 31, 32]);
    let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
    let copies = SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed);
    drop(candidate);
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
    assert_eq!(
        SYNCHRONOUS_COPIES.load(std::sync::atomic::Ordering::Relaxed),
        copies
    );
    let mut stale = turns.begin().unwrap();
    assert!(
        run(&mut stale, 3, 4)
            .unwrap_err()
            .to_string()
            .contains("last completed output")
    );
    assert!(stale.commit().is_err());
    let mut retry = turns.begin().unwrap();
    assert_eq!(run(&mut retry, 3, 2).unwrap(), [1, 2, 3]);
    assert_eq!(run(&mut retry, 4, 3).unwrap(), [1, 2, 3, 4]);
    retry.commit().unwrap();
    REPLAY_CALLS.with_borrow(|calls| {
        assert_eq!(calls.len(), 6);
        for (discarded, retried) in [(2, 4), (3, 5)] {
            let (d, past, present, state) = calls[discarded];
            let (r, other_past, other_present, other_state) = calls[retried];
            assert_eq!(
                (d.slot, past, present, state),
                (r.slot, other_past, other_present, other_state)
            );
            assert!(d.generation < r.generation);
        }
        assert_ne!(calls[2].2, calls[2].1);
        assert_ne!(
            calls[3].2, calls[2].1,
            "second forward must not replace the pinned baseline"
        );
    });

    {
        let mut known_failure = turns.begin().unwrap();
        let releases = STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(run(&mut known_failure, 5, 4).unwrap(), [1, 2, 3, 4, 5]);
        assert_eq!(
            STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
            releases + 1,
            "changing predecessor must retire the old executable for this destination"
        );
        let rejected = run(&mut known_failure, 99, 5).unwrap_err().to_string();
        assert!(
            rejected.contains("fake retained Compute failed"),
            "{rejected}"
        );
        assert!(run(&mut known_failure, 6, 5).is_err());
        assert!(
            known_failure.commit().is_err(),
            "a progressed turn cannot commit after a fenced error"
        );
    }
    let mut incomplete = turns.begin().unwrap();
    assert_eq!(run(&mut incomplete, 5, 4).unwrap(), [1, 2, 3, 4, 5]);
    let completed = compiled.calls.load(std::sync::atomic::Ordering::Relaxed);
    let (rejected, io) = PluginDeviceIo::measure(|| run(&mut incomplete, 98, 5));
    let rejected = rejected.unwrap_err().to_string();
    assert_eq!(io.flush.calls, 1);
    assert_eq!(io.readback.calls, 0);
    assert_eq!(
        compiled.calls.load(std::sync::atomic::Ordering::Relaxed),
        completed
    );
    assert!(
        rejected.contains("did not acquire output 1") && !rejected.contains("quarantined"),
        "{rejected}"
    );
    assert!(incomplete.commit().is_err());
    let mut continued = turns.begin().unwrap();
    assert_eq!(run(&mut continued, 6, 4).unwrap(), [1, 2, 3, 4, 6]);
    assert_eq!(
        compiled.calls.load(std::sync::atomic::Ordering::Relaxed),
        completed + 1
    );
    assert_eq!(run(&mut continued, 7, 5).unwrap(), [1, 2, 3, 4, 6, 7]);
    continued.commit().unwrap();

    let mut unknown = turns.begin().unwrap();
    for (p, token) in (6..9).zip([8, 9, 10]) {
        let output = run(&mut unknown, token, p).unwrap();
        assert_eq!(&output[..6], &[1, 2, 3, 4, 6, 7]);
    }
    let released = STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed);
    let freed = DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed);
    let completed = compiled.calls.load(std::sync::atomic::Ordering::Relaxed);
    FAIL_FLUSH.store(true, std::sync::atomic::Ordering::Relaxed);
    let failure = run(&mut unknown, 99, 9);
    FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(failure.unwrap_err().to_string().contains("quarantined"));
    assert!(
        unknown
            .commit()
            .unwrap_err()
            .to_string()
            .contains("quarantined")
    );
    assert!(
        turns
            .begin()
            .err()
            .unwrap()
            .to_string()
            .contains("quarantined")
    );
    assert_eq!(
        compiled.calls.load(std::sync::atomic::Ordering::Relaxed),
        completed
    );
    drop(turns);
    assert_eq!(
        STATE_RELEASES.load(std::sync::atomic::Ordering::Relaxed),
        released
    );
    assert_eq!(
        DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed),
        freed,
        "unknown fence quarantines all reachable owners, including the pinned baseline"
    );
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/external_device_range.c");
        let dylib = std::env::temp_dir().join(format!(
            "nxrt-external-device-range-{}.so",
            std::process::id()
        ));
        assert!(
            std::process::Command::new("cc")
                .args(["-shared", "-fPIC"])
                .arg(fixture)
                .arg("-o")
                .arg(&dylib)
                .status()
                .unwrap()
                .success()
        );
        let transport = unsafe { super::super::super::PluginLibrary::open(&dylib) }.unwrap();
        std::fs::remove_file(&dylib).unwrap();
        let retained = transport.clone().with_session_config(
            super::super::super::PluginSessionOptions::new([(
                "nxrt.pre_factory.cuda.wheel_search_paths".into(),
                "/fixture/site-packages".into(),
            )])
            .unwrap(),
        );
        drop(transport);
        let range = |address, bytes| {
            Some((
                std::num::NonZeroUsize::new(address).unwrap(),
                std::num::NonZeroUsize::new(bytes).unwrap(),
            ))
        };
        retained.fence_cuda_legacy_stream(3, None).unwrap();
        retained.fence_cuda_legacy_stream(3, range(42, 4)).unwrap();
        assert!(
            retained
                .fence_cuda_legacy_stream(3, range(42, 5))
                .unwrap_err()
                .to_string()
                .contains("outside the selected primary context")
        );
        assert!(
            retained
                .fence_cuda_legacy_stream(2, None)
                .unwrap_err()
                .to_string()
                .contains("could not be fenced")
        );
        let image = retained.image.clone();
        let mut missing = retained;
        missing.image = super::super::super::code::NativeCodeImage::current_process();
        assert!(
            missing
                .fence_cuda_legacy_stream(3, None)
                .unwrap_err()
                .to_string()
                .contains("fence v1 unavailable")
        );
        for (error, fail_fence) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut exact = runtime(&mut factory, &mut ep, boundary());
            exact.lib = image.clone();
            let exact = Arc::new(exact);
            let shared = shared(exact.clone(), 0);
            let mut value = Rc::new(42_u32);
            let address = Rc::get_mut(&mut value).unwrap() as *mut u32;
            let weak = Rc::downgrade(&value);
            let plan = Rc::new(
                super::super::super::PluginCompiledKernel { shared }
                    .prepare_external_device_invocation()
                    .unwrap(),
            );
            let nested = plan.clone();
            let producer = move |handle: usize| {
                assert_eq!(*value, 42);
                assert_eq!(
                    *nested
                        .0
                        .kernel()
                        .shared
                        .runtime
                        .device
                        .as_ref()
                        .unwrap()
                        .transaction
                        .try_lock()
                        .unwrap(),
                    DeviceTransaction::Acquiring,
                );
                // SAFETY: reentry must decline before the callback.
                let nested_error = unsafe { nested.run(|_| panic!("unexpected nested producer")) }
                    .err()
                    .expect("nested submission must reject the busy stream");
                assert!(
                    nested_error
                        .to_string()
                        .contains("reserved by an external producer")
                );
                unsafe { (*(handle as *mut Stream)).producer = address };
                if error {
                    Err(kernel_error("fake producer enqueued then failed"))
                } else {
                    Ok(address as usize)
                }
            };
            FAIL_FLUSH.store(fail_fence, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: the callback owns the aligned u32 until stream retirement.
            let result = unsafe { plan.run(producer) };
            FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(
                *exact.device.as_ref().unwrap().transaction.lock().unwrap(),
                if fail_fence {
                    DeviceTransaction::Quarantined
                } else {
                    DeviceTransaction::Idle
                },
            );
            assert_eq!(weak.strong_count(), usize::from(fail_fence));
            if error || fail_fence {
                let message = result.err().unwrap().to_string();
                if error {
                    assert!(
                        message.contains("fake producer enqueued then failed"),
                        "{message}"
                    );
                }
                if fail_fence {
                    assert!(
                        message.contains("fake flush could not prove completion"),
                        "{message}"
                    );
                }
            } else {
                let output = result.unwrap();
                let HostOrtValueStorage::Resident(buffer) = &output.0.storage else {
                    unreachable!()
                };
                assert_eq!(unsafe { *buffer.token.cast::<u32>() }, 43);
            }
            if fail_fence {
                // SAFETY: no pointer is returned. Quarantine must precede acquisition.
                let blocked = unsafe {
                    plan.run_to_host(|_| panic!("quarantined runtime acquired a new producer"))
                }
                .unwrap_err();
                assert!(blocked.to_string().contains("Quarantined"), "{blocked}");
            } else {
                // Even an unwinding producer may have enqueued work.
                // Flush reads its input before the producer can drop.
                let mut input = Rc::new(42_u32);
                let address = ptr::from_mut(Rc::get_mut(&mut input).unwrap());
                let released = Rc::downgrade(&input);
                let flushes = FLUSHES.load(std::sync::atomic::Ordering::Relaxed);
                // SAFETY: the closure pins its input and the mock stream
                // checks that exact value on Flush.
                let error = unsafe {
                    plan.run_to_host(move |handle| {
                        assert_eq!(*input, 42);
                        (*(handle as *mut Stream)).producer = address;
                        panic!("producer unwound after enqueue")
                    })
                }
                .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("panicked during stream acquisition")
                );
                assert_eq!(
                    FLUSHES.load(std::sync::atomic::Ordering::Relaxed),
                    flushes + 1
                );
                assert!(released.upgrade().is_none());
                // SAFETY: this independent producer owns its current input.
                let next = Box::new([7_u32]);
                let bytes =
                    unsafe { plan.run_to_host(move |_| Ok(next.as_ptr() as usize)) }.unwrap();
                assert_eq!(bytes, 8_u32.to_ne_bytes());
            }
        }
    }
    // A genuine zero-scratch fixed route uses the same invocation stream,
    // disjoint banks, fenced publication and quarantine as compact replay.
    let query = SymbolId(11);
    let static_dim = Dim::Static;
    let live_dim = Dim::Symbolic(query);
    let cache = |name| {
        shape(
            name,
            DataType::Float16,
            vec![static_dim(1), static_dim(1), static_dim(6), static_dim(1)],
        )
    };
    let rows = |name, dtype| {
        shape(
            name,
            dtype,
            vec![static_dim(1), static_dim(1), live_dim, static_dim(1)],
        )
    };
    let fixed_runtime = Arc::new(runtime(&mut factory, &mut ep, boundary()));
    let mut compiled = shared(fixed_runtime.clone(), 1);
    let inner = Arc::get_mut(&mut compiled).unwrap();
    inner.compute = compute_fixed_pair;
    inner.ports =
        super::super::super::CompiledPorts::Device(DeviceGeometry::Explicit(PartitionTemplate {
            inputs: vec![
                cache("past_k".into()),
                cache("past_v".into()),
                rows("update_k".into(), DataType::Float16),
                rows("update_v".into(), DataType::Float16),
                rows("query".into(), DataType::Float32),
                shape(
                    "positions".into(),
                    DataType::Int64,
                    vec![static_dim(1), live_dim],
                ),
            ],
            outputs: vec![
                cache("present_k".into()),
                cache("present_v".into()),
                rows("y".into(), DataType::Float32),
            ],
        }));
    let pairs = [(0, 0), (1, 1)];
    let ceilings = HashMap::from([(query, 2)]);
    let outputs = [
        PluginOutputDisposition::Resident,
        PluginOutputDisposition::Resident,
        PluginOutputDisposition::Host,
    ];
    let invocation = super::super::super::PluginCompiledKernel {
        shared: compiled.clone(),
    }
    .prepare_device_invocation(&outputs)
    .unwrap();
    assert!(
        invocation
            .prepare_fixed_pair_replay(&ceilings, &pairs, FixedReplayStorage::Separate, None)
            .err()
            .unwrap()
            .to_string()
            .contains("does not authorize fixed-pair replay")
    );
    use crate::device_recording::FixedReplayStorage;
    let route = replay::FixedPairRoute {
        key_update: 2,
        value_update: 3,
        query: 4,
        positions: 5,
        output: 2,
    };
    let step = |replay: &mut PreparedDeviceReplay,
                positions: &[i64],
                keys: &[u16],
                values: &[u16],
                marker: f32| {
        let pos = positions
            .iter()
            .flat_map(|p| p.to_ne_bytes())
            .collect::<Vec<_>>();
        let key = keys
            .iter()
            .flat_map(|p| p.to_ne_bytes())
            .collect::<Vec<_>>();
        let value = values
            .iter()
            .flat_map(|p| p.to_ne_bytes())
            .collect::<Vec<_>>();
        let q = positions
            .iter()
            .flat_map(|_| marker.to_ne_bytes())
            .collect::<Vec<_>>();
        FIXED_UPLOAD.with_borrow_mut(|upload| *upload = None);
        let result = replay.run(
            &[None, None, Some(&key), Some(&value), Some(&q), Some(&pos)],
            &HashMap::from([(query, positions.len())]),
        );
        FIXED_UPLOAD.with_borrow(|upload| {
            if let Some((source, _, staged)) = upload {
                assert_ne!(
                    *source,
                    pos.as_ptr().addr(),
                    "upload loans its own Host copy"
                );
                assert_eq!(
                    *staged, pos,
                    "the validated copy is the original exact payload"
                );
            }
        });
        result
    };
    let output = |returned: Vec<Option<Vec<u8>>>| {
        assert!(returned[0].is_none() && returned[1].is_none());
        returned[2]
            .as_ref()
            .unwrap()
            .chunks_exact(4)
            .map(|bytes| u32::from_ne_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let allocated = DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed);
    let mut full = replay::prepare_fixed_authorized(
        &compiled,
        &[2],
        &ceilings,
        &pairs,
        route,
        FixedReplayStorage::Separate,
        None,
    )
    .unwrap();
    assert_eq!(
        output(step(&mut full, &[0, 1], &[1, 2], &[10, 20], 0.).unwrap()),
        [34, 33]
    );
    let staging = STAGING_ALLOCS.with(Cell::get);
    let position_source = FIXED_UPLOAD.with_borrow(|v| v.as_ref().unwrap().0);
    assert_eq!(
        output(step(&mut full, &[2, 3], &[3, 4], &[30, 40], 0.).unwrap()),
        [111, 110]
    );
    assert_eq!(
        FIXED_UPLOAD.with_borrow(|v| v.as_ref().unwrap().0),
        position_source
    );
    // Only the independent Host snapshot still allocates.
    assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
    let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
    let computes = FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed);
    let error = step(&mut full, &[4, 6], &[99, 99], &[99, 99], 0.)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("position_ids row 1 is 6, expected 5"),
        "{error}"
    );
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
    assert_eq!(
        FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed),
        computes
    );
    assert_eq!(
        output(step(&mut full, &[4, 5], &[5, 6], &[50, 60], 0.).unwrap()),
        [232, 231]
    );
    let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
    let computes = FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed);
    let error = step(&mut full, &[6, 7], &[99, 99], &[99, 99], 0.)
        .unwrap_err()
        .to_string();
    assert!(error.contains("6 with 2 rows but capacity is 6"), "{error}");
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
    assert_eq!(
        FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed),
        computes
    );
    assert_eq!(
        DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed) - allocated,
        10
    );
    drop(full);

    // A failed write to the private suffix must never advance the cursor.
    // Recover with a shorter append, then truncate and reset without
    // migrating the banks or revealing stale rows from the previous use.
    {
        use std::sync::atomic::Ordering::Relaxed;
        let allocated = DEVICE_ALLOCS.load(Relaxed);
        let freed = DEVICE_FREES.load(Relaxed);
        const P: u16 = 0x7e00;
        FIXED_POISON.set(true);
        APPEND_AUDIT.replace(Some([[P; 6]; 2]));
        let mut append = replay::prepare_fixed_authorized(
            &compiled,
            &[2],
            &ceilings,
            &pairs,
            route,
            FixedReplayStorage::Append,
            None,
        )
        .unwrap();
        FIXED_POISON.set(false);
        assert_eq!(DEVICE_ALLOCS.load(Relaxed) - allocated, 7);
        assert!(append.truncate_fixed_prefix(1).is_err());
        assert_eq!(
            output(step(&mut append, &[0, 1], &[1, 2], &[10, 20], 0.).unwrap()),
            [34, 33]
        );
        let prefill_source = FIXED_UPLOAD.with_borrow(|v| v.as_ref().unwrap().0);
        let snapshot = || APPEND_AUDIT.with_borrow(|cells| cells.unwrap());
        let before = [[1, 2, P, P, P, P], [10, 20, P, P, P, P]];
        assert_eq!(snapshot(), before);
        let uploads = UPLOADS.load(Relaxed);
        for invalid in [[1, 2], [2, 2], [2, 4]] {
            assert!(step(&mut append, &invalid, &[7, 8], &[70, 80], 0.).is_err());
        }
        assert_eq!(UPLOADS.load(Relaxed), uploads);
        assert_eq!(snapshot(), before);
        for marker in [-1., -3.] {
            assert!(step(&mut append, &[2, 3], &[7, 8], &[70, 80], marker).is_err());
            assert!(append.truncate_fixed_prefix(3).is_err());
            assert_eq!(snapshot(), [[1, 2, 7, 8, P, P], [10, 20, P, P, P, P]]);
        }
        let staging = STAGING_ALLOCS.with(Cell::get);
        assert_eq!(
            output(step(&mut append, &[2], &[3], &[30], 0.).unwrap()),
            [67]
        );
        assert_eq!(STAGING_ALLOCS.with(Cell::get), staging + 1);
        assert_eq!(
            FIXED_UPLOAD.with_borrow(|v| v.as_ref().unwrap().0),
            prefill_source
        );
        assert_eq!(snapshot(), [[1, 2, 3, 8, P, P], [10, 20, 30, P, P, P]]);
        append.truncate_fixed_prefix(1).unwrap();
        assert!(append.truncate_fixed_prefix(2).is_err());
        assert_eq!(
            output(step(&mut append, &[1, 2], &[4, 5], &[40, 50], 0.).unwrap()),
            [111, 110]
        );
        append.truncate_fixed_prefix(0).unwrap();
        assert_eq!(
            output(step(&mut append, &[0], &[6], &[60], 0.).unwrap()),
            [67]
        );
        assert_eq!(snapshot(), [[6, 4, 5, 8, P, P], [60, 40, 50, P, P, P]]);
        assert_eq!(DEVICE_ALLOCS.load(Relaxed) - allocated, 7);
        append.truncate_fixed_prefix(0).unwrap();
        step(&mut append, &[0, 1], &[1, 2], &[10, 20], 0.).unwrap();
        let provisional = |turn: &mut PreparedDeviceReplayTurn<'_>, pos: i64| {
            turn.run(
                &[
                    None,
                    None,
                    Some(&7u16.to_ne_bytes()),
                    Some(&70u16.to_ne_bytes()),
                    Some(&0f32.to_ne_bytes()),
                    Some(&pos.to_ne_bytes()),
                ],
                &HashMap::from([(query, 1)]),
            )
        };
        {
            let mut turn = append.begin_turn().unwrap();
            assert_eq!(output(provisional(&mut turn, 2).unwrap()), [111]);
            assert_eq!(output(provisional(&mut turn, 3).unwrap()), [188]);
            // A downstream error drops the guard without publishing either row.
        }
        assert!(append.truncate_fixed_prefix(3).is_err());
        let mut turn = append.begin_turn().unwrap();
        provisional(&mut turn, 2).unwrap();
        assert!(provisional(&mut turn, 2).is_err());
        assert!(turn.commit().is_err());
        let mut turn = append.begin_turn().unwrap();
        provisional(&mut turn, 2).unwrap();
        turn.commit().unwrap();
        assert!(step(&mut append, &[2], &[3], &[30], 0.).is_err());
        append.truncate_fixed_prefix(2).unwrap();
        assert_eq!(DEVICE_ALLOCS.load(Relaxed) - allocated, 7);
        drop(append);
        assert_eq!(DEVICE_FREES.load(Relaxed) - freed, 7);

        // No earlier writer may commit or truncate when a later writer
        // has an empty turn, a different end position or a shorter prefix.
        FIXED_POISON.set(true);
        let prepare_writer = || {
            replay::prepare_fixed_authorized(
                &compiled,
                &[2],
                &ceilings,
                &pairs,
                route,
                FixedReplayStorage::Append,
                None,
            )
        };
        let mut group = [(); 2].map(|_| prepare_writer().unwrap());
        FIXED_POISON.set(false);
        // A new plan cannot take ownership of a live bank. The original
        // group must still be able to append after the rejected allocation.
        let freed = DEVICE_FREES.load(Relaxed);
        DUPLICATE_NEXT.set(true);
        let error = prepare_writer().err().unwrap().to_string();
        assert!(error.contains("same live token twice"), "{error}");
        assert_eq!(DEVICE_FREES.load(Relaxed), freed);
        for second_rows in [0, 2, 1] {
            let mut turns = group
                .iter_mut()
                .map(|p| p.begin_turn().unwrap())
                .collect::<Vec<_>>();
            provisional(&mut turns[0], 0).unwrap();
            for row in 0..second_rows {
                provisional(&mut turns[1], row).unwrap();
            }
            let storage = turns.as_ptr();
            let result = PreparedDeviceReplayTurn::commit_fixed_appends(&mut turns);
            assert!(turns.is_empty());
            assert_eq!(storage, turns.as_ptr());
            assert_eq!(result.is_ok(), second_rows == 1, "{result:?}");
        }
        step(&mut group[0], &[1, 2], &[2, 3], &[20, 30], 0.).unwrap();
        assert!(PreparedDeviceReplay::truncate_fixed_prefixes(&mut group, 2).is_err());
        group[0].truncate_fixed_prefix(3).unwrap();
        group[0].truncate_fixed_prefix(0).unwrap();
        let mut reader = replay::prepare_fixed_authorized(
            &compiled,
            &[2],
            &ceilings,
            &pairs,
            route,
            FixedReplayStorage::Append,
            Some(SharedReplayPositions {
                source: &group[0],
                source_input: 5,
                destination_input: 5,
            }),
        )
        .unwrap();
        check_shared_append_positions(&mut group[0], &mut reader, query, provisional);
        drop(reader);
        // A failed fence must pin even a partially written bank. Reset
        // cannot turn an unconfirmed stream into a fresh session.
        let mut isolated = shared(Arc::new(runtime(&mut factory, &mut ep, boundary())), 1);
        let inner = Arc::get_mut(&mut isolated).unwrap();
        inner.compute = compute_fixed_pair;
        inner.ports = compiled.ports.clone();
        for (target, source_input, destination_input) in
            [(&isolated, 5, 5), (&compiled, 2, 5), (&compiled, 5, 4)]
        {
            let before = DEVICE_ALLOCS.load(Relaxed);
            assert!(
                replay::prepare_fixed_authorized(
                    target,
                    &[2],
                    &ceilings,
                    &pairs,
                    route,
                    FixedReplayStorage::Append,
                    Some(SharedReplayPositions {
                        source: &group[0],
                        source_input,
                        destination_input
                    })
                )
                .is_err()
            );
            assert_eq!(DEVICE_ALLOCS.load(Relaxed), before);
        }
        drop(group);
        let mut attempt = replay::prepare_fixed_authorized(
            &isolated,
            &[2],
            &ceilings,
            &pairs,
            route,
            FixedReplayStorage::Append,
            None,
        )
        .unwrap();
        step(&mut attempt, &[0], &[1], &[10], 0.).unwrap();
        let released = DEVICE_FREES.load(Relaxed);
        FAIL_FLUSH.store(true, Relaxed);
        let error = step(&mut attempt, &[1], &[2], &[20], -1.).unwrap_err();
        FAIL_FLUSH.store(false, Relaxed);
        assert!(error.to_string().contains("quarantined"), "{error}");
        let uploads = UPLOADS.load(Relaxed);
        assert!(attempt.truncate_fixed_prefix(0).is_err());
        assert!(step(&mut attempt, &[1], &[2], &[20], 0.).is_err());
        assert_eq!(UPLOADS.load(Relaxed), uploads);
        drop(attempt);
        assert_eq!(DEVICE_FREES.load(Relaxed), released);
        APPEND_AUDIT.replace(None);
    }

    let allocated = DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed);
    FIXED_POISON.set(true);
    let mut replay = replay::prepare_fixed_authorized(
        &compiled,
        &[2],
        &ceilings,
        &pairs,
        route,
        FixedReplayStorage::Separate,
        None,
    )
    .unwrap();
    FIXED_POISON.set(false);
    assert_eq!(
        DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed) - allocated,
        4 + 2 * 3,
        "only four ingress owners and the two banks of physical K/V/Y; no dummy scratch"
    );
    let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        step(&mut replay, &[1, 2], &[1, 2], &[10, 20], 0.).is_err(),
        "cold history must start at zero"
    );
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
    assert_eq!(
        output(step(&mut replay, &[0, 1], &[1, 2], &[10, 20], 0.).unwrap()),
        [34, 33]
    );
    let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
    let computes = FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed);
    for invalid in [[1, 2], [2, 2], [2, 4], [2, -1]] {
        assert!(matches!(
            step(&mut replay, &invalid, &[3, 4], &[30, 40], 0.),
            Err(EpError::InvalidTensorData { .. })
        ));
    }
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
    assert_eq!(
        FIXED_COMPUTES.load(std::sync::atomic::Ordering::Relaxed),
        computes
    );
    for (marker, message) in [
        (-1., "failed after writing K only"),
        (-2., "read-only tensor storage"),
        (-3., "did not acquire output 1"),
    ] {
        let error = step(&mut replay, &[2, 3], &[99, 99], &[99, 99], marker)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(message) && !error.contains("quarantined"),
            "{error}"
        );
    }
    assert_eq!(
        output(step(&mut replay, &[2], &[3], &[30], 0.).unwrap()),
        [67]
    );
    assert_eq!(
        DEVICE_ALLOCS.load(std::sync::atomic::Ordering::Relaxed) - allocated,
        10,
        "retries must reuse the prepared banks"
    );
    let released = DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed);
    let calls = compiled.calls.load(std::sync::atomic::Ordering::Relaxed);
    FAIL_FLUSH.store(true, std::sync::atomic::Ordering::Relaxed);
    let error = step(&mut replay, &[3], &[4], &[40], 0.)
        .unwrap_err()
        .to_string();
    FAIL_FLUSH.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(error.contains("quarantined"), "{error}");
    let uploads = UPLOADS.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        step(&mut replay, &[3], &[4], &[40], 0.)
            .unwrap_err()
            .to_string()
            .contains("quarantined")
    );
    assert_eq!(UPLOADS.load(std::sync::atomic::Ordering::Relaxed), uploads);
    assert_eq!(
        compiled.calls.load(std::sync::atomic::Ordering::Relaxed),
        calls
    );
    drop(replay);
    assert_eq!(
        DEVICE_FREES.load(std::sync::atomic::Ordering::Relaxed),
        released
    );

    for abandon in [false, true] {
        use std::sync::atomic::Ordering::Relaxed;
        let owner = Arc::new(runtime(&mut factory, &mut ep, boundary()));
        let compiled = super::super::super::PluginCompiledKernel {
            shared: shared(owner.clone(), 0),
        };
        let invocation = compiled
            .prepare_device_invocation(&[PluginOutputDisposition::Resident])
            .unwrap();
        let input = invocation
            .upload_input(0, &42_u32.to_ne_bytes(), None)
            .unwrap();
        let stream = invocation.open_device_stream().unwrap();
        let pending = invocation
            .resolve_resident(None)
            .unwrap()
            .prepare_dispatch(
                &stream,
                [Ok(&input)],
                &mut vec![stream.allocate(4).unwrap()],
                &mut vec![stream.allocate(4).unwrap()],
            )
            .unwrap()
            .enqueue()
            .unwrap();
        let flushes = FLUSHES.load(Relaxed);
        let frees = DEVICE_FREES.load(Relaxed);
        let states = STATE_RELEASES.load(Relaxed);
        drop((input, stream));
        if abandon {
            drop(pending);
        } else {
            FAIL_FLUSH.store(true, Relaxed);
            let error = pending.finish().err().unwrap().to_string();
            FAIL_FLUSH.store(false, Relaxed);
            assert!(
                error.contains("fake flush could not prove completion"),
                "{error}"
            );
        }
        assert_eq!(FLUSHES.load(Relaxed), flushes + usize::from(!abandon));
        assert_eq!(DEVICE_FREES.load(Relaxed), frees);
        assert_eq!(STATE_RELEASES.load(Relaxed), states);
        assert_eq!(
            *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
            DeviceTransaction::Quarantined
        );
    }

    for fail_fence in [false, true] {
        use std::sync::atomic::Ordering::Relaxed;
        let owner = Arc::new(runtime(&mut factory, &mut ep, boundary()));
        let compiled = super::super::super::PluginCompiledKernel {
            shared: shared(owner.clone(), 5),
        };
        let invocation = compiled
            .prepare_device_invocation(&[PluginOutputDisposition::Resident; 2])
            .unwrap();
        let input = invocation
            .upload_input(0, &42_u32.to_ne_bytes(), None)
            .unwrap();
        // A successful plugin status cannot mask a rejected allocation,
        // even outside the explicitly budgeted path.
        let error = invocation
            .run(vec![PluginDeviceInput::Host(&42_u32.to_ne_bytes())], None)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("allocator rejected 17 bytes"), "{error}");
        assert_eq!(
            *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
            DeviceTransaction::Idle
        );
        let stream = invocation.open_device_stream().unwrap();
        let mut warm = invocation
            .resolve_resident(None)
            .unwrap()
            .prepare_budgeted_dispatch(
                &stream,
                [Ok(&input)],
                &mut vec![stream.allocate(4).unwrap(), stream.allocate(4).unwrap()],
                &mut vec![stream.allocate(4).unwrap()],
                8,
            )
            .unwrap();
        let (allocs, frees, states) = (
            DEVICE_ALLOCS.load(Relaxed),
            DEVICE_FREES.load(Relaxed),
            STATE_RELEASES.load(Relaxed),
        );
        FAIL_FLUSH.store(fail_fence, Relaxed);
        let error = warm.run().err().unwrap().to_string();
        FAIL_FLUSH.store(false, Relaxed);
        assert!(
            error.contains("request for 5 bytes exceeds the remaining 4 bytes"),
            "{error}"
        );
        assert_eq!(error.contains("quarantined"), fail_fence, "{error}");
        assert_eq!(
            DEVICE_ALLOCS.load(Relaxed),
            allocs,
            "reuse the completed loan and never allocate after refusal"
        );
        assert_eq!(
            DEVICE_FREES.load(Relaxed),
            frees + if fail_fence { 0 } else { 3 }
        );
        assert_eq!(
            STATE_RELEASES.load(Relaxed),
            states + usize::from(!fail_fence)
        );
        assert_eq!(
            *owner.device.as_ref().unwrap().transaction.lock().unwrap(),
            if fail_fence {
                DeviceTransaction::Quarantined
            } else {
                DeviceTransaction::Idle
            }
        );
    }

    unsafe { memory_info::release(memory) };
}
