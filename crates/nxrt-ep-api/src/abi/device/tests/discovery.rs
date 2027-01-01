use super::*;

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
fn enumeration_retains_explicit_or_plugin_hardware_until_runtime_teardown() {
    unsafe extern "C" fn discover_fake(
        factory: *mut ort::OrtEpFactory,
        candidates: *const *const ort::OrtHardwareDevice,
        num: usize,
        out: *mut *mut ort::OrtEpDevice,
        _: usize,
        count: *mut usize,
    ) -> ort::OrtStatusPtr {
        if num > 1 {
            return status_error("fake factory expected at most one candidate");
        }
        let mut hw = ptr::null_mut();
        let api = unsafe { &*(*host::ort_api()).GetEpApi.unwrap()() };
        unsafe {
            if num == 0 {
                let status = api.CreateHardwareDevice.unwrap()(
                    ort::OrtHardwareDeviceType_GPU,
                    4321,
                    7,
                    c"Fake".as_ptr(),
                    ptr::null(),
                    &mut hw,
                );
                if !status.is_null() {
                    return status;
                }
            } else {
                hw = (*candidates).cast_mut();
            }
            let (vendor, ordinal) = (hardware_vendor(hw), hardware_id(hw));
            let Ok(ordinal) = i32::try_from(ordinal) else {
                return status_error("fake factory expected a signed allocator ordinal");
            };
            let status = api.CreateEpDevice.unwrap()(factory, hw, ptr::null(), ptr::null(), out);
            if num == 0 {
                api.ReleaseHardwareDevice.unwrap()(hw);
            }
            if !status.is_null() {
                return status;
            }
            let mut info = ptr::null_mut();
            let status = memory_info::create(
                c"Fake".as_ptr(),
                ort::OrtMemoryInfoDeviceType_GPU,
                vendor,
                ordinal,
                ort::OrtDeviceMemoryType_DEFAULT,
                64,
                ort::OrtDeviceAllocator,
                &mut info,
            );
            if !status.is_null() {
                return status;
            }
            let status = api.EpDevice_AddAllocatorInfo.unwrap()(*out, info);
            memory_info::release(info);
            if !status.is_null() {
                return status;
            }
            *count = 1;
            ptr::null_mut()
        }
    }
    let library: libloading::Library = libloading::os::unix::Library::this().into();
    let mut factory = ort::OrtEpFactory {
        GetSupportedDevices: Some(discover_fake),
        ..Default::default()
    };
    let runtime = PluginRuntime {
        initializer_owners: vec![],
        path: "fake-discovery".into(),
        lib: super::super::super::code::NativeCodeImage::new(library),
        factory: &mut factory,
        ep: ptr::null_mut(),
        release_factory: None,
        compute_infos: vec![],
        registered_device: None,
        device: None,
    };
    for (candidate, vendor, ordinal) in [
        (None, 4321, 7),
        (
            Some(PluginHardwareDevice::new(
                ort::OrtHardwareDeviceType_GPU,
                1234,
                19,
            )),
            1234,
            19,
        ),
    ] {
        let registered = RegisteredDevice::open(&runtime, candidate).unwrap();
        assert_eq!(registered.hardware(), registered.device.hardware);
        assert_eq!(registered.ordinal(), ordinal);
        assert_eq!(unsafe { hardware_vendor(registered.hardware()) }, vendor);
        let info = registered.resolve(None).unwrap();
        let mut wrong = memory_info::identity(info).unwrap().0;
        wrong.id += 1;
        assert!(registered.resolve(Some(wrong)).is_none());
        let lifetime = memory_info::lifetime(info);
        drop(registered);
        assert!(lifetime.upgrade().is_none());
    }
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
fn compute_observes_the_flushed_stream_and_failed_flush_quarantines_it() {
    use std::sync::atomic::{AtomicBool, Ordering};

    #[repr(C)]
    struct FakeStream {
        table: ort::OrtSyncStreamImpl,
        seen_by_compute: bool,
        fail: bool,
        released: Arc<AtomicBool>,
    }
    unsafe extern "C" fn handle(raw: *mut ort::OrtSyncStreamImpl) -> *mut c_void {
        raw.cast()
    }
    unsafe extern "C" fn flush(raw: *mut ort::OrtSyncStreamImpl) -> ort::OrtStatusPtr {
        let stream = unsafe { &*raw.cast::<FakeStream>() };
        if !stream.seen_by_compute || stream.fail {
            status_error("fake stream did not complete")
        } else {
            ptr::null_mut()
        }
    }
    unsafe extern "C" fn release(raw: *mut ort::OrtSyncStreamImpl) {
        let stream = unsafe { Box::from_raw(raw.cast::<FakeStream>()) };
        stream.released.store(true, Ordering::Release);
    }
    let image: libloading::Library = libloading::os::unix::Library::this().into();
    let image = super::super::super::code::NativeCodeImage::new(image);
    let make_runtime = || {
        Arc::new(PluginRuntime {
            initializer_owners: vec![],
            path: "fake-stream".into(),
            lib: image.clone(),
            factory: ptr::null_mut(),
            ep: ptr::null_mut(),
            release_factory: None,
            compute_infos: vec![],
            registered_device: None,
            device: None,
        })
    };
    let runtime = make_runtime();
    let other_runtime = make_runtime();
    let mut no_stream = HostKernelContext::device(vec![], vec![], DeviceScratch::empty_for_test());
    let mut out = ptr::null_mut();
    // SAFETY: out is writable. An invalid descriptor is rejected before use.
    unsafe {
        no_stream
            .device_scratch()
            .request(ptr::null(), 1, None, &mut out)
    }
    .unwrap_err();
    assert!(matches!(
        finish_compute(&no_stream, 0, Ok(())),
        Err(SubmissionFailure::Quarantine(error)) if error.to_string().contains("scratch request failed")
    ));
    let submitted = invoke_device_compute(&mut no_stream, &runtime, 0, |_| unsafe {
        host::host_create_status(ort::ORT_INVALID_ARGUMENT, c"invalid index".as_ptr())
    });
    let Err(SubmissionFailure::Quarantine(error)) = finish_compute(&no_stream, 0, submitted) else {
        panic!("an invalid argument without a stream cannot prove completion");
    };
    let mut transaction = DeviceTransaction::Idle;
    let error = quarantine_submission(&mut transaction, no_stream, error);
    assert_eq!(transaction, DeviceTransaction::Quarantined);
    assert!(error.to_string().contains("invalid index"));

    for (fail, invalid) in [(false, false), (true, false), (false, true), (true, true)] {
        let released = Arc::new(AtomicBool::new(false));
        let raw = Box::into_raw(Box::new(FakeStream {
            table: ort::OrtSyncStreamImpl {
                ort_version_supported: ort::ORT_API_VERSION,
                GetHandle: Some(handle),
                Flush: Some(flush),
                Release: Some(release),
                ..Default::default()
            },
            seen_by_compute: false,
            fail,
            released: released.clone(),
        }));
        let spec = TensorSpec {
            dtype: DataType::Float32,
            shape: vec![1],
            len: 4,
        };
        let output = spec
            .value(HostOrtValueStorage::Staging(
                HostStaging::new(&staging_provider(), &spec).unwrap(),
            ))
            .unwrap();
        let mut context =
            HostKernelContext::device(vec![], vec![output], DeviceScratch::empty_for_test());
        context.stream = Some(Rc::new(InvocationStream {
            raw: raw.cast(),
            release,
            runtime: runtime.clone(),
        }));
        let stream = context.stream.as_ref().unwrap();
        assert!(
            stream
                .validate_external_range_with(&other_runtime, 42, 4, || {
                    panic!("must not negotiate across runtimes")
                })
                .unwrap_err()
                .to_string()
                .contains("exact invocation runtime")
        );
        assert!(
            stream
                .validate_external_device_range(&runtime, 42, 4)
                .unwrap_err()
                .to_string()
                .contains("lacks external device range validation v1")
        );
        unsafe extern "C" fn validate(
            raw: *mut ort::OrtSyncStreamImpl,
            address: usize,
            bytes: usize,
        ) -> *mut ort::OrtStatus {
            let stream = unsafe { &*raw.cast::<FakeStream>() };
            if stream.table.GetHandle.is_some() && address == 42 && bytes == 4 {
                ptr::null_mut()
            } else {
                status_error("unexpected invocation range")
            }
        }
        assert!(
            stream
                .validate_external_range_with(&runtime, 42, 4, || Some(validate))
                .is_ok()
        );
        assert!(
            stream
                .validate_external_range_with(&runtime, 42, 3, || Some(validate))
                .unwrap_err()
                .to_string()
                .contains("unexpected invocation range")
        );
        let submitted = invoke_device_compute(&mut context, &runtime, 0, |context| unsafe {
            let api = &*host::ort_api();
            let mut sync = ptr::null_mut();
            let mut gpu = ptr::null_mut();
            assert!(api.KernelContext_GetSyncStream.unwrap()(context, &mut sync).is_null());
            assert!(api.KernelContext_GetGPUComputeStream.unwrap()(context, &mut gpu).is_null());
            assert_eq!(sync, raw.cast());
            assert_eq!(gpu, raw.cast());
            assert_eq!(api.SyncStream_GetHandle.unwrap()(sync), gpu);
            (*raw).seen_by_compute = true;
            if invalid {
                host::host_create_status(ort::ORT_INVALID_ARGUMENT, c"invalid index".as_ptr())
            } else {
                ptr::null_mut()
            }
        });
        let (result, counters) = PluginDeviceIo::measure(|| finish_compute(&context, 0, submitted));
        assert_eq!(counters.flush.calls, 1);
        assert_eq!(counters.flush.failures, u64::from(fail));
        if fail {
            let mut quarantined = DeviceTransaction::Idle;
            let Err(SubmissionFailure::Quarantine(error)) = result else {
                panic!("failed fence must reject completion");
            };
            let error = quarantine_submission(&mut quarantined, context, error);
            assert_eq!(quarantined, DeviceTransaction::Quarantined);
            assert!(error.to_string().contains("OrtSyncStreamImpl.Flush"));
            if invalid {
                assert!(error.to_string().contains("invalid index"));
            }
            assert!(!released.load(Ordering::Acquire));
        } else {
            if invalid {
                let Err(SubmissionFailure::Retire(error)) = result else {
                    panic!("bad input must retire after a successful fence");
                };
                assert!(error.to_string().contains("invalid index"));
            } else {
                assert!(result.is_ok());
            }
            drop(context);
            assert!(released.load(Ordering::Acquire));
        }
    }
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore = "requires the OS dynamic loader")]
fn opaque_device_binding_keeps_exact_plan_alive_and_checks_extent() {
    unsafe extern "C" fn free(_: *mut ort::OrtAllocator, _: *mut c_void) {}
    unsafe extern "C" fn release(_: *mut ort::OrtEpFactory, _: *mut ort::OrtAllocator) {}

    let mut info = ptr::null_mut();
    assert!(
        unsafe {
            memory_info::create(
                c"Fake device".as_ptr(),
                ort::OrtMemoryInfoDeviceType_GPU,
                123,
                7,
                ort::OrtDeviceMemoryType_DEFAULT,
                64,
                ort::OrtDeviceAllocator,
                &mut info,
            )
        }
        .is_null()
    );
    let image: libloading::Library = libloading::os::unix::Library::this().into();
    let image = super::super::super::code::NativeCodeImage::new(image);
    let runtime = || {
        Arc::new(PluginRuntime {
            initializer_owners: vec![],
            path: "fake-device".into(),
            lib: image.clone(),
            factory: ptr::null_mut(),
            ep: ptr::null_mut(),
            release_factory: None,
            compute_infos: vec![],
            registered_device: None,
            device: Some(DeviceBoundary::new(info, false, DeviceAccess::Resident)),
        })
    };
    let owner = runtime();
    let weak = Arc::downgrade(&owner);
    let token = ptr::dangling_mut::<u8>().cast();
    let buffer = |len| DeviceBuffer {
        token,
        len,
        info,
        allocator: Rc::new(DeviceAllocator {
            raw: ptr::null_mut(),
            release,
            free,
            runtime: owner.clone(),
        }),
    };
    let spec = TensorSpec {
        dtype: DataType::Float32,
        shape: vec![1],
        len: 4,
    };
    assert!(buffer(4).bind(&runtime(), &spec).is_err());
    assert!(buffer(8).bind(&owner, &spec).is_err());
    let value = buffer(4).bind(&owner, &spec).unwrap();
    assert_eq!(value.memory_info(), info);
    assert!(
        matches!(&value.storage, HostOrtValueStorage::Device(storage) if storage.token == token)
    );
    drop(owner);
    assert!(weak.upgrade().is_some());
    drop(value);
    assert!(weak.upgrade().is_none());
    unsafe { memory_info::release(info) };
}

#[test]
fn registration_resolves_default_and_rejects_alignment_mismatch() {
    let hardware = Arc::new(Hardware {
        kind: ort::OrtHardwareDeviceType_GPU,
        vendor: 123,
        id: 7,
        metadata: None,
    });
    let hardware_ptr = ptr::from_ref(hardware.as_ref()).cast();
    let mut factory = ort::OrtEpFactory::default();
    let factory = ptr::from_mut(&mut factory);
    DISCOVERY.with_borrow_mut(|slot| {
        *slot = Some(Discovery {
            factory,
            hardware: hardware_ptr,
            virtual_hardware: None,
            devices: HashMap::new(),
        });
    });
    let mut device = ptr::null_mut();
    let mut info = ptr::null_mut();
    // SAFETY: all pointers are live test fixtures in this synchronous registration.
    unsafe {
        assert!(
            create_ep_device(factory, hardware_ptr, ptr::null(), ptr::null(), &mut device)
                .is_null()
        );
        assert!(
            memory_info::create(
                c"Test GPU".as_ptr(),
                ort::OrtMemoryInfoDeviceType_GPU,
                123,
                7,
                ort::OrtDeviceMemoryType_DEFAULT,
                64,
                ort::OrtDeviceAllocator,
                &mut info,
            )
            .is_null()
        );
        assert!(add_allocator_info(device, info).is_null());
    }
    let mut discovery = DISCOVERY.with_borrow_mut(Option::take).unwrap();
    let registration = RegisteredDevice {
        hardware,
        device: discovery.adopt(device).unwrap(),
    };
    let mut actual = memory_info::identity(info).unwrap().0;
    assert_eq!(registration.ordinal(), 7);
    let copied = registration.resolve(None).unwrap();
    assert_ne!(copied, info.cast_const());
    assert_eq!(memory_info::identity(copied), memory_info::identity(info));
    assert_eq!(registration.resolve(Some(actual)), Some(copied));
    actual.alignment = 32;
    assert!(registration.resolve(Some(actual)).is_none());
    let lifetime = memory_info::lifetime(copied);
    drop(registration);
    assert!(lifetime.upgrade().is_none());
    assert!(memory_info::identity(info).is_some());
    unsafe { memory_info::release(info) };
}

#[test]
fn two_registrations_do_not_free_each_other_or_the_caller_descriptor() {
    let hardware = cpu_hardware_device();
    let factory = &mut ort::OrtEpFactory::default();
    let factory = ptr::from_mut(factory);
    DISCOVERY.with_borrow_mut(|slot| {
        *slot = Some(Discovery {
            factory,
            hardware,
            virtual_hardware: None,
            devices: HashMap::new(),
        });
    });
    let mut info = ptr::null_mut();
    let mut handles = [ptr::null_mut(); 2];
    unsafe {
        assert!(
            memory_info::create(
                c"Fake".as_ptr(),
                ort::OrtMemoryInfoDeviceType_GPU,
                123,
                0,
                ort::OrtDeviceMemoryType_DEFAULT,
                64,
                ort::OrtDeviceAllocator,
                &mut info,
            )
            .is_null()
        );
        for handle in &mut handles {
            assert!(
                create_ep_device(factory, hardware, ptr::null(), ptr::null(), handle).is_null()
            );
            assert!(add_allocator_info(*handle, info).is_null());
        }
    }
    let copies = DISCOVERY.with_borrow(|slot| {
        handles.map(|handle| {
            slot.as_ref().unwrap().devices[&handle]
                .allocators
                .as_ref()
                .unwrap()[0]
                .as_ptr()
        })
    });
    assert_ne!(copies[0], copies[1]);
    let lifetimes = copies.map(memory_info::lifetime);
    unsafe { release_ep_device(handles[0]) };
    assert!(lifetimes[0].upgrade().is_none());
    assert!(lifetimes[1].upgrade().is_some());
    assert_eq!(
        memory_info::identity(copies[1]),
        memory_info::identity(info)
    );
    drop(DISCOVERY.with_borrow_mut(Option::take));
    assert!(lifetimes[1].upgrade().is_none());
    assert!(memory_info::identity(info).is_some());
    unsafe { memory_info::release(info) };
}

#[test]
fn device_discovery_accepts_empty_ort_dictionaries_but_not_configuration() {
    let hardware = cpu_hardware_device();
    let mut factory = ort::OrtEpFactory::default();
    let factory = ptr::from_mut(&mut factory);
    DISCOVERY.with_borrow_mut(|slot| {
        *slot = Some(Discovery {
            factory,
            hardware,
            virtual_hardware: None,
            devices: HashMap::new(),
        });
    });
    let empty = HostKeyValuePairs::new();
    let mut nonempty = HostKeyValuePairs::new();
    nonempty.insert(c"mode".into(), c"unsupported".into());
    let mut live = ptr::null_mut();
    // SAFETY: All dictionaries and the registered hardware outlive CreateEpDevice.
    unsafe {
        assert!(
            create_ep_device(factory, hardware, empty.as_ort(), empty.as_ort(), &mut live)
                .is_null()
        );
        for (metadata, options) in [
            (empty.as_ort(), nonempty.as_ort()),
            (nonempty.as_ort(), empty.as_ort()),
        ] {
            let mut rejected = live;
            let status = create_ep_device(factory, hardware, metadata, options, &mut rejected);
            assert!(!status.is_null());
            assert!(rejected.is_null());
            host::release_status(status);
        }
    }
    assert!(
        DISCOVERY
            .with_borrow_mut(Option::take)
            .unwrap()
            .adopt(live)
            .is_some()
    );
}

#[test]
fn release_ep_device_retires_pending_handle_without_reusing_it() {
    let hardware = cpu_hardware_device();
    let mut factory = ort::OrtEpFactory::default();
    let factory = ptr::from_mut(&mut factory);
    DISCOVERY.with_borrow_mut(|slot| {
        *slot = Some(Discovery {
            factory,
            hardware,
            virtual_hardware: None,
            devices: HashMap::new(),
        });
    });
    let mut released = ptr::null_mut();
    let mut live = ptr::null_mut();
    unsafe {
        let api = &*host::ort_api();
        let ep = &*api.GetEpApi.unwrap()();
        let create = ep.CreateEpDevice.unwrap();
        let release = ep.ReleaseEpDevice.unwrap();
        assert!(create(factory, hardware, ptr::null(), ptr::null(), &mut released).is_null());
        release(released);
        assert!(create(factory, hardware, ptr::null(), ptr::null(), &mut live).is_null());
        assert_ne!(released, live);
        release(released);
        let status =
            ep.EpDevice_AddAllocatorInfo.unwrap()(released, memory_info::host_cpu_memory_info());
        assert!(!status.is_null());
        host::release_status(status);
    }
    let mut discovery = DISCOVERY.with_borrow_mut(Option::take).unwrap();
    assert!(discovery.adopt(released).is_none());
    assert!(discovery.adopt(live).is_some());
    assert!(discovery.adopt(live).is_none());
}
