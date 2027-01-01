use super::*;

pub(super) struct Transfer {
    pub(super) raw: *mut ort::OrtDataTransferImpl,
    pub(super) release: unsafe extern "C" fn(*mut ort::OrtDataTransferImpl),
    pub(super) runtime: Arc<PluginRuntime>,
}

impl Transfer {
    pub(super) fn for_upload(runtime: &Arc<PluginRuntime>, action: &str) -> Result<Self> {
        let boundary = runtime.device.as_ref().expect("prepared Device runtime");
        let transfer = Self::create(runtime)?;
        transfer.check_pair(
            action,
            memory_info::host_cpu_memory_info().cast(),
            boundary.info.cast(),
        )?;
        Ok(transfer)
    }

    pub(super) fn create(runtime: &Arc<PluginRuntime>) -> Result<Self> {
        let create = unsafe { (*runtime.factory).CreateDataTransfer }.ok_or_else(|| {
            kernel_error("factory has no CreateDataTransfer; use a plugin supporting synchronous device transfers")
        })?;
        let mut raw = ptr::null_mut();
        let status = unsafe { create(runtime.factory, &mut raw) };
        let owner = if let Some(raw) = std::ptr::NonNull::new(raw) {
            unsafe { raw.as_ref().Release }.map(|release| Self {
                raw: raw.as_ptr(),
                release,
                runtime: Arc::clone(runtime),
            })
        } else {
            None
        };
        super::super::host::check_status(&runtime.path, "OrtEpFactory.CreateDataTransfer", status)?;
        owner.ok_or_else(|| kernel_error("CreateDataTransfer did not return a releasable transfer; use a complete device plugin"))
    }

    pub(super) fn check_pair(
        &self,
        action: &str,
        src: *const ort::OrtMemoryDevice,
        dst: *const ort::OrtMemoryDevice,
    ) -> Result<()> {
        if !self.supports_pair(action, src, dst)? {
            return Err(kernel_error(format!(
                "{action} was rejected by CanCopy for {:?} -> {:?}; use a plugin supporting this device/Host pair",
                memory_info::memory_device(src),
                memory_info::memory_device(dst)
            )));
        }
        Ok(())
    }

    pub(super) fn supports_pair(
        &self,
        action: &str,
        src: *const ort::OrtMemoryDevice,
        dst: *const ort::OrtMemoryDevice,
    ) -> Result<bool> {
        let table = unsafe { &*self.raw };
        if !(23..=ort::ORT_API_VERSION).contains(&table.ort_version_supported) {
            return Err(kernel_error(format!(
                "{action} transfer ABI {} is not supported; rebuild the plugin with a compatible ORT ABI",
                table.ort_version_supported
            )));
        }
        let can_copy = table
            .CanCopy
            .ok_or_else(|| kernel_error("transfer has no CanCopy; use a complete device plugin"))?;
        if table.CopyTensors.is_none() {
            return Err(kernel_error(
                "transfer has no CopyTensors; use a complete device plugin",
            ));
        }
        Ok(unsafe { can_copy(self.raw, src, dst) })
    }

    pub(super) fn copy(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
    ) -> Result<()> {
        self.copy_with_stream(index, action, src, dst, None)
    }

    pub(super) fn copy_with_stream(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
        stream: Option<&InvocationStream>,
    ) -> Result<()> {
        let src_mem = src.memory_info().cast();
        let dst_mem = dst.memory_info().cast();
        let device = self
            .runtime
            .device
            .as_ref()
            .expect("device runtime")
            .info
            .cast();
        let host = memory_info::host_cpu_memory_device();
        let desc = memory_info::memory_device(device);
        let matched = match (
            memory_info::memory_device(src_mem),
            memory_info::memory_device(dst_mem),
        ) {
            (Some(a), Some(b)) => (a == host && Some(b) == desc) || (Some(a) == desc && b == host),
            _ => false,
        };
        if !matched {
            return Err(kernel_error(format!(
                "{action} descriptor mismatch; use one Host tensor and one tensor from the registered allocator"
            )));
        }
        self.submit(index, action, src, dst, stream)
    }

    pub(super) fn copy_local(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
    ) -> Result<()> {
        let info = self.runtime.device.as_ref().expect("Device runtime").info;
        let owned = |buffer: &DeviceBuffer| {
            buffer.info == info && Arc::ptr_eq(&buffer.allocator.runtime, &self.runtime)
        };
        if !matches!((&src.storage, &dst.storage),
            (HostOrtValueStorage::Resident(a), HostOrtValueStorage::BoundDeviceOutput(b))
                if owned(a) && owned(b) && a.token != b.token)
        {
            return Err(kernel_error(format!(
                "{action} requires distinct allocations on this exact runtime. Check the source stream and fixed input binding"
            )));
        }
        self.submit(index, action, src, dst, None)
    }

    pub(super) fn submit(
        &self,
        index: usize,
        action: &str,
        src: &HostOrtValue,
        dst: &mut HostOrtValue,
        stream: Option<&InvocationStream>,
    ) -> Result<()> {
        if src.tensor.dtype != dst.tensor.dtype
            || src.tensor.dims != dst.tensor.dims
            || src.byte_len() != dst.byte_len()
        {
            return Err(kernel_error(format!(
                "{action} descriptor, shape, dtype or byte extent mismatch; use matching tensors from the registered allocator"
            )));
        }
        let copy = unsafe { (*self.raw).CopyTensors }.expect("copy direction was preflighted");
        let mut source = ptr::from_ref(src).cast();
        let mut destination = ptr::from_mut(dst).cast();
        let mut stream_handle = stream.map(|stream| stream.raw.cast());
        let streams = stream_handle
            .as_mut()
            .map_or(ptr::null_mut(), ptr::from_mut);
        let started = io::start();
        let status = unsafe { copy(self.raw, &mut source, &mut destination, streams, 1) };
        if let Some(started) = started {
            io::record(started, src.byte_len(), !status.is_null(), |io| {
                let host = memory_info::host_cpu_memory_info();
                if src.memory_info() == host {
                    &mut io.upload
                } else if dst.memory_info() == host {
                    &mut io.readback
                } else {
                    &mut io.local
                }
            });
        }
        check_compute_status(&self.runtime.path, index, status)
            .map_err(|e| kernel_error(format!("{action}: {e}")))
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        unsafe { (self.release)(self.raw) };
    }
}

impl DeviceAllocator {
    pub(super) fn create(runtime: &Arc<PluginRuntime>) -> Result<Rc<Self>> {
        let info = runtime
            .device
            .as_ref()
            .expect("registered Device allocator")
            .info;
        let factory = unsafe { &*runtime.factory };
        let create = factory.CreateAllocator.ok_or_else(|| kernel_error("factory has no CreateAllocator; use a plugin that provides its registered allocator"))?;
        let release = factory.ReleaseAllocator.ok_or_else(|| {
            kernel_error(
                "factory has no ReleaseAllocator; use a plugin that owns its allocator lifecycle",
            )
        })?;
        let mut raw = ptr::null_mut();
        let status = unsafe { create(runtime.factory, info, ptr::null(), &mut raw) };
        let owner = if raw.is_null() {
            None
        } else if let Some(free) = unsafe { (*raw).Free } {
            Some(Rc::new(Self {
                raw,
                release,
                free,
                runtime: Arc::clone(runtime),
            }))
        } else {
            unsafe { release(runtime.factory, raw) };
            None
        };
        super::super::host::check_status(&runtime.path, "OrtEpFactory.CreateAllocator", status)?;
        let owner = owner.ok_or_else(|| kernel_error("CreateAllocator did not return an allocator with Free; use a complete device plugin"))?;
        let get_info = unsafe { (*raw).Info }.ok_or_else(|| {
            kernel_error("allocator has no Info callback; return its registered descriptor")
        })?;
        let actual = memory_info::identity(unsafe { get_info(raw) });
        let expected = memory_info::identity(info);
        if actual.is_none() || actual != expected {
            return Err(kernel_error(format!(
                "allocator descriptor {actual:?} differs from registered device descriptor {expected:?}; return the same memory identity including alignment"
            )));
        }
        Ok(owner)
    }

    pub(super) fn allocate(
        self: &Rc<Self>,
        spec: &TensorSpec,
        live: Option<&mut HashSet<*mut c_void>>,
    ) -> Result<DeviceBuffer> {
        self.allocate_buffer(spec.dtype, &spec.shape, spec.len, live)
    }

    pub(super) fn allocate_bytes(
        self: &Rc<Self>,
        bytes: usize,
        live: Option<&mut HashSet<*mut c_void>>,
    ) -> Result<DeviceBuffer> {
        self.allocate_buffer(DataType::Uint8, &[bytes], bytes.max(1), live)
    }

    // The runtime registry protects every allocation. Only a call with
    // other bindings (including external addresses) needs a local set.
    pub(super) fn allocate_buffer(
        self: &Rc<Self>,
        dtype: DataType,
        shape: &[usize],
        len: usize,
        live: Option<&mut HashSet<*mut c_void>>,
    ) -> Result<DeviceBuffer> {
        let boundary = self
            .runtime
            .device
            .as_ref()
            .expect("registered Device allocator");
        let alloc = unsafe { (*self.raw).Alloc }.ok_or_else(|| {
            kernel_error("allocator has no Alloc callback; use a complete device plugin")
        })?;
        // Empty inputs still carry a real Device pointer, but no payload.
        let allocation_len = len.max(dtype.byte_size());
        let token = unsafe { alloc(self.raw, allocation_len) };
        if token.is_null() {
            return Err(kernel_error(format!(
                "allocator rejected {allocation_len} bytes for {dtype:?} {shape:?}; reduce tensor size or check device memory"
            )));
        }
        if live.as_ref().is_some_and(|set| set.contains(&token))
            || !boundary.allocations.lock().map_err(|_| {
                    kernel_error("Device allocation registry is poisoned; recreate the runtime before acquiring another owner")
                })?.insert(token.addr())
        {
            return Err(kernel_error(
                "allocator returned the same live token twice; use an allocator that keeps input and output storage separate",
            ));
        }
        if let Some(live) = live {
            live.insert(token);
        }
        Ok(DeviceBuffer {
            token,
            len,
            info: boundary.info,
            allocator: Rc::clone(self),
        })
    }
}
