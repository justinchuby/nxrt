//! Explicit per-Compute resource views; admission stays in the host's cold factory.
use crate::sys::ort;
pub(crate) mod arena;
mod immutable_cache;
pub(crate) use immutable_cache::ImmutableInputCache;
use immutable_cache::ImmutableInputKey;

#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(crate) enum Class {
    Weights = 0,
    Session = 1,
    Kv = 2,
    Step = 3,
}

/// Borrowed only during the originating Compute, including synchronous retraces.
/// Escaped MLX data retains a separate owned scope through its allocator Loan.
pub(crate) struct OperationResources {
    native: Option<Native>,
    inputs: Option<InputContext>,
}
struct Native {
    ort: *const ort::OrtApi,
    api: *const ort::NxrtResourceApi,
    factory: *const ort::NxrtNativeArenaFactory,
    context: *mut ort::OrtKernelContext,
}
/// Tables negotiated once for the actual host API instance at Compile. No
/// global OnceLock or per-Compute lookup can select a different host's API.
#[derive(Clone, Copy)]
pub(crate) struct HostApis {
    native: Option<NativeTables>,
}
#[derive(Clone, Copy)]
struct NativeTables {
    ort: *const ort::OrtApi,
    resources: *const ort::NxrtResourceApi,
    inputs: *const ort::NxrtInputBackingApi,
    factory: *const ort::NxrtNativeArenaFactory,
}
struct InputContext {
    ort: *const ort::OrtApi,
    api: *const ort::NxrtInputBackingApi,
    context: *mut ort::OrtKernelContext,
}
impl HostApis {
    #[cfg(test)]
    pub(crate) fn unscoped_for_test() -> Self {
        Self { native: None }
    }

    pub(crate) fn has_immutable_source_api(&self) -> bool {
        self.native.is_some()
    }

    /// # Safety
    /// The selected OrtApi remains live for the entire compiled callback owner.
    pub(crate) unsafe fn negotiate(api: *const ort::OrtApi) -> Result<Self, String> {
        unsafe {
            let host = api
                .as_ref()
                .ok_or("MLX requires a live NXRT plugin API table")?;
            let lookup = host.GetExecutionProviderApi.ok_or(
                "MLX requires NXRT resource discovery. Rebuild the host and plugin together",
            )?;
            let release = host
                .ReleaseStatus
                .ok_or("MLX needs a host ReleaseStatus callback")?;
            let mut table = std::ptr::null();
            let status = lookup(c"nxrt".as_ptr(), 0, &mut table);
            if !status.is_null() {
                release(status);
                // Detection only: accepting this older contract would make an
                // unsupported nxrt host indistinguishable from stock ORT.
                let mut legacy = std::ptr::null();
                let status = lookup(c"nxrt".as_ptr(), 1, &mut legacy);
                if status.is_null() {
                    return Err("MLX: nxrt host lacks namespace discovery; rebuild host and EP together with the current nxrt SDK rather than running without its resource envelope".into());
                }
                release(status);
                return Ok(Self { native: None }); // Stock ORT has neither namespace.
            }
            let resources = table.cast::<ort::NxrtResourceApi>();
            if resources.is_null()
                || resources.cast::<u32>().read() < size_of::<ort::NxrtResourceApi>() as u32
                || resources.cast::<u32>().add(1).read() != ort::NXRT_RESOURCE_API_VERSION
            {
                return Err("MLX: nxrt resource API size/version is unsupported; rebuild host and EP with the same SDK; an incompatible host is not an absent envelope".into());
            }
            let resource = &*resources;
            if resource.context_has_resources.is_none()
                || resource.context_scope.is_none()
                || resource.retain_scope.is_none()
                || resource.scope_info.is_none()
                || resource.release_scope.is_none()
                || resource.context_input_source_info.is_none()
                || resource.retain_context_input_source.is_none()
                || resource.release_source.is_none()
            {
                return Err("MLX: nxrt resource API is missing required callbacks; rebuild the host bridge with the complete SDK table".into());
            }
            table = std::ptr::null();
            check(
                api,
                lookup(c"nxrt.input_backing".as_ptr(), 0, &mut table),
                "discover original input backing API",
            )?;
            let inputs = table.cast::<ort::NxrtInputBackingApi>();
            if inputs.is_null()
                || inputs.cast::<u32>().read() < size_of::<ort::NxrtInputBackingApi>() as u32
                || inputs.cast::<u32>().add(1).read() != ort::NXRT_INPUT_BACKING_API_VERSION
            {
                return Err("MLX: original input backing API size/version is unsupported; rebuild host and EP with the same SDK before retaining mutable input storage".into());
            }
            let input_api = &*inputs;
            if input_api.context_input_info.is_none()
                || input_api.retain_context_input.is_none()
                || input_api.owned_info.is_none()
                || input_api.same_context_input.is_none()
                || input_api.invalidate_context_input.is_none()
                || input_api.release.is_none()
            {
                return Err("MLX: original input backing API is missing required callbacks; rebuild the host before retaining mutable input storage".into());
            }
            let mut factory = std::ptr::null();
            let mut error = [0; 1024];
            let status = arena::factory(1, &mut factory, error.as_mut_ptr(), error.len());
            if status != 0 || factory.is_null() {
                return Err(native_error("get allocator factory", status, &error));
            }
            Ok(Self {
                native: Some(NativeTables {
                    ort: api,
                    resources,
                    inputs,
                    factory,
                }),
            })
        }
    }
}
/// Cache namespace identifies actual financing, never model names or host byte pointers.
/// Scope ids are unique within the host API instance; provider/device completes the binding.
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub(crate) struct WeightsIdentity {
    host_api_instance: usize,
    scope: u64,
    binding: [u8; 16],
    device_kind: u32,
    device_index: u32,
    custom_device_id: u32,
}

impl OperationResources {
    #[cfg(test)]
    pub(crate) const UNMANAGED: Self = Self {
        native: None,
        inputs: None,
    };

    pub(crate) fn weights_identity(&self) -> Result<Option<WeightsIdentity>, String> {
        unsafe {
            let Some(native) = &self.native else {
                return Ok(None);
            };
            let (_, info) = native.scope(Class::Weights)?;
            let factory = &*native.factory;
            Ok(Some(WeightsIdentity {
                host_api_instance: native.api as usize,
                scope: info.identity,
                binding: factory.binding,
                device_kind: factory.device_kind,
                device_index: factory.device_index,
                custom_device_id: factory.custom_device_id,
            }))
        }
    }
    /// # Safety
    /// The originating context stays live through this invocation. Tables were
    /// checked at Compile and belong to that exact host API instance.
    pub(crate) unsafe fn from_context(
        host: &HostApis,
        context: *mut ort::OrtKernelContext,
    ) -> Result<Self, String> {
        unsafe {
            let Some(tables) = host.native else {
                return Ok(Self {
                    native: None,
                    inputs: None,
                });
            };
            let mut present = 0;
            check(
                tables.ort,
                ((*tables.resources).context_has_resources.unwrap())(context, &mut present),
                "query envelope presence",
            )?;
            Ok(Self {
                native: (present != 0).then_some(Native {
                    ort: tables.ort,
                    api: tables.resources,
                    factory: tables.factory,
                    context,
                }),
                inputs: Some(InputContext {
                    ort: tables.ort,
                    api: tables.inputs,
                    context,
                }),
            })
        }
    }
    pub(crate) fn has_native_scopes(&self) -> bool {
        self.native.is_some()
    }
    pub(crate) fn has_input_backing_api(&self) -> bool {
        self.inputs.is_some()
    }
    /// Failure-only revocation. Visit every positional input even if one
    /// callback fails; malformed view geometry must not hide another owner.
    pub(crate) fn invalidate_input_completion(&self) -> Result<(), String> {
        unsafe {
            let Some(input) = &self.inputs else {
                return Ok(());
            };
            let mut count = 0;
            check(
                input.ort,
                ((*input.ort).KernelContext_GetInputCount.unwrap())(input.context, &mut count),
                "count original inputs for failed completion quarantine",
            )?;
            let mut failures = Vec::new();
            for index in 0..count {
                if let Err(error) = check(
                    input.ort,
                    ((*input.api).invalidate_context_input.unwrap())(input.context, index),
                    "quarantine original input after failed completion",
                ) {
                    failures.push(format!("input {index}: {error}"));
                }
            }
            if failures.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "MLX could not quarantine all original inputs: {}; stop using this provider and its input storage",
                    failures.join("; ")
                ))
            }
        }
    }
    pub(crate) fn same_input_backing(
        &self,
        index: usize,
        owner: &InputOwner,
    ) -> Result<bool, String> {
        let Some(input) = &self.inputs else {
            return Ok(false);
        };
        if input.api != owner.api || input.ort != owner.ort {
            return Ok(false);
        }
        let mut same = 0;
        unsafe {
            check(
                input.ort,
                ((*input.api).same_context_input.unwrap())(
                    input.context,
                    index,
                    owner.raw,
                    &mut same,
                ),
                "compare original input owner",
            )?;
        }
        Ok(same != 0)
    }
    fn input_info(
        &self,
        index: usize,
    ) -> Result<Option<(&InputContext, ort::NxrtInputBackingInfo)>, String> {
        let Some(input) = &self.inputs else {
            return Ok(None);
        };
        let mut info: ort::NxrtInputBackingInfo = unsafe { std::mem::zeroed() };
        info.struct_size = size_of::<ort::NxrtInputBackingInfo>() as u32;
        unsafe {
            check(
                input.ort,
                ((*input.api).context_input_info.unwrap())(input.context, index, &mut info),
                "inspect original input backing",
            )?;
        }
        Ok((info.present != 0).then_some((input, info)))
    }

    /// Synchronous Host access only. The context keeps the original owner
    /// live until Compute returns. No device may retain this address.
    pub(crate) fn require_original_input(
        &self,
        index: usize,
        ptr: *const std::ffi::c_void,
        len: usize,
    ) -> Result<(), String> {
        let (_, info) = self.input_info(index)?.ok_or_else(|| format!(
            "MLX compact KV input {index} requires registered Host history. Bind the original retained tensor"
        ))?;
        let (base, _, offset, bytes) =
            arena::Backing::Input(&info)
                .checked_range()
                .map_err(|(_, message)| {
                    format!(
                        "MLX compact KV input {index}: {}",
                        message.to_string_lossy()
                    )
                })?;
        if bytes != len as u64 || base.wrapping_byte_add(offset as usize) != ptr {
            return Err(format!(
                "MLX compact KV input {index} differs from its registered {bytes}-byte range. Supply the original dense Host history"
            ));
        }
        Ok(())
    }

    pub(crate) fn retain_input_backing(
        &self,
        index: usize,
    ) -> Result<Option<std::sync::Arc<InputOwner>>, String> {
        let Some((input, info)) = self.input_info(index)? else {
            return Ok(None);
        };
        let mut raw = std::ptr::null_mut();
        unsafe {
            check(
                input.ort,
                ((*input.api).retain_context_input.unwrap())(input.context, index, &mut raw),
                "retain original input backing",
            )?;
        }
        if raw.is_null() {
            return Err(format!(
                "MLX input {index}: host returned a null retained backing; fix the host input lifetime implementation"
            ));
        }
        Ok(Some(std::sync::Arc::new(InputOwner {
            raw,
            info,
            api: input.api,
            ort: input.ort,
        })))
    }
    /// Import only an input certified by the host's actual original source.
    /// Unsupported page ranges keep the existing scoped-copy path.
    pub(crate) fn try_import_immutable_input(
        &self,
        index: usize,
        shape: &[i32],
        dtype: crate::sys::mlx::mlx_dtype,
        cache: &mut ImmutableInputCache,
    ) -> Result<Option<crate::sys::mlx::mlx_array>, String> {
        unsafe {
            let Some(native) = &self.native else {
                cache.forget(index);
                return Ok(None);
            };
            let mut info: ort::NxrtSourceInfo = std::mem::zeroed();
            info.struct_size = size_of::<ort::NxrtSourceInfo>() as u32;
            check(
                native.ort,
                ((*native.api).context_input_source_info.unwrap())(
                    native.context,
                    index,
                    &mut info,
                ),
                "inspect immutable input source",
            )?;
            if info.present == 0 {
                cache.forget(index);
                return Ok(None);
            }
            let key = ImmutableInputKey {
                identity: info.identity,
                offset: info.view_offset,
                bytes: info.view_bytes,
                dtype,
            };
            if let Some(array) = cache.get_or_bind(index, &key, shape) {
                return Ok(Some(array.as_raw()));
            }
            // This is a descriptor only: CPU accepts float64, which Metal rejects
            // even before evaluation. Import preserves the actual execution stream.
            let stream = crate::mlx::Stream::new_default_cpu();
            let mut prototype = crate::sys::mlx::mlx_array_new();
            if crate::sys::mlx::mlx_zeros(
                &mut prototype,
                shape.as_ptr(),
                shape.len(),
                dtype,
                stream.as_raw(),
            ) != 0
            {
                crate::sys::mlx::mlx_array_free(prototype);
                return Err(format!(
                    "MLX immutable input {index}: cannot construct shape/dtype descriptor"
                ));
            }
            let array = crate::mlx::Array::from_raw(prototype);
            let mut source = std::ptr::null_mut();
            check(
                native.ort,
                ((*native.api).retain_context_input_source.unwrap())(
                    native.context,
                    index,
                    &mut source,
                ),
                "retain original immutable source",
            )?;
            let owner = Box::into_raw(Box::new(SourceOwner {
                source,
                ort: native.ort,
                api: native.api,
            }))
            .cast();
            let mut error = [0; 1024];
            // Native consumes the owner on entry on every result. Neither Data
            // nor its origin references this Compute's Step allocator Loan.
            let status = arena::Backing::Source(&info).import(
                &array,
                owner,
                release_source_owner,
                &mut error,
            );
            match status {
                0 => {
                    crate::trace::tracer().record_immutable_import(
                        info.identity,
                        info.view_offset,
                        info.view_bytes,
                        dtype,
                        shape,
                    );
                    let raw = array.as_raw();
                    cache.insert(index, key, shape, array);
                    Ok(Some(raw))
                }
                1 => {
                    cache.forget(index);
                    Ok(None) // NXRT_ARENA_UNSUPPORTED: scoped copy remains valid.
                }
                _ => Err(native_error("import immutable input", status, &error)),
            }
        }
    }
    pub(crate) fn with_scope<T>(
        &self,
        class: Class,
        call: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        {
            match &self.native {
                None => call(),
                Some(native) => unsafe { native.run(class, call) },
            }
        }
    }
}
unsafe fn check(
    api: *const ort::OrtApi,
    status: *mut ort::OrtStatus,
    operation: &str,
) -> Result<(), String> {
    if status.is_null() {
        return Ok(());
    }
    unsafe {
        let Some(get_message) = (*api).GetErrorMessage else {
            if let Some(release) = (*api).ReleaseStatus {
                release(status);
            }
            return Err(format!(
                "MLX resource {operation}: host OrtApi omits GetErrorMessage; rebuild the host with standard status accessors"
            ));
        };
        let text = get_message(status);
        let reason = if text.is_null() {
            "host returned no error message".into()
        } else {
            std::ffi::CStr::from_ptr(text)
                .to_string_lossy()
                .into_owned()
        };
        ((*api).ReleaseStatus.unwrap())(status);
        Err(format!("MLX resource {operation}: {reason}"))
    }
}
fn native_error(operation: &str, status: i32, error: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = error
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b.to_ne_bytes()[0])
        .collect();
    format!(
        "MLX resource {operation} returned {status}: {}; check the supplied arena binding and capacity",
        String::from_utf8_lossy(&bytes)
    )
}
struct Owner {
    scope: *mut ort::NxrtOwnedScope,
    ort: *const ort::OrtApi,
    api: *const ort::NxrtResourceApi,
}
unsafe extern "C" fn release_owner(raw: *mut std::ffi::c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        let owner = Box::from_raw(raw.cast::<Owner>());
        if let Err(error) = check(
            owner.ort,
            ((*owner.api).release_scope.unwrap())(owner.scope),
            "release allocator loan",
        ) {
            eprintln!("{error}");
        }
    }));
}
struct Invocation<F, T> {
    call: Option<F>,
    result: Option<Result<T, String>>,
}
unsafe extern "C" fn invoke<F: FnOnce() -> Result<T, String>, T>(raw: *mut std::ffi::c_void) {
    let state = unsafe { &mut *raw.cast::<Invocation<F, T>>() };
    state.result = Some(
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            state
                .call
                .take()
                .expect("native arena invokes callback once")()
        })) {
            Ok(result) => result,
            Err(payload) => Err(format!(
                "MLX resource callback panicked: {}",
                crate::panic_payload_message(&payload)
            )),
        },
    );
}
impl Native {
    unsafe fn scope(
        &self,
        class: Class,
    ) -> Result<(*const ort::NxrtScope, ort::NxrtScopeInfo), String> {
        unsafe {
            let factory = &*self.factory;
            let slot = ort::NxrtResourceSlot {
                struct_size: size_of::<ort::NxrtResourceSlot>() as u32,
                binding: factory.binding,
                device_kind: factory.device_kind,
                device_index: factory.device_index,
                custom_device_id: factory.custom_device_id,
                resource_class: class as u32,
            };
            let mut borrowed = std::ptr::null();
            check(
                self.ort,
                ((*self.api).context_scope.unwrap())(self.context, &slot, &mut borrowed),
                "find required scope",
            )?;
            let mut info = ort::NxrtScopeInfo {
                struct_size: size_of::<ort::NxrtScopeInfo>() as u32,
                identity: 0,
                funded_bytes: 0,
                native_handle: std::ptr::null_mut(),
            };
            check(
                self.ort,
                ((*self.api).scope_info.unwrap())(borrowed, &mut info),
                "read required scope",
            )?;
            Ok((borrowed, info))
        }
    }
    unsafe fn run<T, F: FnOnce() -> Result<T, String>>(
        &self,
        class: Class,
        call: F,
    ) -> Result<T, String> {
        unsafe {
            let factory = &*self.factory;
            let (borrowed, info) = self.scope(class)?;
            let mut owned = std::ptr::null_mut();
            check(
                self.ort,
                ((*self.api).retain_scope.unwrap())(self.context, borrowed, &mut owned),
                "retain allocator loan",
            )?;
            let owner = Box::into_raw(Box::new(Owner {
                scope: owned,
                ort: self.ort,
                api: self.api,
            }))
            .cast();
            let mut state = Invocation {
                call: Some(call),
                result: None,
            };
            let mut error = [0; 1024];
            // activate consumes owner on entry, on success AND failure. No refund
            // or owner reconstruction is legal here. Data may retain its Loan.
            let status = factory.activate.unwrap()(
                info.native_handle,
                owner,
                Some(release_owner),
                Some(invoke::<F, T>),
                (&mut state as *mut Invocation<F, T>).cast(),
                error.as_mut_ptr(),
                error.len(),
            );
            if status != 0 {
                return Err(native_error("activate allocator", status, &error));
            }
            state.result.ok_or_else(|| "MLX resource activation succeeded without executing its callback; fix the native arena implementation".to_string())?
        }
    }
}

struct SourceOwner {
    source: *mut ort::NxrtOwnedSource,
    ort: *const ort::OrtApi,
    api: *const ort::NxrtResourceApi,
}
unsafe extern "C" fn release_source_owner(raw: *mut std::ffi::c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        let owner = Box::from_raw(raw.cast::<SourceOwner>());
        if let Err(error) = check(
            owner.ort,
            ((*owner.api).release_source.unwrap())(owner.source),
            "release immutable source",
        ) {
            eprintln!("{error}");
        }
    }));
}

/// An original host owner shared by the cache entry, escaped Data and MTLBuffer.
/// It does not retain a Plan, Runtime, Step scope or replacement quota grant.
pub(crate) struct InputOwner {
    raw: *mut ort::NxrtOwnedInputBacking,
    info: ort::NxrtInputBackingInfo,
    api: *const ort::NxrtInputBackingApi,
    ort: *const ort::OrtApi,
}
// SAFETY: the negotiated host ABI guarantees immutable owner metadata and
// thread-safe final release. This grants no cross-thread MLX execution/access.
unsafe impl Send for InputOwner {}
unsafe impl Sync for InputOwner {}
impl Drop for InputOwner {
    fn drop(&mut self) {
        unsafe {
            if let Err(error) = check(
                self.ort,
                ((*self.api).release.unwrap())(self.raw),
                "release original input backing",
            ) {
                eprintln!("{error}");
            }
        }
    }
}
unsafe extern "C" fn release_input_owner(raw: *mut std::ffi::c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(raw.cast::<std::sync::Arc<InputOwner>>()));
    }));
}
impl InputOwner {
    pub(crate) fn import(
        self: &std::sync::Arc<Self>,
        shape: &[i32],
        dtype: crate::sys::mlx::mlx_dtype,
    ) -> Result<Option<crate::mlx::Array>, String> {
        let stream = crate::mlx::Stream::new_default_cpu();
        let mut raw = unsafe { crate::sys::mlx::mlx_array_new() };
        if unsafe {
            crate::sys::mlx::mlx_zeros(
                &mut raw,
                shape.as_ptr(),
                shape.len(),
                dtype,
                stream.as_raw(),
            )
        } != 0
        {
            unsafe {
                crate::sys::mlx::mlx_array_free(raw);
            }
            return Err("MLX input backing: cannot construct shape/dtype descriptor; check its concrete layout".into());
        }
        let array = crate::mlx::Array::from_raw(raw);
        let owner = Box::into_raw(Box::new(self.clone())).cast();
        let mut error = [0; 1024];
        // Native consumes owner on every result; its Data and Metal buffer each
        // keep the same Arc through all actual device use and escaped views.
        let status = unsafe {
            arena::Backing::Input(&self.info).import(&array, owner, release_input_owner, &mut error)
        };
        match status {
            0 => Ok(Some(array)),
            1 => Ok(None),
            _ => Err(native_error(
                "import original input backing",
                status,
                &error,
            )),
        }
    }
}

#[cfg(test)]
#[path = "resource_protocol_tests.rs"]
mod protocol_tests;
