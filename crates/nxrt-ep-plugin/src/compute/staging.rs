use super::*;

/// Derive the memory device of **one node's own operands**.
///
/// `ort_operands` lists the kernel-context input indices this node actually
/// reads, in node-operand order, with absent optional operands and
/// intermediate-buffer operands already filtered out. `subgraph_fallback` is
/// [`device_mem_info`], used only when the node binds no ORT operand at all.
///
/// # What this guarantees, and what it does not
///
/// It guarantees the returned memory info is the one ORT reported for an
/// operand **of this node** — not, as before, for input 0 of the whole fused
/// subgraph, which for node `k > 0` may be a different tensor on a different
/// device entirely.
///
/// When the node binds more than one ORT operand, every one of them is compared
/// against the first with `OrtApi::CompareMemoryInfo`, and a disagreement is
/// reported as [`OperandMemInfo::Divergent`] rather than resolved by guessing.
/// This is a real check on real handles, not an assumption: mixed-device
/// operands are legal in ORT (an op may declare `OrtMemTypeCPUInput` for a
/// small control operand), and in that case the operands genuinely do not
/// determine where the kernel's compute runs.
///
/// If `CompareMemoryInfo` is unavailable on the host API, a multi-operand node
/// reports [`OperandMemInfo::Unavailable`] — no comparison is claimed that was
/// not performed. A single-operand node never needs the comparator.
///
/// # Inputs only
///
/// Every handle consulted here comes from `OrtApi::KernelContext_GetInput`.
/// Outputs are never queried, for two reasons: ORT does not require an output
/// to be materialised before `Compute` runs, and the output the kernel is about
/// to write is not evidence about where its *compute* happens. So "this node's
/// operands" means, precisely, its ORT-bound **inputs** — nothing here inspects
/// output placement, and no claim is made about it.
///
/// # Cost
///
/// For `n` ORT-bound inputs this performs `2 * n` ORT FFI calls plus `n - 1`
/// `CompareMemoryInfo` calls; the [`OperandMemInfo::FromIntermediates`] path
/// (no ORT-bound inputs) performs none. [`prepare_workspace`] therefore calls
/// this **only after** it knows a workspace is both non-empty and servable, so
/// a dispatch that requests **zero bytes** and one whose `SessionPersistent`
/// request is **declined** resolve nothing. Note the gates are about the
/// *requirement*, not the device: a kernel on a CPU-placed node that does ask
/// for a step-scoped workspace still resolves placement, which is exactly what
/// tells the executor to serve it from host memory.
/// [`WORKSPACE_PLACEMENT_QUERIES`] counts the resolutions that do happen.
///
/// # Safety
///
/// `api` must be valid and `ctx` a valid `OrtKernelContext*`.
pub(super) unsafe fn operand_mem_info(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    sources: PlacementSources<'_>,
) -> OperandMemInfo {
    WORKSPACE_PLACEMENT_QUERIES.fetch_add(1, Ordering::Relaxed);
    let mut rest = sources.ort_inputs.indices();
    let Some(first_idx) = rest.next() else {
        let fallback = unsafe { sources.subgraph_fallback.resolve(api, ctx) };
        return match fallback {
            Some(ptr) => OperandMemInfo::FromIntermediates(ptr),
            None => OperandMemInfo::Unavailable,
        };
    };
    let Some(first) = (unsafe { ort_input_mem_info(api, ctx, first_idx) }) else {
        return OperandMemInfo::Unavailable;
    };
    let mut rest = rest.peekable();
    if rest.peek().is_none() {
        return OperandMemInfo::Uniform(first);
    }
    let Some(compare) = api.CompareMemoryInfo else {
        return OperandMemInfo::Unavailable;
    };
    for idx in rest {
        let Some(other) = (unsafe { ort_input_mem_info(api, ctx, idx) }) else {
            return OperandMemInfo::Unavailable;
        };
        let mut equal: std::os::raw::c_int = 0;
        crate::dispatch_probe::ort_call();
        let status = unsafe { compare(first, other, &mut equal) };
        if !status.is_null() {
            // ORT allocated this status and handed us ownership; dropping the
            // pointer would leak it. Released inline rather than through a new
            // shared helper, to keep this fix to the one site this PR adds.
            if let Some(release) = api.ReleaseStatus {
                unsafe { release(status) };
            }
            return OperandMemInfo::Unavailable;
        }
        if equal != 0 {
            return OperandMemInfo::Divergent {
                first: first_idx,
                other: idx,
            };
        }
    }
    OperandMemInfo::Uniform(first)
}

/// Allocates `bytes` of scratch memory via ORT for the given `mem_info`. The
/// memory is owned by ORT for the duration of the `Compute` call — never freed
/// by the caller. For a device EP this returns device memory.
///
/// # Safety
///
/// `api`, `ctx`, and `mem_info` must be valid.
pub(super) unsafe fn alloc_scratch(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    mem_info: *const ort::OrtMemoryInfo,
    bytes: usize,
) -> Result<*mut c_void, String> {
    let get_scratch = api
        .KernelContext_GetScratchBuffer
        .ok_or("OrtApi.KernelContext_GetScratchBuffer is null")?;
    let mut out: *mut c_void = std::ptr::null_mut();
    crate::dispatch_probe::ort_call();
    let status = unsafe { get_scratch(ctx, mem_info, bytes.max(1), &mut out) };
    if !status.is_null() {
        let action = "KernelContext_GetScratchBuffer";
        let release = api
            .ReleaseStatus
            .ok_or_else(|| format!("{action} failed and the host does not expose ReleaseStatus"))?;
        let reason = unsafe { crate::status::take_status_message(api, status, release) };
        return Err(format!(
            "{action} failed for {bytes} bytes: {}",
            reason
                .as_deref()
                .unwrap_or("host did not provide an error message")
        ));
    }
    if out.is_null() {
        return Err("KernelContext_GetScratchBuffer returned null".into());
    }
    Ok(out)
}

// ──────────────────────────────────────────────────────────────────────────────
// Host→device boundary-input staging (#982)
// ──────────────────────────────────────────────────────────────────────────────

/// `true` when `NXRT_PLUGIN_TRANSFER_TRACE=1` asks the input-staging path
/// to print, *before* each synchronous host→device upload, which operand it is
/// staging, the memory-info source it resolved, and the destination pointer —
/// so a hang inside the driver memcpy can be named to the exact call (#982).
pub(super) fn staging_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("NXRT_PLUGIN_TRANSFER_TRACE").as_deref() == Ok("1"))
}

/// Emit one staging-trace line. Goes to stderr (buffered by pipes, so it can be
/// lost when the process hangs) *and*, when `NXRT_PLUGIN_TRANSFER_TRACE_FILE`
/// is set, is appended to that file with an immediate flush — the file path is
/// the only trace that survives a boundary hang. No-op unless the trace is on.
///
/// Prefer the [`staging_log!`] macro: it checks the gate before formatting.
pub(super) fn staging_log(msg: &str) {
    if !staging_trace_enabled() {
        return;
    }
    eprintln!("{msg}");
    use std::io::Write as _;
    let _ = std::io::stderr().flush();
    if let Ok(path) = std::env::var("NXRT_PLUGIN_TRANSFER_TRACE_FILE")
        && let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
    {
        let _ = writeln!(f, "{msg}");
        let _ = f.flush();
    }
}

/// Reconstruct the device `OrtMemoryInfo` the plugin factory registered the
/// device allocator against (`GetSupportedDevices` uses the same
/// `CreateMemoryInfo_V2` recipe). ORT keys its allocator lookup by the
/// `OrtDevice` fields — device type, vendor id, device id, memory type — so a
/// memory info rebuilt with matching fields resolves to the same allocator in
/// `KernelContext_GetScratchBuffer`. `device_id` is 0 to match the factory.
///
/// Returns `None` if the API is unavailable; the caller then falls back to a
/// device memory info sourced from a live `OrtValue`.
pub(super) fn reconstruct_device_mem_info(
    allocator_name: &str,
    device_type: ort::OrtMemoryInfoDeviceType,
    vendor_id: u32,
) -> Option<ReconstructedMemInfo> {
    let api = crate::status::host_api();
    if api.is_null() {
        return None;
    }
    let create = unsafe { (*api).CreateMemoryInfo_V2 }?;
    let name = std::ffi::CString::new(allocator_name).ok()?;
    let mut ptr: *mut ort::OrtMemoryInfo = std::ptr::null_mut();
    crate::dispatch_probe::ort_call();
    let status = unsafe {
        create(
            name.as_ptr(),
            device_type,
            vendor_id,
            0,
            ort::OrtDeviceMemoryType_DEFAULT,
            0,
            ort::OrtDeviceAllocator,
            &mut ptr,
        )
    };
    if !status.is_null() {
        if let Some(release) = unsafe { (*api).ReleaseStatus } {
            crate::dispatch_probe::ort_call();
            unsafe { release(status) };
        }
        return None;
    }
    if ptr.is_null() {
        return None;
    }
    Some(ReconstructedMemInfo {
        ptr,
        is_device: device_type != ort::OrtMemoryInfoDeviceType_CPU,
    })
}

/// Device type ORT placed a memory info on, or `None` if unreadable.
///
/// # Safety
///
/// `api` and `mem_info` must be valid.
pub(super) unsafe fn mem_info_device_type(
    api: &ort::OrtApi,
    mem_info: *const ort::OrtMemoryInfo,
) -> Option<ort::OrtMemoryInfoDeviceType> {
    let f = api.MemoryInfoGetDeviceType?;
    let mut out: ort::OrtMemoryInfoDeviceType = ort::OrtMemoryInfoDeviceType_CPU;
    crate::dispatch_probe::ort_call();
    unsafe { f(mem_info, &mut out) };
    Some(out)
}

/// Whether a memory info denotes non-host (device) memory.
///
/// # Safety
///
/// `api` and `mem_info` must be valid.
pub(super) unsafe fn mem_info_is_device(
    api: &ort::OrtApi,
    mem_info: *const ort::OrtMemoryInfo,
) -> bool {
    matches!(
        unsafe { mem_info_device_type(api, mem_info) },
        Some(t) if t != ort::OrtMemoryInfoDeviceType_CPU
    )
}

/// Node-operand positions that a kernel legitimately reads on **host** — the
/// shape/index/axes control operands `infer_shapes` dereferences via
/// `read_i64_tensor`. These are the `OrtMemTypeCPUInput`-style operands that
/// must **never** be uploaded to the device: they are supposed to stay on host,
/// and staging them would both waste a copy and hand the host-reading path a
/// device pointer. Every other host-resident input of a device kernel is a data
/// operand that crossed a CPU→device boundary and must be staged (#982).
pub(super) fn host_operand_indices(strategy: &ShapeInference) -> &'static [usize] {
    match strategy {
        ShapeInference::NativeRegistry { shape_operands, .. } => shape_operands,
        ShapeInference::SharedNative { fallback, .. } => host_operand_indices(fallback),
        ShapeInference::ReshapeData { .. } | ShapeInference::SqueezeFromInput => &[1],
        ShapeInference::Pad(spec) if spec.axes_input => &[1, 3],
        ShapeInference::Pad(spec) if spec.pads.is_none() => &[1],
        ShapeInference::Split(spec) if matches!(spec.parts, nxrt_ir::split::Parts::Input) => &[1],
        ShapeInference::SliceData => &[1, 2, 3, 4],
        ShapeInference::ReductionFromInput { .. } | ShapeInference::TopK { legacy_k: None, .. } => {
            &[1]
        }
        ShapeInference::GroupQueryAttention { .. } => &[6],
        _ => &[],
    }
}

/// Stage every host-resident **data** operand of one node into device scratch,
/// substituting the device pointer into `kernel_inputs` in place (#982).
///
/// For each operand position `p`:
///  - skipped if it is not ORT-bound (`ort_indices[p]` is `None`) — intermediate
///    buffers already live on the device;
///  - skipped if it is a host-required control operand (`host_operands`);
///  - skipped if absent or zero-length;
///  - skipped if ORT already placed it on the device.
///
/// A host-resident data operand is uploaded into ORT device scratch (freed by
/// ORT after `Compute`, past the stream sync, so the async kernel that reads it
/// cannot outlive the buffer) and `kernel_inputs[p].data` is repointed at it.
///
/// The scratch is allocated against a device `OrtMemoryInfo` resolved, in order,
/// from: a device-resident ORT input, a device-resident node output, then the
/// reconstructed EP device memory info. If a data operand needs staging but no
/// device memory info can be found, this fails closed rather than launching a
/// device kernel on a host pointer.
///
/// # Safety
///
/// `api` and `ctx` must be valid; `ort_indices[p]`, when `Some`, must be a valid
/// kernel-context input index for `ctx`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn stage_host_boundary_inputs(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    staging: &DeviceStaging,
    kernel_inputs: &mut [TensorView<'_>],
    ort_indices: &[Option<usize>],
    host_operands: &[usize],
    output_mem_infos: &[*const ort::OrtMemoryInfo],
    label: &str,
) -> Result<(), String> {
    // First pass: which operands are host-resident data operands needing upload?
    let mut to_stage: Vec<usize> = Vec::new();
    staging_log!(
        "[plugin/staging #982] {label}: enter operands={} host_operands={:?}",
        ort_indices.len(),
        host_operands
    );
    for (p, slot) in ort_indices.iter().enumerate() {
        let Some(ort_idx) = *slot else {
            staging_log!("[plugin/staging #982] {label}: op[{p}] skip (not ORT-bound)");
            continue;
        };
        if host_operands.contains(&p) {
            staging_log!(
                "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (host control operand)"
            );
            continue;
        }
        let view = &kernel_inputs[p];
        if view.is_absent() || view.data.0.is_null() {
            staging_log!(
                "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (absent/null)"
            );
            continue;
        }
        let numel: usize = view.shape.iter().product();
        if numel == 0 || view.dtype.byte_size() == 0 {
            staging_log!("[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (empty)");
            continue;
        }
        let Some(mem_info) = (unsafe { ort_input_mem_info(api, ctx, ort_idx) }) else {
            staging_log!(
                "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (no mem info)"
            );
            continue;
        };
        let dev_type = unsafe { mem_info_device_type(api, mem_info) };
        if unsafe { mem_info_is_device(api, mem_info) } {
            staging_log!(
                "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (already device, dev_type={dev_type:?})"
            );
            continue; // already on device — nothing to do
        }
        staging_log!(
            "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} HOST (dev_type={dev_type:?}) → will stage"
        );
        to_stage.push(p);
    }

    if to_stage.is_empty() {
        return Ok(());
    }

    // Resolve a device memory info to allocate scratch against.
    let mut device_mi: *const ort::OrtMemoryInfo = std::ptr::null();
    for slot in ort_indices.iter() {
        if let Some(ort_idx) = *slot
            && let Some(mi) = unsafe { ort_input_mem_info(api, ctx, ort_idx) }
            && unsafe { mem_info_is_device(api, mi) }
        {
            device_mi = mi;
            break;
        }
    }
    if device_mi.is_null() {
        for &mi in output_mem_infos {
            if !mi.is_null() && unsafe { mem_info_is_device(api, mi) } {
                device_mi = mi;
                break;
            }
        }
    }
    if device_mi.is_null()
        && let Some(recon) = staging.recon_mem_info.as_ref()
    {
        device_mi = recon.ptr;
        staging_log!(
            "[plugin/staging #982] {label}: no device OrtValue found; \
             falling back to reconstructed EP memory info recon={device_mi:?}"
        );
    }
    if device_mi.is_null() {
        return Err(format!(
            "{label}: a host-resident boundary input must be uploaded to the \
             device, but no device memory info is available (no device-resident \
             operand and no reconstructed EP memory info). Refusing to launch a \
             device kernel on a host pointer."
        ));
    }

    // Second pass: upload and repoint.
    let mem_dev = unsafe { mem_info_device_type(api, device_mi) };
    for p in to_stage {
        let view = &kernel_inputs[p];
        let numel: usize = view.shape.iter().product();
        let byte_len = numel * view.dtype.byte_size();
        let dst = unsafe { alloc_scratch(api, ctx, device_mi, byte_len) }
            .map_err(|e| format!("{label}: staging scratch alloc failed: {e}"))?;
        staging_log!(
            "[plugin/staging #982] {label}: staging op[{p}] byte_len={byte_len} \
             mem_dev={mem_dev:?} dst={dst:?} — issuing host→device upload"
        );
        // SAFETY: the source is a host tensor of `byte_len` contiguous bytes
        // (ORT-provided, contiguous strides); `dst` is device scratch of the
        // same size.
        let src = unsafe { std::slice::from_raw_parts(view.data.0.cast::<u8>(), byte_len) };
        unsafe { staging.copier.copy_host_to_device(src, dst) }
            .map_err(|e| format!("{label}: host→device upload failed: {e}"))?;
        staging_log!("[plugin/staging #982] {label}: op[{p}] host→device upload complete");
        kernel_inputs[p].data = DevicePtr(dst.cast_const());
    }

    Ok(())
}
