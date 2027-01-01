use super::*;

// ──────────────────────────────────────────────────────────────────────────────
// Governed kernel workspace
// ──────────────────────────────────────────────────────────────────────────────

/// Plan one node's workspace using exact input/output metadata. Step-scoped
/// storage uses a synchronous host Compute loan when registered, otherwise
/// ORT scratch on this node's operand placement. Persistent storage
/// borrows the originating provider's state-owned lane; registered execution
/// ordering and exclusive Compute access permit sequential nodes to share peak
/// capacity without allocating, freeing or issuing quota calls on a warm fit.
///
/// # Safety
/// `api`, `ctx` and placement references must be live for this call. The caller
/// retains exclusive lane access through every kernel use of the returned view.
pub(super) unsafe fn prepare_workspace<'k>(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    placement: PlacementSources<'_>,
    kernel: &'k dyn Kernel,
    workspace: (
        &WorkspacePlanCache,
        &mut crate::workspace::WorkspaceLane,
        WorkspaceContextKey,
    ),
    operands: (&[TensorView<'_>], &[OutputMetadata<'_>], &[TensorMut<'_>]),
    node_label: impl std::fmt::Display + Copy,
) -> Result<nxrt_ep_api::ResolvedWorkspace<'k>, String> {
    let (plans, lane, context) = workspace;
    let (inputs, outputs, output_views) = operands;
    let preparation: WorkspacePreparation =
        plans.get_or_plan_views(context, inputs, outputs, |metadata| {
            kernel
                .workspace_requirement(metadata, outputs)
                .map_err(|e| format!("{node_label}: workspace_requirement failed: {e}"))
        })?;
    let metadata: smallvec::SmallVec<TensorMetadata<'_>, 16> = inputs
        .iter()
        .map(|view| TensorMetadata::new(view.dtype, view.shape, !view.is_absent()))
        .collect();
    let execution_preparation = kernel
        .workspace_requirement_for_execution(
            inputs,
            output_views,
            &metadata,
            outputs,
            Some(preparation),
        )
        .map_err(|cause| {
            format!("{node_label}: execution-time workspace planning failed: {cause}")
        })?;
    let host = if matches!(
        execution_preparation,
        nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(_)
    ) {
        lane.host_admission_proof()
    } else {
        None
    };
    execution_preparation
        .resolve_execution::<nxrt_ep_api::EpError>(
            kernel,
            inputs,
            host,
            nxrt_ep_api::WorkspaceTightFloor::Unresolved,
            |request| {
                match request {
                    nxrt_ep_api::WorkspaceAdmissionRequest::Fit(requirement) => {
                        prepare_workspace_requirement(
                            api,
                            ctx,
                            placement,
                            lane,
                            requirement,
                            node_label,
                        )
                    }
                    nxrt_ep_api::WorkspaceAdmissionRequest::Tight(minimum) => {
                        lane.replace_tight(minimum).map(Some)
                    }
                    nxrt_ep_api::WorkspaceAdmissionRequest::Upgrade { minimum, preferred } => {
                        lane.try_upgrade(minimum, preferred).map(Some)
                    }
                }
                .map_err(nxrt_ep_api::EpError::KernelFailed)
            },
        )
        .map_err(|cause| format!("{node_label}: workspace binding failed: {cause}"))
}

pub(super) fn prepare_workspace_requirement(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    placement: PlacementSources<'_>,
    lane: &mut crate::workspace::WorkspaceLane,
    requirement: nxrt_ep_api::WorkspaceRequirement,
    node_label: impl std::fmt::Display + Copy,
) -> Result<Option<WorkspaceView>, String> {
    if requirement.capacity.is_empty() {
        return Ok(None);
    }

    let alignment = requirement.alignment;
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(format!(
            "{node_label}: kernel requested workspace alignment {alignment}, \
             which is not a non-zero power of two"
        ));
    }
    let bytes = usize::try_from(requirement.capacity.minimum()).map_err(|_| {
        format!(
            "{node_label}: workspace requirement of {} bytes exceeds usize on this target",
            requirement.capacity.minimum()
        )
    })?;
    if requirement.lifetime == WorkspaceLifetime::SessionPersistent {
        return lane
            .borrow(requirement.capacity, alignment)
            .map(Some)
            .map_err(|error| format!("{node_label}: {error}"));
    }

    if lane.serves_step() {
        return lane
            .borrow_step(requirement.capacity, alignment)
            .map(Some)
            .map_err(|error| format!("{node_label}: {error}"));
    }

    // ORT's non-provider-owned scratch path offers only the correctness
    // minimum. It has no retained owner/range negotiation, so optional-only
    // demand declines here without placement FFI or a transient allocation.
    if bytes == 0 {
        return Ok(None);
    }
    let total =
        workspace_block_bytes(bytes, alignment).map_err(|e| format!("{node_label}: {e}"))?;

    // Placement is resolved *here*, past every gate, and not by the caller.
    // Resolving it costs up to `2n` ORT FFI calls plus `n-1` comparisons, and
    // for a zero-byte requirement or a provider-owned persistent request the
    // answer is never used. Every dispatch used to pay it; now only a dispatch
    // that is actually about to be served does.
    let mem_info = match unsafe { operand_mem_info(api, ctx, placement) } {
        OperandMemInfo::Uniform(ptr) | OperandMemInfo::FromIntermediates(ptr) => ptr,
        OperandMemInfo::Unavailable => {
            return Err(format!(
                "{node_label}: kernel requires {bytes} bytes of {alignment}-byte-aligned \
                 workspace, but the memory device of its operands could not be read, so the \
                 workspace cannot be placed where the kernel runs. Failing closed rather than \
                 handing a device kernel host memory."
            ));
        }
        OperandMemInfo::Divergent { first, other } => {
            return Err(format!(
                "{node_label}: kernel requires {bytes} bytes of {alignment}-byte-aligned \
                 workspace, but its operands do not agree on a memory device: kernel-context \
                 inputs {first} and {other} report different OrtMemoryInfo (CompareMemoryInfo). \
                 The operands therefore do not determine where this kernel's compute runs. \
                 Failing closed rather than guessing a device."
            ));
        }
    };

    let base = unsafe { alloc_scratch(api, ctx, mem_info, total) }
        .map_err(|e| format!("{node_label}: workspace scratch allocation failed: {e}"))?;

    // `alloc_scratch` already rejects a null block, so no second null check
    // here: a duplicated guard reads as two independent defences and is really
    // one, which is worse than none for a reviewer counting them.
    let aligned = align_workspace_window(base as usize, total, bytes, alignment)
        .map_err(|e| format!("{node_label}: {e}"))?;

    if workspace_trace_enabled() {
        eprintln!(
            "{}",
            workspace_trace_line(node_label, base as usize, aligned, bytes, total, alignment)
        );
    }

    Ok(Some(WorkspaceView::new(
        DevicePtrMut(aligned as *mut c_void),
        bytes,
    )))
}

/// `true` when `NXRT_EP_WORKSPACE_TRACE=1` asks every **served** workspace to
/// print the block it was cut from.
///
/// Off by default and read once. The trace exists because two questions about
/// `KernelContext_GetScratchBuffer` can only be answered on a real device, and
/// neither is answerable from a counter: whether ORT hands back the *same*
/// storage on every step (arena-backed and reused) or a fresh block each time,
/// and what alignment the returned block actually has versus the alignment the
/// kernel asked for. Both are properties of the pointer, so the pointer is what
/// gets reported.
pub(super) fn workspace_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("NXRT_EP_WORKSPACE_TRACE").as_deref() == Ok("1"))
}

/// Format one served-workspace trace record.
///
/// Split from the emission site so the format is unit-testable without an ORT
/// kernel context: a reader of the trace is going to compare `block=` across
/// steps and read `block_align=` against `align=`, so both have to be derived
/// here rather than left for the reader to compute.
///
/// `block_align` is the largest power of two that divides the block ORT
/// returned, capped at 4096 — the useful question is "did ORT already meet the
/// kernel's alignment", not the exact 2-adic valuation of the address.
pub(super) fn workspace_trace_line(
    node_label: impl std::fmt::Display,
    base: usize,
    aligned: usize,
    bytes: usize,
    total: usize,
    alignment: usize,
) -> String {
    let block_align = if base == 0 {
        0
    } else {
        let mut a: usize = 1;
        while a < 4096 && base.is_multiple_of(a << 1) {
            a <<= 1;
        }
        a
    };
    format!(
        "nxrt ep plugin: workspace served node={node_label} bytes={bytes} align={alignment} \
         requested_block={total} block=0x{base:x} block_align={block_align} \
         ptr=0x{aligned:x} skew={}",
        aligned - base
    )
}

/// Bytes to request so that aligning up to `alignment` always lands inside the
/// block. Split out from [`prepare_workspace`] so the overflow behaviour is
/// unit-testable without an ORT kernel context.
pub(super) fn workspace_block_bytes(bytes: usize, alignment: usize) -> Result<usize, String> {
    bytes.checked_add(alignment - 1).ok_or_else(|| {
        format!("workspace request of {bytes} bytes over-aligned to {alignment} overflows usize")
    })
}

/// Align `base` up to `alignment` and prove the resulting `bytes`-long window
/// lies inside the `total`-byte block starting at `base`.
///
/// Split out from [`prepare_workspace`] so the alignment and overflow rules are
/// unit-testable without an ORT kernel context. Every step is checked: a
/// wrapping add here would hand a kernel a pointer outside the allocation.
pub(super) fn align_workspace_window(
    base: usize,
    total: usize,
    bytes: usize,
    alignment: usize,
) -> Result<usize, String> {
    let aligned = base
        .checked_add(alignment - 1)
        .map(|a| a & !(alignment - 1))
        .ok_or("aligning workspace pointer overflows usize")?;
    let end = aligned
        .checked_add(bytes)
        .ok_or("workspace end address overflows usize")?;
    let block_end = base
        .checked_add(total)
        .ok_or("workspace block end overflows usize")?;
    if end > block_end {
        return Err(format!(
            "aligned workspace [{aligned:#x}, {end:#x}) escapes the {total}-byte scratch \
             block at {base:#x}"
        ));
    }
    Ok(aligned)
}
