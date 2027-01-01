use super::*;

/// Returns the `OrtMemoryInfo*` of the EP's tensor memory, read from **fused
/// subgraph input 0**'s `OrtValue`. For a device EP (CUDA) this is device
/// memory; for the CPU EP it is host memory.
///
/// This is the memory info intermediate buffers are allocated against — the
/// exact derivation #832 validated on H200 — and it is deliberately unchanged
/// here. It is a *subgraph*-level fact, not a per-node one: for a fused
/// multi-node subgraph, node `k > 0` may take none of its operands from ORT.
/// The per-node derivation used for kernel workspaces is
/// [`operand_mem_info`]; see its docs for what is and is not guaranteed.
///
/// Returns `None` when there are no inputs or the memory info cannot be read; in
/// that case callers fall back to host-owned intermediate buffers.
///
/// # Safety
///
/// `api` must be valid and `ctx` a valid `OrtKernelContext*`.
/// Whether `Compute` must ask ORT where this EP's tensors live before it can
/// place a routed subgraph's intermediates.
///
/// Keyed on `host_accessible` -- the flag the plugin factory registers its
/// allocator on, so it is the same decision ORT itself made -- and
/// deliberately **not** on the presence of a device-staging context. `staging`
/// is taken and ignored on purpose: it comes from `host_to_device_copier()`,
/// which defaults to `None` and which a device EP may legitimately decline, so
/// keying on it would classify such an EP as host and place its intermediates
/// in host memory for a device kernel to dereference. That was a real defect
/// caught in review; the parameter is kept so the invariant is stated where it
/// can be tested rather than only in a comment.
pub(super) fn must_scan_for_device_placement(
    host_accessible: bool,
    _staging: Option<&DeviceStaging>,
) -> bool {
    !host_accessible
}

pub(super) unsafe fn device_mem_info(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    staging: Option<&DeviceStaging>,
) -> Option<(*const ort::OrtMemoryInfo, bool)> {
    // A routed subgraph's intermediates must be allocated in *device* memory so
    // the device kernels that produce and consume them dereference valid device
    // pointers. On an interspersed CPU→device partition, kernel-context input 0
    // may be a *host* boundary input (#982), so we must not assume input 0 lives
    // on the device — scan every input for a genuinely device-resident one.
    //
    // The scan remembers input 0's memory info as it goes. It used to throw it
    // away and re-fetch it at the bottom, which cost two more FFI calls on the
    // path every host EP takes: the scan finds nothing device-resident, and the
    // fallback then asks ORT again for the value it had already seen first.
    // Whether the result is a device is returned too, for the same reason — the
    // one caller immediately asked, which meant a third query for a fact this
    // function had just established.
    let mut input0: Option<*const ort::OrtMemoryInfo> = None;
    if let Some(get_count) = api.KernelContext_GetInputCount {
        let mut count: usize = 0;
        crate::dispatch_probe::ort_call();
        let status = unsafe { get_count(ctx, &mut count) };
        if status.is_null() {
            for i in 0..count {
                let Some(mi) = (unsafe { ort_input_mem_info(api, ctx, i) }) else {
                    continue;
                };
                if i == 0 {
                    input0 = Some(mi);
                }
                if unsafe { mem_info_is_device(api, mi) } {
                    return Some((mi, true));
                }
            }
        }
    }
    // No device-resident input (e.g. every boundary input is host): if this is a
    // device EP, fall back to the reconstructed EP device memory info — the same
    // recipe the plugin factory registered its device allocator against — so
    // intermediates still land on the device instead of silently on the host.
    if let Some(staging) = staging
        && let Some(recon) = staging.recon_mem_info.as_ref()
        && !recon.ptr.is_null()
    {
        // Device-ness recorded when this was built from the EP's own device
        // recipe, so it matches what the old `mem_info_is_device` call returned
        // without spending an FFI call to re-derive it.
        return Some((recon.ptr, recon.is_device));
    }
    // Host EP (no device staging context): preserve the historical behavior of
    // using input 0's memory info. For a host EP this is host memory, which is
    // exactly where its intermediates belong, so host-only partitions are
    // unchanged by the #982 device-staging work.
    //
    // The scan above already looked at input 0 unless it failed or there are no
    // inputs, so this normally costs nothing.
    match input0 {
        Some(mi) => Some((mi, false)),
        None => unsafe { ort_input_mem_info(api, ctx, 0) }
            .map(|mi| (mi, unsafe { mem_info_is_device(api, mi) })),
    }
}

/// Memory info of the `OrtValue` bound to kernel-context input `index`.
///
/// # Safety
///
/// `api` must be valid and `ctx` a valid `OrtKernelContext*`.
pub(super) unsafe fn ort_input_mem_info(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    index: usize,
) -> Option<*const ort::OrtMemoryInfo> {
    let get_input = api.KernelContext_GetInput?;
    let get_mem_info = api.GetTensorMemoryInfo?;
    let mut value: *const ort::OrtValue = std::ptr::null();
    crate::dispatch_probe::ort_call();
    let status = unsafe { get_input(ctx, index, &mut value) };
    if !status.is_null() || value.is_null() {
        return None;
    }
    let mut mem_info: *const ort::OrtMemoryInfo = std::ptr::null();
    crate::dispatch_probe::ort_call();
    let status = unsafe { get_mem_info(value, &mut mem_info) };
    if !status.is_null() || mem_info.is_null() {
        return None;
    }
    Some(mem_info)
}

/// Where one node's operands live, as far as ORT will tell us.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OperandMemInfo {
    /// Every ORT-bound operand of this node reported the same memory info (or
    /// there was exactly one, so there was nothing to disagree with).
    Uniform(*const ort::OrtMemoryInfo),
    /// This node binds no ORT operand at all — in a fused subgraph every one of
    /// its inputs comes from an intermediate buffer, which was allocated
    /// against the subgraph-level [`device_mem_info`]. That is then the right
    /// answer for this node too, and it is what is carried here.
    FromIntermediates(*const ort::OrtMemoryInfo),
    /// The memory device could not be read (no inputs, or ORT refused).
    Unavailable,
    /// Two ORT-bound operands of the same node reported **different** memory
    /// infos, so "the device this node runs on" is not determined by its
    /// operands. Carries the two kernel-context input indices that disagreed.
    Divergent { first: usize, other: usize },
}

/// Where to look to decide which device a node's workspace must live on.
///
/// Kept as one value so it can be threaded through `prepare_workspace` without
/// resolving anything: the ORT input indices are cheap to carry, the answer
/// they produce is not.
#[derive(Clone, Copy)]
pub(super) struct PlacementSources<'a> {
    /// Kernel-context input indices bound to ORT for *this* node. Outputs are
    /// deliberately absent; see [`operand_mem_info`].
    pub(super) ort_inputs: OrtOperands<'a>,
    /// Memory info to fall back to when the node binds no ORT inputs at all
    /// (every operand is a fused-subgraph intermediate).
    pub(super) subgraph_fallback: SubgraphFallback<'a>,
}

/// Where [`operand_mem_info`] gets its fallback memory info when a node binds
/// no ORT inputs at all, plus the per-`Run` memo of that resolution.
///
/// Resolving it means walking every kernel-context input and asking ORT for its
/// `OrtMemoryInfo` (see [`device_mem_info`]) — four FFI calls for a one-input
/// node. Its only consumer reads it for a node with no ORT-bound operands at
/// all, and then only past [`prepare_workspace`]'s zero-byte and servability
/// gates, so an elementwise dispatch never makes the calls at all.
///
/// The routed path used to resolve it *eagerly*, once per `Run`, to share it
/// across nodes — charging every routed `Run` for a value almost no dispatch
/// reads. Deferring it must not trade that for a resolution *per node*: a fused
/// subgraph whose nodes each take only intermediates and each request a
/// non-zero step-scoped workspace would then rescan every input once per node.
/// `memo` keeps both properties — at most one resolution per `Run`, and none
/// when nothing reaches the fallback.
#[derive(Clone, Copy)]
pub(super) struct SubgraphFallback<'a> {
    /// Staging context to resolve against, `None` for an EP without one.
    pub(super) staging: Option<&'a DeviceStaging>,
    /// `None` = not yet resolved this `Run`; `Some(v)` = resolved to `v`.
    ///
    /// A `Cell` is sufficient: a `Compute` call resolves on one thread, and
    /// each `Run` builds a fresh cell, so nothing is shared across `Run`s or
    /// across sessions.
    pub(super) memo: &'a std::cell::Cell<Option<Option<*const ort::OrtMemoryInfo>>>,
}

impl SubgraphFallback<'_> {
    /// The fallback memory info, resolving (and memoising) on first use.
    ///
    /// # Safety
    ///
    /// `api` must be valid and `ctx` a valid `OrtKernelContext*`.
    pub(super) unsafe fn resolve(
        self,
        api: &ort::OrtApi,
        ctx: *mut ort::OrtKernelContext,
    ) -> Option<*const ort::OrtMemoryInfo> {
        if let Some(cached) = self.memo.get() {
            return cached;
        }
        let resolved = unsafe { device_mem_info(api, ctx, self.staging) }.map(|(mi, _)| mi);
        self.memo.set(Some(resolved));
        resolved
    }
}

/// The ORT-bound operands of a node, in either of the two shapes a caller
/// already has them in.
///
/// Placement is resolved for a vanishing fraction of dispatches -- only past
/// [`prepare_workspace`]'s zero-byte and lifetime gates -- so a caller holding
/// a slot map should not have to flatten it into a fresh `Vec` on every `Run`
/// just to describe operands that will not be looked at. Both spellings
/// iterate the same present ORT indices in the same order.
#[derive(Clone, Copy)]
pub(super) enum OrtOperands<'a> {
    /// Already-resolved kernel-context input indices.
    Resolved(&'a [usize]),
    /// A node's input slots, `None` for an absent optional input. Absent slots
    /// bind no ORT input and are skipped.
    Slots(&'a [Option<usize>]),
}

impl<'a> OrtOperands<'a> {
    /// The present ORT input indices, in slot order.
    pub(super) fn indices(self) -> OrtOperandIter<'a> {
        match self {
            Self::Resolved(v) => OrtOperandIter::Resolved(v.iter()),
            Self::Slots(v) => OrtOperandIter::Slots(v.iter()),
        }
    }
}

/// Iterator over [`OrtOperands`]; see [`OrtOperands::indices`].
pub(super) enum OrtOperandIter<'a> {
    Resolved(std::slice::Iter<'a, usize>),
    Slots(std::slice::Iter<'a, Option<usize>>),
}

impl Iterator for OrtOperandIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        match self {
            Self::Resolved(it) => it.next().copied(),
            Self::Slots(it) => it.by_ref().find_map(|slot| *slot),
        }
    }
}

/// Number of times a node's workspace placement has been **resolved**.
///
/// Incremented once per [`operand_mem_info`] call, which is the only place this
/// executor decides where a node's workspace must live. Read it with
/// [`workspace_placement_queries`].
///
/// It counts *resolutions*, not ORT calls: the
/// [`OperandMemInfo::FromIntermediates`] path resolves placement from the
/// subgraph-level memory info and makes **no** ORT call at all, so a resolution
/// is an upper bound on the FFI a dispatch pays, not a measure of it.
///
/// This is deliberately *not* `cfg(test)`-gated. The property it exists to
/// pin — that a dispatch which needs no workspace never resolves placement —
/// is only observable through a real ORT `Run` against the built
/// cdylib, which is compiled without `cfg(test)`. A gated counter would leave
/// the claim tested in a configuration nobody ships.
pub(super) static WORKSPACE_PLACEMENT_QUERIES: AtomicUsize = AtomicUsize::new(0);
