use super::*;

/// Compute: execute the kernel(s) for this subgraph.
///
/// For single-node subgraphs (the common case for CPU EP), this calls
/// `kernel.execute_in_context()` once. For multi-node fused subgraphs with
/// a `SubgraphRouting` table, it allocates intermediate buffers, threads them
/// between nodes in topological order, and writes only true subgraph outputs
/// back to ORT.
///
/// # Workspace contract
///
/// Every dispatch plans its exact node input/output metadata once per signature.
/// Step-scoped requests use node-placed ORT scratch; persistent requests use the
/// state-owned provider lane only when execution ordering was registered.
/// Unknown ordering is an actionable error, never a downgrade to ORT scratch.
///
/// Kernels declaring [`WorkspaceRequirement::NONE`] behave exactly as before:
/// `execute_in_context`'s default forwards to `execute`.
///
/// Intermediate buffers keep #832's derivation — the subgraph-level
/// [`device_mem_info`] — deliberately unchanged, since that is the allocation
/// that ran on hardware.
///
/// # Safety
///
/// `info` must be a valid `ExportedComputeInfo*`, `state` from `CreateState`,
/// and `kernel_context` a valid `OrtKernelContext*`.
pub(super) unsafe extern "C" fn compute_execute(
    info: *mut ort::OrtNodeComputeInfo,
    state: *mut c_void,
    kernel_context: *mut ort::OrtKernelContext,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::dispatch_probe::count(crate::dispatch_probe::Event::ComputeExecute);
        let entry_probe = crate::dispatch_probe::Phase::CallbackEntry.enter();
        if info.is_null() || state.is_null() || kernel_context.is_null() {
            return fail_status("Compute: null argument");
        }

        let exported = unsafe { &*(info.cast::<ExportedComputeInfo>()) };
        // Read once per Compute without locking the retained provider.
        let workspace_context = exported.workspace_context.read();
        // Lock order is compiled info, then state. A kernel panic retires the
        // shared kernel instance for every state, including previously idle ones.
        let _execution = match exported.execution.lock() {
            Ok(execution) => execution,
            Err(_) => {
                return fail_status(
                    "Compute: shared compiled kernels were poisoned by a prior panic; recreate the session before submitting work from any state",
                );
            }
        };
        // Serialize host submission as well as borrowing. Registration proves
        // device ordering separately; this lock is not a completion fence.
        let state = unsafe { &*state.cast::<ComputeState>() };
        let mut state_inner = match state.inner.lock() {
            Ok(inner) => inner,
            Err(_) => {
                return fail_status(
                    "Compute: workspace lane was poisoned by a prior panic; recreate the session before submitting more work",
                );
            }
        };
        let ComputeStateInner {
            workspace: workspace_lane,
            cache: state_cache,
            device_recording,
        } = &mut *state_inner;

        if let Err(error) = workspace_lane.begin_compute() {
            workspace_lane.retire(&error);
            return fail_status(&format!("Compute: {error}"));
        }

        // This guard outlives all RunScratch views and host helper work. Only
        // an explicit synchronous host proof allows returning step backing.
        let mut workspace_lane = workspace_lane
            .compute_scope(exported.host_accessible && exported.device_staging.is_none());

        if exported.entries.is_empty() {
            return fail_status("Compute: no kernels compiled for this subgraph");
        }

        staging_log!(
            "[plugin/staging #982] compute_execute enter: entries={} routing={} device_staging={}",
            exported.entries.len(),
            exported.routing.is_some(),
            exported.device_staging.is_some()
        );

        let api = crate::status::host_api();
        if api.is_null() {
            return fail_status("Compute: host ORT API not available");
        }
        let api_ref = unsafe { &*api };
        let mut replay_scratch = None;
        let mut replay_scratch_requests = 0;
        let mut active_replay = None;
        let paired_route = exported.paired_recurrent_route();
        let recurrent_ffn = exported.recurrent_ffn_route();
        let mut recurrent_ffn_ranges = Vec::new();
        if exported.device_recording {
            if exported.routing.is_none() {
                return fail_status(
                    "Compute: aggregate Device recording needs a checked routing table; recreate the strict Device plan",
                );
            }
            // SAFETY: api and context belong to the current Compute callback.
            let stream = match unsafe {
                nxrt_ep_api::abi::device_submission::certified_stream(api_ref, kernel_context)
            } {
                Ok(stream) => stream,
                Err(error) => return fail_status(&error),
            };
            // SAFETY: The same live Native context issues both capabilities.
            let replay = match unsafe {
                nxrt_ep_api::abi::device_submission::certified_replay(api_ref, kernel_context)
            } {
                Ok(binding) => binding,
                Err(error) => return fail_status(&error),
            };
            if replay.is_some_and(|binding| {
                binding.plan != info.addr() || binding.stream != stream.get()
            }) || replay.is_none() && device_recording.is_some()
            {
                return fail_status(
                    "Compute: a retained recorder requires the exact active Native plan and stream before each replay; recreate the Device plan",
                );
            }
            if exported.entries.iter().any(|entry| {
                entry
                    .kernel
                    .device_recording()
                    .and_then(|kernel| kernel.paired_recurrent_route())
                    .is_some()
            }) && ((paired_route.is_none() && recurrent_ffn.is_none()) || replay.is_none())
            {
                return fail_status(
                    "Compute: paired recurrent recording requires the certified one-entry retained route and active Native submission; prepare the exact composed plan",
                );
            }
            active_replay = replay;
            if let Some(binding) = replay {
                match unsafe {
                    nxrt_ep_api::abi::device_submission::ReplayScratchAllocator::discover(
                        api_ref,
                        kernel_context,
                    )
                } {
                    Ok(allocator) => replay_scratch = Some(allocator),
                    Err(error) => return fail_status(&error),
                }
                debug_assert_eq!(binding.plan, info.addr());
            }
            for (index, entry) in exported.entries.iter().enumerate() {
                if entry
                    .kernel
                    .device_recording()
                    .and_then(|entry| entry.index_seal())
                    .is_none()
                {
                    continue;
                }
                let (Some(seal), Some(verifier), Some(get_input), Some(get_data)) = (
                    exported.replay_index_seal(index),
                    &replay_scratch,
                    api_ref.KernelContext_GetInput,
                    api_ref.GetTensorData,
                ) else {
                    return fail_status(
                        "Compute: packed GetRows needs the certified retained Host index endpoint and immutable compiled table; prepare a strict Device replay",
                    );
                };
                let mut value = std::ptr::null();
                let mut address = std::ptr::null();
                crate::dispatch_probe::ort_call();
                // SAFETY: These are the live KernelContext, compiled input
                // slot and writable pointer slots from the current callback.
                let status = unsafe { get_input(kernel_context, seal.input, &mut value) };
                if !status.is_null() {
                    return status;
                }
                if value.is_null() {
                    return fail_status(
                        "Compute: the compiled sealed Host index input is absent; bind exact retained indices",
                    );
                }
                crate::dispatch_probe::ort_call();
                // SAFETY: get_input returned a non-null value for this live callback.
                let status = unsafe { get_data(value, &mut address) };
                if !status.is_null() {
                    return status;
                }
                if !unsafe { verifier.verify_index(seal, address.addr()) } {
                    return fail_status(
                        "Compute: packed GetRows indices are not from this active generation's sealed upload; use the exact compiled Host index port",
                    );
                }
            }
            let Some(entry) = exported.entries[0].kernel.device_recording() else {
                return fail_status(
                    "Compute: compiled Device recording entry lost its capability; recompile the strict Device plan",
                );
            };
            if device_recording.is_none() {
                match entry.begin_recording(stream) {
                    Ok(recording) => *device_recording = Some(recording),
                    Err(error) => return fail_status(&error.to_string()),
                }
            }
            if let (Some(binding), Some(recording)) = (replay, device_recording.as_mut()) {
                // SAFETY: Native owns this state, graph and all backing. It
                // does not issue a new attempt until the prior one is fenced.
                if let Err(error) = unsafe { recording.begin_replay(binding) } {
                    return fail_status(&format!("Compute: retained Device recording: {error}"));
                }
            }
        }

        // Lend ORT's intra-op pool to the kernels for this call. Ours would be
        // a second pool on the same cores, and ORT's workers spin: at
        // `intra_op = 16`, splitting a 1 Mi `Sqrt` across our rayon pool cost
        // 252 -> 777 us against staying serial. Dropped at the end of the
        // call, before `kernel_context` goes away.
        //
        // SAFETY: `kernel_context` is the context ORT handed this call and
        // stays valid until it returns, which is after the guard is dropped.
        let _host_pool = unsafe {
            crate::host_pool::install(api_ref, kernel_context, &exported.host_pool_probe)
        };

        entry_probe.end();

        // One thread-local resolution for the whole `Run`, and the scratch is
        // *borrowed* for its duration rather than moved out and put back. The
        // recycle is the guard's `Drop`, so it happens on every exit -- the
        // early `return`s below included, and an unwinding kernel too.
        let mut input_rejected = false;
        let status = with_run_scratch(|scratch| {
            let wide_guard = WideScratchGuard {
                scratch: &mut state_cache.wide_scratch,
            };
            let (
                inputs,
                owned_outputs,
                slot_map,
                shapes,
                mut wide_kernel_inputs,
                mut wide_output_views,
            ) = if exported.uses_state_scratch {
                (
                    &mut wide_guard.scratch.inputs,
                    &mut wide_guard.scratch.owned,
                    &mut wide_guard.scratch.slots,
                    &mut wide_guard.scratch.shapes,
                    Some(&mut wide_guard.scratch.kernel_inputs),
                    Some(&mut wide_guard.scratch.output_views),
                )
            } else {
                (
                    &mut scratch.inputs,
                    &mut scratch.owned,
                    &mut scratch.slots,
                    &mut scratch.shapes,
                    None,
                    None,
                )
            };
            let host_pool = &mut scratch.host_pool;
            let discovered_sources = if !exported.constant_input_slots.is_empty() {
                // SAFETY: `api_ref` and `kernel_context` are live for this Compute.
                unsafe {
                    nxrt_ep_api::abi::resources::ComputeInputSources::discover(
                        api_ref,
                        kernel_context,
                    )
                }
            } else {
                None
            };
            if let Err(e) = unsafe {
                read_inputs_into_with_cache(
                    api_ref,
                    kernel_context,
                    inputs,
                    &exported.constant_input_slots,
                    discovered_sources,
                    &mut state_cache.constant_inputs,
                )
            } {
                return fail_status(&format!("Compute: {e}"));
            }
            let inputs = &*inputs;

            if let Some(routing) = &exported.routing {
                // ── Routed multi-node path ────────────────────────────────────
                // Where a routed subgraph's *intermediates* are allocated.
                //
                // Device memory is not optional: a device kernel handed a host pointer
                // dereferences it as device memory. Host memory is different — the
                // intermediate only has to be readable by the next kernel on this
                // thread, and `KernelContext_GetScratchBuffer` is a much worse way to
                // get it than the Rust allocator. ORT's host scratch goes through an
                // aligned allocation that glibc always services with a fresh `mmap`
                // for buffers of this size, so every intermediate is a new mapping,
                // first-touch page-faulted while the kernel writes it and unmapped at
                // the end of the `Run`. Measured on an 8-node f32 `Relu` chain of
                // 262144 elements (1 MiB per intermediate), one thread: 3246 us
                // through ORT scratch vs 383 us through host buffers, an 8.5x
                // difference on identical kernels, against ORT's own 220 us for the
                // same graph. So: device memory when the resolved memory info is a
                // device, host buffers otherwise.
                //
                // Resolving this costs an ORT memory-info query *per kernel-context
                // input* on every `Run` — four fixed FFI calls on the one-input
                // graphs this path is measured on. When ORT placed this EP's
                // tensors in **host-accessible** memory the answer is always
                // `None`, and it is knowable without asking ORT anything: that is
                // the same flag the factory registers the allocator on, so every
                // `OrtValue` here is host-resident and the intermediates belong in
                // host buffers.
                //
                // The discriminator is deliberately `host_accessible` and *not*
                // `device_staging.is_some()`. The latter tracks
                // `host_to_device_copier()`, which defaults to `None` and which a
                // device EP may legitimately decline, so it would wrongly classify
                // such an EP as host and place its intermediates on the wrong side
                // of the bus. `host_accessible` defaults to the conservative
                // `false`, so anything that has not explicitly declared itself
                // host-placed keeps the full scan.
                //
                // The `debug_assert` re-derives the full answer in unoptimised
                // builds, so a host-accessible EP that ever did see a
                // device-resident input fails loudly in tests instead of silently
                // mis-placing intermediates.
                // Memoises the placement fallback for this `Run` (see
                // `SubgraphFallback`): resolved at most once across all nodes, and
                // not at all unless some node actually reaches it.
                let subgraph_fallback_memo = std::cell::Cell::new(None);

                let intermediate_scratch = if must_scan_for_device_placement(
                    exported.host_accessible,
                    exported.device_staging.as_ref(),
                ) {
                    let scanned = unsafe {
                        device_mem_info(api_ref, kernel_context, exported.device_staging.as_ref())
                    };
                    // The subgraph fallback wants this very resolution. Seed the
                    // memo so a node that reaches it later reuses this scan
                    // instead of repeating it -- which is what the eager
                    // once-per-`Run` version this replaced effectively did.
                    subgraph_fallback_memo.set(Some(scanned.map(|(mem_info, _)| mem_info)));
                    scanned.and_then(|(mem_info, is_device)| is_device.then_some(mem_info))
                } else {
                    debug_assert!(
                        unsafe {
                            device_mem_info(
                                api_ref,
                                kernel_context,
                                exported.device_staging.as_ref(),
                            )
                        }
                        .is_none_or(|(_, is_device)| !is_device),
                        "EP declared host-accessible saw a device-resident kernel-context input; \
                     its routed intermediates would be placed in host memory"
                    );
                    None
                };

                if routing.input_sources.len() != exported.entries.len()
                    || routing.output_sinks.len() != exported.entries.len()
                {
                    return fail_status("Compute: routing table length mismatch with entries");
                }
                if device_recording.is_some()
                    && routing.num_intermediate_buffers != 0
                    && intermediate_scratch.is_none()
                {
                    return fail_status(
                        "Compute: aggregate recording requires invocation-owned Device scratch for every intermediate; bind resident inputs through strict Device",
                    );
                }

                // Allocate intermediate buffer slots (uninitialized until written).
                let mut intermediates: Vec<Option<IntermediateBuf>> = (0..routing
                    .num_intermediate_buffers)
                    .map(|_| None)
                    .collect();

                let mut published_outputs = PublishedOrtOutputs::new(&exported.routed_output_slots);

                // Last node that reads each intermediate buffer. A buffer whose
                // last reader has run is dead and its storage can be handed
                // straight back to the next allocation, so a chain of N nodes
                // cycles a couple of buffers instead of touching N fresh ones.
                let (retire_starts, retire_items) = &exported.routed_retirements;

                // Per-node scratch, hoisted so each node reuses the previous
                // node's capacity instead of allocating its own. These were the
                // largest single item in the dispatch allocation table: six of the
                // ~12 allocations per node were these vectors being created and
                // dropped once each.
                //
                // Each is cleared at the top of the iteration that uses it, so a
                // node always starts from empty regardless of how the previous one
                // exited. (Every early exit in this loop is a `return`, so a failed
                // node cannot leak into a later one either way -- the clears are
                // load-bearing for ordinary node-to-node reuse, not for errors.)
                enum RoutedSlotKind {
                    Ort,
                    Buffer,
                    Absent(usize), // index into absent_scratch
                }
                let mut ort_outputs: Vec<crate::kernel_ctx::OwnedOutput> = Vec::new();
                // Stores the *output slot*, not a copy of its shape: cloning the
                // shape cost one more allocation per buffer-bound output, and the
                // shape is already live in `output_shapes` for the whole iteration.
                let mut buf_writes: Vec<(usize, usize, DataType)> = Vec::new();
                let mut absent_scratch: Vec<(usize, Vec<u8>, DataType)> = Vec::new();
                let mut slot_kinds: Vec<RoutedSlotKind> = Vec::new();
                let mut new_bufs: Vec<(usize, IntermediateBuf)> = Vec::new();
                let mut node_ort_operands: Vec<usize> = Vec::new();

                let mapped_sources = std::cell::OnceCell::new();

                for (node_idx, entry) in exported.entries.iter().enumerate() {
                    let node_probe = crate::dispatch_probe::Phase::TensorBind.enter();
                    let sources = &routing.input_sources[node_idx];
                    let sinks = &routing.output_sinks[node_idx];

                    // Gather input views for this node.
                    let mut kernel_inputs: Vec<TensorView<'_>> = Vec::with_capacity(sources.len());
                    for src in sources {
                        match src {
                            NodeInputSource::Ort(i) => {
                                if *i >= inputs.len() {
                                    return fail_status(&format!(
                                        "Compute: routing ORT input {i} out of range"
                                    ));
                                }
                                kernel_inputs.push(inputs[*i].view());
                            }
                            NodeInputSource::Weight(index) => match exported.weights.view(*index) {
                                Ok(view) => kernel_inputs.push(view),
                                Err(error) => return fail_status(&error),
                            },
                            NodeInputSource::Buffer(b) => {
                                let buf = match intermediates.get(*b).and_then(|o| o.as_ref()) {
                                    Some(b) => b,
                                    None => {
                                        return fail_status(&format!(
                                            "Compute: intermediate buffer {b} not yet written"
                                        ));
                                    }
                                };
                                // SAFETY: buf lives for the duration of this loop body.
                                // We extend the lifetime here; the borrow is valid
                                // because intermediates is not mutated while we hold
                                // this view (we only push to kernel_inputs first).
                                let view = buf.view();
                                // Transmute lifetime to 'static so we can store in the
                                // Vec; we ensure the buf outlives this scope.
                                let view: TensorView<'static> =
                                    unsafe { std::mem::transmute(view) };
                                kernel_inputs.push(view);
                            }
                            NodeInputSource::OrtOutput(index) => {
                                let view = match published_outputs.view(*index) {
                                    Ok(view) => view,
                                    Err(error) => return fail_status(&error),
                                };
                                // SAFETY: retained descriptors live through this node;
                                // all input views are dropped before publishing outputs.
                                kernel_inputs.push(unsafe {
                                    std::mem::transmute::<TensorView<'_>, TensorView<'static>>(view)
                                });
                            }
                            NodeInputSource::Absent => {
                                // Absent optional input — provide a null-backed
                                // sentinel TensorView so the kernel can detect it
                                // via `view.is_absent()`.
                                kernel_inputs.push(TensorView::absent(DataType::Undefined));
                            }
                        }
                    }

                    if exported.device_recording
                        && let Some(axis) = entry
                            .kernel
                            .device_recording()
                            .and_then(|recorder| recorder.index_output_axis())
                    {
                        let (Some(seal), Some(verifier), Some(data), Some(indices)) = (
                            exported.replay_output_axis_index(node_idx),
                            &replay_scratch,
                            kernel_inputs.get(axis.data),
                            kernel_inputs.get(axis.indices),
                        ) else {
                            return fail_status(
                                "Compute: logical Gather requires the exact public Device data operand and sealed Host index slot",
                            );
                        };
                        let Some(rows) = data
                            .shape
                            .get(axis.axis)
                            .and_then(|&extent| i64::try_from(extent).ok().filter(|&n| n > 0))
                        else {
                            return fail_status(
                                "Compute: logical Gather requires a positive signed extent on the actual routed Device axis",
                            );
                        };
                        // SAFETY: the routed view and active Native verifier are for
                        // this Compute. Do not read the uploaded index on the host.
                        if indices.dtype.to_onnx() != seal.onnx_dtype
                            || !unsafe {
                                verifier.verify_logical_index(
                                    seal,
                                    rows,
                                    indices.data_ptr::<c_void>().addr(),
                                    data.data_ptr::<c_void>().addr(),
                                )
                            }
                        {
                            return fail_status(
                                "Compute: logical Gather has no active sealed upload matching its exact index slot and current Device extent; bind current signed Host indices",
                            );
                        }
                    }

                    let mapped_slots = entry.kernel.mapped_input_slots();
                    if !mapped_slots.is_empty()
                        && let Some(mapped) = mapped_sources.get_or_init(|| {
                            discovered_sources.or_else(|| {
                                // SAFETY: the API and context are live for this Compute.
                                unsafe {
                                    nxrt_ep_api::abi::resources::ComputeInputSources::discover(
                                        api_ref,
                                        kernel_context,
                                    )
                                }
                            })
                        })
                        && let Err(error) = attach_mapped_inputs(
                            *mapped,
                            mapped_slots,
                            |position| match sources.get(position) {
                                Some(NodeInputSource::Ort(slot)) => Some(*slot),
                                _ => None,
                            },
                            &state_cache.constant_inputs,
                            &mut state_cache.mapped_sources,
                            &mut kernel_inputs,
                        )
                    {
                        return fail_status(&format!("Compute: node {node_idx}: {error}"));
                    }

                    node_probe.end();
                    if matches!(&entry.shape_inference, ShapeInference::KernelSizedOutputs) {
                        let requested_outputs: Vec<bool> = (0..entry.num_outputs)
                            .map(|slot| !entry.absent_output_slots.contains(&slot))
                            .collect();
                        if entry.kernel.kernel_sized_output_policy()
                            == KernelSizedOutputPolicy::DeviceWorkspace
                        {
                            let ort_indices: Vec<Option<usize>> = sources
                                .iter()
                                .map(|source| match source {
                                    NodeInputSource::Ort(index) => Some(*index),
                                    NodeInputSource::Buffer(_)
                                    | NodeInputSource::OrtOutput(_)
                                    | NodeInputSource::Weight(_)
                                    | NodeInputSource::Absent => None,
                                })
                                .collect();
                            if let Some(staging) = exported.device_staging.as_ref() {
                                let output_mem_infos: Vec<*const ort::OrtMemoryInfo> =
                                    ort_outputs.iter().map(|output| output.mem_info).collect();
                                if let Err(error) = unsafe {
                                    stage_host_boundary_inputs(
                                        api_ref,
                                        kernel_context,
                                        staging,
                                        &mut kernel_inputs,
                                        &ort_indices,
                                        &[],
                                        &output_mem_infos,
                                        &format!("Compute: node {node_idx} kernel-sized metadata"),
                                    )
                                } {
                                    return fail_status(&error);
                                }
                            }

                            let plans = match exported.workspace_plan_cache(node_idx) {
                                Some(plans) => plans,
                                None => {
                                    return fail_status(&format!(
                                        "Compute: node {node_idx}: no workspace plan cache for \
                                         kernel-sized device outputs"
                                    ));
                                }
                            };
                            node_ort_operands.clear();
                            node_ort_operands.extend(sources.iter().filter_map(
                                |source| match source {
                                    NodeInputSource::Ort(index) => Some(*index),
                                    NodeInputSource::Buffer(_)
                                    | NodeInputSource::OrtOutput(_)
                                    | NodeInputSource::Weight(_)
                                    | NodeInputSource::Absent => None,
                                },
                            ));
                            let workspace = match unsafe {
                                prepare_workspace(
                                    api_ref,
                                    kernel_context,
                                    PlacementSources {
                                        ort_inputs: OrtOperands::Resolved(&node_ort_operands),
                                        subgraph_fallback: SubgraphFallback {
                                            staging: exported.device_staging.as_ref(),
                                            memo: &subgraph_fallback_memo,
                                        },
                                    },
                                    &*entry.kernel,
                                    (plans, &mut workspace_lane, workspace_context),
                                    (
                                        &kernel_inputs,
                                        &unresolved_workspace_outputs(
                                            &requested_outputs,
                                            &entry.output_dtypes,
                                        ),
                                        &[],
                                    ),
                                    format_args!(
                                        "Compute: node {node_idx} kernel-sized device workspace"
                                    ),
                                )
                            } {
                                Ok(workspace) => workspace,
                                Err(error) => return fail_status(&error),
                            };
                            let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                            let metadata = match run_device_kernel_sized(
                                &*entry.kernel,
                                &kernel_inputs,
                                &requested_outputs,
                                &entry.output_dtypes,
                                workspace.view(),
                                &format!("Compute: node {node_idx}"),
                            ) {
                                Ok(outputs) => outputs,
                                Err(error) => return fail_status(&error),
                            };

                            ort_outputs.clear();
                            new_bufs.clear();
                            slot_kinds.clear();
                            for (slot, output) in metadata.iter().enumerate() {
                                let sink = match sinks.get(slot) {
                                    Some(sink) => sink,
                                    None => {
                                        return fail_status(&format!(
                                            "Compute: device kernel-sized output slot {slot} has \
                                             no sink"
                                        ));
                                    }
                                };
                                let Some(output) = output else {
                                    if !matches!(sink, NodeOutputSink::Absent) {
                                        return fail_status(&format!(
                                            "Compute: absent device kernel-sized slot {slot} has a \
                                             non-absent sink"
                                        ));
                                    }
                                    slot_kinds.push(RoutedSlotKind::Absent(0));
                                    continue;
                                };
                                match sink {
                                    NodeOutputSink::Ort(ort_index) => {
                                        match unsafe {
                                            allocate_output(
                                                api_ref,
                                                kernel_context,
                                                *ort_index,
                                                &output.shape,
                                                output.dtype,
                                                true,
                                            )
                                        } {
                                            Ok(output) => ort_outputs.push(output),
                                            Err(error) => {
                                                return fail_status(&format!(
                                                    "Compute: device kernel-sized output slot \
                                                     {slot} allocation failed: {error}"
                                                ));
                                            }
                                        }
                                        slot_kinds.push(RoutedSlotKind::Ort);
                                    }
                                    NodeOutputSink::Buffer(buffer_index) => {
                                        let mem_info = match intermediate_scratch {
                                            Some(mem_info) => mem_info,
                                            None => {
                                                return fail_status(
                                                    "Compute: device kernel-sized intermediate \
                                                     has no device scratch placement",
                                                );
                                            }
                                        };
                                        let bytes = match nxrt_ir::checked_expected_bytes(
                                            output.dtype,
                                            &output.shape,
                                        ) {
                                            Some(v) => v,
                                            None => {
                                                return fail_status(&format!(
                                                    "Compute: node {node_idx} dynamic output dtype {:?} shape {:?} has unrepresentable storage bytes; reduce output dimensions",
                                                    output.dtype, output.shape
                                                ));
                                            }
                                        };
                                        let strides = match contiguous_strides(&output.shape) {
                                            Ok(v) => v,
                                            Err(e) => {
                                                return fail_status(&format!(
                                                    "Compute: node {node_idx} dynamic output: {e}"
                                                ));
                                            }
                                        };
                                        let scratch = match unsafe {
                                            alloc_scratch(
                                                api_ref,
                                                kernel_context,
                                                mem_info,
                                                bytes.max(1),
                                            )
                                        } {
                                            Ok(scratch) => scratch.cast::<u8>(),
                                            Err(error) => {
                                                return fail_status(&format!(
                                                    "Compute: device kernel-sized intermediate \
                                                     allocation failed: {error}"
                                                ));
                                            }
                                        };
                                        let device = match unsafe {
                                            crate::kernel_ctx::device_from_memory_info(
                                                api_ref,
                                                mem_info,
                                                format_args!(
                                                    "node {node_idx} dynamic intermediate"
                                                ),
                                            )
                                        } {
                                            Ok(device) => device,
                                            Err(error) => return fail_status(&error),
                                        };
                                        new_bufs.push((
                                            *buffer_index,
                                            IntermediateBuf {
                                                byte_offset: 0,
                                                storage: IntermediateStorage::Scratch(scratch),
                                                shape: crate::dim_vec::DimVec::from_slice(
                                                    &output.shape,
                                                ),
                                                strides,
                                                dtype: output.dtype,
                                                device,
                                            },
                                        ));
                                        slot_kinds.push(RoutedSlotKind::Buffer);
                                    }
                                    NodeOutputSink::Absent => {
                                        return fail_status(&format!(
                                            "Compute: present device kernel-sized slot {slot} has \
                                             an absent sink"
                                        ));
                                    }
                                }
                            }

                            let mut ort_iter =
                                ort_outputs.iter_mut().map(|output| output.view_mut());
                            let mut buffer_iter = new_bufs.iter_mut();
                            let output_views: Result<Vec<TensorMut<'_>>, String> = slot_kinds
                                .iter()
                                .map(|kind| match kind {
                                    RoutedSlotKind::Ort => Ok(ort_iter.next().unwrap()),
                                    RoutedSlotKind::Buffer => {
                                        let (_, buffer) = buffer_iter.next().unwrap();
                                        buf_view_mut(buffer)
                                    }
                                    RoutedSlotKind::Absent(_) => Ok(absent_output_view()),
                                })
                                .collect();
                            let mut output_views = match output_views {
                                Ok(views) => views,
                                Err(error) => return fail_status(&format!("Compute: {error}")),
                            };
                            if let Err(error) = entry.kernel.materialize_kernel_sized_device(
                                &kernel_inputs,
                                &mut output_views,
                                nxrt_ep_api::resources::KernelExecutionContext::new(
                                    workspace.view(),
                                    None,
                                ),
                            ) {
                                return fail_status(&format!(
                                    "Compute: device kernel-sized materialization failed: {error}"
                                ));
                            }
                            kernel_probe.end();
                            crate::dispatch_probe::count(
                                crate::dispatch_probe::Event::NodeExecuted,
                            );
                            EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                            drop(kernel_inputs);
                            if let Err(error) = published_outputs.publish(sinks, &mut ort_outputs) {
                                return fail_status(&error);
                            }
                            for (buffer_index, buffer) in new_bufs.drain(..) {
                                if buffer_index >= intermediates.len() {
                                    return fail_status(&format!(
                                        "Compute: buffer index {buffer_index} out of range"
                                    ));
                                }
                                if let Some(stale) = intermediates[buffer_index].take() {
                                    host_pool.recycle_storage(stale.storage);
                                }
                                intermediates[buffer_index] = Some(buffer);
                            }
                            for &buffer_index in
                                &retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                            {
                                if let Some(dead) = intermediates[buffer_index].take() {
                                    host_pool.recycle_storage(dead.storage);
                                }
                            }
                            continue;
                        }

                        let plans = match exported.workspace_plan_cache(node_idx) {
                            Some(plans) => plans,
                            None => {
                                return fail_status(&format!(
                                    "Compute: node {node_idx}: missing workspace plan cache; compile all node workspace plans before execution"
                                ));
                            }
                        };
                        node_ort_operands.clear();
                        node_ort_operands.extend(sources.iter().filter_map(
                            |source| match source {
                                NodeInputSource::Ort(index) => Some(*index),
                                NodeInputSource::Buffer(_)
                                | NodeInputSource::OrtOutput(_)
                                | NodeInputSource::Weight(_)
                                | NodeInputSource::Absent => None,
                            },
                        ));
                        let workspace = match unsafe {
                            prepare_workspace(
                                api_ref,
                                kernel_context,
                                PlacementSources {
                                    ort_inputs: OrtOperands::Resolved(&node_ort_operands),
                                    subgraph_fallback: SubgraphFallback {
                                        staging: exported.device_staging.as_ref(),
                                        memo: &subgraph_fallback_memo,
                                    },
                                },
                                &*entry.kernel,
                                (plans, &mut workspace_lane, workspace_context),
                                (
                                    &kernel_inputs,
                                    &unresolved_workspace_outputs(
                                        &requested_outputs,
                                        &entry.output_dtypes,
                                    ),
                                    &[],
                                ),
                                format_args!(
                                    "Compute: node {node_idx} host-owned dynamic-output workspace"
                                ),
                            )
                        } {
                            Ok(workspace) => workspace,
                            Err(error) => return fail_status(&error),
                        };
                        let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                        let deferred = match run_kernel_sized(
                            exported,
                            &*entry.kernel,
                            &kernel_inputs,
                            &requested_outputs,
                            &entry.output_dtypes,
                            &format!("Compute: node {node_idx}"),
                            workspace.view(),
                        ) {
                            Ok(outputs) => outputs,
                            Err(error) => return fail_status(&error),
                        };
                        kernel_probe.end();

                        ort_outputs.clear();
                        new_bufs.clear();
                        for (out_slot, output) in deferred.into_iter().enumerate() {
                            let sink = match sinks.get(out_slot) {
                                Some(sink) => sink,
                                None => {
                                    return fail_status(&format!(
                                        "Compute: kernel-sized output slot {out_slot} has no sink"
                                    ));
                                }
                            };
                            let Some(output) = output else {
                                if !matches!(sink, NodeOutputSink::Absent) {
                                    return fail_status(&format!(
                                        "Compute: absent kernel-sized output slot {out_slot} has a \
                                         non-absent sink"
                                    ));
                                }
                                continue;
                            };
                            match sink {
                                NodeOutputSink::Ort(ort_idx) => {
                                    let mut ort_output = match unsafe {
                                        allocate_output(
                                            api_ref,
                                            kernel_context,
                                            *ort_idx,
                                            &output.shape,
                                            output.dtype,
                                            !exported.host_accessible,
                                        )
                                    } {
                                        Ok(output) => output,
                                        Err(error) => {
                                            return fail_status(&format!(
                                                "Compute: kernel-sized output slot {out_slot} \
                                                 allocation failed: {error}"
                                            ));
                                        }
                                    };
                                    if let Err(error) =
                                        materialize_kernel_sized(&mut ort_output, &output, out_slot)
                                    {
                                        return fail_status(&format!("Compute: {error}"));
                                    }
                                    ort_outputs.push(ort_output);
                                }
                                NodeOutputSink::Buffer(buf_idx) => {
                                    let strides = match contiguous_strides(&output.shape) {
                                        Ok(v) => v,
                                        Err(e) => {
                                            return fail_status(&format!(
                                                "Compute: node {node_idx} output: {e}"
                                            ));
                                        }
                                    };
                                    new_bufs.push((
                                        *buf_idx,
                                        IntermediateBuf {
                                            byte_offset: 0,
                                            storage: IntermediateStorage::returned(output.bytes),
                                            shape: crate::dim_vec::DimVec::from_slice(
                                                &output.shape,
                                            ),
                                            strides,
                                            dtype: output.dtype,
                                            device: DeviceId::cpu(),
                                        },
                                    ));
                                }
                                NodeOutputSink::Absent => {
                                    return fail_status(&format!(
                                        "Compute: present kernel-sized output slot {out_slot} has \
                                         an absent sink"
                                    ));
                                }
                            }
                        }

                        crate::dispatch_probe::count(crate::dispatch_probe::Event::NodeExecuted);
                        EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                        drop(kernel_inputs);
                        if let Err(error) = published_outputs.publish(sinks, &mut ort_outputs) {
                            return fail_status(&error);
                        }
                        for (buf_idx, buf) in new_bufs.drain(..) {
                            if buf_idx >= intermediates.len() {
                                return fail_status(&format!(
                                    "Compute: buffer index {buf_idx} out of range"
                                ));
                            }
                            if let Some(stale) = intermediates[buf_idx].take() {
                                host_pool.recycle_storage(stale.storage);
                            }
                            intermediates[buf_idx] = Some(buf);
                        }
                        for &buf_idx in
                            &retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                        {
                            if let Some(dead) = intermediates[buf_idx].take() {
                                host_pool.recycle_storage(dead.storage);
                            }
                        }
                        continue;
                    }

                    // Infer output shapes.
                    let shape_probe = crate::dispatch_probe::Phase::DispatchLookup.enter();
                    if let Err(e) = infer_entry_shapes(entry, &kernel_inputs, shapes) {
                        if device_recording.is_some() {
                            input_rejected = true;
                            return crate::status::invalid_arg_status(&format!(
                                "Compute: aggregate Device input geometry for entry {node_idx}: {e}"
                            ));
                        }
                        return fail_status(&format!("Compute: shape inference failed: {e}"));
                    }
                    let output_shapes = &*shapes;
                    shape_probe.end();

                    // A metadata-only view can take ownership of a contiguous
                    // intermediate when the input has no remaining readers.
                    if device_recording.is_none()
                        && let ([NodeOutputSink::Buffer(destination)], [output_shape], [dtype]) = (
                            sinks.as_slice(),
                            output_shapes.as_slice(),
                            entry.output_dtypes.as_slice(),
                        )
                        && let Some((port, offset)) =
                            entry.kernel.forwarded_input(&kernel_inputs, output_shape)
                        && let (Some(NodeInputSource::Buffer(source)), Some(input)) =
                            (sources.get(port), kernel_inputs.get(port))
                        && source != destination
                        && retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                            .contains(source)
                        && input.dtype == *dtype
                        && input.is_contiguous()
                        && offset.is_multiple_of(dtype.byte_size().max(1))
                        && input.checked_byte_size().is_some_and(|bytes| {
                            nxrt_ir::checked_expected_bytes(*dtype, output_shape)
                                .and_then(|extent| offset.checked_add(extent))
                                .is_some_and(|end| end <= bytes)
                        })
                    {
                        let strides = match contiguous_strides(output_shape) {
                            Ok(strides) => strides,
                            Err(error) => {
                                return fail_status(&format!(
                                    "Compute: cannot forward view at node {node_idx}: {error}"
                                ));
                            }
                        };
                        drop(kernel_inputs);
                        let Some(mut buffer) = intermediates[*source].take() else {
                            return fail_status(&format!(
                                "Compute: view at node {node_idx} has no source buffer {source}"
                            ));
                        };
                        let Some(origin) = buffer.byte_offset.checked_add(offset) else {
                            return fail_status(&format!(
                                "Compute: view offset at node {node_idx} overflows"
                            ));
                        };
                        buffer.byte_offset = origin;
                        buffer.shape = output_shape.clone();
                        buffer.strides = strides;
                        if let Some(stale) = intermediates[*destination].replace(buffer) {
                            host_pool.recycle_storage(stale.storage);
                        }
                        for &retired in
                            &retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                        {
                            if let Some(dead) = intermediates[retired].take() {
                                host_pool.recycle_storage(dead.storage);
                            }
                        }
                        continue;
                    }

                    // Execute — dispatch based on sinks.
                    // For outputs going to ORT we allocate via ORT API;
                    // for outputs going to intermediate buffers we allocate on heap;
                    // for absent slots we allocate a scratch buffer.
                    ort_outputs.clear();
                    buf_writes.clear();
                    absent_scratch.clear();
                    slot_kinds.clear();
                    slot_kinds.reserve(sinks.len());

                    // We need to know which output slot → which sink.
                    for (out_slot, shape) in output_shapes.iter().enumerate() {
                        if entry.absent_output_slots.contains(&out_slot) {
                            // Absent output slot — allocate scratch using the
                            // slot's own dtype. Fail closed if unknown.
                            let scratch_dtype = match entry.output_dtypes.get(out_slot).copied() {
                                Some(dt) if dt != DataType::Undefined && dt.byte_size() > 0 => dt,
                                _ => {
                                    return fail_status(&format!(
                                        "Compute: absent output slot {out_slot} has unknown dtype; \
                                     cannot allocate scratch buffer (fail closed)"
                                    ));
                                }
                            };
                            let bytes = match absent_output_scratch_bytes(shape, scratch_dtype) {
                                Ok(bytes) => bytes,
                                Err(reason) => {
                                    return fail_status(&format!(
                                        "Compute: node {node_idx} output slot {out_slot}: {reason}"
                                    ));
                                }
                            };
                            let buf = vec![0u8; bytes];
                            let idx = absent_scratch.len();
                            absent_scratch.push((out_slot, buf, scratch_dtype));
                            slot_kinds.push(RoutedSlotKind::Absent(idx));
                            continue;
                        }
                        let out_dtype = match entry.output_dtypes.get(out_slot).copied() {
                            Some(dt) => dt,
                            None => {
                                return fail_status(&format!(
                                    "Compute: output slot {out_slot} has no declared dtype \
                                 (output_dtypes vec is too short)"
                                ));
                            }
                        };
                        let sink = match sinks.get(out_slot) {
                            Some(s) => s,
                            None => {
                                return fail_status(&format!(
                                    "Compute: output slot {out_slot} has no sink"
                                ));
                            }
                        };
                        match sink {
                            NodeOutputSink::Ort(ort_idx) => {
                                match unsafe {
                                    allocate_output(
                                        api_ref,
                                        kernel_context,
                                        *ort_idx,
                                        shape,
                                        out_dtype,
                                        !exported.host_accessible
                                            || exported.device_staging.is_some(),
                                    )
                                } {
                                    Ok(out) => ort_outputs.push(out),
                                    Err(e) => return output_failure_status(e, &mut input_rejected),
                                }
                                slot_kinds.push(RoutedSlotKind::Ort);
                            }
                            NodeOutputSink::Buffer(buf_idx) => {
                                buf_writes.push((*buf_idx, out_slot, out_dtype));
                                slot_kinds.push(RoutedSlotKind::Buffer);
                            }
                            NodeOutputSink::Absent => {
                                // Should not reach here — absent slots are handled
                                // above via absent_output_slots. Defensive fallback:
                                // treat as absent scratch allocation.
                                return fail_status(&format!(
                                    "Compute: output slot {out_slot} has Absent sink \
                                 but was not in absent_output_slots"
                                ));
                            }
                        }
                    }

                    // Stage host-resident boundary inputs onto the device before
                    // this node launches (#982). Buffer/absent operands are skipped
                    // inside the helper (only ORT-bound inputs can be host
                    // boundaries); host-required control operands are excluded.
                    if let Some(staging) = exported.device_staging.as_ref() {
                        let ort_indices: Vec<Option<usize>> = sources
                            .iter()
                            .map(|src| match src {
                                NodeInputSource::Ort(i) => Some(*i),
                                NodeInputSource::Buffer(_)
                                | NodeInputSource::OrtOutput(_)
                                | NodeInputSource::Weight(_)
                                | NodeInputSource::Absent => None,
                            })
                            .collect();
                        let output_mem_infos: Vec<*const ort::OrtMemoryInfo> =
                            ort_outputs.iter().map(|o| o.mem_info).collect();
                        if let Err(e) = unsafe {
                            stage_host_boundary_inputs(
                                api_ref,
                                kernel_context,
                                staging,
                                &mut kernel_inputs,
                                &ort_indices,
                                host_operand_indices(&entry.shape_inference),
                                &output_mem_infos,
                                &format!("Compute: node {node_idx}"),
                            )
                        } {
                            return fail_status(&e);
                        }
                    }

                    // For buffer-sink outputs, allocate the IntermediateBuf and get a
                    // mutable pointer into it. Device EPs take ORT scratch memory so
                    // intermediates live where the kernels execute; host EPs take a
                    // plain host buffer, which is both correct and measurably faster
                    // than ORT's host scratch allocator (see `intermediate_scratch`).
                    // Redundant while `drain(..)` below is the only consumer, and
                    // kept so the invariant survives an early `continue` being
                    // added to this loop.
                    new_bufs.clear();
                    for &(buf_idx, out_slot, dtype) in &buf_writes {
                        let shape = &output_shapes[out_slot];
                        let byte_len = match nxrt_ir::checked_expected_bytes(dtype, shape) {
                            Some(v) => v,
                            None => {
                                return fail_status(&format!(
                                    "Compute: node {node_idx} output {out_slot} dtype {dtype:?} shape {shape:?} has unrepresentable storage bytes; reduce output dimensions"
                                ));
                            }
                        };
                        let strides = match contiguous_strides(shape) {
                            Ok(v) => v,
                            Err(e) => {
                                return fail_status(&format!(
                                    "Compute: node {node_idx} output {out_slot}: {e}"
                                ));
                            }
                        };
                        let (storage, device) = match intermediate_scratch {
                            Some(mem_info) => {
                                match unsafe {
                                    if let Some(replay) = &replay_scratch {
                                        replay.allocate(
                                            mem_info,
                                            if recurrent_ffn.is_some() {
                                                RecurrentFfnRouteV1::ordinary_slot(buf_idx)
                                            } else {
                                                buf_idx
                                            },
                                            dtype.to_onnx(),
                                            byte_len,
                                        )
                                    } else {
                                        alloc_scratch(api_ref, kernel_context, mem_info, byte_len)
                                    }
                                } {
                                    Ok(ptr) => {
                                        if replay_scratch.is_some() {
                                            replay_scratch_requests += 1;
                                        }
                                        let device = match unsafe {
                                            crate::kernel_ctx::device_from_memory_info(
                                                api_ref,
                                                mem_info,
                                                format_args!("node {node_idx} intermediate output"),
                                            )
                                        } {
                                            Ok(device) => device,
                                            Err(error) => return fail_status(&error),
                                        };
                                        (IntermediateStorage::Scratch(ptr.cast::<u8>()), device)
                                    }
                                    Err(e) => {
                                        return fail_status(&format!(
                                            "Compute: intermediate scratch alloc failed: {e}"
                                        ));
                                    }
                                }
                            }
                            None => (
                                IntermediateStorage::Host(host_pool.take_intermediate(byte_len)),
                                DeviceId::cpu(),
                            ),
                        };
                        new_bufs.push((
                            buf_idx,
                            IntermediateBuf {
                                byte_offset: 0,
                                storage,
                                // `shape` is borrowed from the reusable buffer,
                                // which the next node overwrites, so the buf
                                // owns a copy. Now an inline copy rather than
                                // an allocation, for a rank that fits.
                                shape: (*shape).clone(),
                                strides,
                                dtype,
                                device,
                            },
                        ));
                    }

                    // Collect all output views using the per-slot view map so
                    // positions stay aligned even when absent slots are present.
                    let absent_shapes: &[crate::dim_vec::DimVec<usize>] = output_shapes;
                    // One entry per *absent* slot, not per output slot. Only
                    // absent slots read these, and a node with an absent output is
                    // the exception, so building them for every output cost an
                    // allocation per output on every node that has none. Each entry
                    // is keyed by the same index that keys `absent_scratch`, where
                    // the slot it belongs to is recorded -- so this stays aligned by
                    // construction rather than by an invariant about emptiness.
                    let absent_strides_storage = match absent_slot_strides(
                        absent_scratch.iter().map(|(slot, _, _)| *slot),
                        absent_shapes,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            return fail_status(&format!("Compute: absent output strides: {e}"));
                        }
                    };
                    // Same stack storage as the single-node path's output views
                    // below, for the same reason and with the same seed. On the
                    // routed path it is paid once per *node* rather than once per
                    // `Run`, so a 100-node graph collected -- and freed -- a
                    // hundred short-lived vectors of views per `Run` for storage
                    // that never outlives the node that built it.
                    let mut inline_views;
                    let mut heap_views;
                    let all_output_views: &mut [TensorMut<'_>] = {
                        // Taken lazily. Collecting these into their own `Vec` and
                        // immediately draining it built a second vector of views per
                        // node, for every node of every `Run`, to hand each view
                        // straight to the map below. The single-node path stopped
                        // doing this; the routed path is where it is paid per node.
                        let mut ort_iter = ort_outputs.iter_mut().map(|o| o.view_mut());
                        let mut buf_iter = new_bufs.iter_mut();
                        let views =
                            slot_kinds
                                .iter()
                                .enumerate()
                                .map(|(slot_idx, kind)| match kind {
                                    RoutedSlotKind::Ort => Ok(ort_iter.next().unwrap()),
                                    RoutedSlotKind::Buffer => {
                                        let (_, buf) = buf_iter.next().unwrap();
                                        buf_view_mut(buf)
                                    }
                                    RoutedSlotKind::Absent(idx) => {
                                        let (_, scratch_buf, dtype) = &mut absent_scratch[*idx];
                                        let shape = &absent_shapes[slot_idx];
                                        let strides = &absent_strides_storage[*idx];
                                        Ok(TensorMut::new(
                                            DevicePtrMut(scratch_buf.as_mut_ptr().cast()),
                                            *dtype,
                                            shape.as_slice(),
                                            strides.as_slice(),
                                            DeviceId::cpu(),
                                        )
                                        .mark_absent())
                                    }
                                });
                        if slot_kinds.len() <= INLINE_OPERANDS {
                            inline_views = std::array::from_fn::<_, INLINE_OPERANDS, _>(|_| {
                                absent_output_view()
                            });
                            // `zip` stops at the shorter side, which is `views`
                            // here -- the seeded tail past `slot_kinds.len()` is
                            // left alone and never handed to the kernel.
                            for (dst, view) in inline_views.iter_mut().zip(views) {
                                *dst = match view {
                                    Ok(view) => view,
                                    Err(error) => return fail_status(&format!("Compute: {error}")),
                                };
                            }
                            &mut inline_views[..slot_kinds.len()]
                        } else {
                            // Unreachable for every op this EP can currently
                            // claim -- four is the widest any of them gets
                            // (`SkipLayerNormalization` and `AttentionStd` are
                            // the ones that reach it), and a node whose shapes
                            // cannot be inferred is declined before it ever
                            // reaches here. `Unique` is not a counter-example
                            // despite also having four: kernel-sized outputs
                            // take the branch above and never arrive. Kept
                            // because that is a fact about today's table rather
                            // than about this code, and because the alternative
                            // to a heap arm is a panic on the first op that adds
                            // a fifth output.
                            crate::dispatch_probe::count(
                                crate::dispatch_probe::Event::DispatchAlloc,
                            );
                            heap_views = match views.collect::<Result<Vec<_>, String>>() {
                                Ok(views) => views,
                                Err(error) => return fail_status(&format!("Compute: {error}")),
                            };
                            &mut heap_views[..]
                        }
                    };

                    let execution = if let Some(recording) = device_recording.as_deref_mut() {
                        let Some(kernel) = entry.kernel.device_recording() else {
                            return fail_status(
                                "Compute: aggregate recording encountered an uncertified entry; recompile the strict Device plan",
                            );
                        };
                        if recurrent_ffn.is_some() {
                            use RecurrentFfnBacking as Backing;
                            if sources.len() != kernel_inputs.len()
                                || sinks.len() != all_output_views.len()
                            {
                                return fail_status(
                                    "Compute: incomplete recurrent/FFN entry bindings",
                                );
                            }
                            for (source, view) in sources.iter().zip(kernel_inputs.iter()) {
                                let kind = match source {
                                    NodeInputSource::Ort(slot) => Backing::Input(*slot),
                                    NodeInputSource::Weight(slot) => Backing::Weight(*slot),
                                    NodeInputSource::Buffer(slot) => Backing::Routed(*slot),
                                    _ => {
                                        return fail_status(
                                            "Compute: unexpected recurrent/FFN input route",
                                        );
                                    }
                                };
                                if let Err(error) = bind_recurrent_ffn_range(
                                    &mut recurrent_ffn_ranges,
                                    kind,
                                    view.data_ptr::<c_void>().addr(),
                                    view.byte_size(),
                                ) {
                                    return fail_status(&error);
                                }
                            }
                            for (sink, view) in sinks.iter().zip(all_output_views.iter_mut()) {
                                let kind = match sink {
                                    NodeOutputSink::Ort(slot) => Backing::Output(*slot),
                                    NodeOutputSink::Buffer(slot) => Backing::Routed(*slot),
                                    _ => {
                                        return fail_status(
                                            "Compute: unexpected recurrent/FFN output route",
                                        );
                                    }
                                };
                                if let Err(error) = bind_recurrent_ffn_range(
                                    &mut recurrent_ffn_ranges,
                                    kind,
                                    view.data_ptr_mut::<c_void>().addr(),
                                    view.byte_size(),
                                ) {
                                    return fail_status(&error);
                                }
                            }
                        }
                        let _probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                        // SAFETY: Native certified this exact context. All routed
                        // buffers and the recording state survive its fence or quarantine.
                        let local_route = paired_route.or_else(|| {
                            recurrent_ffn
                                .filter(|_| node_idx == RecurrentFfnRouteV1::PAIRED_ENTRY)
                                .map(|p| p.paired)
                        });
                        if let Some(route) = local_route {
                            let loan_offset = if recurrent_ffn.is_some() {
                                RecurrentFfnRouteV1::LOAN_OFFSET
                            } else {
                                0
                            };
                            let (Some(loan), Some(binding), Some(mem_info)) =
                                (&replay_scratch, active_replay, intermediate_scratch)
                            else {
                                return fail_status(
                                    "Compute: paired recurrent workspace has no active exact Device loan; prepare the composed route",
                                );
                            };
                            let Some(&[1, rows, hidden]) =
                                kernel_inputs.first().map(|view| view.shape)
                            else {
                                return fail_status(
                                    "Compute: paired recurrent workspace needs the actual compiled activation rows",
                                );
                            };
                            let Some(shapes) =
                                route.workspace(rows).filter(|_| hidden == route.hidden)
                            else {
                                return fail_status(
                                    "Compute: paired recurrent workspace geometry differs from the compiled extent",
                                );
                            };
                            let mut strides = Vec::with_capacity(shapes.len());
                            let mut addresses = Vec::with_capacity(shapes.len());
                            for (slot, shape) in shapes.iter().enumerate() {
                                let Some(bytes) =
                                    nxrt_ir::checked_expected_bytes(DataType::Float32, shape)
                                else {
                                    return fail_status(
                                        "Compute: paired recurrent workspace byte count overflows",
                                    );
                                };
                                strides.push(match contiguous_strides(shape) {
                                    Ok(strides) => strides,
                                    Err(error) => return fail_status(&error),
                                });
                                match unsafe {
                                    loan.allocate(
                                        mem_info,
                                        slot + loan_offset,
                                        DataType::Float32.to_onnx(),
                                        bytes,
                                    )
                                } {
                                    Ok(pointer)
                                        if !pointer.is_null()
                                            && pointer.addr().is_multiple_of(
                                                PairedRecurrentRouteV1::ALIGNMENT,
                                            ) =>
                                    {
                                        if recurrent_ffn.is_some()
                                            && let Err(error) = bind_recurrent_ffn_range(
                                                &mut recurrent_ffn_ranges,
                                                RecurrentFfnBacking::Loan(slot),
                                                pointer.addr(),
                                                bytes,
                                            )
                                        {
                                            return fail_status(&error);
                                        }
                                        addresses.push(pointer);
                                        replay_scratch_requests += 1;
                                    }
                                    Ok(_) => {
                                        return fail_status(
                                            "Compute: paired recurrent workspace allocation violates its compiled alignment",
                                        );
                                    }
                                    Err(error) => return fail_status(&error),
                                }
                            }
                            let mut views = std::array::from_fn(|slot| PairedRecurrentLoan {
                                slot,
                                submission: binding,
                                tensor: TensorMut::new(
                                    DevicePtrMut(addresses[slot].cast()),
                                    DataType::Float32,
                                    &shapes[slot],
                                    &strides[slot],
                                    kernel_inputs[0].device,
                                ),
                            });
                            unsafe {
                                kernel.record_paired_recurrent(
                                    recording,
                                    binding,
                                    &kernel_inputs,
                                    all_output_views,
                                    &mut views,
                                )
                            }
                        } else {
                            unsafe { kernel.record(recording, &kernel_inputs, all_output_views) }
                        }
                    } else {
                        let plans = match exported.workspace_plan_cache(node_idx) {
                            Some(plans) => plans,
                            None => {
                                return fail_status(&format!(
                                    "Compute: node {node_idx}: no workspace plan cache for this node \
                                 (entries and workspace_plans have drifted)"
                                ));
                            }
                        };
                        // This node's own ORT-bound operands — not subgraph input 0.
                        // Resolved lazily inside `prepare_workspace`, so a node that
                        // needs no workspace never queries ORT for placement.
                        node_ort_operands.clear();
                        node_ort_operands.extend(sources.iter().filter_map(|src| match src {
                            NodeInputSource::Ort(i) => Some(*i),
                            NodeInputSource::Buffer(_)
                            | NodeInputSource::OrtOutput(_)
                            | NodeInputSource::Weight(_)
                            | NodeInputSource::Absent => None,
                        }));
                        let workspace = match unsafe {
                            prepare_workspace(
                                api_ref,
                                kernel_context,
                                PlacementSources {
                                    ort_inputs: OrtOperands::Resolved(&node_ort_operands),
                                    subgraph_fallback: SubgraphFallback {
                                        staging: exported.device_staging.as_ref(),
                                        memo: &subgraph_fallback_memo,
                                    },
                                },
                                &*entry.kernel,
                                (plans, &mut workspace_lane, workspace_context),
                                (
                                    &kernel_inputs,
                                    &workspace_outputs(all_output_views),
                                    all_output_views,
                                ),
                                format_args!("Compute: node {node_idx}"),
                            )
                        } {
                            Ok(w) => w,
                            Err(e) => return fail_status(&e),
                        };

                        let _probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                        entry.kernel.execute_in_context(
                            &kernel_inputs,
                            all_output_views,
                            nxrt_ep_api::resources::KernelExecutionContext::new(
                                workspace.view(),
                                None,
                            ),
                        )
                    };
                    if let Err(e) = execution {
                        return kernel_failure_status(e, &mut input_rejected);
                    }
                    crate::dispatch_probe::count(crate::dispatch_probe::Event::NodeExecuted);
                    EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);

                    drop(kernel_inputs);
                    if let Err(error) = published_outputs.publish(sinks, &mut ort_outputs) {
                        return fail_status(&error);
                    }

                    // Store new intermediate buffers.
                    for (buf_idx, buf) in new_bufs.drain(..) {
                        if buf_idx >= intermediates.len() {
                            return fail_status(&format!(
                                "Compute: buffer index {buf_idx} out of range"
                            ));
                        }
                        if let Some(stale) = intermediates[buf_idx].take() {
                            host_pool.recycle_storage(stale.storage);
                        }
                        intermediates[buf_idx] = Some(buf);
                    }

                    // Retire every buffer this node was the last reader of. Doing
                    // it here — rather than at the end of the subgraph — is what
                    // lets the next node's allocation land on storage that is
                    // still hot in cache.
                    for &buf_idx in
                        &retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                    {
                        if let Some(dead) = intermediates[buf_idx].take() {
                            host_pool.recycle_storage(dead.storage);
                        }
                    }
                }

                for slot in intermediates.drain(..).flatten() {
                    host_pool.recycle_storage(slot.storage);
                }
            } else if exported.entries.len() == 1 {
                // ── Fast path: single-kernel subgraph ─────────────────────────
                let entry = &exported.entries[0];
                // Reconstruct positional inputs with absent sentinels so the
                // kernel sees the correct arity and position.
                // Fail closed rather than indexing: a slot beyond ORT's input
                // count means the compile-time slot map and the runtime binding
                // disagree, and panicking across the C ABI inside `Compute` turns
                // that into an opaque "internal panic" instead of a diagnosable
                // session error.
                crate::dispatch_probe::count(crate::dispatch_probe::Event::NodeExecuted);
                let bind_probe = crate::dispatch_probe::Phase::TensorBind.enter();
                // Operand views for an ordinary node live on the stack. A
                // `Vec::with_capacity` here was one `malloc`/`free` pair per
                // `Run` -- pure fixed cost -- to hold a handful of `Copy`
                // views that never outlive this block. The `absent` seed is
                // what the unbound-slot arm used to push, so a slot with no
                // ORT input is already correct and the loop leaves it alone.
                let operand_count = entry.input_slots.len();
                let mut inline_inputs;
                let mut heap_inputs: Vec<TensorView<'_>> = Vec::new();
                let kernel_inputs: &mut [TensorView<'_>] = if operand_count <= INLINE_OPERANDS {
                    inline_inputs = [TensorView::absent(DataType::Undefined); INLINE_OPERANDS];
                    &mut inline_inputs[..operand_count]
                } else {
                    crate::dispatch_probe::count(crate::dispatch_probe::Event::DispatchAlloc);
                    heap_inputs = match wide_kernel_inputs.as_deref_mut() {
                        Some(reused) => reuse_empty_vec(std::mem::take(reused)),
                        None => Vec::new(),
                    };
                    heap_inputs.resize(operand_count, TensorView::absent(DataType::Undefined));
                    &mut heap_inputs[..]
                };
                for (position, (dst, slot)) in
                    kernel_inputs.iter_mut().zip(&entry.input_slots).enumerate()
                {
                    // A slot beyond ORT's input count means the compile-time
                    // slot map and the runtime binding disagree; fail closed
                    // rather than index.
                    if let Some(ort_idx) = slot {
                        match inputs.get(*ort_idx) {
                            Some(input) => *dst = input.view(),
                            None => {
                                return fail_status(&format!(
                                    "Compute: input slot {position} maps to ORT input \
                                 {ort_idx}, but ORT bound only {} input(s) to this \
                                 fused node",
                                    inputs.len()
                                ));
                            }
                        }
                    }
                }
                bind_probe.end();
                if matches!(&entry.shape_inference, ShapeInference::KernelSizedOutputs) {
                    let requested_outputs: Vec<bool> = (0..entry.num_outputs)
                        .map(|slot| !entry.absent_output_slots.contains(&slot))
                        .collect();
                    if entry.kernel.kernel_sized_output_policy()
                        == KernelSizedOutputPolicy::DeviceWorkspace
                    {
                        if let Some(staging) = exported.device_staging.as_ref()
                            && let Err(error) = unsafe {
                                stage_host_boundary_inputs(
                                    api_ref,
                                    kernel_context,
                                    staging,
                                    kernel_inputs,
                                    &entry.input_slots,
                                    &[],
                                    &[],
                                    "Compute: node 0 kernel-sized metadata",
                                )
                            }
                        {
                            return fail_status(&error);
                        }
                        let plans = match exported.workspace_plan_cache(0) {
                            Some(plans) => plans,
                            None => {
                                return fail_status(
                                    "Compute: node 0: no workspace plan cache for kernel-sized \
                                     device outputs",
                                );
                            }
                        };
                        let subgraph_fallback_memo = std::cell::Cell::new(None);
                        let workspace = match unsafe {
                            prepare_workspace(
                                api_ref,
                                kernel_context,
                                PlacementSources {
                                    ort_inputs: OrtOperands::Slots(&entry.input_slots),
                                    subgraph_fallback: SubgraphFallback {
                                        staging: exported.device_staging.as_ref(),
                                        memo: &subgraph_fallback_memo,
                                    },
                                },
                                &*entry.kernel,
                                (plans, &mut workspace_lane, workspace_context),
                                (
                                    kernel_inputs,
                                    &unresolved_workspace_outputs(
                                        &requested_outputs,
                                        &entry.output_dtypes,
                                    ),
                                    &[],
                                ),
                                "Compute: node 0 kernel-sized device workspace",
                            )
                        } {
                            Ok(workspace) => workspace,
                            Err(error) => return fail_status(&error),
                        };
                        let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                        let metadata = match run_device_kernel_sized(
                            &*entry.kernel,
                            kernel_inputs,
                            &requested_outputs,
                            &entry.output_dtypes,
                            workspace.view(),
                            "Compute: node 0",
                        ) {
                            Ok(outputs) => outputs,
                            Err(error) => return fail_status(&error),
                        };
                        owned_outputs.reserve(entry.num_outputs);
                        let mut ort_output_index = 0usize;
                        for (slot, output) in metadata.iter().enumerate() {
                            let Some(output) = output else {
                                continue;
                            };
                            match unsafe {
                                allocate_output(
                                    api_ref,
                                    kernel_context,
                                    ort_output_index,
                                    &output.shape,
                                    output.dtype,
                                    true,
                                )
                            } {
                                Ok(output) => owned_outputs.push(output),
                                Err(error) => {
                                    return fail_status(&format!(
                                        "Compute: device kernel-sized output slot {slot} \
                                         allocation failed: {error}"
                                    ));
                                }
                            }
                            ort_output_index += 1;
                        }
                        let mut ort_iter = owned_outputs.iter_mut().map(|output| output.view_mut());
                        let mut output_views: Vec<TensorMut<'_>> = metadata
                            .iter()
                            .map(|output| {
                                if output.is_some() {
                                    ort_iter.next().unwrap()
                                } else {
                                    absent_output_view()
                                }
                            })
                            .collect();
                        if let Err(error) = entry.kernel.materialize_kernel_sized_device(
                            kernel_inputs,
                            &mut output_views,
                            nxrt_ep_api::resources::KernelExecutionContext::new(
                                workspace.view(),
                                None,
                            ),
                        ) {
                            return fail_status(&format!(
                                "Compute: device kernel-sized materialization failed: {error}"
                            ));
                        }
                        kernel_probe.end();
                        EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                        return ok_status();
                    }

                    let plans = match exported.workspace_plan_cache(0) {
                        Some(plans) => plans,
                        None => {
                            return fail_status(
                                "Compute: node 0: missing workspace plan cache; compile the node workspace plan before execution",
                            );
                        }
                    };
                    let subgraph_fallback_memo = std::cell::Cell::new(None);
                    let workspace = match unsafe {
                        prepare_workspace(
                            api_ref,
                            kernel_context,
                            PlacementSources {
                                ort_inputs: OrtOperands::Slots(&entry.input_slots),
                                subgraph_fallback: SubgraphFallback {
                                    staging: exported.device_staging.as_ref(),
                                    memo: &subgraph_fallback_memo,
                                },
                            },
                            &*entry.kernel,
                            (plans, &mut workspace_lane, workspace_context),
                            (
                                kernel_inputs,
                                &unresolved_workspace_outputs(
                                    &requested_outputs,
                                    &entry.output_dtypes,
                                ),
                                &[],
                            ),
                            "Compute: node 0 host-owned dynamic-output workspace",
                        )
                    } {
                        Ok(workspace) => workspace,
                        Err(error) => return fail_status(&error),
                    };
                    let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                    let deferred = match run_kernel_sized(
                        exported,
                        &*entry.kernel,
                        kernel_inputs,
                        &requested_outputs,
                        &entry.output_dtypes,
                        "Compute: node 0",
                        workspace.view(),
                    ) {
                        Ok(outputs) => outputs,
                        Err(error) => return fail_status(&error),
                    };
                    kernel_probe.end();

                    owned_outputs.reserve(entry.num_outputs);
                    let mut ort_out_idx = 0usize;
                    for (slot, output) in deferred.into_iter().enumerate() {
                        let Some(output) = output else {
                            continue;
                        };
                        let mut ort_output = match unsafe {
                            allocate_output(
                                api_ref,
                                kernel_context,
                                ort_out_idx,
                                &output.shape,
                                output.dtype,
                                false,
                            )
                        } {
                            Ok(output) => output,
                            Err(error) => {
                                return fail_status(&format!(
                                    "Compute: kernel-sized output slot {slot} allocation failed: \
                                     {error}"
                                ));
                            }
                        };
                        if let Err(error) = materialize_kernel_sized(&mut ort_output, &output, slot)
                        {
                            return fail_status(&format!("Compute: {error}"));
                        }
                        owned_outputs.push(ort_output);
                        ort_out_idx += 1;
                    }
                    EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    return ok_status();
                }
                let lookup_probe = crate::dispatch_probe::Phase::DispatchLookup.enter();
                if let Err(e) = infer_entry_shapes(entry, kernel_inputs, shapes) {
                    return fail_status(&format!("Compute: shape inference failed: {e}"));
                }
                let output_shapes = &*shapes;
                lookup_probe.end();
                // Allocate outputs. Absent slots get a local scratch buffer so the
                // kernel sees the full output arity and can index by position,
                // while only present slots are allocated through ORT's kernel
                // context (sequential ORT indices).
                owned_outputs.reserve(entry.num_outputs);
                slot_map.reserve(entry.num_outputs);
                let mut absent_bufs: Vec<Vec<u8>> = Vec::new();
                // Also record the dtype for each absent slot so the TensorMut
                // matches the kernel's element size.
                let mut absent_dtypes: Vec<DataType> = Vec::new();
                let mut ort_out_idx: usize = 0;

                for (out_slot, shape) in output_shapes.iter().enumerate() {
                    if entry.absent_output_slots.contains(&out_slot) {
                        // Absent output slot — allocate scratch buffer using the
                        // slot's own ORT-declared dtype. Fail closed if unknown.
                        let scratch_dtype = match entry.output_dtypes.get(out_slot).copied() {
                            Some(dt) if dt != DataType::Undefined && dt.byte_size() > 0 => dt,
                            _ => {
                                return fail_status(&format!(
                                    "Compute: absent output slot {out_slot} has unknown dtype; \
                                 cannot allocate scratch buffer (fail closed)"
                                ));
                            }
                        };
                        let bytes = match absent_output_scratch_bytes(shape, scratch_dtype) {
                            Ok(bytes) => bytes,
                            Err(reason) => {
                                return fail_status(&format!(
                                    "Compute: output slot {out_slot}: {reason}"
                                ));
                            }
                        };
                        let buf = vec![0u8; bytes];
                        let idx = absent_bufs.len();
                        absent_bufs.push(buf);
                        absent_dtypes.push(scratch_dtype);
                        slot_map.push(SlotKind::Absent(idx));
                        continue;
                    }
                    let out_dtype = match entry.output_dtypes.get(out_slot).copied() {
                        Some(dt) => dt,
                        None => {
                            return fail_status(&format!(
                                "Compute: output slot {out_slot} has no declared dtype \
                             (output_dtypes vec is too short)"
                            ));
                        }
                    };
                    match unsafe {
                        allocate_output(
                            api_ref,
                            kernel_context,
                            ort_out_idx,
                            shape,
                            out_dtype,
                            !exported.host_accessible || exported.device_staging.is_some(),
                        )
                    } {
                        Ok(out) => {
                            owned_outputs.push(out);
                            slot_map.push(SlotKind::Ort);
                        }
                        Err(e) => return output_failure_status(e, &mut input_rejected),
                    }
                    ort_out_idx += 1;
                }
                // Stage host-resident boundary inputs onto the device before the
                // kernel launches (#982). No-op for a host EP (device_staging is
                // None) or when every operand already lives where it should.
                let ordered = exported.ordered_device_kernel(|| {
                    if kernel_inputs
                        .iter()
                        .any(|x| x.is_absent() || x.device.is_host_accessible())
                    {
                        return None;
                    }
                    // SAFETY: Query this live Compute context only. Ordinary ORT
                    // and hosts without a fenced submission keep synchronous execution.
                    unsafe {
                        nxrt_ep_api::abi::device_submission::certified_stream(
                            api_ref,
                            kernel_context,
                        )
                    }
                    .ok()
                });
                if ordered.is_none()
                    && let Some(staging) = exported.device_staging.as_ref()
                {
                    let output_mem_infos: Vec<*const ort::OrtMemoryInfo> =
                        owned_outputs.iter().map(|o| o.mem_info).collect();
                    if let Err(e) = unsafe {
                        stage_host_boundary_inputs(
                            api_ref,
                            kernel_context,
                            staging,
                            kernel_inputs,
                            &entry.input_slots,
                            host_operand_indices(&entry.shape_inference),
                            &output_mem_infos,
                            "Compute: node 0",
                        )
                    } {
                        return fail_status(&e);
                    }
                }
                // Build output views in node-output order so the kernel sees the
                // full arity including absent scratch slots.
                //
                // The stride storage below exists only to back the absent slots'
                // `TensorMut`s. `absent_slot_strides` builds one entry per *absent*
                // slot, so a node with no absent outputs -- every elementwise op,
                // which is most of what reaches this path -- allocates nothing here.
                let absent_shapes: &[crate::dim_vec::DimVec<usize>] = output_shapes;
                // See the routed path. `slot_map` pushes `Absent(idx)` with
                // increasing `idx`, so filtering it in slot order yields the strides
                // in absent-index order.
                let absent_strides_storage = match absent_slot_strides(
                    slot_map.iter().enumerate().filter_map(|(slot_idx, kind)| {
                        matches!(kind, SlotKind::Absent(_)).then_some(slot_idx)
                    }),
                    absent_shapes,
                ) {
                    Ok(v) => v,
                    Err(e) => return fail_status(&format!("Compute: absent output strides: {e}")),
                };
                // Views of the ORT outputs, in order, taken lazily: collecting them
                // into a `Vec` first and immediately draining it allocated a second
                // vector of views per call for nothing.
                let mut ort_view_iter = owned_outputs.iter_mut().map(|o| o.view_mut());
                // Same stack storage as the operand views above. `TensorMut` is
                // not `Copy` — it is a unique borrow — so the seed is built per
                // slot rather than copied, but it is the same null-backed absent
                // sentinel the `Absent` arm produces and it borrows only empty
                // `'static` slices, so it coerces to this block's lifetime.
                let mut inline_outputs;
                let mut heap_outputs: Vec<TensorMut<'_>> = Vec::new();
                let output_views: &mut [TensorMut<'_>] = if slot_map.len() <= INLINE_OPERANDS {
                    inline_outputs =
                        std::array::from_fn::<_, INLINE_OPERANDS, _>(|_| absent_output_view());
                    &mut inline_outputs[..slot_map.len()]
                } else {
                    crate::dispatch_probe::count(crate::dispatch_probe::Event::DispatchAlloc);
                    heap_outputs = match wide_output_views.as_deref_mut() {
                        Some(reused) => reuse_empty_vec(std::mem::take(reused)),
                        None => Vec::new(),
                    };
                    heap_outputs.resize_with(slot_map.len(), absent_output_view);
                    &mut heap_outputs[..]
                };
                for ((slot_idx, kind), dst) in
                    slot_map.iter().enumerate().zip(output_views.iter_mut())
                {
                    match kind {
                        SlotKind::Ort => {
                            *dst = ort_view_iter.next().unwrap();
                        }
                        SlotKind::Absent(idx) => {
                            let buf = &mut absent_bufs[*idx];
                            let shape = &absent_shapes[slot_idx];
                            let strides = &absent_strides_storage[*idx];
                            let scratch_dtype = absent_dtypes[*idx];
                            *dst = TensorMut::new(
                                DevicePtrMut(buf.as_mut_ptr().cast()),
                                scratch_dtype,
                                shape.as_slice(),
                                strides.as_slice(),
                                DeviceId::cpu(),
                            )
                            .mark_absent();
                        }
                    }
                }
                let workspace = if entry.kernel.uses_workspace() {
                    let plans = match exported.workspace_plan_cache(0) {
                        Some(plans) => plans,
                        None => {
                            return fail_status(
                                "Compute: node 0: no workspace plan cache for this node (entries and \
                         workspace_plans have drifted)",
                            );
                        }
                    };
                    // The single-node subgraph's operands are this node's operands, but
                    // only the present ones are ORT-bound. Placement is resolved lazily
                    // inside `prepare_workspace`, past the zero-byte and lifetime gates.
                    let subgraph_fallback_memo = std::cell::Cell::new(None);
                    let lookup2_probe = crate::dispatch_probe::Phase::DispatchLookup.enter();
                    let resolved = match unsafe {
                        prepare_workspace(
                            api_ref,
                            kernel_context,
                            PlacementSources {
                                ort_inputs: OrtOperands::Slots(&entry.input_slots),
                                subgraph_fallback: SubgraphFallback {
                                    staging: exported.device_staging.as_ref(),
                                    memo: &subgraph_fallback_memo,
                                },
                            },
                            &*entry.kernel,
                            (plans, &mut workspace_lane, workspace_context),
                            (
                                kernel_inputs,
                                &workspace_outputs(output_views),
                                output_views,
                            ),
                            "Compute: node 0",
                        )
                    } {
                        Ok(w) => w,
                        Err(e) => return fail_status(&e),
                    };
                    lookup2_probe.end();
                    Some(resolved)
                } else {
                    None
                };
                let mapped_slots = entry.kernel.mapped_input_slots();
                if !mapped_slots.is_empty()
                    && let Some(sources) = discovered_sources.or_else(|| unsafe {
                        nxrt_ep_api::abi::resources::ComputeInputSources::discover(
                            api_ref,
                            kernel_context,
                        )
                    })
                    && let Err(error) = attach_mapped_inputs(
                        sources,
                        mapped_slots,
                        |position| entry.input_slots.get(position).copied().flatten(),
                        &state_cache.constant_inputs,
                        &mut state_cache.mapped_sources,
                        kernel_inputs,
                    )
                {
                    return fail_status(&format!("Compute: {error}"));
                }
                let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                let exec_result = if let Some(kernel) =
                    ordered.filter(|_| output_views.iter().all(|y| !y.device.is_host_accessible()))
                {
                    // SAFETY: The live Native submission owns this direct kernel and
                    // all resident bindings through its fence or quarantine. There
                    // are no mappings, staged inputs, scratch or routed intermediates.
                    // Do not retry a failed enqueue, which may have submitted work.
                    unsafe { kernel.enqueue(kernel_inputs, output_views) }
                } else {
                    entry.kernel.execute_in_context(
                        kernel_inputs,
                        output_views,
                        nxrt_ep_api::resources::KernelExecutionContext::new(
                            workspace.as_ref().and_then(|w| w.view()),
                            None,
                        ),
                    )
                };
                if let Some(reused) = wide_output_views {
                    *reused = reuse_empty_vec(heap_outputs);
                }
                if let Some(reused) = wide_kernel_inputs {
                    *reused = reuse_empty_vec(heap_inputs);
                }
                if let Err(e) = exec_result {
                    return kernel_failure_status(e, &mut input_rejected);
                }
                kernel_probe.end();
                EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                // `output_views` borrows `owned_outputs`, so anything that
                // touches the outputs again has to follow its last use. That
                // used to need an explicit `drop` of the owning `Vec`. It no
                // longer does, and not because the storage moved to the stack
                // -- the spill arm is still a `Vec` that owns an allocation and
                // has a `Drop`. It is because `TensorMut` itself has no `Drop`,
                // so dropck never extends the borrow past the last use and NLL
                // ends it at the kernel call above.
            } else {
                return fail_status(
                    "Compute: multi-node subgraph requires SubgraphRouting — \
                 call ExportedComputeInfo::set_routing before registering",
                );
            }

            // Every `TensorView` borrowing the scratch is out of scope by here.
            // Returning it is the guard's business, not this function's.
            ok_status()
        });
        if let Err(error) = workspace_lane.finish() {
            input_rejected = false;
            if status.is_null() {
                return fail_status(&error);
            }
            // Preserve the original execution failure while reporting return
            // failure too. Real ORT supplies both status callbacks.
            if let (Some(message), Some(release)) = (api_ref.GetErrorMessage, api_ref.ReleaseStatus)
            {
                crate::dispatch_probe::ort_call();
                let original =
                    unsafe { std::ffi::CStr::from_ptr(message(status)) }.to_string_lossy();
                let combined = fail_status(&format!("{original}; {error}"));
                crate::dispatch_probe::ort_call();
                unsafe { release(status) };
                return combined;
            }
            eprintln!("nxrt ep plugin: {error}; original Compute status is preserved");
        }
        if !status.is_null() && !input_rejected {
            workspace_lane.retire("a previous Compute reported an execution, upload or validation error; inspect the original ORT diagnostic");
        }
        if status.is_null()
            && let Some(recording) = device_recording.as_deref_mut()
        {
            let expected_scratch = if recurrent_ffn.is_some() {
                Some(PairedRecurrentRouteV1::RANGES + RecurrentFfnRouteV1::ROUTED)
            } else if paired_route.is_some() {
                Some(PairedRecurrentRouteV1::RANGES)
            } else {
                exported.replay_scratch_count()
            };
            if replay_scratch.is_some() && expected_scratch != Some(replay_scratch_requests) {
                return fail_status(
                    "Compute: retained recording did not acquire the complete compiled scratch route; do not enqueue the incomplete graph",
                );
            }
            // SAFETY: The complete plan recorded without submission. Native
            // flushes this certified stream before returning outputs or releasing
            // State and bindings; it quarantines them on unknown completion.
            if let Err(error) = unsafe { recording.enqueue() } {
                return fail_status(&format!("Compute: aggregate Device submission: {error}"));
            }
        }
        status
    }));
    result.unwrap_or_else(|_| fail_status("Compute: internal panic"))
}
