use super::*;

/// Compile: for each claimed subgraph, create kernels and wrap them as
/// `OrtNodeComputeInfo` callbacks.
pub(super) unsafe extern "C" fn ep_compile(
    ep: *mut ort::OrtEp,
    graphs: *mut *const ort::OrtGraph,
    _fused_nodes: *mut *const ort::OrtNode,
    count: usize,
    out_infos: *mut *mut ort::OrtNodeComputeInfo,
    _out_ep_context_nodes: *mut *mut ort::OrtNode,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        ep_compile_inner(ep, graphs, count, out_infos)
    }));
    result.unwrap_or_else(|_| fail_status("Compile: internal panic"))
}

pub(super) fn ep_compile_inner(
    ep: *mut ort::OrtEp,
    graphs: *mut *const ort::OrtGraph,
    count: usize,
    out_infos: *mut *mut ort::OrtNodeComputeInfo,
) -> *mut ort::OrtStatus {
    if ep.is_null() || out_infos.is_null() || count == 0 {
        return invalid_arg_status("Compile: null argument or zero count");
    }
    // Null-check graphs pointer (H2: would segfault otherwise).
    if graphs.is_null() {
        return invalid_arg_status("Compile: graphs pointer is null");
    }

    let exported = unsafe { &*(ep.cast::<ExportedEp>()) };
    if exported.device_region_proposals_only {
        return fail_status(
            "Compile: this EP is for Device source proposals only; confirm and compile a selected region on an ordinary strict Device registration",
        );
    }

    // Capture the device staging context once (#982). `Some` only for a device
    // EP: it lets each subgraph's `Compute` upload host-resident boundary inputs
    // into device scratch on an interspersed CPU→device partition. A CPU EP
    // returns `None` and its subgraphs run with inputs verbatim, unchanged.
    let device_staging: Option<(
        Arc<dyn nxrt_ep_api::HostToDeviceCopier>,
        String,
        ort::OrtMemoryInfoDeviceType,
        u32,
    )> = exported.ep.with(|ep| {
        ep.host_to_device_copier().map(|copier| {
            let mem_dev_type = match ep.device_type() {
                DeviceType::Cpu => ort::OrtMemoryInfoDeviceType_CPU,
                DeviceType::Qnn => ort::OrtMemoryInfoDeviceType_NPU,
                _ => ort::OrtMemoryInfoDeviceType_GPU,
            };
            (
                copier,
                ep.name().to_string(),
                mem_dev_type,
                ep.memory_vendor_id(),
            )
        })
    });

    // Any early return (including a late upload error) drops every
    // provisional report from this Compile call.
    #[cfg(feature = "fusion-ablation")]
    let stage = exported.device_fusion.as_ref().map(|(_, p)| p.staged());
    for i in 0..count {
        let graph_ptr = unsafe { *graphs.add(i) };
        if graph_ptr.is_null() {
            // Write a null info for this slot and continue.
            unsafe { *out_infos.add(i) = ptr::null_mut() };
            continue;
        }

        let reader = match unsafe {
            if exported.device_initializer_ownership
                != crate::factory::DeviceInitializerOwnership::None
            {
                OutboundGraphReader::from_ort_graph_without_initializer_payloads(graph_ptr)
            } else {
                OutboundGraphReader::from_ort_graph(graph_ptr)
            }
        } {
            Ok(r) => r,
            Err(msg) => {
                // NEW-2 fix: free already-written out_infos[0..i] and null them
                // so that a subsequent ReleaseNodeComputeInfos (if ORT calls it)
                // is a safe no-op. This is safe under both "ORT frees on failure"
                // (all slots are null → no double-free) and "ORT does not free"
                // (we freed → no leak). Header lines 2179/2203–2207 do not
                // specify the failure-path contract.
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!("Compile: failed to read subgraph {i}: {msg}"));
            }
        };

        let source = reader.to_ir_graph();
        let owned_initializers = if exported.device_initializer_ownership
            != crate::factory::DeviceInitializerOwnership::None
            && !reader.constant_initializer_names().is_empty()
        {
            let Some(initializers) = reader
                .ownable_partition_initializers()
                .filter(|_| count == 1 || exported.staged_device_partitions)
            else {
                cleanup_partial_infos(out_infos, i);
                return fail_status(
                    "Compile: Device initializer ownership requires a closed partition without nested graphs and with immutable numeric host initializers; use a compatible Device profile for mixed graphs",
                );
            };
            initializers
        } else {
            Vec::new()
        };
        let owns_initializers = !owned_initializers.is_empty();
        let owned_axes = if owns_initializers
            && !exported.host_accessible
            && !exported.staged_device_partitions
        {
            match unsafe { reader.owned_shape_operand_metadata(graph_ptr, &owned_initializers) } {
                Ok(metadata) => Some(metadata),
                Err(error) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!(
                        "Compile: subgraph {i} owned shape operands: {error}"
                    ));
                }
            }
        } else {
            None
        };
        let shape_metadata = owned_axes
            .as_ref()
            .unwrap_or_else(|| reader.initializer_metadata());
        let mut lowered_region = if owns_initializers {
            None
        } else {
            match exported.lower_device_region(source, &[]) {
                Ok(candidate) => candidate,
                Err(reason) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!("Compile: subgraph {i} Device region: {reason}"));
                }
            }
        };
        // Keep ORT schema admission identical to the ordinary compilation path.
        let partition_allowed = source.nodes().values().all(|node| {
            !excludes_schema_revision(exported.operator_exclusions, node)
                && exceeded_ort_schema_max(node, source.effective_opset(node).unwrap_or(0))
                    .is_none()
        });
        if partition_allowed && !owns_initializers && lowered_region.is_none() {
            let prepared = exported.ep.with(|ep| {
                let graph = crate::initializer_metadata::seed_metadata(
                    source,
                    reader.initializer_metadata(),
                );
                let enabled =
                    exported.host_accessible && ep.borrow_partition_initializers(graph.as_ref());
                // SAFETY: graph_ptr remains live throughout this Compile call.
                unsafe {
                    reader.with_partition_weights(
                        crate::status::host_api(),
                        graph_ptr,
                        enabled,
                        |weights| ep.compile_claimed_partition(graph.as_ref(), weights),
                    )
                }
                .map_err(nxrt_ep_api::EpError::KernelFailed)?
            });
            match prepared {
                Ok(Some(mut kernel)) => {
                    let output_shapes = source
                        .outputs()
                        .iter()
                        .map(|id| {
                            source
                                .value(*id)
                                .tensor_shape()
                                .and_then(|shape| nxrt_ir::as_static_shape(shape))
                        })
                        .collect::<Option<Vec<_>>>();
                    let constant_input_slots: Vec<bool> = source
                        .inputs()
                        .iter()
                        .map(|&id| {
                            source.value(id).name.as_deref().is_some_and(|name| {
                                reader.constant_initializer_names().contains(name)
                            })
                        })
                        .collect();
                    // Whole-partition kernels have the same immutable input contract
                    // as individual kernels, in original graph boundary order.
                    kernel.set_constant_inputs(&constant_input_slots);
                    let mut info =
                        exported.wrap_compiled_kernels(vec![crate::compute::CompiledKernelEntry {
                            kernel,
                            num_inputs: source.inputs().len(),
                            num_outputs: source.outputs().len(),
                            output_dtypes: source
                                .outputs()
                                .iter()
                                .map(|id| source.value(*id).dtype())
                                .collect(),
                            absent_output_slots: Default::default(),
                            shape_inference: output_shapes.map_or(
                                crate::compute::ShapeInference::PartitionMetadata,
                                crate::compute::ShapeInference::StaticOutputs,
                            ),
                            input_slots: (0..source.inputs().len()).map(Some).collect(),
                        }]);
                    info.set_constant_input_slots(constant_input_slots);
                    if let Some((ref copier, ref alloc_name, mem_dev_type, vendor_id)) =
                        device_staging
                    {
                        info.set_device_staging(
                            Arc::clone(copier),
                            alloc_name,
                            mem_dev_type,
                            vendor_id,
                        );
                    }
                    COMPILED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    COMPILED_GRAPH_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    // SAFETY: the caller owns one writable output slot per partition.
                    unsafe {
                        *out_infos.add(i) =
                            Box::into_raw(Box::new(info)).cast::<ort::OrtNodeComputeInfo>()
                    };
                    continue;
                }
                Ok(None) => {}
                Err(error) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!("Compile: claimed partition {i}: {error}"));
                }
            }
        }

        let device_rewrite = if owns_initializers {
            match unsafe {
                plan_device_initializer_rewrite(
                    exported,
                    &reader,
                    graph_ptr,
                    &owned_initializers,
                    shape_metadata,
                    #[cfg(feature = "fusion-ablation")]
                    stage.as_ref(),
                )
            } {
                Ok(rewrite) => rewrite,
                Err(reason) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!(
                        "Compile: subgraph {i} Device initializer rewrite: {reason}"
                    ));
                }
            }
        } else {
            None
        };
        let mut lowering_source = std::borrow::Cow::Borrowed(source);
        if owns_initializers && device_rewrite.is_none() {
            lowering_source = exported.device_lowering_source(source, owned_axes.as_ref());
            lowered_region = match exported
                .lower_device_region(&lowering_source, &owned_initializers)
            {
                Ok(candidate) => candidate,
                Err(reason) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!("Compile: subgraph {i} Device region: {reason}"));
                }
            };
        }
        let binds_private_device_literals = lowered_region.is_some();
        #[cfg(feature = "fusion-ablation")]
        if let (Some(stage), Some(rewrite)) = (&stage, &device_rewrite) {
            rewrite.stage_changes(stage);
        }
        let (device_rewrite_graph, device_graph_kernels, packed_bindings) = device_rewrite
            .map(|rewrite| {
                (
                    Some(rewrite.graph),
                    rewrite.graph_kernels,
                    rewrite.packed_bindings,
                )
            })
            .unwrap_or_default();
        let optimized = if let Some(region) = lowered_region {
            Ok(std::borrow::Cow::Owned(region))
        } else if owns_initializers {
            Ok(device_rewrite_graph
                .map_or(std::borrow::Cow::Borrowed(source), std::borrow::Cow::Owned))
        } else {
            exported.ep.with(|ep| {
                let prepare = if exported.host_accessible {
                    crate::compile_optimizer::prepare_host_region
                } else {
                    crate::compile_optimizer::optimize
                };
                prepare(
                    source,
                    reader.initializer_metadata(),
                    ep,
                    &exported.registry_entries,
                    exported.operator_exclusions,
                )
            })
        };
        let optimized = match optimized {
            Ok(graph) => graph,
            Err(reason) => {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i} EP optimization failed: {reason}"
                ));
            }
        };
        let ir_graph = optimized.as_ref();
        let weight_plan = match if binds_private_device_literals {
            crate::weights::WeightPlan::for_device_region(
                &lowering_source,
                ir_graph,
                &owned_initializers,
            )
            .map(Some)
        } else if owns_initializers {
            Ok(None)
        } else {
            crate::weights::WeightPlan::new(source, ir_graph).map(Some)
        } {
            Ok(plan) => plan,
            Err(reason) => {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i} fusion weight plan: {reason}"
                ));
            }
        };
        let cache = match nxrt_ir::GraphViewCache::build(ir_graph) {
            Ok(c) => c,
            Err(e) => {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: failed to build graph cache for subgraph {i}: {e}"
                ));
            }
        };
        let view = nxrt_ir::GraphView::new(ir_graph, &cache);

        if let Some(node) = view
            .nodes()
            .map(|index| view.node(index))
            .find(|node| excludes_schema_revision(exported.operator_exclusions, node))
        {
            cleanup_partial_infos(out_infos, i);
            return fail_status(&format!(
                "Compile: the ORT plugin cannot run {}::{} node '{}' at schema revision {:?}; use standalone nxrt or a plugin supporting that revision",
                nxrt_ir::normalize_domain(node.domain()),
                node.op_type,
                node.name,
                node.version,
            ));
        }

        let graph_claims = if owns_initializers {
            None
        } else {
            match exported
                .ep
                .with(|ep| nxrt_ep_api::GraphKernelClaims::query(ep, ir_graph))
            {
                Ok(claims) => Some(claims),
                Err(error) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!(
                        "Compile: graph claim validation failed for subgraph {i}: {error}"
                    ));
                }
            }
        };
        let captures = ir_graph.captured_inputs_by_node();
        // Collect kernels for all nodes in the subgraph.
        let mut entries: Vec<crate::compute::CompiledKernelEntry> = Vec::new();
        let mut zero_operands = Vec::new();
        let mut shape_operands = Vec::new();
        for node_idx in view.nodes() {
            let node = view.node(node_idx);
            if !plugin_bitshift_is_admissible(node, ir_graph, &exported.registry_entries) {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: node '{}' (BitShift) does not match the ORT plugin's unsigned integer \
                     dtype contract; use unsigned inputs and output, or run signed BitShift in standalone nxrt",
                    node.name
                ));
            }
            let graph_kernel = device_graph_kernels.contains(&node.id())
                || graph_claims
                    .as_ref()
                    .is_some_and(|claims| claims.contains(node.id()));
            let kernel_inputs = if graph_kernel {
                node.inputs_with_captures(captures.get(&node.id()).into_iter().flatten().copied())
            } else {
                node.inputs().to_vec()
            };

            // Preserve rank: map each dim to Option<usize> so symbolic dims
            // become None rather than being dropped (which would destroy rank).
            let shapes_opt: Vec<Vec<Option<usize>>> = kernel_inputs
                .iter()
                .map(|input| {
                    input
                        .map(|v| {
                            ir_graph
                                .value(v)
                                .shape()
                                .iter()
                                .map(|d| d.as_static())
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect();

            // INVARIANT: The `get_kernel` trait takes `&[Vec<usize>]` — it cannot
            // express "unknown dimension" at the type level. We use the sentinel
            // value `DIM_UNKNOWN` (0) to represent symbolic/dynamic dims.
            //
            // This is safe because:
            //   (a) Valid static dims for non-empty tensors are always ≥ 1.
            //   (b) Kernels receive actual runtime shapes from OrtKernelContext
            //       and MUST NOT pre-allocate buffers based on compile-time shapes.
            //   (c) The `shapes_opt` vector (with full `Option<usize>` fidelity)
            //       is passed separately to `ShapeInference::for_node` below.
            //
            // If the trait is ever extended to accept optional dims, remove this.
            const DIM_UNKNOWN: usize = 0;
            let shapes: Vec<Vec<usize>> = shapes_opt
                .iter()
                .map(|s| s.iter().map(|d| d.unwrap_or(DIM_UNKNOWN)).collect())
                .collect();

            let opset = ir_graph.effective_opset(node).unwrap_or(0);

            if exported.inventories_node_run_state
                && let Some(Err(reason)) =
                    verified_owned_packed_call(node, ir_graph, &owned_initializers)
            {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: packed call '{}' rejected: {reason}; use its canonical two-input function and an immutable packed initializer",
                    node.name
                ));
            }

            if let Some(max) = exceeded_ort_schema_max(node, opset) {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i}, node #{}: {}-{opset} is available only in standalone nxrt; use standalone nxrt or a model using a schema through opset {max}",
                    node.id().0,
                    node.op_type
                ));
            }

            if node
                .runtime_artifact::<nxrt_ep_api::shape_operands::ImmutableI64Operand>()
                .is_some_and(|proof| !proof.still_bound_in(ir_graph, node))
            {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i}, node #{} ('{}'): immutable shape operand changed after lowering; recompute the proof for this initializer binding",
                    node.id().0,
                    node.op_type,
                ));
            }
            let compiled = exported.ep.with(|ep| {
                if graph_kernel {
                    if ep.executor_kernel_scope(node) == nxrt_ep_api::executor_artifacts::ExecutorKernelScope::Required {
                        return Err(nxrt_ep_api::EpError::KernelFailed(format!("graph node #{} requires a native executor namespace; it cannot compile in an unscoped ORT callback", node.id().0)));
                    }
                    ep.get_graph_kernel(nxrt_ep_api::GraphKernelRequest { initializer_resolver: None, execution_resources: None,
                        scope: nxrt_ep_api::GraphKernelScope::Unscoped,
                        graph: ir_graph, node, inputs: &kernel_inputs,
                    }, &shapes, opset)
                } else { ep.get_kernel(node, &shapes, opset) }
            });
            match compiled {
                Ok(mut kernel) => {
                    if let Some(slot) = kernel
                        .device_recording()
                        .and_then(|recording| recording.owned_i64_zero_input())
                    {
                        if !owns_initializers || !device_graph_kernels.contains(&node.id()) {
                            cleanup_partial_infos(out_infos, i);
                            return fail_status(
                                "Compile: an owned recording scalar requires a rewritten strict Device partition; use the matching native recorder",
                            );
                        }
                        match OwnedZeroOperand::new(
                            entries.len(),
                            slot,
                            &kernel_inputs,
                            &owned_initializers,
                        ) {
                            Ok(operand) => zero_operands.push(operand),
                            Err(reason) => {
                                cleanup_partial_infos(out_infos, i);
                                return fail_status(&format!("Compile: subgraph {i}: {reason}"));
                            }
                        }
                    }
                    if let Some(recording) = kernel.device_recording() {
                        let requested = recording.owned_i64_shape_inputs();
                        if !requested.is_empty() {
                            if !owns_initializers || !device_graph_kernels.contains(&node.id()) {
                                cleanup_partial_infos(out_infos, i);
                                return fail_status(
                                    "Compile: shape recording operands require a rewritten strict Device partition; use the matching native recorder",
                                );
                            }
                            match OwnedShapeOperand::collect(
                                entries.len(),
                                requested,
                                &kernel_inputs,
                                &owned_initializers,
                            ) {
                                Ok(operands) => shape_operands.extend(operands),
                                Err(reason) => {
                                    cleanup_partial_infos(out_infos, i);
                                    return fail_status(&format!(
                                        "Compile: subgraph {i}: {reason}"
                                    ));
                                }
                            }
                        }
                    }
                    // Tell the kernel which of its inputs are session-lifetime
                    // constants. Without this every kernel sees all inputs as
                    // runtime tensors and re-does its one-time weight work on
                    // every `Run`: `MatMulNBits` repacks (or, worse, declines
                    // the MLAS SQNBit path, which is gated on the same flag)
                    // and `QLinearMatMul` re-packs B, turning a load-time cost
                    // into a per-token cost.
                    let constant_inputs = constant_input_flags(
                        ir_graph,
                        &kernel_inputs,
                        reader.constant_initializer_names(),
                    );
                    let constant_inputs = constant_inputs
                        .into_iter()
                        .zip(&kernel_inputs)
                        .map(|(constant, input)| {
                            constant
                                || input.is_some_and(|value| {
                                    weight_plan
                                        .as_ref()
                                        .is_some_and(|plan| plan.slots.contains_key(&value))
                                })
                        })
                        .collect::<Vec<_>>();
                    CONSTANT_WEIGHT_INPUTS.fetch_add(
                        constant_inputs.iter().filter(|c| **c).count(),
                        Ordering::Relaxed,
                    );
                    kernel.set_constant_inputs(&constant_inputs);
                    let num_inputs = kernel_inputs.len();
                    let num_outputs = view.node_outputs(node_idx).len();

                    // Prefer ORT's declared output dtype. ORT omits type metadata
                    // for some absent optional slots, so only those slots fall
                    // back to the shared schema/type-inference registry.
                    let node_output_vals = view.node_outputs(node_idx);
                    let require_known_absent_output_dtype = !kernel.has_kernel_sized_outputs();
                    let needs_inferred_output_dtype = require_known_absent_output_dtype
                        && node.outputs().iter().enumerate().any(|(slot, output)| {
                            output.is_none()
                                && reader
                                    .absent_output_dtype(node, slot)
                                    .is_none_or(|dtype| dtype == DataType::Undefined)
                        });
                    let inferred_output_dtypes = if needs_inferred_output_dtype {
                        match crate::shared_shapes::infer_node_output_dtypes(ir_graph, node) {
                            Ok(dtypes) => Some(dtypes),
                            Err(error) => {
                                cleanup_partial_infos(out_infos, i);
                                return fail_status(&format!(
                                    "Compile: failed to infer absent output types for {} node '{}': {error}",
                                    node.op_type, node.name
                                ));
                            }
                        }
                    } else {
                        None
                    };
                    let output_dtypes = match compiled_output_dtypes(
                        node,
                        ir_graph,
                        require_known_absent_output_dtype,
                        |slot| {
                            resolve_absent_output_dtype(
                                slot,
                                reader.absent_output_dtype(node, slot),
                                inferred_output_dtypes.as_deref(),
                            )
                        },
                    ) {
                        Ok(dtypes) => dtypes,
                        Err(reason) => {
                            cleanup_partial_infos(out_infos, i);
                            return fail_status(&format!("Compile: {reason}"));
                        }
                    };
                    let absent_output_slots: std::collections::HashSet<usize> = node_output_vals
                        .iter()
                        .enumerate()
                        .filter(|(_, slot)| slot.is_none())
                        .map(|(slot, _)| slot)
                        .collect();

                    // Determine shape inference strategy using full node
                    // attributes (wired to Deckard's 22 rules).
                    let shape_inference = if graph_kernel {
                        if kernel.has_kernel_sized_outputs() {
                            crate::compute::ShapeInference::KernelSizedOutputs
                        } else {
                            let static_shapes = node
                                .outputs()
                                .iter()
                                .map(|slot| {
                                    slot.map_or(Some(Vec::new()), |value| {
                                        ir_graph
                                            .value(value)
                                            .tensor_shape()
                                            .and_then(|shape| nxrt_ir::as_static_shape(shape))
                                    })
                                })
                                .collect::<Option<Vec<_>>>();
                            if let Some(static_shapes) = static_shapes {
                                crate::compute::ShapeInference::StaticOutputs(static_shapes)
                            } else if kernel.supports_metadata_output_shapes() {
                                let declared_outputs = node
                                    .outputs()
                                    .iter()
                                    .map(|slot| {
                                        slot.and_then(|value| {
                                            ir_graph.value(value).tensor_shape().cloned()
                                        })
                                    })
                                    .collect();
                                crate::compute::ShapeInference::GraphMetadata { declared_outputs }
                            } else {
                                cleanup_partial_infos(out_infos, i);
                                return fail_status(&format!(
                                    "Compile: graph node #{} ('{}') has unresolved output shapes; its kernel must implement kernel-sized outputs or metadata-only output shape resolution",
                                    node.id().0,
                                    node.op_type
                                ));
                            }
                        }
                    } else {
                        crate::compute::ShapeInference::for_graph_node(
                            node,
                            ir_graph,
                            Some(shape_metadata),
                            &shapes_opt,
                            num_outputs,
                        )
                    };
                    if exported.device_initializer_ownership
                        != crate::factory::DeviceInitializerOwnership::None
                        && !exported.host_accessible
                        && !exported.staged_device_partitions
                        && invalid_device_unsqueeze(node, ir_graph, &shape_inference)
                    {
                        cleanup_partial_infos(out_infos, i);
                        return fail_status(&format!(
                            "Compile: subgraph {i} Unsqueeze node '{}' needs valid immutable owned axes for Device shape planning; bind a fixed Int64 axes initializer",
                            node.name,
                        ));
                    }
                    if matches!(
                        &shape_inference,
                        crate::compute::ShapeInference::KernelSizedOutputs
                    ) && !kernel.has_kernel_sized_outputs()
                    {
                        cleanup_partial_infos(out_infos, i);
                        return fail_status(&format!(
                            "Compile: node '{}' ({}) requires kernel-sized outputs, but its \
                             selected kernel did not opt into that contract",
                            node.name, node.op_type
                        ));
                    }

                    entries.push(crate::compute::CompiledKernelEntry {
                        kernel,
                        num_inputs,
                        num_outputs,
                        output_dtypes,
                        absent_output_slots,
                        shape_inference,
                        // Resolved from the authoritative boundary routing below.
                        input_slots: Vec::new(),
                    });
                    COMPILED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    if graph_kernel {
                        COMPILED_GRAPH_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Err(e) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!(
                        "Compile: get_kernel failed for node '{}' ({}): {e}",
                        node.name.as_str(),
                        node.op_type
                    ));
                }
            }
        }

        if entries.is_empty() {
            unsafe { *out_infos.add(i) = ptr::null_mut() };
            continue;
        }

        let mut info = exported.wrap_compiled_kernels(entries);

        // Resolve every partition from the same authoritative ORT boundary.
        // A single kernel can keep its fast path when only its inputs are
        // permuted/repeated; reordered outputs require the routed path too.
        let mut bound_initializers = crate::weights::BoundWeights::default();
        let mut initializer_slots = std::collections::HashMap::new();
        let mut proved_weights = Vec::new();
        let mut proved_shapes = Vec::new();
        let mut proved_packed = Vec::new();
        if owns_initializers {
            let result = unsafe {
                reader.with_weight_bytes(graph_ptr, &owned_initializers, |weights| {
                    if binds_private_device_literals {
                        for weight in &weights {
                            if let Some(nxrt_ir::WeightRef::Inline(fact)) =
                                lowering_source.initializers().get(&weight.id)
                                && !weight.matches_metadata(fact)
                            {
                                return Err(format!(
                                    "owned shape initializer {:?} changed during private Device lowering; supply an immutable operand",
                                    weight.id,
                                ));
                            }
                        }
                    }
                    proved_weights = zero_operands
                        .iter()
                        .map(|operand| operand.verify(&weights))
                        .collect::<Result<Vec<_>, _>>()?;
                    proved_shapes = shape_operands
                        .iter()
                        .map(|operand| operand.verify(&weights))
                        .collect::<Result<Vec<_>, _>>()?;
                    proved_packed = packed_bindings
                        .iter()
                        .map(|binding| {
                            binding.verify_compile(source, ir_graph, &owned_initializers, &weights)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    bound_initializers = if let Some(plan) = &weight_plan {
                        plan.bind_governed(&exported.ep, weights)?
                    } else {
                        crate::weights::BoundWeights::bind_partition_initializers(
                            &exported.ep,
                            weights,
                            &mut initializer_slots,
                            exported.device_initializer_ownership,
                        )?
                    };
                    Ok(())
                })
            };
            if let Err(reason) = result {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i} Device initializer binding: {reason}"
                ));
            }
        }
        let slots = weight_plan
            .as_ref()
            .map_or(&initializer_slots, |plan| &plan.slots);
        let Some(routing) = build_subgraph_routing(&view, ir_graph, slots) else {
            cleanup_partial_infos(out_infos, i);
            return fail_status(&format!(
                "Compile: subgraph {i} has an input not reachable from its ORT boundary \
                 inputs or prior node outputs; preserve captured/initializer inputs in \
                 the compiled boundary, or use standalone nxrt"
            ));
        };
        for (operand, weight) in zero_operands.iter().zip(proved_weights) {
            if let Err(reason) = operand.verify_route(&routing, weight) {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!("Compile: subgraph {i}: {reason}"));
            }
        }
        for (operand, weight) in shape_operands.iter().zip(proved_shapes) {
            if let Err(reason) = operand.target.verify_route(&routing, weight) {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!("Compile: subgraph {i}: {reason}"));
            }
        }
        for (binding, weight) in packed_bindings.iter().zip(proved_packed) {
            let result = view
                .nodes()
                .position(|node| view.node_id(node) == binding.replacement)
                .filter(|_| device_graph_kernels.contains(&binding.replacement))
                .ok_or_else(|| format!(
                    "packed binding is missing rewritten Device entry #{}; recompile the exact region",
                    binding.replacement.0,
                ))
                .and_then(|entry| binding.verify_route(&routing, entry, weight));
            if let Err(reason) = result {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!("Compile: subgraph {i}: {reason}"));
            }
        }
        if let Err(reason) = info.configure_device_recording(
            owns_initializers && device_graph_kernels.len() == info.entries.len(),
        ) {
            cleanup_partial_infos(out_infos, i);
            return fail_status(&format!("Compile: subgraph {i} Device recording: {reason}"));
        }
        // Only ordinary partitions use the adapter's Host-to-Device staging
        // bridge (#982). An admitted recording has preplaced boundary inputs.
        if !info.device_recording
            && let Some((ref copier, ref alloc_name, mem_dev_type, vendor_id)) = device_staging
        {
            info.set_device_staging(Arc::clone(copier), alloc_name, mem_dev_type, vendor_id);
        }
        if !info.device_recording
            && let Some(slots) = routing.single_kernel_input_slots()
        {
            info.entries[0].input_slots = slots;
        } else {
            info.set_routing(routing);
        }
        let constant_input_slots: Vec<bool> = ir_graph
            .inputs()
            .iter()
            .map(|&id| {
                ir_graph
                    .value(id)
                    .name
                    .as_deref()
                    .is_some_and(|name| reader.constant_initializer_names().contains(name))
            })
            .collect();
        info.set_constant_input_slots(constant_input_slots);

        let weights = match weight_plan {
            Some(_) if owns_initializers => Ok(bound_initializers),
            Some(plan) if binds_private_device_literals => plan.bind_governed(&exported.ep, vec![]),
            Some(plan) => plan.bind(&exported.ep),
            None => Ok(bound_initializers),
        };
        info.weights = match weights {
            Ok(weights) => weights,
            Err(reason) => {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i} fusion weight binding: {reason}"
                ));
            }
        };

        if !exported.staged_device_partitions
            && exported.device_initializer_ownership
                != crate::factory::DeviceInitializerOwnership::None
        {
            info.configure_fixed_device_capture(ir_graph);
        }
        #[cfg(feature = "fusion-ablation")]
        if let Some(stage) = &stage {
            stage.compiled_partition(view.nodes().map(|id| {
                let node = view.node(id);
                if node.is_default_domain() {
                    node.op_type.clone()
                } else {
                    format!("{}::{}", node.domain(), node.op_type)
                }
            }));
        }
        let info_ptr = Box::into_raw(Box::new(info));
        unsafe { *out_infos.add(i) = info_ptr.cast::<ort::OrtNodeComputeInfo>() };
    }

    #[cfg(feature = "fusion-ablation")]
    if let (Some((_, policy)), Some(stage)) = (&exported.device_fusion, stage) {
        policy.publish(stage);
    }
    ok_status()
}
