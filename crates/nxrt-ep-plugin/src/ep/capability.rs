use super::*;

pub(super) fn ep_get_capability_inner(
    ep: *mut ort::OrtEp,
    graph: *const ort::OrtGraph,
    support: *mut ort::OrtEpGraphSupportInfo,
) -> *mut ort::OrtStatus {
    if ep.is_null() || graph.is_null() || support.is_null() {
        return invalid_arg_status("GetCapability: null argument");
    }

    let exported = unsafe { &*(ep.cast::<ExportedEp>()) };

    // ORT partitions innermost scopes first. Fusing their leaves would erase
    // source operators before a whole-graph compiler can inspect the owner.
    if exported.ep.with(|ep| ep.nested_graph_policy())
        == nxrt_ep_api::NestedGraphPolicy::PreserveForOwner
    {
        let api = crate::status::host_api();
        if api.is_null() {
            return fail_status(
                "GetCapability: ORT API is unavailable; initialize the plugin factory before querying nested graph policy",
            );
        }
        let Some(get_parent) = (unsafe { (*api).Graph_GetParentNode }) else {
            return fail_status(
                "GetCapability: Graph_GetParentNode is unavailable; use an ORT API supporting explicit nested graph ownership",
            );
        };
        let mut parent = ptr::null();
        let status = unsafe { get_parent(graph, &mut parent) };
        if !status.is_null() {
            return status;
        }
        if !parent.is_null() {
            return ok_status();
        }
    }

    // Read ORT's graph into our IR-compatible structures.
    let reader = match unsafe {
        if exported.device_initializer_ownership != crate::factory::DeviceInitializerOwnership::None
        {
            OutboundGraphReader::from_ort_graph_without_initializer_payloads(graph)
        } else {
            OutboundGraphReader::from_ort_graph(graph)
        }
    } {
        Ok(reader) => reader,
        Err(msg) => {
            return fail_status(&format!("GetCapability: failed to read ORT graph: {msg}"));
        }
    };

    // Build a GraphView and query capabilities using the shared
    // `OrtGraphView::query_capabilities`.
    let ir_graph = reader.to_ir_graph();
    let cache = match nxrt_ir::GraphViewCache::build(ir_graph) {
        Ok(c) => c,
        Err(e) => {
            return fail_status(&format!("GetCapability: failed to build graph cache: {e}"));
        }
    };
    let view = nxrt_ir::GraphView::new(ir_graph, &cache);
    let owns_initializers = exported.device_initializer_ownership
        != crate::factory::DeviceInitializerOwnership::None
        && !reader.constant_initializer_names().is_empty();
    let strict_initializers = if owns_initializers
        && !exported.staged_device_partitions
        && !exported.device_region_proposals_only
    {
        let Some(initializers) = reader.ownable_partition_initializers() else {
            return ok_status();
        };
        initializers
    } else {
        Vec::new()
    };
    let owned_axes = if !exported.host_accessible && !strict_initializers.is_empty() {
        match unsafe { reader.owned_shape_operand_metadata(graph, &strict_initializers) } {
            Ok(metadata) => Some(metadata),
            Err(error) => {
                return fail_status(&format!("GetCapability: owned shape operands: {error}"));
            }
        }
    } else {
        None
    };
    let shape_metadata = owned_axes
        .as_ref()
        .unwrap_or_else(|| reader.initializer_metadata());

    // Is this a non-CPU (GPU) EP? Two capability-time gates below are specific to
    // the GPU plugin and must not disturb the CPU plugin, whose paths already
    // work. Determined from the EP's own device type.
    let is_gpu_ep = exported
        .ep
        .with(|ep| ep.device_type() != nxrt_ir::DeviceType::Cpu);

    // Claim-time routability gate (B2), GPU-only: the plugin's *multi-node*
    // fused-subgraph compile path (`build_subgraph_routing`) can only thread a
    // node input that is a graph input or a
    // prior node's output. A node that consumes a weight *initializer* (a value
    // with no producer that ORT did not surface as a graph input) is therefore
    // un-routable inside a multi-node subgraph. Declining such nodes *here* — at
    // capability time, before convex partitioning — lets ORT partition around
    // them instead of discovering the problem at Compile time, when ORT has
    // already committed the partition and can only surface a hard
    // session-creation failure (the CUDA decoder load regression).
    //
    // This gate is GPU-only. ORT exposes initializers in a single-node
    // compiled partition's input boundary, so the CPU plugin (for example a
    // lone MatMul with initializer weights) must keep claiming such nodes.
    // Applying the capability-time whole-graph gate there would wrongly
    // decline them with CPU fallback disabled.
    // Claim-time *routing preference* gate: removed, permanently.
    //
    // An earlier design asked the EP, per node, whether it *wanted* a node it
    // could already run, and left the losing shape/dtype ranges to the host
    // runtime's own kernel. That is withdrawn as an architectural rule:
    // selecting this EP is a request for this EP, so a range where it is
    // slower than the host is a kernel to optimize, not a node to give away.
    // The `ClaimPreference` type, the `claim_preference`/`claim_preference_node`
    // trait methods and the `host_fallback_available` plumbing that switched
    // the gate off under `session.disable_cpu_ep_fallback=1` are all deleted,
    // so the deferral cannot be reintroduced by overriding a default — there is
    // nothing left to override.
    let mut graph_kernel_nodes = std::collections::HashSet::new();
    let exclusions = exported.operator_exclusions;
    // A closed rewrite can own source operators that are not independently
    // executable. Keep the existing Device profile and boundary gates.
    let lowered_device = if owns_initializers || exported.device_region_proposals_only {
        None
    } else {
        match exported.lower_device_region(ir_graph, &[]) {
            Ok(candidate) => candidate,
            Err(reason) => return fail_status(&format!("GetCapability: Device region: {reason}")),
        }
    };
    let rewritten = if exported.device_region_proposals_only {
        None
    } else if lowered_device.is_some() {
        match crate::compile_optimizer::whole_graph_claim(ir_graph) {
            Ok(claim) => claim,
            Err(reason) => return fail_status(&format!("GetCapability: Device region: {reason}")),
        }
    } else if exported.host_accessible {
        match exported.ep.with(|ep| {
            // SAFETY: this reader belongs to the current GetCapability graph.
            let enabled = ep.borrow_partition_initializers(ir_graph);
            unsafe {
                reader.with_partition_weights(
                    crate::status::host_api(),
                    graph,
                    enabled,
                    |weights| {
                        crate::compile_optimizer::rewritten_whole_graph_claim(
                            ir_graph,
                            weights,
                            reader.initializer_metadata(),
                            reader.constant_initializer_names(),
                            ep,
                            &exported.registry_entries,
                            exclusions,
                        )
                    },
                )
            }
            .unwrap_or(Ok(None))
        }) {
            Ok(claim) => claim,
            Err(reason) => {
                return fail_status(&format!(
                    "GetCapability: whole-graph rewrite planning failed: {reason}"
                ));
            }
        }
    } else {
        let claim = unsafe {
            plan_device_initializer_rewrite(
                exported,
                &reader,
                graph,
                &strict_initializers,
                shape_metadata,
                // Capability probes respect exclusions but never publish.
                #[cfg(feature = "fusion-ablation")]
                exported
                    .device_fusion
                    .as_ref()
                    .map(|(_, p)| p.staged())
                    .as_ref(),
            )
        }
        .and_then(|rewrite| {
            if rewrite.is_some()
                || (owns_initializers
                    && exported
                        .lower_device_region(
                            &exported.device_lowering_source(ir_graph, owned_axes.as_ref()),
                            &strict_initializers,
                        )?
                        .is_some())
            {
                crate::compile_optimizer::whole_graph_claim(ir_graph)
            } else {
                Ok(None)
            }
        });
        match claim {
            Ok(claim) => claim,
            Err(reason) => {
                return fail_status(&format!(
                    "GetCapability: Device initializer rewrite: {reason}"
                ));
            }
        }
    };
    let mut rewritten_nodes: std::collections::HashSet<_> = rewritten
        .as_ref()
        .into_iter()
        .flat_map(|claim| claim.node_ids.iter().copied())
        .collect();
    let mut deferred_shape_nodes = Vec::new();
    let claims = if let Some(claim) = rewritten {
        Ok(vec![claim])
    } else {
        let mut rewritten_regions = if exported.host_accessible {
            match exported.ep.with(|ep| {
                crate::compile_optimizer::rewritten_region_claims(
                    ir_graph,
                    reader.initializer_metadata(),
                    ep,
                    &exported.registry_entries,
                    exclusions,
                )
            }) {
                Ok(claims) => claims,
                Err(reason) => {
                    return fail_status(&format!(
                        "GetCapability: closed-region rewrite planning failed: {reason}"
                    ));
                }
            }
        } else {
            Vec::new()
        };
        if exported.device_region_proposals_only
            && exported.inventories_node_run_state
            && owns_initializers
        {
            // These are only source hints: the exact cut still has to pass
            // normal Device discovery before any weights can reach Compile.
            rewritten_regions.extend(
                nxrt_ep_api::abi::OrtGraphView::new(&view).partition_selected_nodes(|index| {
                    let node = view.node(index);
                    if excludes_schema_revision(exclusions, node)
                        || node.verified_function_specialization().is_none()
                    {
                        return false;
                    }
                    let mut owned = Vec::new();
                    for id in node.input_values() {
                        match reader.source_initializer_ownership(id) {
                            Some(true) => owned.push(id),
                            Some(false) => {}
                            None => return false,
                        }
                    }
                    verified_owned_packed_call(node, ir_graph, &owned)
                        .is_some_and(|check| check.is_ok())
                }),
            );
        }
        rewritten_nodes.extend(
            rewritten_regions
                .iter()
                .flat_map(|claim| claim.node_ids.iter().copied()),
        );
        let retained: Vec<_> = if exported.device_region_proposals_only {
            rewritten_regions
                .iter()
                .map(|claim| claim.node_ids.as_slice())
                .collect()
        } else {
            Vec::new()
        };
        let ordinary_claims = exported.ep.with(|ep| {
            query_remaining_plugin_capabilities(
                &view,
                ep,
                &exported.registry_entries,
                exclusions,
                &retained,
                |node, graph_kernel| {
                    let ir_node = view.node(node);
                    if rewritten_nodes.contains(&ir_node.id()) {
                        return false;
                    }
                    if exceeded_ort_schema_max(
                        ir_node,
                        ir_graph.effective_opset(ir_node).unwrap_or(0),
                    )
                    .is_some()
                    {
                        return false;
                    }
                    if exported.device_region_proposals_only
                        && (!has_resolved_output_dtypes(ir_node, ir_graph)
                            || (owns_initializers
                                && ir_node
                                    .input_values()
                                    .any(|id| reader.source_initializer_ownership(id).is_none()))
                            || (!graph_kernel
                                && !node_passes_dtype_filter(
                                    ir_node,
                                    ir_graph,
                                    &exported.registry_entries,
                                )))
                    {
                        return false;
                    }
                    if graph_kernel {
                        if owns_initializers
                            || ep.executor_kernel_scope(ir_node)
                                == nxrt_ep_api::executor_artifacts::ExecutorKernelScope::Required
                        {
                            return false;
                        }
                        graph_kernel_nodes.insert(ir_node.id());
                        return true;
                    }
                    if is_gpu_ep && !owns_initializers && !node_inputs_all_routable(&view, node) {
                        return false;
                    }
                    if is_gpu_ep || exported.device_region_proposals_only {
                        let opset = ir_graph.effective_opset(ir_node).unwrap_or(0);
                        let input_shapes: Vec<Vec<Option<usize>>> = view
                            .node_inputs(node)
                            .iter()
                            .map(|input| {
                                input
                                    .map(|value| {
                                        view.value(value)
                                            .shape()
                                            .iter()
                                            .map(|dimension| dimension.as_static())
                                            .collect()
                                    })
                                    .unwrap_or_default()
                            })
                            .collect();
                        let strategy = crate::compute::ShapeInference::for_graph_node(
                            ir_node,
                            ir_graph,
                            Some(shape_metadata),
                            &input_shapes,
                            ir_node.outputs().len(),
                        );
                        if (exported.device_region_proposals_only
                            && matches!(strategy, crate::compute::ShapeInference::Declined { .. }))
                            || (is_gpu_ep
                                && (shape_inference_reads_runtime_values(&strategy, ir_node)
                                    || (!exported.host_accessible
                                        && !exported.staged_device_partitions
                                        && exported.device_initializer_ownership
                                            != crate::factory::DeviceInitializerOwnership::None
                                        && invalid_device_unsqueeze(ir_node, ir_graph, &strategy))))
                        {
                            if exported.device_region_proposals_only
                                && owns_initializers
                                && !exported.host_accessible
                                && !exported.staged_device_partitions
                                && reader.owned_shape_operand(ir_node).is_some()
                                && (ep.supports_node(&view, node, opset).is_supported()
                                    || ep.can_lower_with_owned_shape_operand(ir_node, opset))
                            {
                                deferred_shape_nodes.push(node);
                            }
                            return false;
                        }
                    }
                    true
                },
            )
        });
        ordinary_claims.map(|mut claims| {
            claims.extend(rewritten_regions);
            claims
        })
    };

    let claims = match claims {
        Ok(claims) => claims,
        Err(error) => {
            return fail_status(&format!("GetCapability: whole-graph claim failed: {error}"));
        }
    };

    if claims.is_empty() && !exported.device_region_proposals_only {
        return ok_status();
    }

    // Fail-closed filter: remove any claim containing a node whose shape
    // inference returns `Declined`. This prevents over-claiming ops we cannot
    // correctly execute (e.g. NonZero with data-dependent output shape).
    let claims: Vec<_> = claims
        .into_iter()
        .filter(|claim| {
            claim.node_ids.iter().all(|&nid| {
                if exported.device_region_proposals_only
                    || rewritten_nodes.contains(&nid)
                    || graph_kernel_nodes.contains(&nid)
                {
                    return true;
                }
                let node = ir_graph.nodes().get(nid);
                if node.is_none() {
                    return false;
                }
                let node = node.unwrap();
                let input_shapes: Vec<Vec<Option<usize>>> = node
                    .inputs()
                    .iter()
                    .map(|input| {
                        input
                            .and_then(|vid| ir_graph.values().get(vid))
                            .map(|v| v.shape().iter().map(|d| d.as_static()).collect())
                            .unwrap_or_default()
                    })
                    .collect();
                let num_outputs = node.outputs().len();
                let si = crate::compute::ShapeInference::for_graph_node(
                    node,
                    ir_graph,
                    Some(shape_metadata),
                    &input_shapes,
                    num_outputs,
                );
                !matches!(si, crate::compute::ShapeInference::Declined { .. })
            })
        })
        .collect();

    if claims.is_empty() && !exported.device_region_proposals_only {
        return ok_status();
    }

    // Fail-closed dtype filter: remove any claim containing a node whose
    // input/output element types are not in the registry's supported_dtypes
    // for that op. This ensures the claim predicate and the advertised type
    // constraints agree by construction — both are sourced from the same
    // `KernelRegistryEntry` data.
    //
    // Additionally, decline any node with an Undefined output dtype — we
    // cannot produce a tensor if we don't know its element type. This is
    // independent of the registry filter: even when no registry entries
    // exist, we refuse to claim nodes whose output types are unknown.
    // Absent optional slots have no SSA value and are skipped.
    let mut claims: Vec<_> = claims
        .into_iter()
        .filter(|claim| {
            claim.node_ids.iter().all(|&nid| {
                if exported.device_region_proposals_only || rewritten_nodes.contains(&nid) {
                    return true;
                }
                let Some(node) = ir_graph.nodes().get(nid) else {
                    return false;
                };
                if !has_resolved_output_dtypes(node, ir_graph) {
                    return false;
                }
                // A graph compiler proves the complete boundary/body contract;
                // it need not advertise a separate leaf factory for its owner.
                // Only Native's compile-only path receives a verified function
                // tag. Replay the same check in Compile before uploading weights.
                if exported.inventories_node_run_state
                    && !exported.device_region_proposals_only
                    && let Some(check) =
                        verified_owned_packed_call(node, ir_graph, &strict_initializers)
                {
                    return check.is_ok();
                }
                graph_kernel_nodes.contains(&nid)
                    || node_passes_dtype_filter(node, ir_graph, &exported.registry_entries)
            })
        })
        .collect();

    if exported.device_region_proposals_only
        && let Err(reason) = append_singleton_device_proposals(
            exported,
            &view,
            &reader,
            &deferred_shape_nodes,
            &mut claims,
        )
    {
        return fail_status(&format!("GetCapability: Device source proposals: {reason}"));
    }

    if claims.is_empty() {
        return ok_status();
    }

    let claims = if exported.host_accessible && !rewritten_nodes.is_empty() && claims.len() > 1 {
        exported.ep.with(|ep| {
            crate::compile_optimizer::coalesce_validated_claims(
                &view,
                claims,
                reader.initializer_metadata(),
                ep,
                &exported.registry_entries,
                exclusions,
            )
        })
    } else {
        claims
    };
    if owns_initializers
        && !exported.staged_device_partitions
        && !exported.device_region_proposals_only
        && (claims.len() != 1 || claims[0].node_ids.len() != ir_graph.nodes().len())
    {
        return ok_status();
    }
    let initializer_fusion = ort::OrtNodeFusionOptions {
        ort_version_supported: ort::ORT_API_VERSION,
        drop_constant_initializers: true,
    };

    // Stock ORT partial-GPU-claim gate (default OFF) — see #982.
    // The governed Native staged profile supplies already-staged Device inputs.
    //
    // Executing an interspersed CPU/GPU partition (some claimed nodes on this
    // GPU EP, the rest on CPU, with tensors crossing the boundary) currently
    // deadlocks in a synchronous CUDA memcpy (#982). A hang is strictly worse
    // for a user than main's silent all-CPU fallback, so a non-CPU EP does not
    // form such a partition by default: unless a partial-claim env flag is set,
    // it keeps its claims only when they cover the ENTIRE graph — a pure
    // all-GPU graph (e.g. the smoke test) has no CPU boundary and runs fine.
    // Otherwise it declines everything and ORT runs the whole graph on CPU,
    // exactly like main. Setting the flag restores per-node claiming so #982 can
    // be reproduced and worked on. The gate is GPU-specific (`device_type !=
    // Cpu`) so the CPU plugin — whose partial claiming works — is unaffected.
    //
    // NOTE: on a real decoder the nodes this EP *can* claim are default-domain
    // elementwise ops (Add/Mul/Sigmoid) that consume only activations; the
    // `com.microsoft` weight-consuming ops are already declined at claim time by
    // the routability/GQA gates. So the hang is triggered by any interspersed
    // partition, not specifically by `com.microsoft` nodes — which is why the
    // gate is expressed as "whole-graph-or-nothing for GPU EPs" rather than
    // "don't advertise com.microsoft".
    if is_gpu_ep
        && !exported.staged_device_partitions
        && !exported.device_region_proposals_only
        && !partial_gpu_claim_enabled()
    {
        let total_nodes = view.nodes().count();
        // Convex claims are disjoint, so summing lengths counts each claimed
        // node once.
        let claimed_nodes: usize = claims.iter().map(|c| c.node_ids.len()).sum();
        if claimed_nodes != total_nodes {
            return ok_status();
        }
    }

    // Report claims to ORT via EpGraphSupportInfo_AddNodesToFuse.
    let api = crate::status::host_api();
    if api.is_null() {
        return fail_status("GetCapability: host ORT API not available");
    }

    let ep_api = unsafe {
        match (*api).GetEpApi {
            Some(get_ep_api) => get_ep_api(),
            None => return fail_status("GetCapability: host has no OrtEpApi"),
        }
    };
    if ep_api.is_null() {
        return fail_status("GetCapability: OrtEpApi is null");
    }

    let add_nodes = unsafe {
        match (*ep_api).EpGraphSupportInfo_AddNodesToFuse {
            Some(f) => f,
            None => {
                return fail_status(
                    "GetCapability: OrtEpApi.EpGraphSupportInfo_AddNodesToFuse is null",
                );
            }
        }
    };

    let lowered_work = lowered_device
        .as_ref()
        .filter(|_| claims.len() == 1 && claims[0].node_ids.len() == ir_graph.num_nodes())
        .and_then(|lowered| {
            exported
                .ep
                .with(|ep| ep.lowered_device_region_work(lowered))
        });
    // Map our NodeId claims back to ORT node pointers.
    for claim in &claims {
        let owns_claim_initializers = if (exported.staged_device_partitions
            || exported.device_region_proposals_only)
            && owns_initializers
        {
            match reader.claim_initializer_ownership(claim) {
                Some(owned) => owned,
                None => continue,
            }
        } else {
            owns_initializers
        };
        let ort_node_ptrs: Vec<*const ort::OrtNode> = claim
            .node_ids
            .iter()
            .map(|id| reader.node_id_to_ort_ptr(*id))
            .collect();

        if ort_node_ptrs.is_empty() {
            continue;
        }

        let options = if owns_claim_initializers {
            std::ptr::from_ref(&initializer_fusion)
        } else {
            ptr::null()
        };
        // SAFETY: The host table, support and graph nodes all belong to this
        // GetCapability invocation. A priced publication replaces add_nodes.
        let priced = if let Some(work) = &lowered_work {
            match unsafe {
                nxrt_ep_api::abi::device_region_work::try_publish(
                    &*api,
                    support,
                    &ort_node_ptrs,
                    options,
                    work,
                )
            } {
                Ok(status) => status,
                Err(reason) => return fail_status(&format!("GetCapability: {reason}")),
            }
        } else {
            None
        };
        let status = priced.unwrap_or_else(|| unsafe {
            add_nodes(
                support,
                ort_node_ptrs.as_ptr(),
                ort_node_ptrs.len(),
                options,
            )
        });

        if !status.is_null() {
            return status;
        }
    }

    ok_status()
}

/// SAFETY: `graph` is the live callback projection used to construct `reader`.
pub(super) unsafe fn plan_device_initializer_rewrite(
    exported: &ExportedEp,
    reader: &OutboundGraphReader,
    graph: *const ort::OrtGraph,
    owned: &[nxrt_ir::ValueId],
    shape_metadata: &std::collections::HashMap<String, Arc<nxrt_ir::TensorData>>,
    #[cfg(feature = "fusion-ablation")] stage: Option<&nxrt_optimizer::ablation::Ablation>,
) -> Result<Option<crate::compile_optimizer::DeviceRewrite>, String> {
    if !exported.device_initializer_rewrites
        || exported.host_accessible
        || exported.staged_device_partitions
        || owned.is_empty()
    {
        return Ok(None);
    }
    let metadata = unsafe { reader.device_rewrite_metadata(graph) }?;
    let rewrite = exported.ep.with(|provider| {
        crate::compile_optimizer::device_initializer_rewrite(
            reader.to_ir_graph(),
            &metadata,
            shape_metadata,
            owned,
            provider,
            &exported.registry_entries,
            exported.operator_exclusions,
            #[cfg(feature = "fusion-ablation")]
            stage,
        )
    })?;
    Ok(rewrite.filter(|rewrite| {
        rewrite.graph.nodes().values().all(|node| {
            if !is_input_axes_unsqueeze(node, &rewrite.graph) {
                return true;
            }
            let shape = crate::compute::ShapeInference::for_graph_node(
                node,
                &rewrite.graph,
                Some(shape_metadata),
                &[],
                node.outputs().len(),
            );
            !invalid_device_unsqueeze(node, &rewrite.graph, &shape)
        })
    }))
}
