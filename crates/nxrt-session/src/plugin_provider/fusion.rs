use super::*;

impl OptimizationPass for PluginFusionPass {
    fn name(&self) -> &str {
        "plugin_ep_fusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        // A selected Host artifact is already compiled. Validate ownership
        // before skipping discovery. If any source nodes remain, query the
        // complete graph and let the ABI bridge exclude artifact reclaims.
        let mut lowered = 0;
        for node in graph.nodes().values().filter(|node| is_plugin_fused(node)) {
            artifact_kernel(node, &self.identity)
                .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
            lowered += 1;
        }
        if lowered != 0
            && lowered == graph.num_nodes()
            && self.identity.spec.contract().host_accessible()
        {
            return Ok(());
        }
        use nxrt_ep_api::abi::PluginClaimRequirement;
        const MAX_MODEL_FUNCTION_EXPANSION_ROUNDS: usize = 8;
        let (effective_spec, effective_library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())
            .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
        let spec = effective_spec.as_ref();
        let library = effective_library.as_ref();
        let allow_cpu_fallback = spec.contract().allows_cpu_fallback();
        let staged_partitions = spec.contract().stages_device_io();
        let cost_model = PluginFusionCostModel {
            plugin_device: spec.device_type(),
        };
        let host_plugin = spec.contract().host_accessible();
        let exclusive_host = host_plugin && !allow_cpu_fallback;
        let min_net_score = self.min_net_score;

        let mut final_groups = Vec::new();
        let mut final_ep_context: Vec<(
            nxrt_ep_api::abi::SubgraphClaim,
            nxrt_ep_api::abi::PluginEpContextNode,
        )> = Vec::new();
        let mut final_compat_info: Option<String> = None;
        for round in 0..=MAX_MODEL_FUNCTION_EXPANSION_ROUNDS {
            let has_model_function_calls = nxrt_executor::contains_model_function_calls(graph);
            let can_expand_declined_functions =
                round < MAX_MODEL_FUNCTION_EXPANSION_ROUNDS && has_model_function_calls;
            let requirement = if exclusive_host
                || (allow_cpu_fallback
                    && (staged_partitions || has_model_function_calls || round > 0))
                || can_expand_declined_functions
            {
                PluginClaimRequirement::AllowNoNodes
            } else {
                PluginClaimRequirement::AtLeastOneNode
            };
            let projection =
                verified_plugin_projection(Cow::Borrowed(graph), self.function_matcher.as_ref());
            let plugin_graph = projection.as_ref();
            let mut declined = Vec::new();
            let mut exclusive_host_coverage = None;
            let compilation = if host_plugin {
                PluginExecutionPlan::compile_selected_host_claims(
                    plugin_graph,
                    ctx.initializer_resolver(),
                    library,
                    spec.registration(),
                    spec.device_label(),
                    self.cpu.clone(),
                    requirement,
                    ctx.model_path(),
                    &mut |offers, selected| {
                        for (claim, select) in offers.iter().zip(selected.iter_mut()) {
                            if claim.node_ids.is_empty() {
                                declined.push(ClaimDecisionAudit {
                                    estimate: ClaimCostEstimate::empty(),
                                    reason: "empty plugin claim".to_string(),
                                });
                                continue;
                            }
                            if !verified_host_source_members(graph, &claim.node_ids, self.function_matcher.as_ref()) {
                                continue;
                            }
                            if !allow_cpu_fallback {
                                *select = true;
                                continue;
                            }
                            let estimate = cost_model.estimate(graph, &claim.node_ids, &claim.input_values, &claim.output_values);
                            *select = estimate.net_score >= min_net_score;
                            if !*select {
                                let reason = format!(
                                    "estimated net score {} is below configured plugin fusion min_net_score={min_net_score}",
                                    estimate.net_score
                                );
                                declined.push(ClaimDecisionAudit { estimate, reason });
                            }
                        }
                        if !allow_cpu_fallback {
                            let covered = offers.iter().zip(selected.iter())
                                .filter(|&(_, &select)| select)
                                .flat_map(|(claim, _)| claim.node_ids.iter().copied())
                                .collect();
                            if uncovered_exclusive_nodes(graph, &covered).next().is_some() {
                                selected.fill(false);
                            }
                            exclusive_host_coverage = Some(covered);
                        }
                    },
                )
            } else {
                RegionCompiler {
                    spec, library, cpu: &self.cpu, initializers: ctx.initializer_resolver(), model_path: ctx.model_path(),
                }.compile(plugin_graph, requirement)
            }
            .map_err(|err| match err {
                EpError::DeviceClaimDeclined(reason) => OptimizerError::ProviderDeclined {
                    provider: spec.provider_name().to_owned(),
                    reason,
                },
                error => OptimizerError::Fusion(error.to_string()),
            })?;
            let plan = compilation.plan();

            let mut groups = Vec::new();
            let mut staged_ep_context = Vec::new();
            let mut accepted = Vec::new();
            for (index, claim) in compilation.claims().iter().enumerate() {
                if claim.node_ids.is_empty() {
                    declined.push(ClaimDecisionAudit {
                        estimate: ClaimCostEstimate::empty(),
                        reason: "empty plugin claim".to_string(),
                    });
                    continue;
                }
                if claim.node_ids.iter().any(|&id| {
                    !verified_model_functions(graph, graph, id, self.function_matcher.as_ref())
                }) {
                    continue;
                }
                let estimate = cost_model.estimate(
                    graph,
                    &claim.node_ids,
                    &claim.input_values,
                    &claim.output_values,
                );
                let artifact = compilation
                    .retain_partition(index, self.identity.clone())
                    .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
                let node = compiled_partition_node(claim, artifact, spec.device_type(), index);
                groups.push((claim.node_ids.clone(), node));
                if let Some(ctx_node) = plan.ep_context_nodes().get(index).and_then(Clone::clone) {
                    staged_ep_context.push((claim.clone(), ctx_node));
                }
                accepted.push(ClaimDecisionAudit {
                    estimate,
                    reason: if staged_partitions {
                        "explicit staged Device partition"
                    } else if allow_cpu_fallback {
                        "estimated net benefit meets threshold"
                    } else {
                        "exclusive plugin execution requested"
                    }
                    .to_string(),
                });
            }
            let compatibility_info = plan.compatibility_info().map(str::to_owned);
            drop(compilation);
            // A declined function may expose a body with its own older opset.
            // Give the plugin a fresh preparation round before direct Host
            // dispatch. Leave calls that the fallback can execute intact.
            if !allow_cpu_fallback || can_expand_declined_functions {
                let covered = exclusive_host_coverage.unwrap_or_else(|| {
                    groups
                        .iter()
                        .flat_map(|(ids, _)| ids.iter().copied())
                        .collect()
                });
                if can_expand_declined_functions {
                    let declined_functions: Vec<NodeId> = graph
                        .nodes()
                        .iter()
                        .filter_map(|(id, node)| {
                            (!is_plugin_fused(node)
                                && !covered.contains(&id)
                                && graph.model_functions.contains_key(
                                    &nxrt_ir::ModelFunctionKey::new(
                                        node.domain(),
                                        node.op_type.as_str(),
                                        node.overload.as_str(),
                                    ),
                                )
                                && (!allow_cpu_fallback
                                    || !nxrt_ep_api::capability::node_capability(
                                        graph,
                                        node,
                                        self.cpu.as_ref(),
                                    )
                                    .is_supported()))
                            .then_some(id)
                        })
                        .collect();
                    if !declined_functions.is_empty()
                        && nxrt_executor::expand_model_function_nodes(
                            graph,
                            &declined_functions,
                            &nxrt_loader::OnnxLoadLimits::default(),
                        )
                        .map_err(|err| OptimizerError::Fusion(err.to_string()))?
                    {
                        continue;
                    }
                }
                if !allow_cpu_fallback {
                    // Optional and sequence values are owned by the native executor.
                    // Their structural operators are never CPU EP fallback.
                    if let Some((id, node)) = uncovered_exclusive_nodes(graph, &covered).next() {
                        let reason = format!(
                            "plugin {} did not claim node #{} '{}' ({}); CPU fallback is disabled",
                            spec.library().display(),
                            id.0,
                            node.name,
                            node.op_type
                        );
                        return Err(if exclusive_host {
                            OptimizerError::ProviderDeclined {
                                provider: spec.provider_name().to_owned(),
                                reason: format!(
                                    "{reason}; select a provider that covers this node or configure CPU fallback"
                                ),
                            }
                        } else {
                            OptimizerError::Fusion(reason)
                        });
                    }
                }
            }
            annotate_plugin_fusion_decisions(&accepted, &declined, min_net_score);
            final_groups = groups;
            final_ep_context = staged_ep_context;
            final_compat_info = compatibility_info;
            break;
        }
        let groups = final_groups;
        if groups.is_empty() {
            return Ok(());
        }
        // Standard ORT EPContext dump contract: write `*_ctx.onnx` only after
        // placement accepts the claims, using only accepted partitions.
        if !final_ep_context.is_empty()
            && let Some(target) = ContextTarget::requested(spec, self.ep_context_override.as_ref())
        {
            PendingDeviceContext {
                target,
                partitions: final_ep_context,
                compatibility: final_compat_info,
            }
            .publish(graph, ctx.initializer_resolver(), ctx.model_path())?;
        }
        let graph_outputs = graph.outputs().iter().copied().collect::<HashSet<_>>();
        // Declare the domain these fused nodes live in. While they were
        // (wrongly) in `com.microsoft` this was covered by the import the
        // contrib fusions already record; our own domain has no such
        // coincidence to rely on, and a graph carrying operators from a domain
        // it never imported is not self-consistent.
        graph.ensure_opset_import(PLUGIN_FUSED_DOMAIN, 1);
        graph.replace_node_groups(groups, &graph_outputs);
        Ok(())
    }
}

pub(super) fn is_runtime_input(graph: &Graph, value_id: nxrt_ir::ValueId) -> bool {
    !graph.initializers().contains_key(&value_id)
}

pub(super) fn boundary_bytes(
    graph: &Graph,
    inputs: &[ValueId],
    outputs: &[ValueId],
) -> Option<u64> {
    inputs
        .iter()
        .filter(|&&value_id| is_runtime_input(graph, value_id))
        .chain(outputs.iter())
        .try_fold(0u64, |total, &value_id| {
            let value = graph.value(value_id);
            if !graph.value_shape_is_known(value_id) || !graph.value_type_is_known(value_id) {
                return None;
            }
            let dims = nxrt_ir::as_static_shape(value.shape())?;
            let elements = dims
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))?;
            let bytes = if matches!(value.dtype(), DataType::String | DataType::Undefined) {
                return None;
            } else {
                value.dtype().checked_storage_bytes(elements)?
            };
            total.checked_add(bytes as u64)
        })
}

/// Serialize a plugin-compiled `*_ctx.onnx` model using the `EPContext` nodes
/// emitted by `OrtEp::Compile` for accepted partitions.
pub(super) fn write_plugin_ep_context_model(
    source_graph: &Graph,
    accepted_ep_context: &[(
        nxrt_ep_api::abi::SubgraphClaim,
        nxrt_ep_api::abi::PluginEpContextNode,
    )],
    explicit_path: Option<&Path>,
    model_path: Option<&std::path::Path>,
    initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
    compatibility_info: Option<&str>,
) -> std::result::Result<(), String> {
    let out_path = if let Some(path) = explicit_path {
        path.to_owned()
    } else if let Some(orig) = model_path {
        let stem = orig.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        orig.with_file_name(format!("{stem}_ctx.onnx"))
    } else {
        std::path::PathBuf::from("model_ctx.onnx")
    };

    let compiled = plugin_ep_context_graph(source_graph, accepted_ep_context, initializer_resolver)
        .map_err(|e| format!("build EPContext model '{}': {e}", out_path.display()))?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&compiled))
        .map_err(|e| format!("encode EPContext model '{}': {e}", out_path.display()))?;
    crate::epcontext_cache::publish_context(&out_path, &bytes, compatibility_info)
        .map_err(|e| e.to_string())
}

pub(super) fn plugin_ep_context_graph(
    source_graph: &Graph,
    accepted_ep_context: &[(SubgraphClaim, nxrt_ep_api::abi::PluginEpContextNode)],
    initializer_resolver: Option<&dyn InitializerResolver>,
) -> std::result::Result<Graph, String> {
    let mut ctx_graph = source_graph.clone();
    // Map each value name to its live ValueId in ctx_graph so the plugin's
    // EPContext node binds to the exact boundary values.
    let mut name_to_id = std::collections::HashMap::new();
    for (id, value) in ctx_graph.values().iter() {
        if let Some(name) = value.name.as_deref().filter(|n| !n.is_empty()) {
            name_to_id.insert(name.to_owned(), id);
        }
    }

    let mut has_ms_domain = false;
    let mut ctx_groups = Vec::new();
    for (claim, ctx_node) in accepted_ep_context {
        let non_init_inputs: Vec<nxrt_ir::ValueId> = claim
            .input_values
            .iter()
            .copied()
            .filter(|id| !ctx_graph.is_constant_initializer(*id))
            .collect();
        let resolved_inputs: Vec<Option<nxrt_ir::ValueId>> = if !ctx_node.inputs.is_empty()
            && ctx_node
                .inputs
                .iter()
                .all(|n| n.is_empty() || name_to_id.contains_key(n))
        {
            ctx_node
                .inputs
                .iter()
                .map(|n| {
                    if n.is_empty() {
                        None
                    } else {
                        name_to_id.get(n).copied()
                    }
                })
                .collect()
        } else {
            non_init_inputs.into_iter().map(Some).collect()
        };
        let resolved_outputs: Vec<nxrt_ir::ValueId> = if !ctx_node.outputs.is_empty()
            && ctx_node.outputs.iter().all(|n| name_to_id.contains_key(n))
        {
            ctx_node
                .outputs
                .iter()
                .filter_map(|n| name_to_id.get(n).copied())
                .collect()
        } else {
            claim.output_values.clone()
        };

        let mut replacement = Node::new(
            NodeId(0),
            ctx_node.op_type.clone(),
            resolved_inputs,
            resolved_outputs,
        );
        replacement.set_domain(ctx_node.domain.clone());
        replacement.name = ctx_node.name.clone();
        for (k, v) in &ctx_node.attributes {
            replacement.attributes.insert(k.clone(), v.clone());
        }
        // Materialize the com.microsoft::EPContext schema default (`main_context = 1`)
        // when the plugin omitted it on a primary node, matching ORT Graph::Resolve.
        if ctx_node.domain == "com.microsoft" && ctx_node.op_type == "EPContext" {
            has_ms_domain = true;
            replacement
                .attributes
                .entry("main_context".to_string())
                .or_insert(Attribute::Int(1));
        } else if ctx_node.domain == "com.microsoft" {
            has_ms_domain = true;
        }
        ctx_groups.push((claim.node_ids.clone(), replacement));
    }
    let graph_outputs: HashSet<_> = ctx_graph.outputs().iter().copied().collect();
    if has_ms_domain {
        ctx_graph.ensure_opset_import("com.microsoft", 1);
    }
    ctx_graph.replace_node_groups(ctx_groups, &graph_outputs);

    // Prune initializers no longer consumed by any remaining node, explicit
    // output, or lexical capture of a surviving subgraph (weights inside
    // compiled partitions now live in the EPContext payload / sidecar bin).
    let mut used_values = HashSet::new();
    for node in ctx_graph.nodes().values() {
        used_values.extend(node.input_values());
    }
    for captured in ctx_graph.captured_inputs_by_node().values() {
        used_values.extend(captured.iter().copied());
    }
    used_values.extend(ctx_graph.outputs().iter().copied());
    let unused_inits: Vec<nxrt_ir::ValueId> = ctx_graph
        .initializers()
        .keys()
        .copied()
        .filter(|id| !used_values.contains(id))
        .collect();
    for id in unused_inits {
        ctx_graph.remove_initializer(id);
    }
    // Materialize surviving external initializers (e.g., partial dumps with
    // retained CPU fallback nodes or captured subgraphs) so encode_model can
    // serialize them without a separate WeightStore.
    if let Some(resolver) = initializer_resolver {
        let external_inits: Vec<(nxrt_ir::ValueId, nxrt_ir::WeightRef)> = ctx_graph
            .initializers()
            .iter()
            .filter(|(_, w)| matches!(w, nxrt_ir::WeightRef::External { .. }))
            .map(|(&id, w)| (id, w.clone()))
            .collect();
        for (id, weight) in external_inits {
            if let nxrt_ir::WeightRef::External { dtype, dims, .. } = &weight
                && let Some(bytes) = resolver.retained_bytes(&weight)
            {
                let name = ctx_graph.value(id).name.clone();
                ctx_graph.set_initializer(
                    id,
                    nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
                        name,
                        dtype: *dtype,
                        dims: dims.clone(),
                        data: bytes,
                        strings: Arc::new(Vec::new()),
                    })),
                );
            }
        }
    }

    Ok(ctx_graph)
}

pub(super) fn annotate_plugin_fusion_decisions(
    accepted: &[ClaimDecisionAudit],
    declined: &[ClaimDecisionAudit],
    min_net_score: i64,
) {
    annotate_current_span_with(|| {
        let accepted_nodes: usize = accepted
            .iter()
            .map(|decision| decision.estimate.node_count)
            .sum();
        let declined_nodes: usize = declined
            .iter()
            .map(|decision| decision.estimate.node_count)
            .sum();
        Args::new()
            .with(
                "plugin_claims_total",
                (accepted.len() + declined.len()) as u64,
            )
            .with("plugin_claims_accepted", accepted.len() as u64)
            .with("plugin_claims_declined", declined.len() as u64)
            .with("plugin_claim_nodes_accepted", accepted_nodes as u64)
            .with("plugin_claim_nodes_declined", declined_nodes as u64)
            .with("plugin_fusion_min_net_score", min_net_score)
            .with("plugin_claims_declined_detail", decision_details(declined))
            .with("plugin_claims_accepted_detail", decision_details(accepted))
    });
}

/// Summarise declined claims for the trace.
///
/// Grouped rather than listed. A plugin that claims every constant in a model
/// declines them all for the same reason, and writing one line each made this
/// field 24 KB -- 11% of a whole trace -- to say one thing 96 times. The
/// grouping keeps the counts exact and shows one worked example per reason, so
/// the arithmetic is still checkable without the repetition.
pub(super) fn decision_details(decisions: &[ClaimDecisionAudit]) -> String {
    if decisions.is_empty() {
        return String::new();
    }
    let mut groups: Vec<(String, usize, String)> = Vec::new();
    for decision in decisions {
        let estimate = &decision.estimate;
        // The shape of the decision, not its exact numbers: claims that differ
        // only in which constant they hold are one group.
        let key = format!(
            "nodes={},constant_foldable={},inputs_on_plugin={},net={}",
            estimate.node_count,
            estimate.constant_foldable,
            estimate.all_boundary_inputs_on_plugin,
            estimate.net_score,
        );
        if let Some(group) = groups.iter_mut().find(|(k, _, _)| *k == key) {
            group.1 += 1;
        } else {
            let example = format!(
                "arity={},runtime_inputs={},boundary_bytes={},benefit={},fixed_overhead={},transfer_penalty={},reason={}",
                estimate.op_arity,
                estimate.runtime_input_count,
                estimate
                    .boundary_bytes
                    .map(|bytes| bytes.to_string())
                    .unwrap_or_else(|| "unknown".to_string()),
                estimate.benefit_score,
                estimate.fixed_overhead_score,
                estimate.transfer_penalty_score,
                decision.reason,
            );
            groups.push((key, 1, example));
        }
    }
    groups
        .into_iter()
        .map(|(key, count, example)| format!("{count}x[{key},{example}]"))
        .collect::<Vec<_>>()
        .join("; ")
}
