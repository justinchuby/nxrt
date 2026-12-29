//! Validate explicit assignments, partition ports and shape relations.

use super::*;

pub(crate) fn plan_assigned(
    graph: Cow<'_, Graph>,
    legalized: bool,
    providers: &[ProviderPlacement],
    owner: impl Fn(NodeId) -> Option<EpId>,
) -> Result<HeterogeneousPlan> {
    let cache = source_view_cache(&graph)?;

    let mut partitions = Vec::new();
    for slot in providers {
        partitions.extend(provider_partitions(&graph, &cache, slot, &owner));
    }
    plan_placement_regions(graph, legalized, partitions, providers)
}

/// Check the exact source edges used to schedule regions and plan transfers.
/// The executor's extracted boundary includes immutable initializers, even if
/// a provider does not expose them at invocation time.
pub(super) fn validate_partition_ports(
    graph: &Graph,
    partitions: &[Partition],
    value_to_partition: &HashMap<ValueId, usize>,
    uncovered_nodes: impl Iterator<Item = NodeId>,
) -> std::result::Result<(), String> {
    let invalid = |index: usize, reason: String| {
        format!(
            "selected region #{index} on EpId({}) has an invalid source boundary: {reason}",
            partitions[index].ep.0,
        )
    };
    let mut inputs = Vec::with_capacity(partitions.len());
    let mut outputs = Vec::with_capacity(partitions.len());
    for (index, part) in partitions.iter().enumerate() {
        let ports = |values: &[ValueId], external_input| {
            let kind = if external_input { "input" } else { "output" };
            let mut ids = HashSet::with_capacity(values.len());
            for &id in values {
                if graph.try_value(id).is_none() {
                    return Err(invalid(
                        index,
                        format!("{kind} value #{} is not live", id.0),
                    ));
                }
                if !ids.insert(id) {
                    return Err(invalid(
                        index,
                        format!("{kind} value #{} appears twice", id.0),
                    ));
                }
                let produced_inside = value_to_partition.get(&id) == Some(&index);
                if produced_inside == external_input {
                    return Err(invalid(
                        index,
                        format!(
                            "{kind} value #{} must be {}",
                            id.0,
                            if external_input {
                                "supplied by the source graph or another region"
                            } else {
                                "produced by this region"
                            },
                        ),
                    ));
                }
            }
            Ok(ids)
        };
        inputs.push(ports(&part.inputs, true)?);
        outputs.push(ports(&part.outputs, false)?);
    }

    let require_output = |producer: usize, id: ValueId| {
        if !outputs[producer].contains(&id) {
            return Err(invalid(
                producer,
                format!(
                    "escaping value #{} is missing from the output ports; expose it to its consumers",
                    id.0,
                ),
            ));
        }
        Ok(())
    };
    let captures = graph.captured_inputs_by_node();
    let dependencies = |node| {
        graph
            .node(node)
            .input_values()
            .chain(captures.get(&node).into_iter().flatten().copied())
    };
    for (index, part) in partitions.iter().enumerate() {
        let mut read_ports = HashSet::with_capacity(part.inputs.len());
        for &node in &part.nodes {
            for id in dependencies(node) {
                let producer = value_to_partition.get(&id).copied();
                if producer == Some(index) {
                    continue;
                }
                if !inputs[index].contains(&id) {
                    return Err(invalid(
                        index,
                        format!(
                            "node #{} reads external value #{} that is missing from the input ports",
                            node.0, id.0,
                        ),
                    ));
                }
                if read_ports.insert(id)
                    && let Some(producer) = producer
                {
                    require_output(producer, id)?;
                }
            }
        }
        if let Some(id) = part.inputs.iter().find(|id| !read_ports.contains(id)) {
            return Err(invalid(
                index,
                format!(
                    "input value #{} is not read by this region; remove the unused input port",
                    id.0,
                ),
            ));
        }
    }
    for id in uncovered_nodes.flat_map(dependencies) {
        if let Some(&producer) = value_to_partition.get(&id) {
            require_output(producer, id)?;
        }
    }
    for &output in graph.outputs() {
        if let Some(&producer) = value_to_partition.get(&output) {
            require_output(producer, output)?;
        }
    }
    Ok(())
}

pub(super) fn plan_placement_regions(
    source: Cow<'_, Graph>,
    expanded: bool,
    partitions: Vec<Partition>,
    providers: &[ProviderPlacement],
) -> Result<HeterogeneousPlan> {
    let mut plan = select_placement_regions(&source, partitions, providers)?;
    // A homogeneous assignment keeps the full graph. Only a split
    // extracts a subset for execution by a standalone kernel.
    if spans_providers(&plan.partitions)
        && let Some(placement_summary) = plan.standalone_conflict(&source, providers)?
    {
        return Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary });
    }
    if expanded {
        plan.legalized_graph = Some(Arc::new(source.into_owned()));
    }
    Ok(plan)
}

/// Ordered discovery can retain a tentative split to try a closed cover
/// on conflict. It must pass the same checks before becoming executable.
pub(super) fn select_placement_regions(
    source: &Graph,
    partitions: Vec<Partition>,
    providers: &[ProviderPlacement],
) -> Result<HeterogeneousPlan> {
    let plan = plan_selected_regions(source, partitions)?;
    Ok(resolve_host_boundaries(plan, |ep| {
        host_provider(providers, ep)
    }))
}

/// Finalize a cover of regions whose provider and ordered ports have already
/// been resolved by the caller. Validate ownership, ports and schedulability without
/// changing any selected region's membership or ports.
pub(super) fn plan_selected_regions<'a>(
    source: impl Into<RegionSource<'a>>,
    partitions: Vec<Partition>,
) -> Result<HeterogeneousPlan> {
    let source = source.into();
    let graph = source.graph();
    let mut node_placement = HashMap::with_capacity(graph.num_nodes());
    let mut value_to_partition = HashMap::new();
    for (index, part) in partitions.iter().enumerate() {
        if part.nodes.is_empty() {
            return Err(SessionError::Internal(format!(
                "selected region #{index} on EpId({}) has no source nodes; select a nonempty region",
                part.ep.0,
            )));
        }
        for &id in &part.nodes {
            let node = graph.try_node(id).ok_or_else(|| {
                SessionError::Internal(format!(
                    "selected region #{index} on EpId({}) names absent source node #{}; select regions on the current graph",
                    part.ep.0, id.0,
                ))
            })?;
            if let Some(previous) = node_placement.insert(id, part.ep) {
                return Err(SessionError::Internal(format!(
                    "selected regions assign source node #{} '{}' more than once (EpId({}) and EpId({})); select disjoint regions",
                    id.0, node.name, previous.0, part.ep.0,
                )));
            }
            for out in node.output_values() {
                value_to_partition.insert(out, index);
            }
        }
    }
    if node_placement.len() != graph.num_nodes()
        && let Some((id, node)) = graph
            .nodes()
            .iter()
            .find(|(id, _)| !node_placement.contains_key(id))
    {
        return Err(SessionError::Internal(format!(
            "no selected region covers source node #{} '{}' ({}); select a complete cover before compiling regions",
            id.0, node.name, node.op_type,
        )));
    }

    validate_partition_ports(graph, &partitions, &value_to_partition, std::iter::empty())
        .map_err(SessionError::Internal)?;
    let partitions = order_partitions(graph, partitions, &value_to_partition)?;

    // Rebuild the value→partition map against the topological order.
    let mut value_to_partition = HashMap::new();
    for (index, part) in partitions.iter().enumerate() {
        for &node in &part.nodes {
            for out in graph.node(node).output_values() {
                value_to_partition.insert(out, index);
            }
        }
    }
    let transfers = plan_transfers(&partitions, &value_to_partition)?;
    for transfer in &transfers {
        let value = graph.value(transfer.value);
        if value.tensor_dtype() == Some(DataType::String) {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "tensor(string) '{}' (value#{}) crosses EpId({}) -> EpId({}); managed strings \
                     must stay on one host provider because cross-provider transfers require raw \
                     tensor storage",
                    value.name.as_deref().unwrap_or("<unnamed>"),
                    transfer.value.0,
                    transfer.from_ep.0,
                    transfer.to_ep.0,
                ),
            });
        }
    }

    Ok(HeterogeneousPlan {
        partitions,
        transfers,
        node_placement,
        legalized_graph: source.shared(),
        host_model_path: None,
        host_offer_weights: None,
        pinned_device_host_owner: None,
        host_preparation: None,
        shared_host_boundaries: Box::default(),
        host_compiler_forks: Vec::new(),
    })
}

pub(super) fn plan_host_cover<'a>(
    source: impl Into<Arc<Graph>>,
    regions: Vec<Partition>,
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Result<HeterogeneousPlan> {
    let graph = source.into();
    let plan = plan_selected_regions(&graph, regions)?;
    if let Some(placement_summary) = host_exclusive_conflict(&plan.partitions, &provider) {
        return Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary });
    }
    finalize_host_cover(&graph, plan, provider)
}

pub(super) fn host_exclusive_conflict<'a>(
    regions: &[Partition],
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Option<String> {
    if !spans_providers(regions) {
        return None;
    }
    let mut checked = HashSet::new();
    for region in regions {
        if checked.insert(region.ep)
            && let Some(provider) = provider(region.ep)
            && provider.requires_exclusive_graph_claim()
        {
            return Some(host_exclusive_conflict_reason(region.ep, provider.as_ref()));
        }
    }
    None
}

pub(super) fn host_exclusive_conflict_reason(ep: EpId, provider: &dyn ExecutionProvider) -> String {
    format!(
        "provider '{}' (EpId({})) requires exclusive graph ownership and cannot share a Host cover; select its complete cover or use other providers",
        provider.name(),
        ep.0,
    )
}

pub(super) fn finalize_host_cover<'a>(
    graph: &Graph,
    plan: HeterogeneousPlan,
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> Result<HeterogeneousPlan> {
    validate_host_cover_shapes(graph, plan.partitions.iter())?;
    validate_extracted_graph_claims(graph, &plan.partitions, &provider)?;
    Ok(resolve_host_boundaries(plan, provider))
}

/// The same allocation proof applies while comparing candidates and
/// binding a cover. Each search owns its cache: a different provider
/// instance can reuse an EpId but cannot inherit its predecessor's proof.
#[derive(Default)]
pub(crate) struct HostBoundaryProofs {
    pub(super) pairs: HashMap<(EpId, EpId), bool>,
}

impl HostBoundaryProofs {
    pub(crate) fn borrows<'a>(
        &mut self,
        transfer: &Transfer,
        providers: impl FnOnce() -> Option<(
            &'a Arc<dyn ExecutionProvider>,
            &'a Arc<dyn ExecutionProvider>,
        )>,
    ) -> bool {
        if transfer.from != transfer.to || !transfer.from.is_host_accessible() {
            return false;
        }
        *self
            .pairs
            .entry((transfer.from_ep, transfer.to_ep))
            .or_insert_with(|| providers().is_some_and(|(from, to)| shares_host_boundary(from, to)))
    }
}

fn resolve_host_boundaries<'a>(
    mut plan: HeterogeneousPlan,
    provider: impl Fn(EpId) -> Option<&'a Arc<dyn ExecutionProvider>>,
) -> HeterogeneousPlan {
    let mut proofs = HostBoundaryProofs::default();
    plan.transfers.retain(|transfer| {
        !proofs.borrows(transfer, || {
            provider(transfer.from_ep).zip(provider(transfer.to_ep))
        })
    });
    let mut shared: Vec<_> = proofs
        .pairs
        .into_iter()
        .filter_map(|(pair, shared)| shared.then_some(pair))
        .collect();
    shared.sort_unstable();
    plan.shared_host_boundaries = shared.into_boxed_slice();
    plan
}

pub(super) fn validate_device_host_cut_shapes<'a>(
    graph: &Graph,
    host: &[Partition],
    device: impl Iterator<Item = &'a SourceRegionClaim> + Clone,
) -> Result<()> {
    validate_host_region_ports(
        graph,
        host.iter()
            .flat_map(|region| region.inputs.iter().chain(&region.outputs))
            .copied(),
    )?;
    validate_static_values(
        graph,
        device
            .clone()
            .flat_map(|claim| claim.input_values.iter().chain(&claim.output_values))
            .copied(),
    )?;
    let members = host
        .iter()
        .map(|part| part.nodes.as_slice())
        .chain(device.map(|offer| offer.node_ids.as_slice()));
    validate_region_shape_relations(graph, members, "selected")
}

pub(super) fn validate_host_cover_shapes<'a>(
    graph: &Graph,
    partitions: impl Iterator<Item = &'a Partition> + Clone,
) -> Result<()> {
    if !partitions
        .clone()
        .all(|region| matches!(region.execution, PartitionExecution::CompiledHost(_)))
    {
        return validate_static_values(graph, graph.values().keys());
    }
    validate_host_region_ports(
        graph,
        partitions
            .clone()
            .flat_map(|region| region.inputs.iter().chain(&region.outputs))
            .copied(),
    )?;
    validate_region_shape_relations(
        graph,
        partitions.map(|region| region.nodes.as_slice()),
        "Host",
    )
}

pub(super) fn output_symbols(
    graph: &Graph,
    node: NodeId,
) -> impl Iterator<Item = nxrt_ir::SymbolId> + '_ {
    graph
        .node(node)
        .output_values()
        .flat_map(move |value| graph.value(value).tensor_shape().into_iter().flatten())
        .filter_map(|dim| match *dim {
            nxrt_ir::Dim::Symbolic(symbol) => Some(symbol),
            nxrt_ir::Dim::Static(_) => None,
        })
}

pub(super) struct HostShapeCuts<'a> {
    pub(super) graph: &'a Graph,
    occurrences: HashMap<nxrt_ir::SymbolId, usize>,
    pub(super) related: HashMap<nxrt_ir::SymbolId, Vec<nxrt_ir::SymbolId>>,
    unbound_relation: Option<(nxrt_ir::SymbolId, nxrt_ir::SymbolId)>,
}

impl<'a> HostShapeCuts<'a> {
    pub(super) fn new(graph: &'a Graph) -> Self {
        let mut cuts = Self {
            graph,
            occurrences: HashMap::new(),
            related: HashMap::new(),
            unbound_relation: None,
        };
        for symbol in graph
            .nodes()
            .keys()
            .flat_map(|id| output_symbols(graph, id))
        {
            *cuts.occurrences.entry(symbol).or_default() += 1;
        }
        for &(a, b) in graph
            .symbol_unifications
            .iter()
            .chain(&graph.symbol_derivations)
        {
            match (
                cuts.occurrences.contains_key(&a),
                cuts.occurrences.contains_key(&b),
            ) {
                (true, true) if a != b => {
                    cuts.related.entry(a).or_default().push(b);
                    cuts.related.entry(b).or_default().push(a);
                }
                (true, false) | (false, true) => {
                    cuts.unbound_relation.get_or_insert((a, b));
                }
                _ => {}
            }
        }
        cuts
    }

    pub(super) fn validate(&self, claim: &SourceRegionClaim) -> Result<()> {
        validate_host_region_ports(
            self.graph,
            claim
                .input_values
                .iter()
                .chain(&claim.output_values)
                .copied(),
        )?;
        if self.occurrences.is_empty() {
            return Ok(());
        }
        if let Some((a, b)) = self.unbound_relation {
            return Err(shape_relation_crosses_cut(a, b, "Host"));
        }
        // A cut is valid only if every symbol and relation touched by the
        // offer is wholly inside it. The remainder need not be scanned again.
        let mut inside = HashMap::<_, usize>::new();
        for symbol in claim
            .node_ids
            .iter()
            .flat_map(|&id| output_symbols(self.graph, id))
        {
            *inside.entry(symbol).or_default() += 1;
        }
        for (&symbol, &count) in &inside {
            if self.occurrences[&symbol] != count {
                return Err(SessionError::HeterogeneousExecutionUnsupported {
                    placement_summary: format!(
                        "source shape symbol {symbol:?} spans Host regions; specialize the symbol or keep its values in one compiled region",
                    ),
                });
            }
            if let Some(other) = self
                .related
                .get(&symbol)
                .into_iter()
                .flatten()
                .find(|&other| !inside.contains_key(other))
            {
                return Err(shape_relation_crosses_cut(symbol, *other, "Host"));
            }
        }
        Ok(())
    }
}

fn shape_symbol_crosses_cut(
    symbol: nxrt_ir::SymbolId,
    previous: usize,
    index: usize,
    region_kind: &str,
) -> SessionError {
    SessionError::HeterogeneousExecutionUnsupported {
        placement_summary: format!(
            "source shape symbol {symbol:?} spans {region_kind} regions #{previous} and #{index}; specialize the symbol or keep its values in one compiled region",
        ),
    }
}

fn shape_relation_crosses_cut(
    a: nxrt_ir::SymbolId,
    b: nxrt_ir::SymbolId,
    region_kind: &str,
) -> SessionError {
    SessionError::HeterogeneousExecutionUnsupported {
        placement_summary: format!(
            "the source shape relation {a:?} to {b:?} is not private to one {region_kind} region; specialize the related shapes or keep them in one compiled region",
        ),
    }
}

pub(super) fn validate_region_shape_relations<'a>(
    graph: &Graph,
    members: impl Iterator<Item = &'a [NodeId]>,
    region_kind: &str,
) -> Result<()> {
    let mut owners = HashMap::new();
    for (index, nodes) in members.enumerate() {
        for symbol in nodes.iter().flat_map(|&node| output_symbols(graph, node)) {
            if let Some(previous) = owners.insert(symbol, index)
                && previous != index
            {
                return Err(shape_symbol_crosses_cut(
                    symbol,
                    previous,
                    index,
                    region_kind,
                ));
            }
        }
    }
    for &(a, b) in graph
        .symbol_unifications
        .iter()
        .chain(&graph.symbol_derivations)
    {
        if owners.get(&a) != owners.get(&b) {
            return Err(shape_relation_crosses_cut(a, b, region_kind));
        }
    }
    Ok(())
}
