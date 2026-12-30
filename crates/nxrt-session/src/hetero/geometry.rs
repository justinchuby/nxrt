//! Validate tensor boundaries and preserve fixed Device cuts.

use super::*;

/// Valid only for the exact graph borrowed during source admission.
pub(crate) struct ValidatedSource<'a>(pub(super) &'a Graph);

pub(crate) fn validate_execution_subset(graph: &Graph) -> Result<ValidatedSource<'_>> {
    validate_mixed_tensor_graph(graph)?;
    validate_static_values(graph, graph.values().keys())?;
    Ok(ValidatedSource(graph))
}

/// Detect a dynamic edge that cannot be represented by independent Host
/// offers. A dead dynamic result is not a cut and does not qualify.
pub(crate) fn has_private_dynamic_host_edge(graph: &Graph) -> bool {
    validate_host_region_ports(graph, graph.inputs().iter().chain(graph.outputs()).copied()).is_ok()
        && graph.nodes().values().any(|node| {
            node.output_values().any(|id| {
                !graph.uses(id).is_empty()
                    && graph
                        .value(id)
                        .tensor_shape()
                        .is_none_or(|shape| !nxrt_ir::is_fully_static(shape))
            })
        })
}

pub(crate) enum DeviceSourceGeometry {
    Fixed,
    PrivateShapes,
    ExplicitExtents,
}

impl DeviceSourceGeometry {
    pub(crate) fn permits_cuts(&self, governed: bool) -> bool {
        match self {
            Self::Fixed => true,
            Self::PrivateShapes => governed,
            Self::ExplicitExtents => false,
        }
    }

    pub(super) fn needs_cut_proof(&self) -> bool {
        matches!(self, Self::PrivateShapes)
    }
}

pub(crate) fn validate_device_source(
    graph: &Graph,
    plugin: &crate::PluginExecutionProvider,
) -> Result<DeviceSourceGeometry> {
    validate_mixed_tensor_graph(graph)?;
    validate_device_geometry(graph, plugin)
}

pub(super) fn validate_device_geometry(
    graph: &Graph,
    plugin: &crate::PluginExecutionProvider,
) -> Result<DeviceSourceGeometry> {
    if graph.inputs().iter().any(|&id| is_map_input(graph, id)) {
        return Err(SessionError::HeterogeneousExecutionUnsupported {
            placement_summary:
                "Device programs accept only tensor ports. Select a Host region for map inputs"
                    .into(),
        });
    }
    if plugin.spec().contract().uses_symbolic_geometry() {
        // Explicit extents are currently certified only for whole programs.
        return Ok(DeviceSourceGeometry::ExplicitExtents);
    }
    // Mixed cuts bind only the source inputs they read. Unused declarations
    // remain in the session signature; a strict whole-program probe still
    // checks every declared port. Outputs also cover forwarded inputs.
    validate_static_values(
        graph,
        source_ports_requiring_fixed_geometry(graph).chain(graph.initializers().keys().copied()),
    )?;
    let mut geometry = DeviceSourceGeometry::Fixed;
    for (id, value) in graph.values().iter() {
        let shape = value.tensor_shape();
        if shape.is_none() && value.tensor_dtype().is_none() {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "Device value #{} ({}) must be a tensor; declare its tensor type or use a compatible Host provider",
                    id.0,
                    value.name.as_deref().unwrap_or("<unnamed>"),
                ),
            });
        }
        if shape.is_none_or(|shape| !nxrt_ir::is_fully_static(shape)) {
            geometry = DeviceSourceGeometry::PrivateShapes;
        }
    }
    Ok(geometry)
}

pub(super) fn validate_mixed_tensor_graph(graph: &Graph) -> Result<()> {
    validate_top_level_tensor_graph(graph)?;
    validate_immutable_initializer_inputs(graph)
}

pub(super) fn validate_immutable_initializer_inputs(graph: &Graph) -> Result<()> {
    if graph.overridable_initializer_inputs().next().is_some() {
        return Err(SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: "mixed placement does not support overridable initializer inputs; \
                select a single provider that supports mutable parameter defaults, or export \
                immutable initializers"
                .into(),
        });
    }
    Ok(())
}

pub(super) fn is_map_reader(node: &nxrt_ir::Node) -> bool {
    nxrt_ep_api::capability::is_dict_vectorizer(&node.op_type, node.domain())
        || nxrt_ep_api::capability::is_cast_map(&node.op_type, node.domain())
}

pub(super) fn is_map_input(graph: &Graph, id: ValueId) -> bool {
    matches!(
        graph
            .value(id)
            .declared_type
            .as_ref()
            .and_then(|ty| ty.value.as_ref()),
        Some(nxrt_ir::onnx::type_proto::Value::MapType(_))
    ) && graph.inputs().contains(&id)
}

pub(super) fn validate_static_values(
    graph: &Graph,
    ids: impl IntoIterator<Item = ValueId>,
) -> Result<()> {
    for value_id in ids {
        // A map supplied by the caller has no byte-addressable boundary.
        if !is_map_input(graph, value_id) {
            static_region_value_shape(graph, value_id)?;
        }
    }
    Ok(())
}

pub(super) fn source_ports_requiring_fixed_geometry(
    graph: &Graph,
) -> impl Iterator<Item = ValueId> + '_ {
    let captured: HashSet<_> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let region_symbols = std::cell::OnceCell::new();
    graph
        .inputs()
        .iter()
        .copied()
        .filter(move |&id| {
            let value = graph.value(id);
            // An input can constrain a region's shape without being read.
            // Discover shared symbols only for otherwise unused dynamic ports.
            !graph.consumers(id).is_empty()
                || captured.contains(&id)
                || value.tensor_dtype().is_none()
                || value.tensor_shape().is_some_and(|shape| {
                    nxrt_ir::is_fully_static(shape)
                        || shape.iter().any(|dim| match dim {
                            nxrt_ir::Dim::Static(_) => false,
                            nxrt_ir::Dim::Symbolic(symbol) => region_symbols
                                .get_or_init(|| {
                                    graph
                                        .nodes()
                                        .keys()
                                        .flat_map(|node| output_symbols(graph, node))
                                        .collect::<HashSet<_>>()
                                })
                                .contains(symbol),
                        })
                })
        })
        .chain(graph.outputs().iter().copied())
}

/// Extend pins only where a symbolic edge rules out a fixed-port cut.
pub(crate) fn propagate_fixed_cut_pins(
    graph: &Graph,
    mut assignment: HashMap<NodeId, EpId>,
) -> Result<HashMap<NodeId, EpId>> {
    let mut pending: Vec<_> = assignment.keys().copied().collect();
    pending.sort_unstable_by_key(|node| std::cmp::Reverse(node.0));
    let mut visited = HashSet::new();
    while let Some(node) = pending.pop() {
        let ep = assignment[&node];
        let node = graph.node(node);
        for id in node
            .inputs()
            .iter()
            .flatten()
            .copied()
            .chain(node.output_values())
        {
            let value = graph.value(id);
            let Some(producer) = value.producer() else {
                continue;
            };
            if value
                .tensor_shape()
                .is_some_and(|shape| nxrt_ir::is_fully_static(shape))
                || !visited.insert(id)
            {
                continue;
            }
            for member in std::iter::once(producer).chain(graph.consumers(id)) {
                match assignment.entry(member) {
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(ep);
                        pending.push(member);
                    }
                    std::collections::hash_map::Entry::Occupied(entry) if *entry.get() != ep => {
                        return Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary: format!(
                                "pins would split non-fixed source value #{} ({}) between node #{} on EpId({}) and node #{} on EpId({}); specialize its shape or keep its producer and consumers on one provider",
                                id.0,
                                value.name.as_deref().unwrap_or("<unnamed>"),
                                node.id().0,
                                ep.0,
                                member.0,
                                entry.get().0,
                            ),
                        });
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(assignment)
}

pub(super) fn static_region_value_shape(graph: &Graph, id: ValueId) -> Result<Vec<usize>> {
    let value = graph.value(id);
    value
        .tensor_shape()
        .and_then(|shape| as_static_shape(shape))
        .ok_or_else(|| SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: format!(
                "value {} ({}) has unknown rank or symbolic shape {:?}; mixed execution requires \
                 fixed shapes for caller-owned buffers. Specialize this value or keep it private \
                 to a compiled region",
                id.0,
                value.name.as_deref().unwrap_or("<unnamed>"),
                value.shape()
            ),
        })
}

pub(super) fn validate_host_region_ports(
    graph: &Graph,
    ids: impl IntoIterator<Item = ValueId>,
) -> Result<()> {
    for id in ids {
        let value = graph.value(id);
        let shape = static_region_value_shape(graph, id)?;
        if BoundaryLayout::storage(value.dtype(), &shape).is_none() {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "Host region boundary value {} ({}) has unaddressable {:?} storage at shape \
                     {shape:?}; reduce its fixed dimensions or keep the value private to a compiled region",
                    id.0,
                    value.name.as_deref().unwrap_or("<unnamed>"),
                    value.dtype(),
                ),
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_top_level_tensor_graph(graph: &Graph) -> Result<()> {
    validate_tensor_program_boundary(graph, TensorProgram::Region)
}

#[derive(PartialEq, Eq)]
pub(super) enum TensorProgram {
    Region,
    WholeHost,
    RestoredDevice,
}

pub(super) fn validate_tensor_program_boundary(
    graph: &Graph,
    program: TensorProgram,
) -> Result<()> {
    let owns_bodies = program == TensorProgram::WholeHost;
    if !owns_bodies && !graph.subgraphs().is_empty() {
        return Err(SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: format!(
                "the graph contains {} control-flow subgraph body/bodies; the first execution \
                 slice supports only tensor-only acyclic graphs without If/Loop/Scan. Keep \
                 the graph on a single provider until child heterogeneous executors are implemented",
                graph.subgraphs().len()
            ),
        });
    }
    for (node_id, node) in graph.nodes().iter() {
        let domain = if node.domain().is_empty() {
            "ai.onnx"
        } else {
            node.domain()
        };
        let opset = graph.effective_opset(node).unwrap_or(u64::MAX);
        if !owns_bodies && crate::executor::is_control_flow_op(&node.op_type, node.domain()) {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "node {} ({domain}::{}@{opset}) is control flow; the first execution slice \
                     does not build heterogeneous child executors",
                    node_id.0, node.op_type
                ),
            });
        }
        if crate::executor::is_container_op(&node.op_type, node.domain())
            && !(program == TensorProgram::Region
                && is_map_reader(node)
                && node
                    .input_values()
                    .next()
                    .is_some_and(|id| is_map_input(graph, id)))
        {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "node {} ({domain}::{}@{opset}) uses a structural container operator; the first \
                     execution slice supports tensor values only",
                    node_id.0, node.op_type
                ),
            });
        }
        if program != TensorProgram::RestoredDevice
            && nxrt_loader::is_ep_context_op(&node.op_type, node.domain())
        {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "node {} ({domain}::{}@{opset}) is a compiled EPContext; the first execution \
                     slice cannot repartition an already-compiled provider context",
                    node_id.0, node.op_type
                ),
            });
        }
    }
    Ok(())
}
