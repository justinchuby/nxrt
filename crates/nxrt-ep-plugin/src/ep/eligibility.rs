use super::*;

// The shared kernel registry can execute OneHot-28, but that schema is
// standalone-only. Apply the same ceiling to ORT descriptors and callbacks.
pub(super) fn ort_schema_max_version(op_type: &str, domain: &str) -> Option<u64> {
    (op_type == "OneHot" && nxrt_ir::is_default_domain(domain))
        .then_some(nxrt_ep_api::one_hot::BF16_SINCE_VERSION - 1)
}

pub(in super::super) fn exceeded_ort_schema_max(node: &nxrt_ir::Node, opset: u64) -> Option<u64> {
    ort_schema_max_version(&node.op_type, node.domain()).filter(|&max| opset > max)
}

pub(super) fn ort_descriptor_end_version(entry: &KernelRegistryEntry) -> i32 {
    ort_schema_max_version(entry.op_type, entry.domain).map_or(entry.end_version, |max| {
        // CPU's v9 descriptor is otherwise open-ended. Once made finite, it
        // must not overlap v11 or ORT rejects the duplicate type constraints.
        let max = if entry.since_version == 9 { 10 } else { max };
        let max = i32::try_from(max).expect("ORT schema ceiling must fit the i32 version ABI");
        entry.end_version.min(max)
    })
}

pub(super) fn is_standard_bitshift(node: &nxrt_ir::Node) -> bool {
    node.op_type == "BitShift" && nxrt_ir::normalize_domain(node.domain()).is_empty()
}

pub(super) fn append_singleton_device_proposals(
    exported: &ExportedEp,
    view: &nxrt_ir::GraphView<'_>,
    reader: &OutboundGraphReader,
    deferred_shape_nodes: &[NodeIndex],
    claims: &mut Vec<nxrt_ep_api::abi::SubgraphClaim>,
) -> Result<(), String> {
    let graph = view.graph();
    if !graph.subgraphs().is_empty()
        || exported.device_initializer_ownership
            != crate::factory::DeviceInitializerOwnership::Governed
        || !exported.inventories_node_run_state
    {
        return Ok(());
    }
    let mut older = view
        .nodes()
        .filter(|&index| {
            let node = view.node(index);
            node.is_default_domain()
                && graph
                    .effective_opset(node)
                    .is_some_and(|opset| opset < nxrt_ir::TARGET_ONNX_OPSET)
        })
        .peekable();
    if older.peek().is_none() && deferred_shape_nodes.is_empty() {
        return Ok(());
    }
    let mut claimed: std::collections::HashSet<_> = claims
        .iter()
        .flat_map(|claim| claim.node_ids.iter().copied())
        .collect();
    let existing_claims = claims.len();
    let candidates = older
        .filter(|&index| {
            !claimed.contains(&view.node_id(index))
                && !crate::compile_optimizer::excludes_source(
                    view.node(index),
                    graph,
                    &exported.registry_entries,
                    exported.operator_exclusions,
                )
        })
        .map(|index| singleton_source_proposal(view, index))
        .filter_map(|claim| {
            if claim.output_values.is_empty() {
                return None;
            }
            let mut owned = Vec::new();
            for &id in &claim.input_values {
                if reader.source_initializer_ownership(id)? {
                    owned.push(id);
                } else if graph.is_initializer(id) {
                    return None;
                }
            }
            Some((claim, owned))
        });
    // Each private proof clones source arenas. Older graphs with many misses
    // still have the ordinary bounded singleton compatibility search.
    const MAX_METADATA_ONLY_DEVICE_PROBES: usize = 8;
    for (candidate, owned) in candidates.take(MAX_METADATA_ONLY_DEVICE_PROBES) {
        let mut region = graph
            .isolate_region(
                &candidate.node_ids,
                &candidate.input_values,
                &candidate.output_values,
            )
            .map_err(|error| error.to_string())?;
        // Owned initializers are source dependencies, not invocation ports.
        if !owned.is_empty() {
            region.set_inputs(
                candidate
                    .input_values
                    .iter()
                    .copied()
                    .filter(|id| !graph.is_initializer(*id))
                    .collect(),
            );
        }
        if exported.lower_device_region(&region, &owned)?.is_some() {
            claims.push(candidate);
        }
    }
    // Unchecked shape contents can decline at exact confirmation. Keep these
    // hints separate from independently executable neighbors.
    if !deferred_shape_nodes.is_empty() {
        claimed.extend(
            claims[existing_claims..]
                .iter()
                .flat_map(|claim| claim.node_ids.iter().copied()),
        );
        claims.extend(
            deferred_shape_nodes
                .iter()
                .copied()
                .filter(|&index| !claimed.contains(&view.node_id(index)))
                .map(|index| singleton_source_proposal(view, index))
                .filter(|claim| !claim.output_values.is_empty()),
        );
    }
    Ok(())
}

pub(super) fn singleton_source_proposal(
    view: &nxrt_ir::GraphView<'_>,
    index: NodeIndex,
) -> nxrt_ep_api::abi::SubgraphClaim {
    let source = nxrt_ep_api::SourceRegionClaim::from_membership(view, &[index], |n| n == index);
    nxrt_ep_api::abi::SubgraphClaim {
        ep_id: nxrt_ep_api::EpId(0),
        node_ids: source.node_ids,
        input_values: source.input_values,
        output_values: source.output_values,
        meta_def: None,
    }
}

pub(crate) fn query_plugin_capabilities(
    view: &nxrt_ir::GraphView<'_>,
    ep: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
    node_admissible: impl FnMut(NodeIndex, bool) -> bool,
) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::abi::SubgraphClaim>> {
    query_remaining_plugin_capabilities(view, ep, entries, exclusions, &[], node_admissible)
}

pub(super) fn query_remaining_plugin_capabilities(
    view: &nxrt_ir::GraphView<'_>,
    ep: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
    retained: &[&[nxrt_ir::NodeId]],
    mut node_admissible: impl FnMut(NodeIndex, bool) -> bool,
) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::abi::SubgraphClaim>> {
    nxrt_ep_api::abi::OrtGraphView::new(view).query_remaining_capabilities_filtered(
        ep,
        retained,
        |index, graph_kernel| {
            let node = view.node(index);
            // Exclude before partitioning so an unsupported node cannot take
            // supported neighbors out with it in the later registry filter.
            !excludes_schema_revision(exclusions, node)
                && plugin_bitshift_is_admissible(node, view.graph(), entries)
                && node_admissible(index, graph_kernel)
        },
    )
}

// Use the advertised dtype contract before grouping and again before native
// factory lookup. A schema cutoff would also exclude unsigned BitShift-28.
pub(in super::super) fn plugin_bitshift_is_admissible(
    node: &nxrt_ir::Node,
    graph: &nxrt_ir::Graph,
    entries: &[KernelRegistryEntry],
) -> bool {
    !is_standard_bitshift(node) || node_passes_dtype_filter(node, graph, entries)
}

pub(in super::super) fn verified_owned_packed_call(
    node: &nxrt_ir::Node,
    graph: &nxrt_ir::Graph,
    owned: &[nxrt_ir::ValueId],
) -> Option<Result<(), &'static str>> {
    use nxrt_ir::gguf_functions::{VerifiedGgufOp, parse_verified};
    let spec = parse_verified(node)?;
    if !matches!(
        spec,
        VerifiedGgufOp::PackedMulMat(_) | VerifiedGgufOp::PackedGetRows(_)
    ) {
        return None;
    }
    Some(check_owned_packed_call(node, graph, owned, spec))
}

pub(super) fn check_owned_packed_call(
    node: &nxrt_ir::Node,
    graph: &nxrt_ir::Graph,
    owned: &[nxrt_ir::ValueId],
    spec: nxrt_ir::gguf_functions::VerifiedGgufOp,
) -> Result<(), &'static str> {
    use nxrt_ir::gguf_functions::VerifiedGgufOp;
    let ([Some(first), Some(second)], [Some(result)]) = (node.inputs(), node.outputs()) else {
        return Err("expected exactly two present inputs and one result");
    };
    let (a, w, y) = (
        graph.value(*first),
        graph.value(*second),
        graph.value(*result),
    );
    if let VerifiedGgufOp::PackedGetRows(spec) = spec {
        let [rows, width] = spec.shape.as_slice() else {
            return Err("packed row gather requires a rank-two table");
        };
        let rows = usize::try_from(*rows).map_err(|_| "invalid packed table row count")?;
        let width = usize::try_from(*width).map_err(|_| "invalid packed table width")?;
        if spec.batch_dims != 0 || !matches!(w.dtype(), DataType::Int32 | DataType::Int64) {
            return Err("packed row gather requires unbatched INT32 or INT64 indices");
        }
        let metadata = nxrt_ir::dequantize_packed::Metadata::from_parts(
            spec.format,
            vec![rows, width],
            spec.output_dtype,
        )
        .map_err(|_| "invalid packed row gather dimensions")?;
        check_owned_packed_weight(*first, a, owned, metadata.packed_bytes())?;
        if y.dtype() != spec.output_dtype
            || !matches!(y.shape().split_last(), Some((last, prefix))
                if last.as_static() == Some(width) && prefix == w.shape())
        {
            return Err(
                "packed row gather result must match indices shape, row width, and verified dtype",
            );
        }
        return Ok(());
    }
    let VerifiedGgufOp::PackedMulMat(spec) = spec else {
        return Err("expected a verified canonical packed call");
    };
    let width = usize::try_from(spec.width).map_err(|_| "invalid packed projection width")?;
    let depth = usize::try_from(spec.depth).map_err(|_| "invalid packed projection depth")?;
    let metadata = nxrt_ir::dequantize_packed::Metadata::from_parts(
        spec.format,
        vec![width, depth],
        DataType::Float32,
    )
    .map_err(|_| "invalid packed projection dimensions")?;
    check_owned_packed_weight(*second, w, owned, metadata.packed_bytes())?;
    let Some((a_last, a_prefix)) = a.shape().split_last() else {
        return Err("activation must have a trailing projection dimension");
    };
    let Some((y_last, y_prefix)) = y.shape().split_last() else {
        return Err("result must have a trailing projection dimension");
    };
    if a.dtype() != spec.activation_dtype
        || y.dtype() != spec.output_dtype
        || a_last.as_static() != Some(depth)
        || y_last.as_static() != Some(width)
        || a_prefix != y_prefix
    {
        return Err("activation and result must match the verified dtype and projection geometry");
    }
    Ok(())
}

pub(super) fn check_owned_packed_weight(
    weight: nxrt_ir::ValueId,
    value: &nxrt_ir::Value,
    owned: &[nxrt_ir::ValueId],
    bytes: usize,
) -> Result<(), &'static str> {
    if !owned.contains(&weight) || value.dtype() != DataType::Uint8 {
        return Err("packed weight must be an owned immutable UINT8 initializer");
    }
    if value.shape() != [nxrt_ir::Dim::Static(bytes)] {
        return Err("packed initializer extent does not match the canonical function");
    }
    Ok(())
}

pub(super) fn has_resolved_output_dtypes(node: &nxrt_ir::Node, graph: &nxrt_ir::Graph) -> bool {
    node.output_values().all(|id| {
        graph
            .try_value(id)
            .is_some_and(|value| value.dtype() != DataType::Undefined)
    })
}

/// Check whether a node's input/output element types are all supported by the
/// corresponding registry entry. Returns `true` if the node should be claimed.
///
/// Fail-closed: returns `false` if the op has no registry entry, or if any
/// value has `DataType::Undefined`.
pub(crate) fn node_passes_dtype_filter(
    node: &nxrt_ir::Node,
    ir_graph: &nxrt_ir::Graph,
    entries: &[KernelRegistryEntry],
) -> bool {
    if entries.is_empty() {
        return true;
    }
    let domain = if is_standard_bitshift(node) {
        ""
    } else {
        node.domain()
    };
    let matching = entries
        .iter()
        .filter(|entry| entry.op_type == node.op_type && entry.domain == domain)
        .collect::<Vec<_>>();
    let entry = match ir_graph
        .effective_opset(node)
        .and_then(|version| i32::try_from(version).ok())
    {
        Some(version) if version > 0 => matching
            .into_iter()
            .filter(|entry| entry.since_version <= version && version <= entry.end_version)
            .max_by_key(|entry| entry.since_version),
        _ if matching.len() == 1 => matching.into_iter().next(),
        _ => None,
    };
    let Some(entry) = entry else {
        return false;
    };
    if node.is_default_domain() && node.op_type == "BitCast" {
        use nxrt_ir::opset26::{bit_cast_target, validate_bit_cast};
        let input = node
            .inputs()
            .first()
            .copied()
            .flatten()
            .and_then(|id| ir_graph.values().get(id));
        let output = node
            .outputs()
            .first()
            .copied()
            .flatten()
            .and_then(|id| ir_graph.values().get(id));
        if !matches!(
            (input, output, bit_cast_target(node)),
            (Some(x), Some(y), Ok(to)) if y.dtype() == to && validate_bit_cast(x.dtype(), to).is_ok()
        ) {
            return false;
        }
    }
    // The slot sets describe which types the op can use; the attribute selects
    // the one dtype this particular node produces.
    if node.is_default_domain() && node.op_type == "DequantizePacked" {
        let Ok(metadata) = nxrt_ir::dequantize_packed::Metadata::from_node(node) else {
            return false;
        };
        let output = node.outputs().first().copied().flatten();
        if output
            .and_then(|id| ir_graph.values().get(id))
            .map(|value| value.dtype())
            != Some(metadata.dtype())
        {
            return false;
        }
    }
    for (slot, input) in node.inputs().iter().enumerate() {
        let Some(vid) = input else { continue };
        let Some(value) = ir_graph.values().get(*vid) else {
            continue;
        };
        if value.dtype() == DataType::Undefined {
            return false;
        }
        // A per-slot constraint replaces the union for that position; without
        // it a mixed-dtype op is claimed for combinations its kernel rejects,
        // which turns a decline into a run-time failure.
        let allowed = entry
            .input_dtype_constraints
            .iter()
            .find(|(index, _)| *index == slot)
            .map_or(entry.supported_dtypes, |(_, dtypes)| *dtypes);
        if !allowed.contains(&value.dtype()) {
            return false;
        }
    }
    for (slot, &vid) in node.outputs().iter().enumerate() {
        let Some(vid) = vid else { continue };
        let Some(value) = ir_graph.values().get(vid) else {
            continue;
        };
        if value.dtype() == DataType::Undefined {
            return false;
        }
        let allowed = entry
            .output_dtype_constraints
            .iter()
            .find(|(index, _)| *index == slot)
            .map_or(entry.supported_dtypes, |(_, dtypes)| *dtypes);
        if !allowed.contains(&value.dtype()) {
            return false;
        }
    }
    true
}

pub(in super::super) fn shape_inference_reads_runtime_values(
    strategy: &crate::compute::ShapeInference,
    node: &nxrt_ir::Node,
) -> bool {
    use crate::compute::ShapeInference;

    match strategy {
        ShapeInference::NativeRegistry { shape_operands, .. } => !shape_operands.is_empty(),
        ShapeInference::SharedNative { node, .. } if node.op_type == "DFT" => {
            node.inputs().get(1).is_some_and(Option::is_some)
                || node.inputs().get(2).is_some_and(Option::is_some)
        }
        ShapeInference::ReductionFromInput { .. } | ShapeInference::SqueezeFromInput => {
            node.inputs().get(1).is_some_and(Option::is_some)
        }
        ShapeInference::SharedNative { .. }
        | ShapeInference::ReshapeData { .. }
        | ShapeInference::SliceData
        | ShapeInference::ConstantOfShape
        | ShapeInference::Expand
        | ShapeInference::Tile
        | ShapeInference::Window
        | ShapeInference::Compress { .. } => true,
        ShapeInference::Dft { .. } => {
            node.inputs().get(1).is_some_and(Option::is_some)
                || node.inputs().get(2).is_some_and(Option::is_some)
        }
        _ => false,
    }
}

pub(super) fn is_input_axes_unsqueeze(node: &nxrt_ir::Node, graph: &nxrt_ir::Graph) -> bool {
    node.is_default_domain()
        && node.op_type == "Unsqueeze"
        && graph
            .effective_opset(node)
            .is_some_and(|version| version >= 13)
}

pub(super) fn invalid_device_unsqueeze(
    node: &nxrt_ir::Node,
    graph: &nxrt_ir::Graph,
    shape: &crate::compute::ShapeInference,
) -> bool {
    if !is_input_axes_unsqueeze(node, graph) {
        return false;
    }
    let (
        [Some(data), Some(axes)],
        [Some(_)],
        crate::compute::ShapeInference::Unsqueeze { axes: planned },
    ) = (node.inputs(), node.outputs(), shape)
    else {
        return true;
    };
    !node.attributes.is_empty()
        || !graph.is_constant_initializer(*axes)
        || graph.value(*data).tensor_shape().is_none_or(|shape| {
            nxrt_ir::shape_transform::unsqueeze(shape, planned, nxrt_ir::Dim::Static(1)).is_err()
        })
}

/// Preserve each output's own type. An omitted operand has no SSA value, so
/// only a declared or inferred type fact for that exact schema/slot can type its scratch.
pub(super) fn compiled_output_dtypes(
    node: &nxrt_ir::Node,
    graph: &nxrt_ir::Graph,
    requires_scratch: bool,
    absent_dtype: impl Fn(usize) -> Option<DataType>,
) -> Result<Vec<DataType>, String> {
    node.outputs().iter().enumerate().map(|(slot, value)| {
        if let Some(value) = value {
            return Ok(graph.value(*value).dtype());
        }
        let dtype = absent_dtype(slot).unwrap_or(DataType::Undefined);
        if !requires_scratch || dtype != DataType::Undefined {
            return Ok(dtype);
        }
        Err(format!(
            "node #{} ('{}::{}') absent output slot {slot} has no resolved element type; expose this slot's ORT type information or add a schema inference rule before compiling scratch storage",
            node.id().0, node.domain(), node.op_type,
        ))
    }).collect()
}

/// ORT's exact slot declaration wins; otherwise use a resolved schema fact.
/// Neither an unknown rule nor an unresolved tensor type can type scratch.
pub(super) fn resolve_absent_output_dtype(
    slot: usize,
    declared: Option<DataType>,
    inferred: Option<&[Option<DataType>]>,
) -> Option<DataType> {
    declared
        .filter(|&dtype| dtype != DataType::Undefined)
        .or_else(|| {
            inferred
                .and_then(|dtypes| dtypes.get(slot))
                .copied()
                .flatten()
        })
        .filter(|&dtype| dtype != DataType::Undefined)
}
