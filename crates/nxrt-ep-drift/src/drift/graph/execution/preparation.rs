use super::*;

pub(in super::super) fn infer_shapes(graph: &mut Graph) -> Result<()> {
    use nxrt_shape_inference::{InferenceRegistry, MergePolicy};
    let opsets = graph.opset_imports().clone();
    InferenceRegistry::default_registry()
        .infer_graph(graph, &opsets, MergePolicy::Strict)
        .map_err(|error| invalid(format!("inferring specialized Drift graph shapes: {error}")))?;
    Ok(())
}

pub(in super::super) fn prepare_concrete(
    api: Api,
    graph: &Graph,
    chunk_limit: usize,
    row_compiler: Option<&RowIndexCompiler>,
) -> Result<Box<dyn Kernel>> {
    let device = Device::open_device(api, 0)?;
    Ok(Box::new(prepare_graph_kernel(
        device,
        graph,
        chunk_limit,
        &[],
        row_compiler,
    )?))
}

/// Prune zero-element outputs, zero-element `Concat` operands, and unreachable
/// producer nodes from a concrete specialized graph before ML Drift compilation.
///
/// Omnimodal models (e.g. Mixture-of-Transformers world models with optional
/// audio/action branches) routinely specialize a shared fused subgraph where
/// active modality outputs are non-empty while inactive modality inputs/outputs
/// have a zero dimension. Dropping dead zero-element outputs and simplifying
/// `Concat` avoids compiling 0-byte Metal buffers/dispatches while keeping the
/// outer `graph.inputs` slot numbering intact.
pub(in super::super) fn prune_empty_branches(
    graph: &Graph,
    output_bytes: &[usize],
) -> Option<(Graph, Vec<usize>)> {
    let active_outputs: Vec<usize> = output_bytes
        .iter()
        .enumerate()
        .filter_map(|(slot, &bytes)| (bytes > 0).then_some(slot))
        .collect();
    let is_empty_value = |id: ValueId| {
        graph.value(id).tensor_shape().is_some_and(|shape| {
            shape
                .iter()
                .any(|dim| matches!(dim, nxrt_ir::Dim::Static(0)))
        })
    };
    let has_empty_concat_input = graph.nodes().values().any(|node| {
        node.is_default_domain()
            && node.op_type == "Concat"
            && node.inputs().iter().flatten().any(|&id| is_empty_value(id))
    });
    if active_outputs.len() == graph.outputs().len() && !has_empty_concat_input {
        return None;
    }

    let mut pruned = graph.clone();
    pruned.set_outputs(
        active_outputs
            .iter()
            .map(|&slot| graph.outputs()[slot])
            .collect(),
    );

    // Drop zero-element inputs from Concat nodes using `replace_node` so IR
    // producer/consumer link metadata stays consistent. A Concat with one
    // surviving non-empty input lowers cleanly as Identity without renumbering
    // output ValueIds.
    let concat_rewrites: Vec<(NodeId, Node)> = pruned
        .nodes()
        .iter()
        .filter_map(|(node_id, node)| {
            if !node.is_default_domain() || node.op_type != "Concat" {
                return None;
            }
            let surviving: Vec<Option<ValueId>> = node
                .inputs()
                .iter()
                .copied()
                .filter(|opt| opt.is_some_and(|id| !is_empty_value(id)))
                .collect();
            if surviving.len() < node.inputs().len() && !surviving.is_empty() {
                let mut updated = node.clone();
                if surviving.len() == 1 {
                    updated.op_type = "Identity".to_string();
                    updated.attributes.clear();
                }
                let updated = updated.with_inputs(surviving);
                Some((node_id, updated))
            } else {
                None
            }
        })
        .collect();
    for (node_id, updated) in concat_rewrites {
        pruned.replace_node(node_id, updated);
    }

    // Empty token batches have no recurrent updates. Once empty boundary
    // outputs are retired, the only live result can be the unchanged state.
    // Check the concrete contract before pruning its Q/K/V producers.
    let mut carries = Vec::new();
    for (id, node) in pruned.nodes().iter() {
        let version = pruned.effective_opset(node).unwrap_or(0);
        if !node.is_default_domain() || !crate::linear_attention::matches(node, version) {
            continue;
        }
        let Some(past) = node.inputs().get(3).copied().flatten() else {
            continue;
        };
        let Some(state) = node.outputs().get(1).copied().flatten() else {
            continue;
        };
        if node.outputs().iter().enumerate().any(|(slot, value)| {
            slot != 1
                && value.is_some_and(|v| {
                    !is_empty_value(v)
                        || !pruned.uses(v).is_empty()
                        || pruned.outputs().contains(&v)
                })
        }) || pruned.value(state).dtype() != pruned.value(past).dtype()
            || pruned.value(state).tensor_shape() != pruned.value(past).tensor_shape()
        {
            continue;
        }
        let Some(query) = node.inputs().first().copied().flatten() else {
            continue;
        };
        if pruned
            .value(query)
            .shape()
            .get(1)
            .and_then(|d| d.as_static())
            != Some(0)
        {
            continue;
        }
        let Ok(spec) = crate::linear_attention::Spec::parse(node, version) else {
            continue;
        };
        if node.inputs().iter().flatten().any(|&v| {
            pruned
                .value(v)
                .tensor_shape()
                .and_then(|s| nxrt_ir::as_static_shape(s))
                .is_none()
        }) {
            continue;
        }
        let mut shapes = Vec::new();
        let mut dtypes = Vec::new();
        for slot in node.inputs() {
            if let Some(v) = slot {
                let value = pruned.value(*v);
                shapes.push(value.shape().to_vec());
                dtypes.push(value.dtype());
            } else {
                shapes.push(Vec::new());
                dtypes.push(DataType::Undefined);
            }
        }
        if spec.validate(&shapes, &dtypes).is_ok() {
            carries.push((id, Node::new(id, "Identity", vec![Some(past)], vec![state])));
        }
    }
    for (id, carry) in carries {
        pruned.replace_node(id, carry);
    }

    // Backward reachability DCE from `pruned.outputs()`.
    let mut producer: HashMap<ValueId, NodeId> = HashMap::new();
    for (node_id, node) in pruned.nodes().iter() {
        for &out_id in node.outputs() {
            if let Some(out_id) = out_id {
                producer.insert(out_id, node_id);
            }
        }
    }
    let mut live_nodes: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    let mut worklist: Vec<ValueId> = pruned.outputs().to_vec();
    while let Some(val_id) = worklist.pop() {
        if let Some(&node_id) = producer.get(&val_id)
            && live_nodes.insert(node_id)
        {
            for &inp in pruned.node(node_id).inputs() {
                if let Some(inp_id) = inp {
                    worklist.push(inp_id);
                }
            }
        }
    }
    let dead: Vec<NodeId> = pruned
        .nodes()
        .keys()
        .filter(|id| !live_nodes.contains(id))
        .collect();
    // Preserve runtime index bounds validation: do not prune a dead indexing
    // node if its index operand is non-empty (it could still reject an invalid
    // runtime index even when the data/output tensor has zero elements).
    for &id in &dead {
        let node = pruned.node(id);
        let index_slot = if node.op_type == "RotaryEmbedding" {
            Some(3usize)
        } else if node.op_type == "TensorScatter" {
            Some(2usize)
        } else if matches!(
            node.op_type.as_str(),
            "Gather" | "GatherND" | "GatherElements" | "ScatterElements" | "ScatterND"
        ) || crate::packed_codecs::is_dequantize_gather(
            node,
            pruned.effective_opset(node).unwrap_or(0),
        ) {
            Some(1usize)
        } else {
            None
        };
        if let Some(slot) = index_slot
            && node
                .inputs()
                .get(slot)
                .copied()
                .flatten()
                .is_some_and(|idx| !is_empty_value(idx))
        {
            return None;
        }
    }
    if !dead.is_empty() {
        pruned.remove_nodes(&dead);
    }

    Some((pruned, active_outputs))
}

pub(in super::super) fn prepare_graph_kernel(
    device: Device,
    graph: &Graph,
    chunk_limit: usize,
    aliased_outputs: &[bool],
    row_compiler: Option<&RowIndexCompiler>,
) -> Result<GraphKernel> {
    prepare_with_filters(
        device,
        graph,
        chunk_limit,
        aliased_outputs,
        row_compiler,
        &|_| false,
    )
}

pub(in super::super) fn prepare_with_filters(
    device: Device,
    graph: &Graph,
    chunk_limit: usize,
    aliased_outputs: &[bool],
    row_compiler: Option<&RowIndexCompiler>,
    shifted_filters: &dyn Fn(usize) -> bool,
) -> Result<GraphKernel> {
    let capabilities = device.info()?.capabilities;
    if !whole_graph_capable(capabilities) {
        return Err(invalid(
            "whole graph needs a transferable device with host-visible boundary buffers",
        ));
    }
    let shapes = |ports: &[ValueId]| {
        ports
            .iter()
            .map(|&id| {
                let dtype = graph.value(id).dtype();
                let shape = logical_shape(graph, id)?;
                let bytes = nxrt_ir::checked_expected_bytes(dtype, &shape)
                    .ok_or_else(|| invalid("whole graph boundary byte size overflows"))?;
                Ok((dtype, shape, bytes))
            })
            .collect::<Result<Vec<_>>>()
    };
    let input_meta = shapes(graph.inputs())?;
    let output_meta = shapes(graph.outputs())?;
    let input_bytes: Vec<usize> = input_meta.iter().map(|(_, _, b)| *b).collect();
    let output_bytes: Vec<usize> = output_meta.iter().map(|(_, _, b)| *b).collect();
    let input_shapes: Vec<(DataType, Vec<usize>)> =
        input_meta.into_iter().map(|(d, s, _)| (d, s)).collect();
    let output_shapes: Vec<(DataType, Vec<usize>)> =
        output_meta.into_iter().map(|(d, s, _)| (d, s)).collect();
    let pruned_storage;
    let active_outputs: Vec<usize>;
    let pruned_aliased: Vec<bool>;
    let (compile_target, compile_aliased) =
        if let Some((pruned, active)) = prune_empty_branches(graph, &output_bytes) {
            pruned_aliased = active
                .iter()
                .map(|&slot| aliased_outputs.get(slot).copied().unwrap_or(false))
                .collect();
            active_outputs = active;
            pruned_storage = pruned;
            (&pruned_storage, pruned_aliased.as_slice())
        } else {
            active_outputs = (0..output_shapes.len()).collect();
            (graph, aliased_outputs)
        };
    // A graph specialization fixes physical K capacity, never the live
    // per-batch lengths. Check each external vector once before submission,
    // even when many layers share it, and use the tightest capacity.
    let mut length_limits = std::collections::BTreeMap::<usize, usize>::new();
    for node in compile_target
        .nodes()
        .values()
        .filter(|n| n.is_default_domain() && n.op_type == "Attention")
    {
        let Some(lengths) = node.inputs().get(6).copied().flatten() else {
            continue;
        };
        let Some(slot) = compile_target.inputs().iter().position(|&v| v == lengths) else {
            continue;
        };
        let key = node
            .inputs()
            .get(1)
            .copied()
            .flatten()
            .ok_or_else(|| invalid("missing Attention key"))?;
        let capacity = match logical_shape(compile_target, key)?.as_slice() {
            [_, time, _] | [_, _, time, _] => *time,
            _ => return Err(invalid("Attention key must have rank 3 or 4")),
        };
        if compile_target.value(lengths).dtype() != DataType::Int64 {
            return Err(invalid("Attention lengths must be INT64"));
        }
        length_limits
            .entry(slot)
            .and_modify(|n| *n = (*n).min(capacity))
            .or_insert(capacity);
    }
    let (executable, index_status, bindings, row_bindings) = compile_graph(
        shifted_filters,
        &device,
        compile_target,
        chunk_limit,
        compile_aliased,
        row_compiler,
    )?;
    let mut staged_inputs: Vec<_> = input_shapes
        .iter()
        .zip(&input_bytes)
        .map(|((dtype, _), &bytes)| {
            *dtype == DataType::Bool || has_half_word_padding(*dtype, bytes)
        })
        .collect();
    for (port, (slot, range)) in bindings.iter().enumerate() {
        if row_bindings
            .iter()
            .any(|plan| port == plan.first_port || port == plan.first_port + 1)
        {
            continue;
        }

        let bytes = input_bytes[*slot];
        if input_shapes[*slot].0 == DataType::Bool {
            if range.start == 0 && range.end == bytes && bytes.is_multiple_of(4) {
                staged_inputs[*slot] = false;
            } else if range.start != 0 || bytes.checked_mul(4) != Some(range.end) {
                return Err(invalid(
                    "whole graph BOOL inputs require complete packed words or one word per element",
                ));
            }
            continue;
        }
        if executable.inputs[port].half_prefix {
            if range.start != 0
                || bytes.checked_add(16) != Some(range.end)
                || !bytes.is_multiple_of(16)
            {
                return Err(invalid(
                    "shifted half filter requires a padded full-vector port",
                ));
            }
            continue;
        }
        if range.end > bytes
            && !(staged_inputs[*slot]
                && range.start == 0
                && range.end.checked_sub(bytes) == Some(2))
        {
            return Err(invalid(format!(
                "whole graph input {slot} has {bytes} host bytes but needs wire range {range:?}; choose a compatible graph input layout"
            )));
        }
    }
    for (&slot, port) in active_outputs.iter().zip(&executable.outputs) {
        let bytes = output_bytes[slot];
        if port.bytes != bytes
            && !(has_half_word_padding(output_shapes[slot].0, bytes)
                && port.bytes.checked_sub(bytes) == Some(2))
        {
            return Err(invalid(format!(
                "whole graph output {slot} has {bytes} host bytes but needs {} wire bytes; choose a compatible graph output layout",
                port.bytes
            )));
        }
    }
    let import_host = capabilities & u64::from(ffi::NXRT_DRIFT_FFI_IMPORT_HOST) != 0;
    let mapped_slots = if import_host {
        mapped_weight_slots(compile_target)
            .into_iter()
            .filter(|slot| {
                !staged_inputs[*slot]
                    && bindings
                        .binary_search_by_key(slot, |(bound, _)| *bound)
                        .is_ok()
            })
            .collect()
    } else {
        Vec::new()
    };
    // If a mapped filter is rebound to plain host data the wire port
    // includes padding and must never borrow that shorter host slice.
    for ((slot, _), port) in bindings.iter().zip(&executable.inputs) {
        staged_inputs[*slot] |= port.half_prefix;
    }
    let weight_inputs = graph
        .inputs()
        .iter()
        .map(|&id| graph.initializers().contains_key(&id))
        .collect();
    let subgroup = capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0;
    let state_layouts = recurrent_boundary_layouts(compile_target, subgroup)?;
    let boundary_pair = |node: &Node, input_port, output_port| {
        let past = node.inputs().get(input_port).copied().flatten()?;
        let present = node.outputs().get(output_port).copied().flatten()?;
        let input = compile_target.inputs().iter().position(|&id| id == past)?;
        let exec_output = compile_target
            .outputs()
            .iter()
            .position(|&id| id == present)?;
        let outer_output = active_outputs[exec_output];
        Some((past, present, input, outer_output, exec_output))
    };
    let mut state_pairs = Vec::new();
    for node in compile_target.nodes().values() {
        let opset = compile_target.effective_opset(node).unwrap_or(0);
        let state_kind = if crate::linear_attention::matches(node, opset) {
            Some(StateKind::Recurrent)
        } else if crate::causal_conv::matches(node, opset) {
            Some(StateKind::Convolution)
        } else {
            None
        };
        if let Some(kind) = state_kind {
            if let Some((past, present, input, output, exec_output)) = boundary_pair(node, 3, 1)
                && let (Some(past_layout), Some(present_layout)) =
                    (state_layouts.get(&past), state_layouts.get(&present))
                && past_layout.shape() == present_layout.shape()
                && logical_shape(compile_target, past)? == logical_shape(compile_target, present)?
            {
                state_pairs.push(StatePair {
                    input,
                    output,
                    exec_output,
                    kind,
                });
            }
        } else if crate::attention::AttentionSpec::parse(node, opset).is_some() {
            for (input_port, output_port) in [(4, 1), (5, 2)] {
                if let Some((past, present, input, output, exec_output)) =
                    boundary_pair(node, input_port, output_port)
                    && compile_target.value(past).dtype() == DataType::Float32
                    && compile_target.value(present).dtype() == DataType::Float32
                    && let (Ok(past_shape), Ok(present_shape)) = (
                        logical_shape(compile_target, past),
                        logical_shape(compile_target, present),
                    )
                    && let ([pb, ph, pl, pw], [nb, nh, nl, nw]) =
                        (past_shape.as_slice(), present_shape.as_slice())
                    && (pb, ph, pw) == (nb, nh, nw)
                    && nl >= pl
                {
                    state_pairs.push(StatePair {
                        input,
                        output,
                        exec_output,
                        kind: StateKind::Attention,
                    });
                }
            }
        }
    }
    let inputs: Vec<_> = (0..executable.inputs.len()).map(|_| None).collect();
    let outputs = (0..executable.outputs.len()).map(|_| None).collect();
    let mut is_mapped_slot = vec![false; input_shapes.len()];
    for &slot in &mapped_slots {
        if let Some(flag) = is_mapped_slot.get_mut(slot) {
            *flag = true;
        }
    }
    let mut is_compact_bank = vec![false; input_shapes.len()];
    for plan in &row_bindings {
        if let Some(flag) = is_compact_bank.get_mut(plan.bank_slot) {
            *flag = true;
        }
    }
    Ok(GraphKernel {
        repack_bytes: 0,
        constants: vec![false; input_shapes.len()],
        input_shapes,
        input_bytes,
        staged_inputs,
        output_shapes,
        output_bytes,
        active_outputs,
        mapped_slots,
        is_mapped_slot,
        is_compact_bank,
        bindings,
        weight_inputs,
        state_pairs,
        index_status,
        length_limits: length_limits.into_iter().collect(),
        execution: Mutex::new(GraphExecution {
            history: HashMap::new(),
            device,
            executable,
            resident: vec![false; inputs.len()],
            inputs,
            outputs,
            row_bindings,
            recurrent: HashMap::new(),
            mappings: Vec::new(),
        }),
    })
}
