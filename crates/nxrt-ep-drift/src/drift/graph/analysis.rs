//! Discover physical tensor layouts and compatible projections.
use super::*;

// A published state can also feed the next transition. Both endpoints
// must accept the flat wire. Keep the logical layout for other readers.
fn published_state(graph: &Graph, id: ValueId, subgroup: bool) -> bool {
    if !graph.value(id).is_graph_output() {
        return false;
    }
    let uses = graph.uses(id);
    let [(reader, 3)] = uses.as_slice() else {
        return uses.is_empty();
    };
    let next = graph.node(*reader);
    if !graph.subgraphs().is_empty() || !next.overload.is_empty() || next.has_runtime_artifact() {
        return false;
    }
    let version = graph.effective_opset(next).unwrap_or(0);
    if crate::causal_conv::matches(next, version) {
        return graph.value(id).shape().len() == 3;
    }
    if !crate::linear_attention::matches(next, version) {
        return false;
    }
    let Some(query) = next.inputs().first().copied().flatten() else {
        return false;
    };
    let (Ok(spec), Ok(query), Ok(state)) = (
        crate::linear_attention::Spec::parse(next, version),
        logical_shape(graph, query),
        logical_shape(graph, id),
    ) else {
        return false;
    };
    spec.graph_state_wire(&query, &state, subgroup).is_some()
}

pub(super) fn recurrent_boundary_layouts(
    graph: &Graph,
    subgroup: bool,
) -> Result<HashMap<ValueId, Tensor>> {
    let mut layouts = HashMap::new();
    for node in graph.nodes().values() {
        let opset = graph.effective_opset(node).unwrap_or(0);
        let convolution = crate::causal_conv::matches(node, opset);
        let linear_attention = crate::linear_attention::matches(node, opset);
        if !(convolution || linear_attention)
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
        {
            continue;
        }
        if convolution {
            let valid_gather = node
                .inputs()
                .first()
                .copied()
                .flatten()
                .zip(node.inputs().get(1).copied().flatten())
                .zip(node.inputs().get(3).copied().flatten())
                .and_then(|((x_id, w_id), past_id)| {
                    let spec = crate::causal_conv::Spec::parse(node, opset).ok()?;
                    let x_shape = logical_shape(graph, x_id).ok()?;
                    let w_shape = logical_shape(graph, w_id).ok()?;
                    let past_shape = logical_shape(graph, past_id).ok()?;
                    let [1, channels, length] = *x_shape.as_slice() else {
                        return None;
                    };
                    let [wc, 1, 4] = *w_shape.as_slice() else {
                        return None;
                    };
                    if wc != channels
                        || length < 2
                        || channels % 4 != 0
                        || !spec.supports_single_token_prefix(4)
                        || spec
                            .geometry(&x_shape, &w_shape, None, Some(&past_shape))
                            .ok()
                            .is_none_or(|[b, _, _, k, h, d]| b != 1 || k != 4 || h != 3 || d != 1)
                    {
                        return None;
                    }
                    let y_id = node.outputs().first().copied().flatten()?;
                    if graph.outputs().contains(&x_id) || graph.outputs().contains(&y_id) {
                        return None;
                    }
                    if node
                        .input_values()
                        .chain(node.output_values())
                        .any(|id| graph.value(id).dtype() != DataType::Float32)
                    {
                        return None;
                    }
                    let in_t = graph.node(graph.value(x_id).producer()?);
                    let &[(out_tid, 0)] = graph.uses(y_id).as_slice() else {
                        return None;
                    };
                    let out_t = graph.node(out_tid);
                    let is_perm_021 = |n: &Node| {
                        n.is_default_domain()
                            && n.op_type == "Transpose"
                            && n.overload.is_empty()
                            && !n.has_runtime_artifact()
                            && n.attributes.len() == 1
                            && n.attr("perm").and_then(|a| a.as_ints()) == Some(&[0, 2, 1])
                    };
                    if !is_perm_021(in_t) || !is_perm_021(out_t) {
                        return None;
                    }
                    let ([Some(src_val)], [Some(out_val)]) = (in_t.inputs(), out_t.outputs())
                    else {
                        return None;
                    };
                    let expected_tm = [1, length, channels];
                    if logical_shape(graph, *src_val).ok().as_deref()
                        != Some(expected_tm.as_slice())
                        || logical_shape(graph, *out_val).ok().as_deref()
                            != Some(expected_tm.as_slice())
                    {
                        return None;
                    }
                    match_conv_valid_gather(graph, node, x_id, past_id, 3)
                })
                .filter(|(vt_id, ..)| graph.value(*vt_id).name.as_deref() == Some("valid_tokens"));
            let past = node.inputs().get(3).copied().flatten().filter(|id| {
                if !graph.inputs().contains(id)
                    || graph.outputs().contains(id)
                    || node.input_values().filter(|other| other == id).count() != 1
                {
                    return false;
                }
                let consumers = graph.consumers(*id);
                if consumers.as_slice() == [node.id()] {
                    return true;
                }
                valid_gather.is_some_and(|(_, _, concat_id, _, _)| {
                    consumers.len() == 2
                        && consumers.contains(&node.id())
                        && consumers.contains(&concat_id)
                })
            });
            let present = valid_gather
                .map(|(_, gather_out, ..)| gather_out)
                .or_else(|| node.outputs().get(1).copied().flatten())
                .filter(|&id| published_state(graph, id, subgroup));
            for id in past.into_iter().chain(present) {
                let shape = logical_shape(graph, id)?;
                if graph.value(id).dtype() == DataType::Float32
                    && shape.len() == 3
                    && let Some(words) = nxrt_ir::checked_numel(&shape)
                        .and_then(|n| i32::try_from(n).ok())
                        .filter(|&n| n > 0 && n <= i32::MAX - 3)
                {
                    layouts.insert(id, Tensor::new([1, 1, 1, words], Scalar::F32)?);
                }
            }
        } else {
            let past = node.inputs().get(3).copied().flatten().filter(|id| {
                graph.inputs().contains(id)
                    && !graph.outputs().contains(id)
                    && graph.consumers(*id).as_slice() == [node.id()]
                    && node.input_values().filter(|other| other == id).count() == 1
            });
            let present = node
                .outputs()
                .get(1)
                .copied()
                .flatten()
                .filter(|&id| published_state(graph, id, subgroup));
            let trajectory_out = node
                .outputs()
                .get(2)
                .copied()
                .flatten()
                .filter(|id| graph.outputs().contains(id) && graph.consumers(*id).is_empty());
            let spec = crate::linear_attention::Spec::parse(node, opset)
                .map_err(|error| unsupported(node, error))?;
            let Some(query) = node.inputs().first().copied().flatten() else {
                continue;
            };
            let query_shape = logical_shape(graph, query)?;
            for id in past.into_iter().chain(present) {
                if graph.value(id).dtype() == DataType::Float32
                    && let Some(wire) =
                        spec.graph_state_wire(&query_shape, &logical_shape(graph, id)?, subgroup)
                {
                    layouts.insert(id, Tensor::new(wire, Scalar::F32)?);
                }
            }
            if let Some(traj_id) = trajectory_out
                && graph.value(traj_id).dtype() == DataType::Float32
                && subgroup
                && query_shape.get(1).copied().unwrap_or(0) > 1
            {
                let traj_shape = logical_shape(graph, traj_id)?;
                if let &[b, _s, h, k, v] = traj_shape.as_slice()
                    && spec.supports_prefill_simd_sum(&[b, h, k, v])
                    && let Some(words) = nxrt_ir::checked_numel(&traj_shape)
                        .and_then(|n| i32::try_from(n).ok())
                        .filter(|&n| n > 0 && n <= i32::MAX - 3)
                {
                    layouts.insert(traj_id, Tensor::new([1, 1, 1, words], Scalar::F32)?);
                }
            }
        }
    }
    Ok(layouts)
}

pub(super) fn channels_last_filter(graph: &Graph, conv: &Node) -> Option<(NodeId, ValueId)> {
    let matched = nxrt_ir::conv::channels_last_filter(graph, conv)?;
    is_graph_conv_or_transpose(graph, conv).then_some(matched)
}

// The GEMV reads original [N,K] rows. The transpose can be omitted only
// when this MatMul exclusively consumes it and its wire shapes match the shader.
pub(super) fn direct_matmul_source(
    graph: &Graph,
    transpose: &Node,
) -> Option<(NodeId, ValueId, i32)> {
    let plain = |node: &Node, op| {
        node.is_default_domain()
            && node.op_type == op
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
    };
    if !matrix_swap(transpose) {
        return None;
    }
    let ([Some(right)], [Some(view)]) = (transpose.inputs(), transpose.outputs()) else {
        return None;
    };
    if graph.outputs().contains(view) {
        return None;
    }
    let uses = graph.uses(*view);
    let [(consumer, 1)] = uses.as_slice() else {
        return None;
    };
    let matmul = graph.node(*consumer);
    let ([Some(left), Some(_)], [Some(output)]) = (matmul.inputs(), matmul.outputs()) else {
        return None;
    };
    if !plain(matmul, "MatMul")
        || !matmul.attributes.is_empty()
        || [left, right, view, output]
            .into_iter()
            .any(|&id| graph.value(id).dtype() != DataType::Float32)
        || logical_shape(graph, *right).ok()?.len() != 2
    {
        return None;
    }
    let [1, 1, rows, inner] = tensor(graph, *left).ok()?.shape() else {
        return None;
    };
    let [1, 1, columns, rhs_inner] = tensor(graph, *right).ok()?.shape() else {
        return None;
    };
    // Do not consume a transpose if the physical call would be declined
    // later (including an explicitly strided output).
    let candidate = crate::fused_matmul::TransposedProduct {
        left: *left,
        right: *right,
        output: *output,
        trans_b: 1,
    };
    if !nxrt_ep_api::registry::KernelSpec::admits(
        &crate::fused_matmul::DenseProduct,
        &candidate,
        graph,
    ) {
        return None;
    }
    const SHORT_PREFILL_ROWS: i32 = 16;
    (rows <= SHORT_PREFILL_ROWS
        && inner == rhs_inner
        && inner <= i32::MAX - 128
        && tensor(graph, *output).ok()?.shape() == [1, 1, rows, columns])
    .then_some((*consumer, *right, rows))
}

#[derive(Clone, Copy)]
pub(super) enum ProjectionRhs {
    Transposed(ValueId),
    Column,
}

#[derive(Clone, Copy)]
pub(super) struct ProjectionPort {
    pub(super) weights: ValueId,
    pub(super) rhs: ProjectionRhs,
    pub(super) layout: Tensor,
    pub(super) output: ValueId,
}

// A [K, 1] column and a [1, K] row have identical dense storage. A
// singleton-axis transpose can disappear before projection pairing.
fn column_projection(graph: &Graph, node: &Node) -> Option<(ValueId, ProjectionPort)> {
    if !node.is_default_domain()
        || node.op_type != "MatMul"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || !node.attributes.is_empty()
    {
        return None;
    }
    let ([Some(left), Some(rhs)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    if !graph.inputs().contains(rhs)
        || graph.value(*rhs).producer().is_some()
        || graph.outputs().contains(rhs)
        || graph.uses(*rhs).len() != 1
        || [left, rhs, output]
            .into_iter()
            .any(|&id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let [1, 1, rows, inner] = tensor(graph, *left).ok()?.shape() else {
        return None;
    };
    // The ordered column kernel handles one row and complete 8-float4 tiles.
    // Multi-row MatMul keeps its native prefill accumulation.
    if rows != 1
        || inner % 32 != 0
        || logical_shape(graph, *rhs).ok()? != [inner as usize, 1]
        || tensor(graph, *output).ok()?.shape() != [1, 1, rows, 1]
    {
        return None;
    }
    Some((
        *left,
        ProjectionPort {
            weights: *rhs,
            rhs: ProjectionRhs::Column,
            layout: Tensor::new([1, 1, 1, inner], Scalar::F32).ok()?,
            output: *output,
        },
    ))
}

// Static matrix views can share the original binding. Shape inference
// supplies the logical matrix shape and the backing must cover it exactly.
pub(super) fn projection_input(g: &Graph, rhs: ValueId) -> Option<ValueId> {
    let input = if let Some(id) = g.value(rhs).producer() {
        let n = g.node(id);
        let [Some(data), Some(shape)] = n.inputs() else {
            return None;
        };
        if !n.is_default_domain()
            || n.op_type != "Reshape"
            || !n.overload.is_empty()
            || n.has_runtime_artifact()
            || !g.is_constant_initializer(*shape)
        {
            return None;
        }
        *data
    } else {
        rhs
    };
    (g.inputs().contains(&input)
        && g.value(input).dtype() == DataType::Float32
        && tensor(g, input).ok()?.bytes == tensor(g, rhs).ok()?.bytes)
        .then_some(input)
}

pub(super) fn pair_ordered_matmuls(
    selection: &mut selection::Selection<'_>,
    mut enabled: impl FnMut(fixed::ProjectionPair) -> bool,
    graph: &Graph,
    order: &[NodeId],
    separate: &mut HashMap<NodeId, ValueId>,
    skipped: &mut std::collections::HashSet<NodeId>,
) -> Result<HashMap<NodeId, [ProjectionPort; 2]>> {
    if separate.is_empty() {
        return Ok(HashMap::new());
    }
    let mut by_activation = HashMap::<_, Vec<_>>::new();
    for &id in order {
        let node = graph.node(id);
        let Some(&right) = separate.get(&id) else {
            if !skipped.contains(&id)
                && let Some((left, port)) = column_projection(graph, node)
            {
                by_activation.entry(left).or_default().push((id, port));
            }
            continue;
        };
        let left = node.inputs()[0].expect("validated MatMul input");
        let output = node.outputs()[0].expect("validated MatMul output");
        // Both banks must be available before the first projection.
        let Some(weights) = projection_input(graph, right) else {
            continue;
        };
        let layout = tensor(graph, right)?;
        by_activation.entry(left).or_default().push((
            id,
            ProjectionPort {
                weights,
                rhs: ProjectionRhs::Transposed(right),
                layout,
                output,
            },
        ));
    }
    let mut paired = HashMap::new();
    for group in by_activation.into_values() {
        let [(first, a), (second, b)] = group.as_slice() else {
            continue;
        };
        // The two projections share a ready activation and independent weights.
        // Emit both at the first projection, whichever output is ordered first.
        let (wide, gate) = if tensor(graph, a.output)?.shape()[3] == 1 {
            (b, a)
        } else {
            (a, b)
        };
        let [1, 1, rows, columns] = tensor(graph, wide.output)?.shape() else {
            continue;
        };
        if columns < 4
            || (matches!(gate.rhs, ProjectionRhs::Column) && columns % 4 != 0)
            || tensor(graph, gate.output)?.shape() != [1, 1, rows, 1]
            || graph.outputs().contains(&gate.output)
        {
            continue;
        }
        let uses = graph.uses(gate.output);
        let [(sigmoid, 0)] = uses.as_slice() else {
            continue;
        };
        let node = graph.node(*sigmoid);
        let [Some(output)] = node.outputs() else {
            continue;
        };
        if !node.is_default_domain()
            || node.op_type != "Sigmoid"
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || !node.attributes.is_empty()
            || node.inputs() != [Some(gate.output)]
            || graph.value(*output).dtype() != DataType::Float32
            || tensor(graph, *output)?.shape() != [1, 1, rows, 1]
        {
            continue;
        }
        let ports = [
            *wide,
            ProjectionPort {
                output: *output,
                ..*gate
            },
        ];
        let x = graph.node(*first).inputs()[0].expect("validated projection");
        let op = fixed::ProjectionPair::from_ports(x, ports);
        // A fixed pair defines both outputs. A dead branch is absent
        // from the visible boundary and cannot be contracted.
        if !op.admitted(graph)
            || [op.scores, op.gate]
                .into_iter()
                .any(|v| !selection.exposed(v) && graph.consumers(v).is_empty())
        {
            continue;
        }
        let transposes = [*first, *second].into_iter().filter_map(|id| {
            let rhs = graph.node(id).inputs()[1]?;
            graph
                .value(rhs)
                .producer()
                .filter(|&id| graph.node(id).op_type == "Transpose")
        });
        if !selection.commit(
            selection::Candidate::new(*first, [*second, *sigmoid].into_iter().chain(transposes))
                .publish([op.scores, op.gate]),
            skipped,
            || enabled(op),
        ) {
            continue;
        }
        paired.insert(*first, ports);
        separate.remove(first);
        separate.remove(second);
    }
    if graph_timer().is_some() {
        eprintln!("drift-ordered-pairs count={}", paired.len());
    }
    Ok(paired)
}

// Only the K/V ports know how to read a flat cache. Optional mask holes
// and nonpad_kv_seqlen do not change those ports. Appending past state or
// returning present state requires a different layout contract.
fn attention_reader(graph: &Graph, node: &Node) -> bool {
    !node.has_runtime_artifact()
        && node.overload.is_empty()
        && (crate::attention::AttentionSpec::parse(node, graph.effective_opset(node).unwrap_or(0))
            .is_some()
            || matches!(fixed::select(graph, node), Some(fixed::Kernel::Sparse(_))))
}

fn flat_attention_port(graph: &Graph, node: &Node, slot: u32) -> bool {
    matches!(slot, 1 | 2)
        // The private fifth input is the tail of the sparse key list,
        // whereas ONNX Attention uses this position for the past cache.
        && (!node.is_default_domain() || node.inputs().iter().skip(4).take(2).all(Option::is_none))
        && matches!(node.outputs(), [Some(_)])
        && attention_reader(graph, node)
}

// Share the symbolic alias decision with the concrete wire planner. An
// ordinary FP32 BHWC input cannot share its span with a writable output.
pub(super) fn flat_attention_cache(graph: &Graph, output: ValueId) -> bool {
    let uses = graph.uses(output);
    let Some(&(reader, _)) = uses.first() else {
        return false;
    };
    let node = graph.node(reader);
    uses.iter()
        .all(|&(id, slot)| id == reader && flat_attention_port(graph, node, slot))
        && node
            .inputs()
            .first()
            .copied()
            .flatten()
            .and_then(|query| graph.value(query).tensor_shape())
            .is_some_and(|shape| shape.len() == 4)
}

// Keep ONNX Attention's FP32 K/V signature while reading the original F16
// cache directly. Only elide casts whose results are private to these reads.
pub(super) fn packed_attention_casts(graph: &Graph) -> HashMap<ValueId, ValueId> {
    graph.nodes().values().filter_map(|cast| {
        let ([Some(input)], [Some(output)]) = (cast.inputs(), cast.outputs()) else {
            return None;
        };
        let in_dtype = graph.value(*input).dtype();
        let align = match in_dtype {
            DataType::Float16 => 8,
            DataType::Float8E4M3FN => 16,
            _ => return None,
        };
        if cast.has_runtime_artifact()
            || !cast.overload.is_empty()
            || crate::cast::cast_target(cast, graph.effective_opset(cast)?) != Some(DataType::Float32)
            || graph.value(*output).dtype() != DataType::Float32
            || graph.outputs().contains(output)
        {
            return None;
        }
        let shape = logical_shape(graph, *input).ok()?;
        // A growing cache starts with no storage. Attention treats empty
        // past ports as absent. Do not try to bind their private widening
        // casts, or apply this exception to the first nonempty decode.
        let empty_past = matches!(shape.as_slice(), [_, _, 0, _]);
        if (!empty_past && !matches!(shape.as_slice(), [1, _, _, width] if *width > 0 && width.is_multiple_of(align)))
            || shape != logical_shape(graph, *output).ok()?
        {
            return None;
        }
        let uses = graph.uses(*output);
        (!uses.is_empty() && uses.iter().all(|(id, slot)| {
            let node = graph.node(*id);
            if empty_past {
                matches!(slot, 4 | 5) && attention_reader(graph, node)
            } else {
                flat_attention_port(graph, node, *slot)
            }
        })).then_some((*output, *input))
    }).collect()
}

/// Both the combined and separate cache writers consume a flat past
/// and produce a flat result. Keep that layout across terminal ports so
/// the builder need not materialize two full-cache reshapes per writer.
/// This is an out-of-place layout decision, never evidence of donation.
pub(super) fn terminal_cache_layouts(graph: &Graph) -> Result<HashMap<ValueId, Tensor>> {
    let mut layouts = HashMap::new();
    if !graph.subgraphs().is_empty() {
        return Ok(layouts);
    }
    let mut bind = |past, present| -> Result<()> {
        if !graph.inputs().contains(&past)
            || graph.value(past).is_graph_output()
            || graph.initializer(past).is_some()
            || graph.num_uses(past) != 1
            || !graph.value(present).is_graph_output()
            || graph.num_uses(present) != 0
            || graph.value(past).dtype() != DataType::Float32
            || graph.value(present).dtype() != DataType::Float32
        {
            return Ok(());
        }
        let shape = logical_shape(graph, past)?;
        if shape != logical_shape(graph, present)?
            || !matches!(shape.as_slice(), [_, _, _, c] if c.is_multiple_of(4))
        {
            return Ok(());
        }
        if let Some(words) = nxrt_ir::checked_numel(&shape)
            .and_then(|n| i32::try_from(n).ok())
            .filter(|&n| n > 0 && n <= i32::MAX - 3)
        {
            let wire = Tensor::new([1, 1, 1, words], Scalar::F32)?;
            layouts.insert(past, wire);
            layouts.insert(present, wire);
        }
        Ok(())
    };
    for n in graph.nodes().values().filter(|n| {
        matches!(
            n.op_type.as_str(),
            "TensorScatter" | "ScatterElements" | "TensorScatterPair" | "ScatterElementsPair"
        )
    }) {
        let version = graph.effective_opset(n).unwrap_or(0);
        if crate::scatter::is_tensor_scatter(n, version)
            || crate::scatter::is_scatter_elements(n, version)
        {
            if let ([Some(past), ..], [Some(present)]) = (n.inputs(), n.outputs()) {
                bind(*past, *present)?;
            }
        } else if matches!(
            n.op_type.as_str(),
            "ScatterElementsPair" | "TensorScatterPair"
        ) {
            let (a, b, x, y) = match fixed::select(graph, n) {
                Some(fixed::Kernel::ElementsPair(op)) => {
                    (op.past_a, op.past_b, op.present_a, op.present_b)
                }
                Some(fixed::Kernel::TensorPair(op)) => {
                    (op.past_a, op.past_b, op.present_a, op.present_b)
                }
                _ => continue,
            };
            bind(a, x)?;
            bind(b, y)?;
        }
    }
    Ok(layouts)
}

pub(super) fn flat_scatter_cache_layouts(graph: &Graph) -> Result<HashMap<ValueId, Tensor>> {
    let mut layouts = HashMap::new();
    for node in graph.nodes().values() {
        let opset = graph.effective_opset(node).unwrap_or(0);
        let is_elements = crate::scatter::is_scatter_elements(node, opset);
        let is_tensor = crate::scatter::is_tensor_scatter(node, opset);
        if !is_elements && !is_tensor {
            continue;
        }
        let Some(Some(data)) = node.inputs().first() else {
            continue;
        };
        let [Some(output)] = node.outputs() else {
            continue;
        };
        if !graph.inputs().contains(data)
            || graph.outputs().contains(data)
            || graph.consumers(*data).as_slice() != [node.id()]
            || !graph.outputs().contains(output)
            || graph.value(*data).dtype() != DataType::Float32
            || graph.value(*output).dtype() != DataType::Float32
        {
            continue;
        }
        let consumers = graph.consumers(*output);
        let [consumer] = consumers.as_slice() else {
            continue;
        };
        let consumer = graph.node(*consumer);
        let shape = logical_shape(graph, *data)?;
        if shape != logical_shape(graph, *output)? {
            continue;
        }
        let axis = if is_tensor {
            crate::scatter::tensor_scatter_axis_mode(node, shape.len()).map(|(axis, _)| axis)
        } else {
            crate::scatter::elements_axis(node, shape.len())
        };
        let supported = match (shape.as_slice(), axis) {
            ([1, _, _, channels], Some(2)) => {
                channels.is_multiple_of(4) && flat_attention_cache(graph, *output)
            }
            ([1, _, channels], Some(1)) => {
                channels.is_multiple_of(4)
                    && consumer.is_default_domain()
                    && consumer.op_type == "Transpose"
                    && consumer.overload.is_empty()
                    && !consumer.has_runtime_artifact()
                    && consumer.inputs() == [Some(*output)]
                    && consumer.attributes.len() == 1
                    && consumer.attr("perm").and_then(|attr| attr.as_ints()) == Some(&[0, 2, 1])
            }
            _ => false,
        };
        if !supported {
            continue;
        }
        if let Some(words) = nxrt_ir::checked_numel(&shape)
            .and_then(|words| i32::try_from(words).ok())
            .filter(|&words| words > 0 && words <= i32::MAX - 3)
        {
            let wire = Tensor::new([1, 1, 1, words], Scalar::F32)?;
            layouts.insert(*data, wire);
            layouts.insert(*output, wire);
        }
    }
    Ok(layouts)
}

// A unit-axis transpose preserves the contiguous prefix consumed by a
// single-token convolution. Record the source before lowering Slice.
pub(super) fn conv_input_prefix(graph: &Graph, slice: &Node) -> Option<(NodeId, NodeId, ValueId)> {
    if !crate::slice::is_slice(slice, graph.effective_opset(slice)?)
        || !slice.overload.is_empty()
        || slice.has_runtime_artifact()
        || !slice.attributes.is_empty()
        || slice.inputs().len() != 4
        || constant_i64(graph, slice, 1).ok()?.as_slice() != [0]
        || !matches!(constant_i64(graph, slice, 3).ok()?.as_slice(), [-1] | [2])
    {
        return None;
    }
    let source = slice.inputs()[0]?;
    let [Some(prefix)] = slice.outputs() else {
        return None;
    };
    let [1, 1, full] = *logical_shape(graph, source).ok()?.as_slice() else {
        return None;
    };
    let [1, 1, channels] = *logical_shape(graph, *prefix).ok()?.as_slice() else {
        return None;
    };
    let [end] = *constant_i64(graph, slice, 2).ok()?.as_slice() else {
        return None;
    };
    if !(0 < channels
        && channels < full
        && i32::try_from(full).is_ok()
        && usize::try_from(end).ok()? == channels)
        || graph.value(source).dtype() != DataType::Float32
        || graph.value(*prefix).dtype() != DataType::Float32
        || graph.outputs().contains(prefix)
    {
        return None;
    }
    let uses = graph.uses(*prefix);
    let [(transpose, 0)] = uses.as_slice() else {
        return None;
    };
    let view = graph.node(*transpose);
    let [Some(view_output)] = view.outputs() else {
        return None;
    };
    if !view.is_default_domain()
        || view.op_type != "Transpose"
        || !view.overload.is_empty()
        || view.has_runtime_artifact()
        || view.attributes.len() != 1
        || view.attr("perm").and_then(|attr| attr.as_ints()) != Some(&[0, 2, 1])
        || logical_shape(graph, *view_output).ok()? != [1, channels, 1]
        || graph.outputs().contains(view_output)
    {
        return None;
    }
    let uses = graph.uses(*view_output);
    let [(conv, 0)] = uses.as_slice() else {
        return None;
    };
    let conv_node = graph.node(*conv);
    if !crate::causal_conv::matches(conv_node, graph.effective_opset(conv_node)?)
        || !conv_node.overload.is_empty()
        || conv_node.has_runtime_artifact()
    {
        return None;
    }
    let [_, _, taps] = *logical_shape(graph, conv_node.inputs().get(1).copied().flatten()?)
        .ok()?
        .as_slice()
    else {
        return None;
    };
    let spec =
        crate::causal_conv::Spec::parse(conv_node, graph.effective_opset(conv_node)?).ok()?;
    if !spec.supports_single_token_prefix(taps) {
        return None;
    }
    Some((*conv, *transpose, source))
}

// A single-token convolution transposes only unit axes before its channel slices.
#[allow(clippy::type_complexity)]
pub(super) fn conv_channel_parts(
    graph: &Graph,
    output: ValueId,
) -> Option<(NodeId, [(NodeId, ValueId, i32); 3])> {
    let [1, channels, 1] = *logical_shape(graph, output).ok()?.as_slice() else {
        return None;
    };
    if graph.outputs().contains(&output) {
        return None;
    }
    let uses = graph.uses(output);
    let [(transpose, 0)] = uses.as_slice() else {
        return None;
    };
    let node = graph.node(*transpose);
    let [Some(view)] = node.outputs() else {
        return None;
    };
    if !node.is_default_domain()
        || node.op_type != "Transpose"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || node.attributes.len() != 1
        || node.attr("perm").and_then(|attr| attr.as_ints()) != Some(&[0, 2, 1])
        || logical_shape(graph, *view).ok()? != [1, 1, channels]
        || graph.outputs().contains(view)
    {
        return None;
    }
    Some((*transpose, token_channel_parts(graph, *view, 1, channels)?))
}

pub(super) fn token_channel_parts<const N: usize>(
    graph: &Graph,
    view: ValueId,
    length: usize,
    channels: usize,
) -> Option<[(NodeId, ValueId, i32); N]> {
    if nxrt_optimizer::selection::observable(graph, view)
        || graph.value(view).dtype() != DataType::Float32
    {
        return None;
    }
    let mut slices = Vec::new();
    for (id, slot) in graph.uses(view) {
        let slice = graph.node(id);
        if slot != 0
            || !crate::slice::is_slice(slice, graph.effective_opset(slice)?)
            || !slice.overload.is_empty()
            || slice.has_runtime_artifact()
            || slice.inputs().len() != 4
            || !matches!(constant_i64(graph, slice, 3).ok()?.as_slice(), [-1] | [2])
        {
            return None;
        }
        let [Some(part)] = slice.outputs() else {
            return None;
        };
        let [start] = *constant_i64(graph, slice, 1).ok()?.as_slice() else {
            return None;
        };
        let [end] = *constant_i64(graph, slice, 2).ok()?.as_slice() else {
            return None;
        };
        let (start, end) = (usize::try_from(start).ok()?, usize::try_from(end).ok()?);
        let width = end.checked_sub(start)?;
        if width == 0
            || !width.is_multiple_of(4)
            || graph.value(*part).dtype() != DataType::Float32
            || logical_shape(graph, *part).ok()? != [1, length, width]
        {
            return None;
        }
        slices.push((start, end, (id, *part, i32::try_from(width).ok()?)));
    }
    slices.sort_unstable_by_key(|&(start, _, _)| start);
    let slices: [_; N] = slices.try_into().ok()?;
    let mut next = 0;
    for &(start, end, _) in &slices {
        if start != next {
            return None;
        }
        next = end;
    }
    (next == channels).then(|| slices.map(|(_, _, part)| part))
}

// A sole static reshape can consume the convolution directly in head layout.
pub(super) fn conv_part_reshape(
    graph: &Graph,
    part: ValueId,
    width: i32,
) -> Option<(NodeId, ValueId, [i32; 2])> {
    if graph.outputs().contains(&part) {
        return None;
    }
    let uses = graph.uses(part);
    let [(id, 0)] = uses.as_slice() else {
        return None;
    };
    let reshape = graph.node(*id);
    let ([Some(_), Some(shape)], [Some(output)]) = (reshape.inputs(), reshape.outputs()) else {
        return None;
    };
    if !reshape.is_default_domain()
        || reshape.op_type != "Reshape"
        || !reshape.overload.is_empty()
        || reshape.has_runtime_artifact()
        || !reshape.attributes.is_empty()
        || !graph.is_constant_initializer(*shape)
        || graph.value(*output).dtype() != DataType::Float32
    {
        return None;
    }
    let [1, 1, heads, depth] = tensor(graph, *output).ok()?.shape() else {
        return None;
    };
    (heads > 1 && depth > 0 && depth % 4 == 0 && heads.checked_mul(depth) == Some(width))
        .then_some((*id, *output, [heads, depth]))
}

// Track the permutation separately when a scalar gate transpose feeds
// only a shape view and that view feeds only recurrence.
pub(super) fn recurrent_gate_transposes(
    graph: &Graph,
) -> Result<HashMap<ValueId, (ValueId, [i32; 2])>> {
    let mut gates = HashMap::new();
    for recurrence in graph.nodes().values() {
        let opset = graph.effective_opset(recurrence).unwrap_or(0);
        if !crate::linear_attention::matches(recurrence, opset)
            || !recurrence.overload.is_empty()
            || recurrence.has_runtime_artifact()
        {
            continue;
        }
        let spec = crate::linear_attention::Spec::parse(recurrence, opset)
            .map_err(|error| unsupported(recurrence, error))?;
        let valid_where_pair = match_la_valid_where_pair(graph, recurrence, None);
        for slot in [4, 5] {
            let Some(heads) = spec.scalar_gate_heads(slot) else {
                continue;
            };
            let Some(mut gate) = recurrence.inputs().get(slot).copied().flatten() else {
                continue;
            };
            let mut consumer_id = recurrence.id();
            let mut consumer_slot = slot as u32;
            if graph.outputs().contains(&gate)
                || graph.uses(gate).as_slice() != [(consumer_id, consumer_slot)]
            {
                continue;
            }
            if let Some(ref pair) = valid_where_pair {
                let (wid, inner) = if slot == 4 {
                    (pair.decay_where, pair.decay_inner)
                } else {
                    (pair.beta_where, pair.beta_inner)
                };
                gate = inner;
                consumer_id = wid;
                consumer_slot = 1;
                if graph.outputs().contains(&gate)
                    || graph.uses(gate).as_slice() != [(consumer_id, consumer_slot)]
                {
                    continue;
                }
            }
            let Some(view) = graph.value(gate).producer().map(|id| graph.node(id)) else {
                continue;
            };
            let [Some(transposed), Some(_)] = view.inputs() else {
                continue;
            };
            if !view.is_default_domain()
                || view.op_type != "Reshape"
                || !view.overload.is_empty()
                || view.has_runtime_artifact()
                || graph.outputs().contains(transposed)
                || graph.uses(*transposed).as_slice() != [(view.id(), 0)]
            {
                continue;
            }
            let Some(op) = graph.value(*transposed).producer().map(|id| graph.node(id)) else {
                continue;
            };
            let [Some(source)] = op.inputs() else {
                continue;
            };
            if !op.is_default_domain()
                || op.op_type != "Transpose"
                || !op.overload.is_empty()
                || op.has_runtime_artifact()
                || op.outputs() != [Some(*transposed)]
                || op.attributes.len() != 1
                || op.attr("perm").and_then(nxrt_ir::Attribute::as_ints) != Some(&[0, 1, 3, 2, 4])
                || [*source, *transposed, gate]
                    .iter()
                    .any(|&id| graph.value(id).dtype() != DataType::Float32)
            {
                continue;
            }
            let source_shape = logical_shape(graph, *source)?;
            let [1, rows, groups, channels, 1] = source_shape.as_slice() else {
                continue;
            };
            if groups.checked_mul(*channels) != Some(heads)
                || logical_shape(graph, *transposed)? != [1, *rows, *channels, *groups, 1]
                || logical_shape(graph, gate)? != [1, *rows, heads]
                || *groups <= 1
                || *channels <= 1
            {
                continue;
            }
            let (Ok(groups), Ok(channels)) = (i32::try_from(*groups), i32::try_from(*channels))
            else {
                continue;
            };
            gates.insert(*transposed, (gate, [groups, channels]));
        }
    }
    Ok(gates)
}

pub(super) fn half_cast_input(graph: &Graph, value: ValueId) -> Option<(ValueId, DataType)> {
    if graph.value(value).dtype() != DataType::Float32
        || nxrt_optimizer::selection::observable(graph, value)
    {
        return None;
    }
    let prod_id = graph.value(value).producer()?;
    let prod = graph.node(prod_id);
    if !prod.is_default_domain()
        || !crate::cast::is_f32_cast(prod, graph.effective_opset(prod)?)
        || !prod.overload.is_empty()
        || prod.has_runtime_artifact()
    {
        return None;
    }
    let ([Some(raw_id)], [Some(out_id)]) = (prod.inputs(), prod.outputs()) else {
        return None;
    };
    if *out_id != value {
        return None;
    }
    let raw_dtype = graph.value(*raw_id).dtype();
    if !matches!(raw_dtype, DataType::BFloat16 | DataType::Float16) {
        return None;
    }
    let raw_shape = logical_shape(graph, *raw_id).ok()?;
    let numel = nxrt_ir::checked_numel(&raw_shape)?;
    if raw_shape != logical_shape(graph, value).ok()? || numel == 0 || !numel.is_multiple_of(2) {
        return None;
    }
    Some((*raw_id, raw_dtype))
}
