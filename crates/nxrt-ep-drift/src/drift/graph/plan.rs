//! Closed decisions for one immutable graph revision. No input ports or
//! shaders are created here. Decisions requiring concrete builder values
//! stay in emission and must still pass the same ownership checks.
use super::*;
use std::collections::HashSet;
pub(super) struct FusedConvLa {
    pub(super) conv_x: ValueId,
    pub(super) conv_w: ValueId,
    pub(super) conv_past: ValueId,
    pub(super) conv_present: ValueId,
    pub(super) channels: i32,
    pub(super) q_eps_bits: u32,
    pub(super) k_eps_bits: u32,
    pub(super) value_view: Option<([i32; 3], bool)>,
}
pub(super) struct TokenMajorConv {
    pub(super) src: ValueId,
    pub(super) out: ValueId,
    pub(super) valid_present: Option<(ValueId, ValueId)>,
}

mod combine_projections;
mod gates;
pub(crate) use gates::FuseGatedRms;
mod linear_attention;
mod pair_quantized;
mod projections;
mod routed_experts;
mod state_updates;
mod terminal_math;
mod terminal_regions;
pub(super) struct Writeback {
    pub(super) gate: Option<(ValueId, i32, u32, u32)>,
    pub(super) rms: Option<FlatStreamRms>,
    pub(super) combined: Option<ValueId>,
}
pub(super) struct Recurrence {
    pub(super) fused_conv_la: Option<FusedConvLa>,
    pub(super) paired_recurrent_l2: Option<[(ValueId, u32, ValueId); 2]>,
    pub(super) fused_recurrent_gates: Option<FusedRecurrentGatePlan>,
    pub(super) la_valid_tokens: Option<(ValueId, ValueId, ValueId)>,
    pub(super) fused_la_gated_rms: Option<GatedRms>,
}
/// One lowering decision per anchor. Compound kernels can emit multiple dispatches. Keep uncommon payloads off the
/// linear schedule so a plain ONNX node never pays for the largest kernel.
pub(super) struct Step {
    pub(super) anchor: NodeId,
    pub(super) op: Operation,
}
pub(super) enum Operation {
    Reserved,

    Fixed(NodeId),
    SampleLogits,
    ConvPrefix((NodeId, NodeId, ValueId, i32)),
    CausalConv,
    Recurrence,
    Attention(Box<crate::attention::AttentionSpec>),
    View,
    Layout,
    Standard,
}

pub(super) struct LoweringPlan<'g> {
    pub(super) program: super::emission::private::Revision<'g>,
    pub(super) steps: Vec<Step>,
    pub(super) layout: Layout<'g>,
}
pub(super) struct Layout<'g> {
    pub(super) l2_sources: HashSet<ValueId>,
    pub(super) fused_visibility_bound: bool,
    pub(super) matcher: MatchSession<'g>,
    pub(super) recurrent_layouts: HashMap<ValueId, Tensor>,
    pub(super) flat_cache_layouts: HashMap<ValueId, Tensor>,
    pub(super) tail_layouts: crate::drift::tail_state::TailLayouts,
    pub(super) packed_cache_casts: HashMap<ValueId, ValueId>,
    pub(super) packed_update_casts: HashMap<ValueId, ValueId>,
    pub(super) half_conv_casts: HashMap<ValueId, ValueId>,
    pub(super) in_place_scatter_outputs: HashSet<ValueId>,
    pub(super) gate_views: HashMap<ValueId, (ValueId, [i32; 2])>,
    pub(super) skipped_views: HashSet<NodeId>,
    pub(super) selection: selection::Selection<'g>,
    pub(super) conv_norm_pairs: HashMap<[ValueId; 2], ([u32; 2], [ValueId; 2])>,
    pub(super) ordered_weight_layouts: HashMap<ValueId, Tensor>,
    pub(super) bounded_decode_keys: usize,
    pub(super) parallel_mask_bounds: bool,
    pub(super) aliased_inputs: HashSet<ValueId>,
    pub(super) graph: &'g Graph,
    pub(super) subgroup: bool,
}
/// Only discovery owns speculative matches. Each family retains the
/// typed participants needed by subsequent compound upgrades.
struct Discovery<'g> {
    order: Vec<NodeId>,
    layout: Layout<'g>,
    projection: projections::Candidates,
    gate: gates::Candidates,
    quantized: pair_quantized::Candidates,
    sequence: linear_attention::Candidates,
    expert: routed_experts::Candidates,
    state: state_updates::Candidates,
    terminal: terminal_regions::Candidates,
}
impl<'g> Layout<'g> {
    fn new(graph: &'g Graph, order: &[NodeId], subgroup: bool) -> Result<Self> {
        let selection = selection::Selection::new(graph, order);
        let matcher = MatchSession::new(graph)
            .map_err(|error| invalid(format!("indexing Drift whole-graph IR patterns: {error}")))?;
        // A mixed partition can contain a lowered pair alongside ordinary
        // nodes. Reconstruct direct bank bindings on both compiler entries.
        let mut ordered_weight_layouts = HashMap::new();
        for node in graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "DenseSwiGLU")
        {
            let Some(fixed::Kernel::Dense(op)) = fixed::select(graph, node) else {
                continue;
            };
            if let Some(bank) = op.bank(graph) {
                for w in [op.gate, op.up] {
                    if graph.inputs().contains(&w)
                        && graph.num_uses(w) == 1
                        && !selection::observable(graph, w)
                    {
                        ordered_weight_layouts.insert(w, bank);
                    }
                }
            }
        }
        Ok(Self {
            l2_sources: Default::default(),
            fused_visibility_bound: Default::default(),
            matcher,
            recurrent_layouts: Default::default(),
            flat_cache_layouts: terminal_cache_layouts(graph)?,
            tail_layouts: Default::default(),
            packed_cache_casts: Default::default(),
            packed_update_casts: Default::default(),
            half_conv_casts: Default::default(),
            in_place_scatter_outputs: Default::default(),
            gate_views: Default::default(),
            skipped_views: Default::default(),
            selection,
            conv_norm_pairs: Default::default(),
            ordered_weight_layouts,
            bounded_decode_keys: Default::default(),
            parallel_mask_bounds: Default::default(),
            aliased_inputs: Default::default(),
            graph,
            subgroup,
        })
    }
}

// A decoded graph can contain malformed standard nodes even if every
// private call is valid. Verify the remaining views and arithmetic before planning.
pub(in crate::drift) fn replay_standard(graph: &Graph, n: &Node) -> Option<()> {
    if !n.is_default_domain()
        || !n.overload.is_empty()
        || n.has_runtime_artifact()
        || !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(graph, n)
    {
        return None;
    }
    let version = graph.effective_opset(n)?;
    let [Some(out)] = n.outputs() else {
        return None;
    };
    let shape = |id| {
        (graph.try_value(id)?.dtype() == DataType::Float32)
            .then(|| logical_shape(graph, id).ok())?
    };
    if (math29::parse(graph, n, version).is_some() || packed_swish(graph, n, version).is_some())
        && n.input_values()
            .chain(n.output_values())
            .all(|id| logical_shape(graph, id).is_ok())
    {
        return Some(());
    }
    if let Some(primitive) = pointwise(n, version) {
        let expected = match (primitive, n.inputs()) {
            (Pointwise::Unary(_) | Pointwise::Shader(_), [Some(x)]) => shape(*x)?,
            (Pointwise::Binary(_), [Some(x), Some(y)]) => {
                let (lhs, rhs) = (shape(*x)?, shape(*y)?);
                let dims = nxrt_ir::broadcast_shapes(&lhs, &rhs).ok()?;
                if dims.len() > 4 {
                    crate::folded_broadcast(&[&lhs, &rhs])?;
                }
                dims
            }
            _ => return None,
        };
        return (expected == shape(*out)?).then_some(());
    }
    if let [Some(x)] = n.inputs() {
        let supported = match n.op_type.as_str() {
            "Swish" => crate::elementwise::swish_alpha(n, version).is_some(),
            "Gelu" if version >= 20 => {
                n.attributes.is_empty()
                    || (n.attributes.len() == 1
                        && matches!(n.attr("approximate")?.as_str()?, "none" | "tanh"))
            }
            _ => false,
        };
        if supported {
            return (shape(*x)? == shape(*out)?).then_some(());
        }
    }
    if let [Some(gate), Some(up)] = n.inputs()
        && nxrt_ir::standard_math::gated(n, version).is_some()
        && math29::standalone(graph, n)
    {
        let dims = shape(*gate)?;
        return (dims == shape(*up)? && dims == shape(*out)?).then_some(());
    }
    if terminal_math::accepts(graph, n, version, *out) {
        return Some(());
    }
    if version < 14 {
        return None;
    }
    if is_static_view(n) || matches!(n.op_type.as_str(), "Concat" | "Transpose") {
        return replay_view(graph, n, version, *out);
    }
    if !n.attributes.is_empty()
        && !(n.op_type == "Cast" && n.attributes.len() == 1 && n.attr("to").is_some())
    {
        return None;
    }
    let expected = match (n.op_type.as_str(), n.inputs()) {
        ("Greater", [Some(x), Some(y)])
            if graph.value(*x).dtype() == DataType::Int64
                && graph.value(*y).dtype() == DataType::Int64
                && graph.value(*out).dtype() == DataType::Bool =>
        {
            let dims = nxrt_ir::broadcast_shapes(
                &logical_shape(graph, *x).ok()?,
                &logical_shape(graph, *y).ok()?,
            )
            .ok()?;
            return (dims == logical_shape(graph, *out).ok()?).then_some(());
        }
        ("Cast", [Some(x)])
            if graph.value(*x).dtype() == DataType::Bool
                && crate::cast::cast_target(n, graph.effective_opset(n)?)
                    == Some(DataType::Float32) =>
        {
            logical_shape(graph, *x).ok()?
        }
        _ => return None,
    };
    (expected == shape(*out)?).then_some(())
}

// INT64 axes, shape targets and gate scalars may be Constant nodes. The typed
// consumer validates their payload. Omit a dispatch only for parameters
// with no observable result and no other readers.
pub(super) fn constant_parameter(g: &Graph, n: &Node) -> bool {
    let [Some(id)] = n.outputs() else {
        return false;
    };
    n.is_default_domain()
        && n.op_type == "Constant"
        && n.inputs().is_empty()
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
        && g.effective_opset(n).is_some_and(|v| v >= 13)
        && n.attributes.len() == 1
        && g.try_value(*id).is_some_and(|v| {
            v.dtype() == DataType::Int64
                || (v.dtype() == DataType::Float32 && g.consumers(*id).is_empty())
        })
        && !g.inputs().contains(id)
}

// Specialization may encode the final use as an attribute, leaving a dead literal.
fn fixed_parameter(g: &Graph, n: &Node) -> bool {
    let [Some(id)] = n.outputs() else {
        return false;
    };
    constant_parameter(g, n)
        && !selection::observable(g, *id)
        && g.uses(*id).iter().all(|&(user, slot)| {
            let reader = g.node(user);
            // replay_standard validates every view's payload and shape.
            // Only parameter slots can be omitted from the executable.
            if slot > 0 && is_static_view(reader) && reader.op_type != "Gather" {
                return true;
            }
            // Standard reductions read their axes at compile time. The
            // complete call is checked independently in replay_standard.
            if slot == 1 && graph_reduction(g, reader).is_some() {
                return true;
            }
            match fixed::select(g, reader) {
                Some(fixed::Kernel::SumSquares(op)) => op.axes == *id,
                Some(fixed::Kernel::Permuted(op)) => op.target == *id || op.flat == Some(*id),
                _ => false,
            }
        })
}

// Emission still verifies the actual weight spans and output geometry.
fn runtime_step(graph: &Graph, node: &Node, subgroup: bool) -> Option<Operation> {
    if node.domain() != nxrt_ir::RUNTIME_DOMAIN
        || !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(graph, node)
    {
        return None;
    }
    if subgroup && crate::sample_logits::accepts_graph(graph, node) {
        return Some(Operation::SampleLogits);
    }
    let version = graph.effective_opset(node)?;
    if crate::packed_matmul::admits_replay(graph, node, version).is_some() {
        return Some(Operation::Standard);
    }
    if !crate::packed_grouped::accepts_graph_at(node, version) {
        return None;
    }
    let [Some(y)] = node.outputs() else {
        return None;
    };
    if graph.try_value(*y)?.tensor_dtype()? != DataType::Float32 {
        return None;
    }
    let mut shapes = Vec::new();
    let mut types = Vec::new();
    for id in node.input_values() {
        let v = graph.try_value(id)?;
        shapes.push(v.tensor_shape()?.to_vec());
        types.push(v.tensor_dtype()?);
    }
    crate::packed_grouped::admit(node, &shapes, &types).ok()?;
    Some(Operation::Standard)
}

// A packed output head with a terminal Add and/or SampleLogits needs no
// source discovery. Emit each operation in order, preserving exposed logits.
// Multiple banks, gates and half projections with bias still need selection.
fn runtime_tail(graph: &Graph, subgroup: bool, order: &[NodeId]) -> Option<Vec<Step>> {
    let (&anchor, tail) = order.split_first()?;
    let head = graph.node(anchor);
    if head.op_type != nxrt_ir::packed_matmul::OP {
        return None;
    }
    let mut steps = Vec::with_capacity(order.len());
    steps.push(Step {
        anchor,
        op: runtime_step(graph, head, subgroup)?,
    });
    let mut value = head.output_values().next()?;
    for &anchor in tail {
        let node = graph.node(anchor);
        let op = if steps.len() == 1
            && node.is_default_domain()
            && node.op_type == "Add"
            && node.input_values().any(|id| id == value)
        {
            replay_standard(graph, node)?;
            Operation::Standard
        } else if steps.len() + 1 == order.len()
            && subgroup
            && crate::sample_logits::accepts_graph(graph, node)
            && node.inputs()[0] == Some(value)
        {
            Operation::SampleLogits
        } else {
            return None;
        };
        steps.push(Step { anchor, op });
        value = node.output_values().next()?;
    }
    Some(steps)
}

/// Replay typed calls, simple arithmetic, validated cache reads and state convolution. Other standard
/// nodes still need layout planning and source discovery. Never bypass
/// discovery for a plain standard graph.
pub(super) fn lowered(graph: &Graph, subgroup: bool) -> Result<Option<LoweringPlan<'_>>> {
    if graph.num_nodes() == 1
        && let Some((anchor, node)) = graph.nodes().iter().next()
        && let Some(op) = runtime_step(graph, node, subgroup)
    {
        let layout = Layout::new(graph, &[anchor], subgroup)?;
        let program = super::emission::private::Revision::borrowed(&layout.selection)?;
        return Ok(Some(LoweringPlan {
            layout,
            steps: vec![Step { anchor, op }],
            program,
        }));
    }
    let private = graph
        .nodes()
        .values()
        .any(|n| n.domain() == crate::drift::DRIFT_DOMAIN);
    let projection =
        |n: &Node| n.domain() == nxrt_ir::RUNTIME_DOMAIN && n.op_type == nxrt_ir::packed_matmul::OP;
    if !private && (!matches!(graph.num_nodes(), 2 | 3) || !graph.nodes().values().any(projection))
    {
        return Ok(None);
    }
    if graph
        .outputs()
        .iter()
        .any(|&id| graph.value(id).dtype() == DataType::Bool)
    {
        return Ok(None);
    }
    // A single private call does not prove that neighbouring source
    // expressions have been prepared. Preserve Swish and Snake opportunities
    // without running the pattern matcher on terminal arithmetic.
    if nxrt_optimizer::standard_fusion::LocalSwish::applicable(graph)
        || graph.nodes().values().any(|n| {
            n.is_default_domain()
                && n.op_type == "Sin"
                && n.output_values().any(|wave| {
                    graph.consumers(wave).iter().any(|&id| {
                        let square = graph.node(id);
                        square.is_default_domain()
                            && square.op_type == "Mul"
                            && square.inputs() == [Some(wave), Some(wave)]
                    })
                })
        })
    {
        return Ok(None);
    }
    let order = graph
        .topological_order()
        .map_err(|e| invalid(format!("Invalid lowered graph order: {e:?}")))?;
    // A packed head may consume an already lowered region. Require a
    // direct private producer and validate the entire suffix. A second
    // projection or a gate must still go through compound selection.
    let split = order
        .iter()
        .position(|&id| projection(graph.node(id)))
        .unwrap_or(order.len());
    let (prefix, suffix) = order.split_at(split);
    let tail = if let Some(&id) = suffix.first() {
        if !prefix.is_empty() {
            let activation = graph.node(id).inputs().first().copied().flatten();
            let producer = activation.and_then(|v| graph.try_value(v)?.producer());
            if producer.is_none_or(|p| graph.node(p).domain() != crate::drift::DRIFT_DOMAIN) {
                return Ok(None);
            }
        }
        let Some(steps) = runtime_tail(graph, subgroup, suffix) else {
            return Ok(None);
        };
        steps
    } else {
        Vec::new()
    };
    let packed = packed_attention_casts(graph);
    let filters = half_conv_weight_casts(graph);
    let mut samplers = HashSet::new();
    let mut convs = HashSet::new();
    let mut pairs = Vec::new();
    let mut parameters = HashSet::new();
    for &id in prefix {
        let n = graph.node(id);
        if fixed_parameter(graph, n)
            || matches!(n.outputs(), [Some(id)] if packed.contains_key(id) || filters.contains_key(id))
        {
            parameters.insert(n.id());
        } else if subgroup && crate::sample_logits::accepts_graph(graph, n) {
            samplers.insert(n.id());
        } else if n.overload.is_empty()
            && !n.has_runtime_artifact()
            && crate::causal_conv::admits_standard(n, graph)
        {
            // A state result may feed the next chunk directly.
            convs.insert(n.id());
        } else if n.is_default_domain() {
            if replay_standard(graph, n).is_none() {
                return Ok(None);
            }
        } else {
            match fixed::select(graph, n) {
                Some(fixed::Kernel::Pair(op)) => pairs.push(op),
                Some(fixed::Kernel::Routed(op)) => pairs.push(op.projection()),
                Some(_) => {}
                None => return Ok(None),
            }
        }
    }
    let mut layout = Layout::new(graph, &order, subgroup)?;
    layout.packed_cache_casts = packed;
    layout.half_conv_casts = filters;
    for op in pairs {
        layout.pair_layout(op.ports(graph)?)?;
    }
    let steps = prefix
        .iter()
        .copied()
        .filter(|id| !parameters.contains(id))
        .map(|anchor| Step {
            anchor,
            op: if samplers.contains(&anchor) {
                Operation::SampleLogits
            } else if convs.contains(&anchor) {
                Operation::CausalConv
            } else if graph.node(anchor).is_default_domain() {
                Operation::Standard
            } else {
                Operation::Fixed(anchor)
            },
        })
        .chain(tail)
        .collect();
    let program = super::emission::private::Revision::borrowed(&layout.selection)?;
    Ok(Some(LoweringPlan {
        layout,
        steps,
        program,
    }))
}

#[cfg(all(test, feature = "fusion-ablation", target_os = "macos"))]
thread_local! {
    pub(super) static DISCOVERIES:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};
}

pub(super) fn discover<'g>(
    graph: &'g Graph,
    device_info: &ffi::NxrtDriftDeviceInfo,
    subgroup: bool,
    aliased_outputs: &[bool],
    #[cfg(feature = "fusion-ablation")] api: &Api,
) -> Result<LoweringPlan<'g>> {
    #[cfg(all(test, feature = "fusion-ablation", target_os = "macos"))]
    DISCOVERIES.with(|n| n.set(n.get() + 1));
    if graph
        .outputs()
        .iter()
        .any(|&id| graph.value(id).dtype() == DataType::Bool)
    {
        return Err(invalid(
            "whole graph BOOL results cannot expose internal word storage",
        ));
    }
    let order = graph
        .topological_order()
        .map_err(|error| invalid(format!("ONNX graph order: {error:?}")))?;
    // Fusion upgrades can consume an entire stream call. Reject malformed
    // wire contracts before the upgrade can hide the original ports.
    for n in graph.nodes().values() {
        if n.domain() == crate::drift::DRIFT_DOMAIN
            && matches!(
                n.op_type.as_str(),
                "StreamProjectionSlices" | "StreamMix" | "StreamWriteback" | "IndexVisibility"
            )
            && fixed::select(graph, n).is_none()
        {
            return Err(unsupported(
                n,
                "invalid stream revision, attributes or tensor geometry. Rebuild the region from its source graph",
            ));
        }
    }
    let recurrent_layouts = recurrent_boundary_layouts(graph, subgroup)?;
    let flat_cache_layouts = flat_scatter_cache_layouts(graph)?;
    let tail_layouts = crate::drift::tail_state::TailLayouts::recognize(graph)?;

    let packed_cache_casts = packed_attention_casts(graph);
    let packed_update_casts = packed_scatter_casts(graph, aliased_outputs);
    let half_conv_casts = half_conv_weight_casts(graph);
    // Identify single-row fixed-KV ScatterElements whose input and output alias
    // the exact same live MetalSharedTensor so we can omit the input port and
    // update only the single target row in place (O(head_dim) instead of O(ctx)).
    let mut aliased_inputs: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    let mut in_place_scatter_outputs: std::collections::HashSet<ValueId> =
        std::collections::HashSet::new();
    for (out_slot, &out_id) in graph.outputs().iter().enumerate() {
        if !aliased_outputs.get(out_slot).copied().unwrap_or(false) {
            continue;
        }
        let Some(prod_id) = graph.value(out_id).producer() else {
            continue;
        };
        let prod = graph.node(prod_id);
        let opset = graph.effective_opset(prod).unwrap_or(0);
        if !prod.overload.is_empty() || prod.has_runtime_artifact() {
            continue;
        }
        let is_tensor_scatter = crate::scatter::is_tensor_scatter(prod, opset);
        let is_elements = crate::scatter::is_scatter_elements(prod, opset)
            && !prod
                .attr("reduction")
                .and_then(|v| v.as_str())
                .is_some_and(|r| r != "none");
        if !is_tensor_scatter && !is_elements {
            continue;
        }
        let (data, updates, indices_opt) = if is_tensor_scatter {
            match prod.inputs() {
                [Some(data), Some(updates)] => (*data, *updates, None),
                [Some(data), Some(updates), opt_idx] => (*data, *updates, *opt_idx),
                _ => continue,
            }
        } else {
            let [Some(data), Some(indices), Some(updates)] = prod.inputs() else {
                continue;
            };
            (*data, *updates, Some(*indices))
        };
        if !graph.inputs().contains(&data)
            || graph.outputs().contains(&data)
            || graph.uses(data).as_slice() != [(prod_id, 0)]
        {
            continue;
        }
        let dtype = graph.value(data).dtype();
        let narrow = packed_update_casts.contains_key(&updates);
        let dtype_ok = if is_tensor_scatter {
            matches!(
                (dtype, narrow),
                (DataType::Float16 | DataType::Float8E4M3FN, _)
                    | (DataType::Float32 | DataType::BFloat16, false)
            )
        } else {
            matches!(
                (dtype, narrow),
                (DataType::Float16 | DataType::Float8E4M3FN, true) | (DataType::Float32, false)
            )
        };
        if !dtype_ok {
            continue;
        }
        let (Ok(shape), Ok(upd_shape)) =
            (logical_shape(graph, data), logical_shape(graph, updates))
        else {
            continue;
        };
        let axis = if is_tensor_scatter {
            let Some((axis, _)) = crate::scatter::tensor_scatter_axis_mode(prod, shape.len())
            else {
                continue;
            };
            axis
        } else {
            let Some(axis) = crate::scatter::elements_axis(prod, shape.len()) else {
                continue;
            };
            axis
        };
        let upd_rows = upd_shape.get(axis).copied().unwrap_or(0);
        let index_ok = if is_tensor_scatter {
            upd_rows >= 1
                && upd_rows <= shape[axis]
                && indices_opt.is_none_or(|idx| {
                    graph.value(idx).dtype() == DataType::Int64
                        && logical_shape(graph, idx).is_ok_and(|s| s == [shape[0]])
                })
        } else {
            let indices = indices_opt.expect("ScatterElements indices");
            let idx_src = graph
                .value(indices)
                .producer()
                .and_then(|pid| {
                    let pn = graph.node(pid);
                    scatter_index_expand(graph, pn, graph.effective_opset(pn).unwrap_or(0))
                        .map(|(src, _, _)| src)
                })
                .unwrap_or(indices);
            let Ok(idx_shape) = logical_shape(graph, idx_src) else {
                continue;
            };
            upd_rows >= 1
                && logical_shape(graph, indices).ok().as_ref() == Some(&upd_shape)
                && shared_scatter_rows(&idx_shape, &upd_shape, axis)
        };
        let direct_metal_unified = cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && device_info.capabilities
                & u64::from(
                    ffi::NXRT_DRIFT_FFI_HOST_VISIBLE
                        | ffi::NXRT_DRIFT_FFI_IMPORT_HOST
                        | ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER,
                )
                == u64::from(
                    ffi::NXRT_DRIFT_FFI_HOST_VISIBLE
                        | ffi::NXRT_DRIFT_FFI_IMPORT_HOST
                        | ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER,
                );
        let lowered_output = flat_cache_layouts
            .get(&out_id)
            .copied()
            .or_else(|| tensor(graph, out_id).ok());
        let flat_output = lowered_output.is_some_and(|t| matches!(t.shape(), [1, 1, 1, _]));
        if direct_metal_unified
            && flat_output
            && index_ok
            && shape == logical_shape(graph, out_id).unwrap_or_default()
        {
            aliased_inputs.insert(data);
            in_place_scatter_outputs.insert(out_id);
        }
    }
    let gate_views = recurrent_gate_transposes(graph)?;
    let mut layout = Layout::new(graph, &order, subgroup)?;
    layout.recurrent_layouts = recurrent_layouts;
    layout.flat_cache_layouts.extend(flat_cache_layouts);
    layout.tail_layouts = tail_layouts;
    layout.packed_cache_casts = packed_cache_casts;
    layout.packed_update_casts = packed_update_casts;
    layout.half_conv_casts = half_conv_casts;
    layout.in_place_scatter_outputs = in_place_scatter_outputs;
    layout.gate_views = gate_views;
    layout.aliased_inputs = aliased_inputs;
    let mut plan = Discovery {
        order,
        layout,
        projection: Default::default(),
        gate: Default::default(),
        quantized: Default::default(),
        sequence: Default::default(),
        expert: Default::default(),
        state: Default::default(),
        terminal: Default::default(),
    };
    plan.projections(
        device_info,
        #[cfg(feature = "fusion-ablation")]
        api,
    )?;
    plan.gates(
        device_info,
        #[cfg(feature = "fusion-ablation")]
        api,
    )?;
    if subgroup && crate::drift::builder::supports_x(device_info, 32) {
        plan.pair_quantized(
            #[cfg(feature = "fusion-ablation")]
            api,
        )?;
        plan.linear_attention(
            device_info,
            #[cfg(feature = "fusion-ablation")]
            api,
        )?;
        plan.combine_projections(
            device_info,
            #[cfg(feature = "fusion-ablation")]
            api,
        )?;
        // QKV upgrades take priority. Only surviving pairs own their bias
        // operands. Store them on the wire before freezing the revision.
        for &id in &plan.order {
            if let Some(op) = plan
                .quantized
                .q8_kv_pairs
                .get_mut(&id)
                .or_else(|| plan.quantized.q8_qkv_gates.get_mut(&id).map(|(_, kv)| kv))
            {
                op.absorb_bias(
                    graph,
                    id,
                    &mut plan.layout.selection,
                    &mut plan.layout.skipped_views,
                    || enabled!(DriftPackedBias, api),
                );
            }
        }
        plan.routed_experts(
            device_info,
            #[cfg(feature = "fusion-ablation")]
            api,
        )?;
    }
    plan.state_updates(
        device_info,
        #[cfg(feature = "fusion-ablation")]
        api,
    )?;
    plan.terminal_regions(
        device_info,
        #[cfg(feature = "fusion-ablation")]
        api,
    )?;
    plan.freeze()
}
impl<'g> Discovery<'g> {
    fn freeze(mut self) -> Result<LoweringPlan<'g>> {
        self.layout.l2_sources = self
            .projection
            .l2_normalizations
            .values()
            .map(|op| op.x)
            .collect();
        let positions = self.layout.selection.schedule();
        let order = std::mem::take(&mut self.order);
        let mut proposals: Vec<_> = order.iter().map(|_| None).collect();
        // Place winners directly by topological position. Never scan every
        // rule table for every node. Family order preserves the existing
        // preference among alternatives at one anchor.
        let mut schedule = Schedule {
            positions: &positions,
            proposals: &mut proposals,
        };
        let mut signatures = HashMap::new();
        for (id, p) in self.projection.affine.embeddings.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::banks::Embedding {
                    indices: p.indices,
                    words: p.words,
                    scales: p.scales,
                    offsets: p.offsets,
                    output: p.output,
                    bits: p.bits as i64,
                    group_width: p.group_width as i64,
                }
                .into_node(),
            );
        }
        for (id, p) in self.projection.affine.products.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::banks::Product {
                    activation: p.activation,
                    words: p.words,
                    scales: p.scales,
                    offsets: p.offsets,
                    output: p.output,
                    bits: p.bits as i64,
                    group_width: p.group_width as i64,
                }
                .into_node(),
            );
        }
        for id in self
            .state
            .fused_writeback_gates
            .keys()
            .chain(self.state.fused_wb_rms.keys())
            .chain(self.state.wb_combined_block.keys())
            .copied()
            .collect::<HashSet<_>>()
        {
            let wb_gate_fusion = self.state.fused_writeback_gates.remove(&id);
            let wb_rms_fusion = self.state.fused_wb_rms.remove(&id);
            let wb_combined = self.state.wb_combined_block.remove(&id);
            let n = self.layout.graph.node(id);
            let expose = n
                .output_values()
                .any(|v| self.layout.selection.region(id).outputs.contains(&v));
            let call = fixed::streams::Write::encode(
                n,
                Writeback {
                    gate: wb_gate_fusion,
                    rms: wb_rms_fusion,
                    combined: wb_combined,
                },
                expose,
            )
            .ok_or_else(|| invalid("invalid stream writeback ports"))?;
            schedule.fixed(&mut signatures, id, call);
        }
        for (id, p) in self.state.stream_tails.drain() {
            schedule.fixed(&mut signatures, id, fixed::streams::Tail::encode(p));
        }

        for (id, op) in self.gate.rotary_rms_pairs.drain() {
            schedule.fixed(&mut signatures, id, op.into_node());
        }
        for (id, (q, kv)) in self.quantized.q8_qkv_gates.drain() {
            schedule.fixed(&mut signatures, id, fixed::Qkv::compose(q, kv).call());
        }
        for (id, (sw, ports)) in self.quantized.q8_swiglu_routers.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::Routed::new(&sw, ports).into_node(),
            );
        }
        for (id, op) in self.gate.rotary_layouts.drain() {
            schedule.fixed(&mut signatures, id, op.call());
        }
        for (id, p) in self.expert.routers.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::banks::Router {
                    scores: p.scores,
                    weights: p.weights,
                    indices: p.indices,
                    floor: p.floor,
                }
                .into_node(),
            );
        }
        for (id, router) in self.expert.fused_router_grouped.drain() {
            let down = self.expert.fused_grouped_shared_downs.remove(&id);
            schedule.fixed(
                &mut signatures,
                id,
                fixed::compound::Expert::call(self.layout.graph.node(id), Some(router), down),
            );
        }
        for (id, down) in self.expert.fused_grouped_shared_downs.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::compound::Expert::call(self.layout.graph.node(id), None, Some(down)),
            );
        }
        for (id, (indices, width)) in self.terminal.sparse_attention_indices.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::compound::Sparse::call(self.layout.graph.node(id), indices, width),
            );
        }
        for (id, call) in self.terminal.resize_convs.drain() {
            schedule.fixed(&mut signatures, id, call);
        }
        for (id, activation) in self.terminal.group_swishes.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::spatial::Spatial::group(
                    self.layout.graph,
                    self.layout.graph.node(id),
                    &activation,
                ),
            );
        }
        for (id, source) in self.projection.direct_filters.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::spatial::Spatial::conv(
                    self.layout.graph,
                    self.layout.graph.node(id),
                    Some(source),
                    None,
                ),
            );
        }

        for (&id, &op) in &self.gate.permuted_gates {
            schedule.fixed(&mut signatures, id, op.into_node());
        }
        for (&id, &ports) in &self.projection.paired_matmuls {
            let x = self.layout.graph.node(id).inputs()[0].expect("validated projection input");
            schedule.fixed(
                &mut signatures,
                id,
                fixed::ProjectionPair::from_ports(x, ports).into_node(),
            );
        }
        for (id, (p, sum, masked)) in self.projection.packed_rhs_matmuls.drain() {
            let output = masked
                .as_ref()
                .map(|m| m.output)
                .or(sum)
                .or(p.relu.map(|(_, v)| v))
                .or_else(|| self.layout.graph.node(id).output_values().next())
                .ok_or_else(|| {
                    invalid("PackedRhsScores needs a visible product, activation or score output")
                })?;
            schedule.fixed(
                &mut signatures,
                id,
                fixed::banks::Scores {
                    left: p.left,
                    right: p.right,
                    output,
                    mask: masked.as_ref().map(|m| m.mask),
                    scale: masked.map_or(1., |m| m.scale),
                    relu: i64::from(p.relu.is_some()),
                    sum_heads: i64::from(sum.is_some()),
                }
                .call(),
            );
        }
        for (&id, &right) in &self.projection.direct_matmuls {
            let n = self.layout.graph.node(id);
            schedule.fixed(
                &mut signatures,
                id,
                crate::fused_matmul::TransposedProduct {
                    left: n.inputs()[0].expect("admitted projection input"),
                    right,
                    output: n.outputs()[0].expect("admitted projection output"),
                    trans_b: 1,
                }
                .into_node(),
            );
        }
        for (id, op) in self.terminal.biased_projections.drain() {
            schedule.fixed(&mut signatures, id, op.call());
        }
        for (id, op) in self.terminal.split_gates.drain() {
            schedule.fixed(&mut signatures, id, op.spec().call());
        }
        for (id, op) in self.terminal.flat_pairs.drain() {
            schedule.fixed(&mut signatures, id, op.into_node());
        }
        for (id, spec) in self.terminal.fused_ngram_gates.drain() {
            let expose = spec
                .raw_out
                .is_some_and(|v| self.layout.selection.region(id).outputs.contains(&v));
            schedule.fixed(&mut signatures, id, spec.call(expose));
        }
        for (id, spec) in self.terminal.fused_residual_add_rms.drain() {
            let expose = self
                .layout
                .selection
                .region(id)
                .outputs
                .contains(&spec.sum_out);
            schedule.fixed(
                &mut signatures,
                id,
                fixed::Residual::from_match(&spec).call(expose),
            );
        }
        for (id, op) in self.terminal.fused_ngram_hashes.drain() {
            schedule.fixed(&mut signatures, id, op.call(&self.layout.selection, id));
        }
        for (id, spec) in self.terminal.flat_norms.drain() {
            let op = fixed::Flat::from_match(self.layout.graph, &spec)
                .ok_or_else(|| invalid("lost grouped RMS geometry"))?;
            schedule.fixed(&mut signatures, id, op.into_node());
        }
        for (id, sg) in self.quantized.q8_split_gates.drain() {
            schedule.fixed(&mut signatures, id, sg.into_node());
        }
        for (id, kv) in self.quantized.q8_kv_pairs.drain() {
            schedule.fixed(&mut signatures, id, kv.call());
        }
        for (id, op) in self.quantized.q8_half_pairs.drain() {
            schedule.fixed(&mut signatures, id, op.call());
        }
        for (id, op) in self.terminal.scatter_pairs.drain() {
            schedule.fixed(&mut signatures, id, op.into_node());
        }
        for (id, op) in self.terminal.tensor_scatter_pairs.drain() {
            schedule.fixed(&mut signatures, id, op.call());
        }
        for (id, sw) in self.gate.packed_swiglu_pairs.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::Packed::from_match(&sw).into_node(),
            );
        }
        for (id, m) in self.quantized.q8_gated_projs.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::GatedProjection::scalar(&m).into_node(),
            );
        }
        for (id, m) in self.quantized.q8_input_gated_projs.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::GatedProjection::vector(&m).into_node(),
            );
        }
        for (&id, m) in &self.gate.gated_norms {
            let op = fixed::GatedNorm::from_match(self.layout.graph, m)
                .ok_or_else(|| invalid("gated RMS lost its admitted layout"))?;
            schedule.fixed(&mut signatures, id, op.into_node());
        }
        for (id, op) in self.projection.snakes.drain() {
            schedule.fixed(&mut signatures, id, op.into_node());
        }
        for (id, op) in self.projection.l2_normalizations.drain() {
            schedule.fixed(&mut signatures, id, op.into_node());
        }

        for (id, t) in self.sequence.token_major_convs.drain() {
            schedule.fixed(
                &mut signatures,
                id,
                fixed::sequence::Conv::token(self.layout.graph, self.layout.graph.node(id), t),
            );
        }
        let seq = &mut self.sequence;
        let active = seq
            .fused_conv_la
            .keys()
            .chain(seq.paired_recurrent_l2.keys())
            .chain(seq.fused_recurrent_gates.keys())
            .chain(seq.la_valid_tokens.keys())
            .chain(seq.fused_la_gated_rms.keys())
            .copied()
            .collect::<HashSet<_>>();
        for id in active {
            let r = Recurrence {
                fused_conv_la: seq.fused_conv_la.remove(&id),
                paired_recurrent_l2: seq.paired_recurrent_l2.remove(&id),
                fused_recurrent_gates: seq.fused_recurrent_gates.remove(&id),
                la_valid_tokens: seq.la_valid_tokens.remove(&id),
                fused_la_gated_rms: seq.fused_la_gated_rms.remove(&id),
            };
            let op =
                fixed::sequence::State::encode(self.layout.graph, self.layout.graph.node(id), r)
                    .ok_or_else(|| invalid("invalid recurrent fusion ports"))?;
            schedule.fixed(&mut signatures, id, op);
        }
        let mut steps: Vec<_> = order
            .into_iter()
            .zip(proposals)
            .map(|(anchor, proposal)| {
                let op = if self.projection.affine.skip.contains(&anchor)
                    || self.layout.skipped_views.contains(&anchor)
                {
                    Operation::Reserved
                } else if let Some(op) = proposal {
                    op
                } else {
                    self.classify(anchor)
                };
                Step { anchor, op }
            })
            .collect();
        let program =
            super::emission::private::materialize(&self.layout.selection, &mut steps, signatures)?;
        Ok(LoweringPlan {
            program,
            steps,
            layout: self.layout,
        })
    }

    fn classify(&mut self, id: NodeId) -> Operation {
        let graph = self.layout.graph;
        let node = graph.node(id);
        if fixed::select(graph, node).is_some() {
            return Operation::Fixed(id);
        }
        if matches!(node.outputs(), [Some(output)] if self.layout.packed_cache_casts.contains_key(output) || self.layout.packed_update_casts.contains_key(output) || self.layout.half_conv_casts.contains_key(output))
        {
            return Operation::Reserved;
        }
        if crate::sample_logits::accepts_graph(graph, node) {
            return Operation::SampleLogits;
        }
        if let Some(prefix) = conv_input_prefix(graph, node) {
            return Operation::ConvPrefix(prefix);
        }
        let opset = graph.effective_opset(node).unwrap_or(0);
        if node.overload.is_empty() && !node.has_runtime_artifact() {
            if crate::causal_conv::matches(node, opset) {
                return Operation::CausalConv;
            }
            if crate::linear_attention::matches(node, opset) {
                return Operation::Recurrence;
            }
        }
        if let Some(spec) = crate::attention::AttentionSpec::parse(node, opset) {
            return Operation::Attention(Box::new(spec));
        }
        if (node.is_default_domain() && matches!(node.op_type.as_str(), "Transpose" | "Expand"))
            || node
                .output_values()
                .any(|v| self.layout.gate_views.contains_key(&v))
        {
            return Operation::View;
        }
        if (node.is_default_domain()
            && matches!(
                node.op_type.as_str(),
                "Range" | "ArgMax" | "ArgMin" | "TopK" | "Split" | "Pad" | "ConstantOfShape"
            ))
            || self.layout.tail_layouts.concats.contains_key(&id)
            || half_layout::rotary_view(graph, node).is_some()
        {
            return Operation::Layout;
        }
        Operation::Standard
    }
}

struct Schedule<'a> {
    positions: &'a HashMap<NodeId, usize>,
    proposals: &'a mut [Option<Operation>],
}
impl Schedule<'_> {
    fn fixed(&mut self, calls: &mut HashMap<NodeId, Node>, id: NodeId, node: Node) {
        self.proposals[self.positions[&id]].get_or_insert_with(|| {
            calls.insert(id, node);
            Operation::Fixed(id)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_respects_topology_and_retains_higher_priority_implementations() {
        // Sparse node numbers and reverse discovery order must not change dispatch order.
        let ids = [NodeId(91), NodeId(2), NodeId(34)];
        let positions = HashMap::from([(ids[0], 0), (ids[1], 1), (ids[2], 2)]);
        let mut proposals = ids.map(|_| None);
        let mut schedule = Schedule {
            positions: &positions,
            proposals: &mut proposals,
        };
        let mut calls = HashMap::new();
        for (id, name) in [(ids[2], "first"), (ids[0], "start"), (ids[2], "loser")] {
            schedule.fixed(&mut calls, id, Node::new(id, name, vec![], vec![]));
        }
        assert!(matches!(proposals[0],Some(Operation::Fixed(id)) if id==ids[0]));
        assert!(proposals[1].is_none());
        assert!(matches!(proposals[2],Some(Operation::Fixed(id)) if id==ids[2]));
        assert_eq!(calls[&ids[2]].op_type, "first");
    }
}
