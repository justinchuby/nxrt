//! Closed decisions for one immutable graph revision. No input ports or
//! shaders are created here. Decisions requiring concrete builder values
//! stay in emission and must still pass the same ownership checks.
use super::*;
use std::collections::HashSet;
pub(super) struct FusedConvLa {
    pub(super) conv_id: NodeId,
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
pub(super) type PermutedGate = (ValueId, ValueId, ValueId, [i32; 3], Vec<NodeId>);

mod combine_projections;
mod gates;
mod linear_attention;
mod pair_quantized;
mod projections;
mod routed_experts;
mod state_updates;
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
    Kernel(Box<Kernel>),
    Visibility,
    ConvPrefix((NodeId, NodeId, ValueId, i32)),
    CausalConv(Option<Box<TokenMajorConv>>),
    Recurrence(Box<Recurrence>),
    Attention(
        Box<crate::attention::AttentionSpec>,
        Option<(ValueId, usize)>,
    ),
    View,
    Layout,
    Standard,
}
impl Operation {
    fn kernel(k: Kernel) -> Self {
        Self::Kernel(Box::new(k))
    }
}
pub(super) enum Kernel {
    Embedding(nxrt_ir::affine_projection::AffineEmbedding),
    Affine(nxrt_ir::affine_projection::AffineProjection),
    Writeback(Writeback),
    StreamTail(crate::drift::stream_writeback::ProjectionTail),
    RotaryRms(
        (
            crate::drift::rotary_layout::RotaryLayout,
            crate::drift::rotary_layout::RotaryLayout,
        ),
    ),
    QkvGate((Q8SplitGate, Q8KvPair, NodeId)),
    SwiGluRouter((PackedSwiGluPair, [ProjectionPort; 2])),
    Rotary(crate::drift::rotary_layout::RotaryLayout),
    Router(RouterProjection),
    RoutedExpert(RouterProjection, Option<(Q8ScalarGate, usize)>),
    SharedDown((Q8ScalarGate, usize)),
    Filter(ValueId),
    PermutedGate(PermutedGate),
    PairedProjection([ProjectionPort; 2]),
    PackedRhs(
        (
            crate::drift::packed_rhs_matmul::Match,
            Option<ValueId>,
            Option<crate::drift::packed_rhs_matmul::MaskedScores>,
        ),
    ),
    DirectMatMul(ValueId),
    BiasedProjection(half_projection::Biased),
    SplitGate(math29::split::Gate),
    FlatPair(flat_swiglu::Pair),
    SampleLogits,
    ProjectionSlices,
    NgramGate(crate::drift::prologue_fusion::FusedConditionedNgramGate),
    ResidualRms(crate::drift::prologue_fusion::FusedResidualAddRms),
    NgramHash(crate::drift::prologue_fusion::FusedNgramHash),
    FlatNorm(FlatStreamRms),
    SplitProjection(Q8SplitGate),
    KvPair(Q8KvPair),
    HalfPair(Q8HalfPair),
    ScatterPair((NodeId, NodeId)),
    TensorScatterPair((NodeId, NodeId)),
    PackedSwiGlu(PackedSwiGluPair),
    GatedProjection(Q8ScalarGate),
    InputGate(Q8VectorInputGate),
    GatedNorm(GatedRms),
    Snake(snake::Snake),
    L2Norm(ValueId),
}
pub(super) struct LoweringPlan<'g> {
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
pub(super) fn discover<'g>(
    graph: &'g Graph,
    device_info: &ffi::NxrtDriftDeviceInfo,
    subgroup: bool,
    aliased_outputs: &[bool],
    #[cfg(feature = "fusion-ablation")] api: &Api,
) -> Result<LoweringPlan<'g>> {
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
    let matcher = MatchSession::new(graph)
        .map_err(|error| invalid(format!("indexing Drift whole-graph IR patterns: {error}")))?;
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
            upd_rows >= 1 && nxrt_ir::checked_numel(&idx_shape) == Some(upd_rows)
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
    let skipped_views = std::collections::HashSet::new();
    let selection = selection::Selection::new(graph, &order);
    let mut plan = Discovery {
        order,
        layout: Layout {
            l2_sources: Default::default(),
            fused_visibility_bound: Default::default(),
            matcher,
            recurrent_layouts,
            flat_cache_layouts,
            tail_layouts,
            packed_cache_casts,
            packed_update_casts,
            half_conv_casts,
            in_place_scatter_outputs,
            gate_views,
            skipped_views,
            selection,
            conv_norm_pairs: Default::default(),
            ordered_weight_layouts: Default::default(),
            bounded_decode_keys: Default::default(),
            parallel_mask_bounds: Default::default(),
            aliased_inputs,
            graph,
            subgroup,
        },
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
    Ok(plan.freeze())
}
impl<'g> Discovery<'g> {
    fn freeze(mut self) -> LoweringPlan<'g> {
        self.layout.l2_sources = self
            .projection
            .l2_normalizations
            .values()
            .copied()
            .collect();
        let positions = self.layout.selection.schedule();
        let mut steps: Vec<_> = std::mem::take(&mut self.order)
            .into_iter()
            .map(|anchor| Step {
                anchor,
                op: Operation::Standard,
            })
            .collect();
        // Place winners directly by topological position. Never scan every
        // rule table for every node. Family order preserves the existing
        // preference among alternatives at one anchor.
        let mut schedule = Schedule {
            positions: &positions,
            steps: &mut steps,
        };
        schedule.place(&mut self.projection.affine.embeddings, Kernel::Embedding);
        schedule.place(&mut self.projection.affine.products, Kernel::Affine);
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
            schedule.install(
                id,
                Kernel::Writeback(Writeback {
                    gate: wb_gate_fusion,
                    rms: wb_rms_fusion,
                    combined: wb_combined,
                }),
            );
        }
        schedule.place(&mut self.state.stream_tails, Kernel::StreamTail);
        schedule.place(&mut self.gate.rotary_rms_pairs, Kernel::RotaryRms);
        schedule.place(&mut self.quantized.q8_qkv_gates, Kernel::QkvGate);
        schedule.place(&mut self.quantized.q8_swiglu_routers, Kernel::SwiGluRouter);
        schedule.place(&mut self.gate.rotary_layouts, Kernel::Rotary);
        schedule.place(&mut self.expert.routers, Kernel::Router);
        for (id, router) in self.expert.fused_router_grouped.drain() {
            let down = self.expert.fused_grouped_shared_downs.remove(&id);
            schedule.install(id, Kernel::RoutedExpert(router, down));
        }
        schedule.place(
            &mut self.expert.fused_grouped_shared_downs,
            Kernel::SharedDown,
        );
        schedule.place(&mut self.projection.direct_filters, Kernel::Filter);
        schedule.place(&mut self.gate.permuted_gates, Kernel::PermutedGate);
        schedule.place(
            &mut self.projection.paired_matmuls,
            Kernel::PairedProjection,
        );
        schedule.place(&mut self.projection.packed_rhs_matmuls, Kernel::PackedRhs);
        schedule.place(&mut self.projection.direct_matmuls, Kernel::DirectMatMul);
        schedule.place(
            &mut self.terminal.biased_projections,
            Kernel::BiasedProjection,
        );
        schedule.place(&mut self.terminal.split_gates, Kernel::SplitGate);
        schedule.place(&mut self.terminal.flat_pairs, Kernel::FlatPair);
        schedule.place(&mut self.terminal.fused_ngram_gates, Kernel::NgramGate);
        schedule.place(
            &mut self.terminal.fused_residual_add_rms,
            Kernel::ResidualRms,
        );
        schedule.place(&mut self.terminal.fused_ngram_hashes, Kernel::NgramHash);
        schedule.place(&mut self.terminal.flat_norms, Kernel::FlatNorm);
        schedule.place(&mut self.quantized.q8_split_gates, Kernel::SplitProjection);
        schedule.place(&mut self.quantized.q8_kv_pairs, Kernel::KvPair);
        schedule.place(&mut self.quantized.q8_half_pairs, Kernel::HalfPair);
        schedule.place(&mut self.terminal.scatter_pairs, Kernel::ScatterPair);
        schedule.place(
            &mut self.terminal.tensor_scatter_pairs,
            Kernel::TensorScatterPair,
        );
        schedule.place(&mut self.gate.packed_swiglu_pairs, Kernel::PackedSwiGlu);
        schedule.place(&mut self.quantized.q8_gated_projs, Kernel::GatedProjection);
        schedule.place(&mut self.quantized.q8_input_gated_projs, Kernel::InputGate);
        schedule.place(&mut self.gate.gated_norms, Kernel::GatedNorm);
        schedule.place(&mut self.projection.snakes, Kernel::Snake);
        schedule.place(&mut self.projection.l2_normalizations, Kernel::L2Norm);

        for step in &mut steps {
            let id = step.anchor;
            if self.projection.affine.skip.contains(&id) || self.layout.skipped_views.contains(&id)
            {
                step.op = Operation::Reserved;
            } else if matches!(step.op, Operation::Standard) {
                step.op = self.classify(id);
            }
        }
        LoweringPlan {
            steps,
            layout: self.layout,
        }
    }

    fn classify(&mut self, id: NodeId) -> Operation {
        let graph = self.layout.graph;
        let node = graph.node(id);
        if self.layout.fused_visibility_bound && is_drift_op(node, crate::drift::visibility::OP) {
            return Operation::Visibility;
        }
        if matches!(node.outputs(), [Some(output)] if self.layout.packed_cache_casts.contains_key(output) || self.layout.packed_update_casts.contains_key(output) || self.layout.half_conv_casts.contains_key(output))
        {
            return Operation::Reserved;
        }
        if crate::sample_logits::matches(node) {
            return Operation::kernel(Kernel::SampleLogits);
        }
        if is_drift_op(node, crate::drift::stream_writeback::PROJECTION_SLICES_OP) {
            return Operation::kernel(Kernel::ProjectionSlices);
        }
        if let Some(prefix) = conv_input_prefix(graph, node) {
            return Operation::ConvPrefix(prefix);
        }
        let opset = graph.effective_opset(node).unwrap_or(0);
        if node.overload.is_empty() && !node.has_runtime_artifact() {
            if crate::causal_conv::matches(node, opset) {
                return Operation::CausalConv(
                    self.sequence.token_major_convs.remove(&id).map(Box::new),
                );
            }
            if crate::linear_attention::matches(node, opset) {
                return Operation::Recurrence(Box::new(Recurrence {
                    fused_conv_la: self.sequence.fused_conv_la.remove(&id),
                    paired_recurrent_l2: self.sequence.paired_recurrent_l2.remove(&id),
                    fused_recurrent_gates: self.sequence.fused_recurrent_gates.remove(&id),
                    la_valid_tokens: self.sequence.la_valid_tokens.remove(&id),
                    fused_la_gated_rms: self.sequence.fused_la_gated_rms.remove(&id),
                }));
            }
        }
        if let Some(spec) = crate::attention::AttentionSpec::parse(node, opset) {
            return Operation::Attention(
                Box::new(spec),
                self.terminal.sparse_attention_indices.remove(&id),
            );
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
    steps: &'a mut [Step],
}
impl Schedule<'_> {
    fn install(&mut self, id: NodeId, kernel: Kernel) {
        let step = &mut self.steps[self.positions[&id]];
        if matches!(step.op, Operation::Standard) {
            step.op = Operation::kernel(kernel);
        }
    }
    fn place<T>(&mut self, table: &mut HashMap<NodeId, T>, to_kernel: fn(T) -> Kernel) {
        for (id, choice) in table.drain() {
            self.install(id, to_kernel(choice));
        }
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
        let mut steps = ids.map(|anchor| Step {
            anchor,
            op: Operation::Standard,
        });
        let mut schedule = Schedule {
            positions: &positions,
            steps: &mut steps,
        };
        schedule.install(ids[2], Kernel::SampleLogits);
        let mut candidates = HashMap::from([(ids[0], ValueId(9)), (ids[2], ValueId(7))]);
        schedule.place(&mut candidates, Kernel::DirectMatMul);
        assert!(candidates.is_empty());
        assert!(
            matches!(&steps[0].op,Operation::Kernel(k) if matches!(**k, Kernel::DirectMatMul(ValueId(9))))
        );
        assert!(matches!(steps[1].op, Operation::Standard));
        assert!(matches!(&steps[2].op,Operation::Kernel(k) if matches!(**k, Kernel::SampleLogits)));
    }
}
