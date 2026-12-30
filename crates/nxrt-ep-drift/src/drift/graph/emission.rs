//! Consume the validated schedule in topological order. Keep port-dependent
//! upgrades local to the dispatch that can prove their physical layout.
use super::*;
pub(super) struct Program {
    pub(super) builder: Builder,
    pub(super) outputs: Vec<Value>,
    pub(super) index_status: GraphIndexStatus,
    pub(super) bindings: Vec<InputBinding>,
    pub(super) row_bindings: Vec<RowBinding>,
    pub(super) resident_initializers: usize,
}
use std::collections::HashSet;

/// Values known only after binding. These never participate in discovery.
#[derive(Default)]
struct Scratch<'g> {
    gate_transposes: HashMap<ValueId, [i32; 2]>,
    failed: Vec<Value>,
    broadcast_indices: HashMap<ValueId, ValueId>,
    checked_scatter_indices: HashSet<(ValueId, usize, Vec<usize>, Vec<usize>)>,
    checked_tensor_scatter_indices: BTreeSet<(ValueId, crate::scatter::TensorScatterBounds)>,
    projection_views: HashMap<ValueId, (Value, [i32; 3])>,
    recurrent_value_views: HashMap<ValueId, ([i32; 3], bool)>,
    shared_mask_bounds: HashMap<ValueId, Value>,
    conv_prefixes: HashMap<NodeId, Value>,
    topk_index_limits: HashMap<ValueId, usize>,
    visibility_bounds: HashMap<ValueId, Value>,
    rotary_views: BTreeSet<ValueId>,
    deferred_resizes: HashMap<NodeId, (&'g Node, Value)>,
}
struct Emitter<'g, 'env> {
    plan: plan::Layout<'g>,
    inputs: bindings::Inputs,
    builder: Builder,
    scratch: Scratch<'g>,
    device_info: &'env ffi::NxrtDriftDeviceInfo,
    chunk_limit: usize,
    #[cfg(feature = "fusion-ablation")]
    api: &'env Api,
}
pub(super) fn lower(
    plan: plan::LoweringPlan<'_>,
    inputs: bindings::Inputs,
    builder: Builder,
    device_info: &ffi::NxrtDriftDeviceInfo,
    chunk_limit: usize,
    #[cfg(feature = "fusion-ablation")] api: &Api,
) -> Result<Program> {
    let mut emitter = Emitter {
        plan: plan.layout,
        inputs,
        builder,
        scratch: Scratch::default(),
        device_info,
        chunk_limit,
        #[cfg(feature = "fusion-ablation")]
        api,
    };

    for step in plan.steps {
        emitter.emit(step)?;
    }
    emitter.finish()
}
use plan::{Kernel, Operation, PermutedGate, Writeback};
impl Emitter<'_, '_> {
    fn emit(&mut self, step: plan::Step) -> Result<()> {
        let id = step.anchor;
        // Layout-dependent upgrades can claim a later step. Check ownership
        // at the last possible point and never issue that dispatch twice.
        if self.plan.skipped_views.contains(&id) {
            return Ok(());
        }
        match step.op {
            Operation::Reserved => Ok(()),
            Operation::Kernel(kernel) => match *kernel {
                Kernel::Embedding(value) => self.embedding(id, value),
                Kernel::Affine(value) => self.affine(id, value),
                Kernel::Writeback(value) => self.writeback(id, value),
                Kernel::StreamTail(value) => self.stream_tail(id, value),
                Kernel::RotaryRms(value) => self.rotary_rms(id, value),
                Kernel::QkvGate(value) => self.qkv_gate(id, value),
                Kernel::SwiGluRouter(value) => self.swi_glu_router(value),
                Kernel::Rotary(value) => self.rotary(id, value),
                Kernel::Router(value) => self.router(value),
                Kernel::RoutedExpert(router, down) => self.routed_expert(id, router, down),
                Kernel::SharedDown(down) => self.emit_operator(id, None, Some(down)),
                Kernel::Filter(filter) => self.emit_operator(id, Some(filter), None),
                Kernel::PermutedGate(value) => self.permuted_gate(value),
                Kernel::PairedProjection(value) => self.paired_projection(id, value),
                Kernel::PackedRhs(value) => self.packed_rhs(id, value),
                Kernel::DirectMatMul(value) => self.direct_mat_mul(id, value),
                Kernel::BiasedProjection(value) => self.biased_projection(value),
                Kernel::SplitGate(value) => self.split_gate(value),
                Kernel::FlatPair(value) => self.flat_pair(id, value),
                Kernel::SampleLogits => self.sample_logits(id),
                Kernel::ProjectionSlices => self.projection_slices(id),
                Kernel::NgramGate(value) => self.ngram_gate(value),
                Kernel::ResidualRms(value) => self.residual_rms(value),
                Kernel::NgramHash(value) => self.ngram_hash(value),
                Kernel::FlatNorm(value) => self.flat_norm(value),
                Kernel::SplitProjection(value) => self.split_projection(id, value),
                Kernel::KvPair(value) => self.kv_pair(id, value),
                Kernel::HalfPair(value) => self.half_pair(id, value),
                Kernel::ScatterPair(value) => self.scatter_pair(value),
                Kernel::TensorScatterPair(value) => self.tensor_scatter_pair(value),
                Kernel::PackedSwiGlu(value) => self.packed_swi_glu(value),
                Kernel::GatedProjection(value) => self.gated_projection(value),
                Kernel::InputGate(value) => self.input_gate(id, value),
                Kernel::GatedNorm(value) => self.gated_norm(id, value),
                Kernel::Snake(value) => self.snake(value),
                Kernel::L2Norm(value) => self.l2_norm(id, value),
            },
            Operation::CausalConv(token) => self.causal_conv(id, token.map(|b| *b)),
            Operation::Recurrence(payload) => self.recurrence(id, *payload),
            Operation::Attention(spec, sparse) => self.attention(id, *spec, sparse),
            Operation::ConvPrefix(prefix) => self.conv_prefix(id, prefix),
            Operation::Visibility => self.visibility(id),
            Operation::View => self.view(id),
            Operation::Layout => self.layout(id),
            Operation::Standard => self.operator(id),
        }
    }
    fn finish(self) -> Result<Program> {
        let Self {
            plan,
            inputs,
            mut builder,
            scratch,
            device_info,
            ..
        } = self;
        let plan::Layout {
            graph,
            tail_layouts,
            ..
        } = plan;
        let bindings::Inputs {
            mut values,
            bindings,
            row_bindings,
            ..
        } = inputs;
        let Scratch {
            failed,
            checked_tensor_scatter_indices,
            ..
        } = scratch;
        let mut outputs = graph
            .outputs()
            .iter()
            .map(|&id| {
                let value = bind_value(graph, &mut builder, &mut values, id)?;
                if let Some(wire) = tail_layouts.outputs.get(&id) {
                    return builder.reshape(&value, wire.shape());
                }
                Ok(value)
            })
            .collect::<Result<Vec<_>>>()?;
        let index_status = GraphIndexStatus {
            checked: !failed.is_empty(),
            tensor_scatter_inputs: checked_tensor_scatter_indices
                .into_iter()
                .filter_map(|(value, bounds)| {
                    graph
                        .inputs()
                        .iter()
                        .position(|&input| input == value)
                        .map(|slot| (slot, bounds))
                })
                .collect(),
        };
        outputs.extend(combine_index_status(
            &mut builder,
            failed,
            device_info.max_buffer_arguments,
        )?);
        let resident_initializers = graph
            .initializers()
            .iter()
            .filter(|(id, weight)| {
                matches!(weight, WeightRef::Inline(_))
                    && !graph.inputs().contains(id)
                    && values.contains_key(id)
            })
            .count();
        Ok(Program {
            builder,
            outputs,
            index_status,
            bindings,
            row_bindings,
            resident_initializers,
        })
    }
}
mod attention;
mod gates;
mod matrix;
mod operator;
mod projection;
mod quantized;
mod routing;
mod scatter;
mod sequence;
mod stream;
mod views;
