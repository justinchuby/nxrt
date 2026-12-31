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
    revision: private::Revision<'g>,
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
        revision: plan.program,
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
pub(super) mod private;
use plan::{Operation, Writeback};
impl Emitter<'_, '_> {
    fn emit(&mut self, step: plan::Step) -> Result<()> {
        let id = step.anchor;
        // Layout-dependent upgrades can claim a later step. Check ownership
        // at the last possible point and never issue that dispatch twice.
        if self.plan.skipped_views.contains(&id) {
            return Ok(());
        }
        match step.op {
            Operation::Fixed(call) => {
                let g = self.revision.graph();
                let node = g.node(call);
                let selected = self.revision.selected(id);
                match fixed::select(g, node).ok_or_else(|| {
                    unsupported(node, "invalid fixed signature or unsupported tensor layout")
                })? {
                    fixed::Kernel::Product(op) => self.direct_mat_mul(call, op, selected),
                    fixed::Kernel::Pair(op) => self.paired_projection(call, op, selected),
                    fixed::Kernel::ProjectionGate(op) => self.gated_projection(op, selected),
                    fixed::Kernel::Split(op) => self.split_projection(op, selected),
                    fixed::Kernel::Qkv(op) => {
                        let (q, kv) = op.parts();
                        self.kv_pair(kv, Some(q), selected)
                    }
                    fixed::Kernel::KvPair(op) => self.kv_pair(op, None, selected),
                    fixed::Kernel::Packed(op) => self.packed_swi_glu(op, selected),
                    fixed::Kernel::Routed(op) => self.swi_glu_router(call, op, selected),
                    fixed::Kernel::Gated(op) => self.gated_norm(call, op, selected),
                    fixed::Kernel::Permuted(op) => self.permuted_gate(op, selected),
                    fixed::Kernel::Snake(op) => self.snake(op, selected),
                    fixed::Kernel::SumSquares(op) => self.sum_squares(op, selected),
                }
            }
            Operation::Reserved => Ok(()),
            Operation::Private(call) => call.emit(id, self),
            Operation::SampleLogits => self.sample_logits(id),
            Operation::ProjectionSlices => self.projection_slices(id),
            Operation::CausalConv => self.causal_conv(id, None),
            Operation::Recurrence(payload) => self.recurrence(id, *payload),
            Operation::Attention(spec) => self.attention(id, *spec, None),
            Operation::ConvPrefix(prefix) => self.conv_prefix(id, prefix),
            Operation::Visibility => self.visibility(id),
            Operation::View => self.view(id),
            Operation::Layout => self.layout(id),
            Operation::Standard => self.operator(id),
        }
    }
    fn packed_bias(
        &mut self,
        id: NodeId,
        outputs: [ValueId; 2],
    ) -> Result<([ValueId; 2], [Option<Value>; 2])> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let result = bind_packed_bias(
            |add, result, skipped| {
                self.plan.selection.upgrade(
                    selection::Candidate::new(id, [add]).publish([result]),
                    skipped,
                    || dispatch!(DriftPackedBias, api),
                )
            },
            self.plan.graph,
            &self.plan.matcher,
            &mut self.builder,
            &mut self.plan.skipped_views,
            &mut self.inputs.values,
            outputs,
        )?;
        if result.1.iter().any(Option::is_some) {
            self.revision
                .upgrade(&self.plan.selection, id, private::Kind::PackedBias)?;
        }
        Ok(result)
    }

    fn finish(self) -> Result<Program> {
        let Self {
            revision,
            plan,
            inputs,
            mut builder,
            scratch,
            device_info,
            ..
        } = self;
        revision.finish()?;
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
