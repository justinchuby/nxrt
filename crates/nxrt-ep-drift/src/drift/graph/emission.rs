//! Consume the validated schedule in topological order. Keep port-dependent
//! upgrades local to the dispatch that can prove their physical layout.
use super::*;
pub(super) struct Program<'g> {
    pub(super) revision: std::borrow::Cow<'g, Graph>,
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
struct Scratch {
    gate_transposes: HashMap<ValueId, [i32; 2]>,
    failed: Vec<Value>,
    expert_inputs: BTreeSet<(usize, usize, bool)>,
    broadcast_indices: HashMap<ValueId, ValueId>,
    checked_scatter_indices: HashSet<(ValueId, usize, Vec<usize>, Vec<usize>)>,
    checked_tensor_scatter_indices: BTreeSet<(ValueId, crate::scatter::TensorScatterBounds)>,
    projection_views: HashMap<ValueId, (Value, [i32; 3])>,
    recurrent_value_views: HashMap<ValueId, ([i32; 3], bool)>,
    shared_mask_bounds: HashMap<ValueId, Value>,
    normalized: HashMap<ValueId, Value>,
    topk_index_limits: HashMap<ValueId, usize>,
    visibility_bounds: HashMap<ValueId, Value>,
    rotary_views: BTreeSet<ValueId>,
}

impl Scratch {
    fn check_routes(
        &mut self,
        graph: &Graph,
        indices: ValueId,
        check: Option<crate::packed_grouped::RouteCheck>,
    ) {
        if let Some(check) = check {
            self.failed.push(check.status);
            if let Some(slot) = graph.inputs().iter().position(|&id| id == indices) {
                self.expert_inputs.insert((slot, check.groups, check.skip));
            }
        }
    }
}

struct Emitter<'g, 'env> {
    revision: private::Revision<'g>,
    plan: plan::Layout<'g>,
    inputs: bindings::Inputs,
    builder: Builder,
    scratch: Scratch,
    device_info: &'env ffi::NxrtDriftDeviceInfo,
    chunk_limit: usize,
    #[cfg(feature = "fusion-ablation")]
    api: &'env Api,
}
pub(super) fn lower<'g>(
    plan: plan::LoweringPlan<'g>,
    inputs: bindings::Inputs,
    builder: Builder,
    device_info: &ffi::NxrtDriftDeviceInfo,
    chunk_limit: usize,
    #[cfg(feature = "fusion-ablation")] api: &Api,
) -> Result<Program<'g>> {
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
use plan::{Direct, Operation};
impl<'g> Emitter<'g, '_> {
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
                    fixed::Kernel::Partition(op) => self.partition(op, selected),
                    fixed::Kernel::Split(op) => self.split_projection(op, selected),
                    fixed::Kernel::Qkv(op) => {
                        let (q, kv) = op.parts();
                        self.kv_pair(kv, Some(q), selected)
                    }
                    fixed::Kernel::Spatial(op) => self.spatial(*op),
                    fixed::Kernel::State(op) => self.recurrence(call, op.spec, Some(*op)),
                    fixed::Kernel::Conv(op) => self.state_conv(call, *op),
                    fixed::Kernel::Sparse(op) => self.attention(call, op.spec, Some(op.source)),
                    fixed::Kernel::Expert(op) => self.routed_expert(*op),
                    fixed::Kernel::Tail(op) => self.stream_tail(call, op),
                    fixed::Kernel::Slices(op) => self.projection_slices(op),
                    fixed::Kernel::Mix(op) => self.stream_mix(op),
                    fixed::Kernel::Visibility(op) => self.visibility(op),
                    fixed::Kernel::Write(op) => self.writeback(op, selected),
                    fixed::Kernel::Glu(op) => self.split_gate(call, op, selected),
                    fixed::Kernel::Rotary(op) => self.rotary(
                        call,
                        op.layout(g).ok_or_else(|| {
                            unsupported(node, "invalid split-half rotary dimensions")
                        })?,
                        selected,
                    ),
                    fixed::Kernel::RotaryPair(op) => self.rotary_rms(
                        call,
                        op.layouts(g).ok_or_else(|| {
                            unsupported(node, "invalid paired RMS rotary dimensions")
                        })?,
                        selected,
                    ),
                    fixed::Kernel::Embedding(op) => self.embedding(call, op),
                    fixed::Kernel::Affine(op) => self.affine(call, op),
                    fixed::Kernel::PaddedTopK(op) => self.padded_topk(call, op, selected),
                    fixed::Kernel::Router(op) => self.router(call, op, selected),
                    fixed::Kernel::Scores(op) => self.packed_rhs(call, op, selected),
                    fixed::Kernel::Rounded(op) => self.biased_projection(call, op, selected),
                    fixed::Kernel::ElementsPair(op) => self.scatter_pair(call, op, selected),
                    fixed::Kernel::TensorPair(op) => self.tensor_scatter_pair(call, op, selected),
                    fixed::Kernel::Dense(op) => self.flat_pair(call, op, selected),
                    fixed::Kernel::Index(op) => self.ngram_hash(op, selected),
                    fixed::Kernel::Ngram(op) => self.ngram_gate(op, selected),
                    fixed::Kernel::Flat(op) => self.flat_norm(op, selected),
                    fixed::Kernel::Residual(op) => self.residual_rms(op, selected),
                    fixed::Kernel::Mixed(op) => self.half_pair(op, selected),
                    fixed::Kernel::KvPair(op) => self.kv_pair(op, None, selected),
                    fixed::Kernel::Packed(op) => self.packed_swi_glu(op, selected),
                    fixed::Kernel::Routed(op) => self.swi_glu_router(call, op, selected),
                    fixed::Kernel::Gated(op) => self.gated_norm(call, op, selected),
                    fixed::Kernel::Permuted(op) => self.permuted_gate(op, selected),
                    fixed::Kernel::CheckedMax(op) => self.checked_max(op, selected),
                    fixed::Kernel::SelectedDot(op) => self.selected_dot(op, selected),
                    fixed::Kernel::NonFinite(op) => self.non_finite(op, selected),
                    fixed::Kernel::Snake(op) => self.snake(op, selected),
                    fixed::Kernel::SumSquares(op) => self.sum_squares(op, selected),
                }
            }
            Operation::Reserved => Ok(()),

            Operation::Direct(kernel) => match kernel {
                Direct::Sample => self.sample_logits(id),
                Direct::Conv(spec) => self.causal_conv(id, spec),
                Direct::Recurrence(spec) => self.recurrence(id, *spec, None),
                Direct::Attention(spec) => self.attention(id, *spec, None),
            },
            Operation::View => self.view(id),
            Operation::Layout => self.layout(id),
            Operation::Standard => self.operator(id),
        }
    }
    fn finish(self) -> Result<Program<'g>> {
        let Self {
            revision,
            plan,
            inputs,
            mut builder,
            scratch,
            device_info,
            ..
        } = self;
        let revision = revision.finish()?;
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
            expert_inputs: scratch.expert_inputs,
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
            revision,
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
