//! CPU floating-point projections over selected expert banks.
//!
//! The positional inputs are:
//! `input`, `router_probs`, `fc1_experts_weights`, `fc1_experts_bias?`,
//! `fc2_experts_weights`, `fc2_experts_bias?`, `fc3_experts_weights?`,
//! `fc3_experts_bias?`. Weights use ORT's expert-major canonical layout.

#[cfg(test)]
use nxrt_ep_api::WorkspaceView;
use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMetadata, TensorMut, TensorView, WorkspaceLayout,
    WorkspaceRequirement,
};
use nxrt_ir::{DataType, Node};
// Only the MLAS bucketing and the `#[cfg(test)]` reference algorithm still
// need an ordered map; the driver itself orders by expert through `RoutingPlan`.
#[cfg(test)]
use std::collections::BTreeMap;

#[cfg(test)]
pub(super) mod numerical_trace;

use super::check_arity;
use super::decoded_projection::ProjectionScratch;
use super::gelu::tanh_gelu;

use super::matmul::gemm_bt;
use crate::dtype::write_dense_f32_narrow;

mod input_workspace;
use input_workspace::MoeInputs;

use nxrt_ir::moe::{Activation, MoeActivationAttributes};
#[cfg(test)]
use nxrt_ir::moe::{DEFAULT_SWIGLU_LIMIT, validate_moe_activation_attributes};

/// Factory for the ORT contrib `MoE` operator.
pub struct MoEFactory;

/// Float MoE kernel that groups routed rows by expert before expert GEMMs.
pub struct MoEKernel {
    attributes: MoeAttributes,
    // Fixed at creation so metadata bounds and dispatch use the same policy.
    grouped_min_work: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MoeAttributes {
    pub k: usize,
    pub activation: Activation,
    pub normalize_routing_weights: bool,
    pub swiglu_fusion: usize,
    activation_alpha: f32,
    activation_beta: f32,
    swiglu_limit: f32,
}

/// Every attribute check `MoEFactory::create` performs, in one place so that
/// [`unsupported_reason`] and the factory cannot disagree.
fn float_moe_attributes(node: &Node) -> Result<MoeAttributes> {
    let attributes = MoeAttributes::from_node(node)?;
    if int_attr(node, "block_size", 0)? != 0 {
        return Err(error(
            "block_size is a QMoE quantization attribute and is unsupported by float MoE",
        ));
    }
    Ok(attributes)
}

/// Why this kernel cannot run a given `MoE` node, if it cannot.
///
/// Must be answered at *claim* time. `GetCapability` consults only the dtype
/// and shape filters, so a rejection raised later, in the kernel factory,
/// arrives after ORT has compiled the node onto this EP and is a **hard session
/// failure that no fallback recovers from**. ORT's own CPU `MoE` kernel runs
/// configurations this one does not yet implement — `use_sparse_mixer=1` most
/// notably, which real sparse-mixer mixtures set — so claiming and then failing
/// would take a model that works today and kill it at `CreateSession`.
///
/// Implemented by running the factory's own attribute parse, so a limit cannot
/// be added to `create` without appearing here too.
fn unsupported_reason(node: &Node) -> Option<String> {
    float_moe_attributes(node).err().map(|e| e.to_string())
}

impl KernelFactory for MoEFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _input_dtypes: &[nxrt_ir::DataType],
    ) -> Option<String> {
        unsupported_reason(node)
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(MoEKernel {
            attributes: float_moe_attributes(node)?,
            grouped_min_work: MOE_GROUPED_MIN_WORK,
        }))
    }
}

impl MoeAttributes {
    pub(super) fn from_node(node: &Node) -> Result<Self> {
        Self::from_node_impl(node, true)
    }

    pub(super) fn from_block_quantized_node(node: &Node) -> Result<Self> {
        Self::from_node_impl(node, false)
    }

    fn from_node_impl(node: &Node, parse_sparse_mixer: bool) -> Result<Self> {
        let k = int_attr(node, "k", 1)?;
        if k <= 0 {
            return Err(error(format!("k must be > 0, got {k}")));
        }
        let normalize = bool_attr(node, "normalize_routing_weights", false)?;
        if parse_sparse_mixer && bool_attr(node, "use_sparse_mixer", false)? {
            return Err(error(
                "use_sparse_mixer=1 is unsupported by the Phase-1 CPU reference kernel",
            ));
        }
        let activation_attributes = MoeActivationAttributes::from_node(node).map_err(error)?;
        Ok(Self {
            k: k as usize,
            activation: activation_attributes.activation,
            normalize_routing_weights: normalize,
            swiglu_fusion: activation_attributes.swiglu_fusion,
            activation_alpha: activation_attributes.activation_alpha,
            activation_beta: activation_attributes.activation_beta,
            swiglu_limit: activation_attributes.swiglu_limit,
        })
    }

    fn swiglu(&self, gate: f32, linear: f32) -> f32 {
        let g = gate.min(self.swiglu_limit);
        let l = linear.clamp(-self.swiglu_limit, self.swiglu_limit);
        g * sigmoid(self.activation_alpha * g) * (l + self.activation_beta)
    }
}

impl MoEKernel {
    fn workspace_layout(
        &self,
        shape: &[usize],
        inter: usize,
        has_fc3: bool,
        conversions: [std::alloc::Layout; 8],
    ) -> Result<WorkspaceLayout<11>> {
        if !matches!(shape.len(), 2 | 3) {
            return Err(error(format!(
                "input must be 2-D [rows, hidden] or 3-D [batch, sequence, hidden], got {shape:?}"
            )));
        }
        let invalid = || {
            error(format!(
                "execution workspace overflows for input {shape:?}, inter_size={inter}, k={}; reduce batch or projection dimensions",
                self.attributes.k
            ))
        };
        let rows = shape[..shape.len() - 1]
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(invalid)?;
        let hidden = shape[shape.len() - 1];
        let input_elements = rows.checked_mul(hidden).ok_or_else(invalid)?;
        let accumulator =
            std::alloc::Layout::array::<f32>(input_elements).map_err(|_| invalid())?;
        let fc1 = self.attributes.checked_fc1_size(inter, "MoE")?;
        let grouped_possible =
            projection_work_units(rows, fc1, hidden, inter) >= self.grouped_min_work;
        let bound = if hidden == 0 {
            0
        } else if grouped_possible {
            rows.checked_mul(self.attributes.k).ok_or_else(invalid)?
        } else {
            rows
        };
        let [a, b] = MoeWorkspace::bank_layouts(bound, hidden, inter, &self.attributes, has_fc3)?;
        let [x, router, fc1, b1, fc2, b2, fc3, b3] = conversions;
        WorkspaceLayout::new([a, b, accumulator, x, router, fc1, b1, fc2, b2, fc3, b3])
    }
}

impl Kernel for MoEKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        let required = |index: usize, name: &str| {
            inputs
                .get(index)
                .filter(|input| input.present)
                .ok_or_else(|| {
                    error(format!(
                        "required input {index} ('{name}') is absent during workspace preparation"
                    ))
                })
        };
        let input = required(0, "input")?;
        if !matches!(
            input.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(error(format!(
                "input 0 requires Float32, Float16, or BFloat16, got {:?}",
                input.dtype
            )));
        }
        let fc2 = required(4, "fc2_experts_weights")?;
        require_shape("fc2_experts_weights", fc2.shape, 3)?;
        let layout = self.workspace_layout(
            input.shape,
            fc2.shape[2],
            inputs.get(6).is_some_and(|v| v.present),
            [std::alloc::Layout::new::<()>(); 8],
        )?;
        if layout.bytes() != 0 {
            // Metadata cannot decide whether a floating source can be borrowed.
            return Ok(nxrt_ep_api::WorkspacePreparation::Deferred);
        }
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(0),
                alignment: layout.alignment(),
                ..WorkspaceRequirement::NONE
            },
        ))
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        _outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        _output_metadata: &[nxrt_ep_api::OutputMetadata<'_>],
        _cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        let sources = MoeInputs::new(inputs, metadata)?;
        require_shape("fc2_experts_weights", inputs[4].shape, 3)?;
        let empty = inputs[0].shape.contains(&0);
        let layout = self.workspace_layout(
            inputs[0].shape,
            inputs[4].shape[2],
            inputs.get(6).is_some_and(|v| !v.is_absent()),
            sources.layouts(empty)?,
        )?;
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(layout.bytes() as u64),
                alignment: layout.alignment(),
                ..WorkspaceRequirement::NONE
            },
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        check_arity("MoE", inputs, outputs, 5, 8, 1)?;
        if outputs.len() != 1 {
            return Err(error(format!(
                "expected exactly 1 output, got {}",
                outputs.len()
            )));
        }

        for (index, name) in [
            (0, "input"),
            (1, "router_probs"),
            (2, "fc1_experts_weights"),
            (4, "fc2_experts_weights"),
        ] {
            if inputs[index].is_absent() {
                return Err(error(format!(
                    "required input {index} ('{name}') is absent"
                )));
            }
        }
        for (index, input) in inputs.iter().enumerate().filter(|(_, v)| !v.is_absent()) {
            if !matches!(
                input.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ) {
                return Err(error(format!(
                    "input {index} requires Float32, Float16, or BFloat16, got {:?}",
                    input.dtype
                )));
            }
            if input.dtype != inputs[0].dtype {
                return Err(error(format!(
                    "input {index} dtype {:?} must match input 0 dtype {:?}",
                    input.dtype, inputs[0].dtype
                )));
            }
        }
        if !matches!(
            outputs[0].dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(error(format!(
                "output requires Float32, Float16, or BFloat16, got {:?}",
                outputs[0].dtype
            )));
        }

        let x_shape = inputs[0].shape;
        if !matches!(x_shape.len(), 2 | 3) {
            return Err(error(format!(
                "input must be 2-D [rows, hidden] or 3-D [batch, sequence, hidden], got {x_shape:?}"
            )));
        }
        if outputs[0].shape != x_shape {
            return Err(error(format!(
                "output shape {:?} must equal input shape {x_shape:?}",
                outputs[0].shape
            )));
        }
        let hidden = *x_shape.last().unwrap();
        let rows = x_shape[..x_shape.len() - 1]
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| {
                error(format!(
                    "flattened input row count overflows for {x_shape:?}; reduce batch dimensions"
                ))
            })?;
        require_shape("router_probs", inputs[1].shape, 2)?;
        if inputs[1].shape[0] != rows {
            return Err(error(format!(
                "router_probs rows {} must equal flattened input rows {rows}",
                inputs[1].shape[0]
            )));
        }
        let experts = inputs[1].shape[1];
        if self.attributes.k > experts {
            return Err(error(format!(
                "requires 0 < k <= num_experts, got k={} and num_experts={experts}",
                self.attributes.k
            )));
        }

        require_shape("fc1_experts_weights", inputs[2].shape, 3)?;
        require_shape("fc2_experts_weights", inputs[4].shape, 3)?;
        if inputs[2].shape[0] != experts || inputs[4].shape[0] != experts {
            return Err(error(format!(
                "expert weight counts must equal router num_experts {experts}"
            )));
        }
        if inputs[2].shape[2] != hidden {
            return Err(error(format!(
                "fc1_experts_weights must have canonical shape [experts, fc1_size, hidden={hidden}], got {:?}",
                inputs[2].shape
            )));
        }
        if inputs[4].shape[1] != hidden {
            return Err(error(format!(
                "fc2_experts_weights must have canonical shape [experts, hidden={hidden}, inter_size], got {:?}",
                inputs[4].shape
            )));
        }
        let inter = inputs[4].shape[2];
        let expected_fc1 = self.attributes.checked_fc1_size(inter, "MoE")?;
        if inputs[2].shape[1] != expected_fc1 {
            return Err(error(format!(
                "fc1_experts_weights dimension 1 must be {expected_fc1}, got {}",
                inputs[2].shape[1]
            )));
        }

        validate_bias("fc1_experts_bias", inputs, 3, experts, expected_fc1)?;
        validate_bias("fc2_experts_bias", inputs, 5, experts, hidden)?;

        let has_fc3 = inputs.get(6).is_some_and(|v| !v.is_absent());
        let uses_separate_gate = self.attributes.uses_separate_gate(has_fc3);
        if uses_separate_gate {
            let view = inputs
                .get(6)
                .filter(|v| !v.is_absent())
                .ok_or_else(|| error("unfused swiglu requires input 6 fc3_experts_weights"))?;
            require_exact_shape("fc3_experts_weights", view.shape, &[experts, inter, hidden])?;
            validate_bias("fc3_experts_bias", inputs, 7, experts, inter)?;
        } else {
            if has_fc3 {
                return Err(error(
                    "fc3_experts_weights is only valid for unfused swiglu or silu gated-GLU",
                ));
            }
            if inputs.get(7).is_some_and(|v| !v.is_absent()) {
                return Err(error(
                    "fc3_experts_bias requires fc3_experts_weights in unfused swiglu or silu gated-GLU",
                ));
            }
        }

        let sources = MoeInputs::new(inputs, &[])?;
        let empty = rows == 0 || hidden == 0;
        let layout = self.workspace_layout(x_shape, inter, has_fc3, sources.layouts(empty)?)?;
        // SAFETY: exclusive Host backing lives through this synchronous call.
        let [
            input,
            projection,
            mut accumulator,
            x,
            router,
            fc1,
            b1,
            fc2,
            b2,
            fc3,
            b3,
        ] = unsafe {
            ProjectionScratch::bind_layout("MoE execution workspace", layout, workspace)?
        };
        let mut scratch = MoeWorkspace { input, projection };

        if empty {
            return write_dense_f32_narrow("MoE", &mut outputs[0], &[]);
        }
        // Every non-borrowable source shares this operation's one admitted owner.
        let mut conversions = [x, router, fc1, b1, fc2, b2, fc3, b3];
        let values = sources.read(&mut conversions)?;
        let mut plan = RoutingPlan::build(
            values.router,
            rows,
            experts,
            self.attributes.k,
            self.attributes.normalize_routing_weights,
        )?;
        let driver =
            if use_grouped_driver(&plan, expected_fc1, hidden, inter, self.grouped_min_work) {
                plan.build_row_slots();
                run_moe_grouped
            } else {
                run_moe_per_expert
            };
        let output = driver(
            &plan,
            values.input,
            values.fc1,
            values.fc1_bias,
            values.fc2,
            values.fc2_bias,
            values.fc3,
            values.fc3_bias,
            expected_fc1,
            hidden,
            inter,
            &self.attributes,
            &mut scratch,
            &mut accumulator,
        )?;
        write_dense_f32_narrow("MoE", &mut outputs[0], output)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl MoeAttributes {
    pub(super) fn checked_fc1_size(&self, inter: usize, op: &str) -> Result<usize> {
        if self.activation == Activation::Swiglu && self.swiglu_fusion != 0 {
            inter.checked_mul(2).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{op}: fused SwiGLU FC1 width overflow for inter_size {inter}"
                ))
            })
        } else {
            Ok(inter)
        }
    }

    fn is_gated(&self, has_fc3: bool) -> bool {
        self.activation == Activation::Swiglu || (self.activation == Activation::Silu && has_fc3)
    }

    fn gated_pair_indices(&self, index: usize, inter: usize, separate: bool) -> (usize, usize) {
        if separate {
            (index, index)
        } else if self.swiglu_fusion == 1 {
            (2 * index, 2 * index + 1)
        } else {
            (index, inter + index)
        }
    }

    pub(super) fn uses_separate_gate(&self, has_fc3: bool) -> bool {
        (self.activation == Activation::Swiglu && self.swiglu_fusion == 0)
            || (self.activation == Activation::Silu && has_fc3)
    }
}

/// Rows below this many elements stay on the calling thread: a `rayon`
/// fan-out costs more than a few thousand floats of memcpy or activation.
const MIN_PARALLEL_MOE_ELEMENTS: usize = 16 * 1024;

/// Apply `f` to every `width`-wide row of `data`, in parallel once the pass is
/// large enough to pay for the fan-out.
///
/// Every stage between the two expert GEMMs - the gather, the bias adds, the
/// activation and the weighted scatter - is a row-wise map, and each was a
/// serial scalar loop before. On a 512-token Mixtral-shaped forward those
/// stages touch more bytes than the GEMMs do, so leaving them serial capped
/// the whole operator's thread scaling regardless of how well MLAS threaded
/// the GEMMs themselves.
fn for_each_row<F>(data: &mut [f32], width: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Send + Sync,
{
    if width == 0 {
        return;
    }
    let rows = data.len() / width;
    match parallel_rows_per_task(rows, width) {
        Some(rows_per_task) => {
            use rayon::prelude::*;
            data.par_chunks_mut(rows_per_task * width)
                .enumerate()
                .for_each(|(chunk, block)| {
                    let base = chunk * rows_per_task;
                    for (offset, row) in block.chunks_mut(width).enumerate() {
                        f(base + offset, row);
                    }
                });
        }
        None => {
            for (index, row) in data.chunks_mut(width).enumerate() {
                f(index, row);
            }
        }
    }
}

/// Whole rows per `rayon` task, or `None` to stay on the calling thread.
///
/// The task count is capped at the width the GEMMs themselves will use, not at
/// `rayon`'s global pool size. `NXRT_CPU_DECODE_THREADS` bounds MLAS but
/// not `rayon`, so fanning these passes out to every logical CPU would run the
/// operator wider than the caller asked for - and, measured against a real ORT
/// session configured with the same width, would not be a like-for-like
/// comparison.
fn parallel_rows_per_task(rows: usize, width: usize) -> Option<usize> {
    if rows < 2 || rows.saturating_mul(width) < MIN_PARALLEL_MOE_ELEMENTS {
        return None;
    }
    let workers = moe_worker_budget().min(rows);
    if workers < 2 {
        return None;
    }
    Some(rows.div_ceil(workers).max(1))
}

fn moe_worker_budget() -> usize {
    rayon::current_num_threads().max(1)
}

/// One contiguous run of routed rows that share an expert.
#[derive(Clone, Copy, Debug)]
struct ExpertGroup {
    expert: usize,
    /// First slot of the run in the routed-row ordering.
    start: usize,
    /// Number of routed rows in the run.
    len: usize,
}

/// Top-k routing flattened into a slot ordering: all rows routed to the lowest
/// active expert first, then the next, and so on.
///
/// Laying the routed rows out this way is what lets every later stage be a flat
/// row-wise map over one buffer, and it makes each expert's GEMM operand a
/// contiguous window - the precondition for handing several experts to MLAS as
/// a single batched GEMM.
struct RoutingPlan {
    rows: usize,
    k: usize,
    /// Source row for each slot.
    slot_row: Vec<u32>,
    /// Expert serving each slot, for the per-expert bias lookup.
    slot_expert: Vec<u32>,
    /// Routing weight for each slot.
    slot_weight: Vec<f32>,
    /// Slots serving each row, `k` entries per row, ascending by expert.
    /// `u32::MAX` marks an unused entry.
    row_slots: Vec<u32>,
    groups: Vec<ExpertGroup>,
}

impl RoutingPlan {
    fn build(
        router: &[f32],
        rows: usize,
        experts: usize,
        k: usize,
        normalize: bool,
    ) -> Result<Self> {
        if rows.checked_mul(experts) != Some(router.len()) {
            return Err(error(format!(
                "routing planner received {} values for rows={rows}, experts={experts}; bind rows * experts router logits",
                router.len()
            )));
        }
        let mut per_expert: Vec<Vec<(u32, f32)>> = vec![Vec::new(); experts];
        let mut routing = RoutingScratch::default();
        for row in 0..rows {
            for &(expert, weight) in routing
                .weights(
                    &router[row * experts..(row + 1) * experts],
                    None,
                    k,
                    normalize,
                )?
                .iter()
            {
                per_expert[expert].push((row as u32, weight));
            }
        }
        drop(routing);
        let total = per_expert.iter().map(Vec::len).sum::<usize>();
        let mut slot_row = Vec::with_capacity(total);
        let mut slot_expert = Vec::with_capacity(total);
        let mut slot_weight = Vec::with_capacity(total);
        let mut groups = Vec::new();
        for (expert, assigned) in per_expert.iter().enumerate() {
            if assigned.is_empty() {
                continue;
            }
            groups.push(ExpertGroup {
                expert,
                start: slot_row.len(),
                len: assigned.len(),
            });
            for &(row, weight) in assigned {
                slot_row.push(row);
                slot_expert.push(expert as u32);
                slot_weight.push(weight);
            }
        }
        Ok(Self {
            rows,
            k,
            slot_row,
            slot_expert,
            slot_weight,
            row_slots: Vec::new(),
            groups,
        })
    }

    /// Invert the layout so the final scatter can be a parallel map over
    /// *output* rows: two experts share an output row, so scattering by expert
    /// would race.
    ///
    /// Only the grouped driver scatters that way, and this is an `rows * k`
    /// allocation, so the per-expert driver does not pay for it.
    fn build_row_slots(&mut self) {
        self.row_slots = vec![u32::MAX; self.rows * self.k];
        let mut filled = vec![0usize; self.rows];
        for (slot, &row) in self.slot_row.iter().enumerate() {
            let row = row as usize;
            self.row_slots[row * self.k + filled[row]] = slot as u32;
            filled[row] += 1;
        }
    }

    fn slots(&self) -> usize {
        self.slot_row.len()
    }
}

/// `output[slot, out_features] = input[slot, in_features] * weights[expert]ᵀ`
/// for every routed slot.
///
/// Experts whose groups hold the same number of rows are issued as one batched
/// MLAS GEMM. A decode step is the extreme case: `k` groups of exactly one row
/// each, which individually look far too small for MLAS to thread and pay a
/// full dispatch each.
///
/// The per-expert bias is deliberately **not** applied here. Both biases fold
/// into a pass that already reads the result - FC1's into the activation,
/// FC2's into the weighted scatter - which removes two full read-modify-write
/// passes over the largest intermediates in the operator.
fn grouped_linear(
    input: &[f32],
    plan: &RoutingPlan,
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    output: &mut [f32],
) -> Result<()> {
    let expert_stride = out_features * in_features;

    {
        for group in &plan.groups {
            let expert = &weights[group.expert * expert_stride..(group.expert + 1) * expert_stride];
            gemm_bt(
                &input[group.start * in_features..(group.start + group.len) * in_features],
                expert,
                &mut output[group.start * out_features..(group.start + group.len) * out_features],
                group.len,
                in_features,
                out_features,
            )?;
        }
    }
    Ok(())
}

/// Average GEMM work per expert group, in multiply-accumulates, below which
/// the grouped driver is *not* used.
///
/// Measured, not derived. Against a real ORT CPU session on 9 synthetic
/// production-shaped MoE graphs x 3 thread counts, the grouped driver wins
/// decisively once each expert's own GEMMs are large (1.35x-1.57x less native
/// time at 512 tokens) and loses by 5-16% when they are small: at that size
/// MLAS's per-GEMM threading is already the limit, and the extra gather and
/// scatter buffers cost more than parallelising the elementwise stages saves.
/// The measured separation was 7.6e7 (losing) to 6.3e8 (winning) work units,
/// so the floor sits near the geometric mean of that band.
///
/// This is a one-host calibration on an AMD EPYC 9V74 (16C/32T, 32 MiB L3).
const MOE_GROUPED_MIN_WORK: u64 = 300_000_000;

/// Whether the grouped/batched driver is expected to beat the per-expert loop.
///
/// The discriminator is the work in *one* expert's GEMMs, not the total: the
/// grouped driver's win comes from parallelising the gather, activation and
/// scatter, which only matters once MLAS is already saturating the machine
/// inside each expert's GEMM. The largest group determines that opportunity;
/// `fc1_size + inter` counts both the FC1(+FC3) and FC2 passes.
fn use_grouped_driver(
    plan: &RoutingPlan,
    fc1_size: usize,
    hidden: usize,
    inter: usize,
    min_work: u64,
) -> bool {
    let groups = plan.groups.len();
    if groups == 0 {
        return true;
    }
    if moe_worker_budget() < 2 {
        // Single-threaded: the two drivers measured identically, so prefer the
        // one with fewer intermediate buffers.
        return false;
    }
    grouped_work_units(plan, fc1_size, hidden, inter) >= min_work
}

/// The gate's work estimate, split out so it can be pinned by a test on a
/// machine of any width.
///
/// The largest group rather than the mean: a collapsed router that sends most
/// of its rows to one expert still has one large GEMM to hide the elementwise
/// stages behind, and the mean would hide it.
fn grouped_work_units(plan: &RoutingPlan, fc1_size: usize, hidden: usize, inter: usize) -> u64 {
    let rows_per_group = plan.groups.iter().map(|group| group.len).max().unwrap_or(0);
    projection_work_units(rows_per_group, fc1_size, hidden, inter)
}

fn projection_work_units(rows: usize, fc1_size: usize, hidden: usize, inter: usize) -> u64 {
    (rows as u64)
        .saturating_mul(hidden as u64)
        .saturating_mul((fc1_size as u64).saturating_add(inter as u64))
}

/// The per-expert driver: gather each expert's rows into the shared lane, run
/// the pair of expert GEMMs, then accumulate the weighted result.
///
/// Kept as the small-shape path: compute one expert at a time, retaining the
/// serial gather, activation and scatter policy. Both scratch banks are reused
/// by every expert rather than allocating intermediate matrices per group.
///
/// Iterating `plan.groups` reproduces the ascending-expert order, and slots
/// inside a group are in ascending row order, so this is **bit-identical** to
/// the grouped driver rather than merely close.
#[allow(clippy::too_many_arguments)]
fn run_moe_per_expert<'out>(
    plan: &RoutingPlan,
    x: &[f32],
    fc1_weights: &[f32],
    fc1_bias: Option<&[f32]>,
    fc2_weights: &[f32],
    fc2_bias: Option<&[f32]>,
    fc3_weights: Option<&[f32]>,
    fc3_bias: Option<&[f32]>,
    fc1_size: usize,
    hidden: usize,
    inter: usize,
    attributes: &MoeAttributes,
    scratch: &mut MoeWorkspace<'_>,
    accumulator: &'out mut ProjectionScratch<'_>,
) -> Result<&'out [f32]> {
    let output = accumulator.zeroed_prefix(plan.rows * hidden)?;
    if plan.slots() == 0 || hidden == 0 {
        return Ok(output);
    }
    for group in &plan.groups {
        let expert = group.expert;
        let slots = group.start..group.start + group.len;
        let expert_out = scratch.run_dense_expert(
            x,
            plan.slot_row[slots.clone()].iter().map(|&row| row as usize),
            DenseExpertWeights {
                fc1: &fc1_weights[expert * fc1_size * hidden..(expert + 1) * fc1_size * hidden],
                fc1_bias: fc1_bias.map(|b| &b[expert * fc1_size..(expert + 1) * fc1_size]),
                fc2: &fc2_weights[expert * hidden * inter..(expert + 1) * hidden * inter],
                fc2_bias: fc2_bias.map(|b| &b[expert * hidden..(expert + 1) * hidden]),
                fc3: fc3_weights
                    .map(|w| &w[expert * inter * hidden..(expert + 1) * inter * hidden]),
                fc3_bias: fc3_bias.map(|b| &b[expert * inter..(expert + 1) * inter]),
            },
            fc1_size,
            hidden,
            inter,
            attributes,
        )?;
        for (local, slot) in slots.enumerate() {
            let row = plan.slot_row[slot] as usize;
            let weight = plan.slot_weight[slot];
            let src = &expert_out[local * hidden..(local + 1) * hidden];
            let dst = &mut output[row * hidden..(row + 1) * hidden];
            for (out, &value) in dst.iter_mut().zip(src) {
                *out += weight * value;
            }
        }
    }
    Ok(output)
}

/// Run every routed row through its expert and scatter the weighted results
/// back onto the output rows.
///
/// This is the whole operator between routing and the output write: gather,
/// FC1 (+ optional FC3 gate), activation, FC2, weighted accumulation. Each
/// stage is one pass over one buffer, so the only serial work left is the
/// routing itself.
#[allow(clippy::too_many_arguments)]
fn run_moe_grouped<'out>(
    plan: &RoutingPlan,
    x: &[f32],
    fc1_weights: &[f32],
    fc1_bias: Option<&[f32]>,
    fc2_weights: &[f32],
    fc2_bias: Option<&[f32]>,
    fc3_weights: Option<&[f32]>,
    fc3_bias: Option<&[f32]>,
    fc1_size: usize,
    hidden: usize,
    inter: usize,
    attributes: &MoeAttributes,
    scratch: &mut MoeWorkspace<'_>,
    accumulator: &'out mut ProjectionScratch<'_>,
) -> Result<&'out [f32]> {
    let slots = plan.slots();
    let output = accumulator.zeroed_prefix(plan.rows * hidden)?;
    if slots == 0 || hidden == 0 {
        return Ok(output);
    }
    debug_assert_eq!(
        plan.row_slots.len(),
        plan.rows * plan.k,
        "run_moe_grouped needs the row->slot inversion; call build_row_slots first"
    );

    let gathered = match parallel_rows_per_task(slots, hidden) {
        Some(rows_per_task) => scratch.input.gather_rows_parallel(
            x,
            hidden,
            &plan.slot_row,
            std::num::NonZeroUsize::new(rows_per_task).expect("parallel row tasks are nonempty"),
        )?,
        None => {
            scratch
                .input
                .gather_rows(x, hidden, plan.slot_row.iter().map(|&row| row as usize))?
        }
    };
    let separate = attributes.uses_separate_gate(fc3_weights.is_some());
    let projections = scratch
        .projection
        .zeroed_prefix(slots * (fc1_size + if separate { inter } else { 0 }))?;
    let (fc1_out, gate) = projections.split_at_mut(slots * fc1_size);
    grouped_linear(gathered, plan, fc1_weights, fc1_size, hidden, fc1_out)?;
    let gate = if separate {
        grouped_linear(
            gathered,
            plan,
            fc3_weights.expect("validated separate gate FC3"),
            inter,
            hidden,
            gate,
        )?;
        Some(&*gate)
    } else {
        None
    };
    let expert_out = if attributes.is_gated(fc3_weights.is_some()) {
        let activated = scratch.input.zeroed_prefix(slots * inter)?;
        apply_gated_activation(
            fc1_out, gate, plan, fc1_bias, fc3_bias, fc1_size, inter, attributes, activated,
        );
        let expert_out = scratch.projection.zeroed_prefix(slots * hidden)?;
        grouped_linear(activated, plan, fc2_weights, hidden, inter, expert_out)?;
        expert_out
    } else {
        for_each_row(fc1_out, fc1_size, |slot, row| {
            let bias = expert_bias(fc1_bias, &plan.slot_expert, slot, fc1_size);
            for (index, value) in row.iter_mut().enumerate() {
                *value = activate(
                    attributes.activation,
                    *value + bias.map_or(0.0, |bias| bias[index]),
                );
            }
        });
        let expert_out = scratch.input.zeroed_prefix(slots * hidden)?;
        grouped_linear(fc1_out, plan, fc2_weights, hidden, inter, expert_out)?;
        expert_out
    };

    let (row_slots, slot_weight, slot_expert, k) = (
        &plan.row_slots,
        &plan.slot_weight,
        &plan.slot_expert,
        plan.k,
    );
    for_each_row(output, hidden, |row, destination| {
        for &slot in &row_slots[row * k..(row + 1) * k] {
            if slot == u32::MAX {
                continue;
            }
            let slot = slot as usize;
            let weight = slot_weight[slot];
            let contribution = &expert_out[slot * hidden..(slot + 1) * hidden];
            match fc2_bias {
                Some(bias) => {
                    let expert = slot_expert[slot] as usize;
                    let bias = &bias[expert * hidden..(expert + 1) * hidden];
                    for ((value, &source), &bias) in
                        destination.iter_mut().zip(contribution).zip(bias)
                    {
                        *value += weight * (source + bias);
                    }
                }
                None => {
                    for (value, &source) in destination.iter_mut().zip(contribution) {
                        *value += weight * source;
                    }
                }
            }
        }
    });
    Ok(output)
}

fn expert_bias<'a>(
    bias: Option<&'a [f32]>,
    slot_expert: &[u32],
    slot: usize,
    width: usize,
) -> Option<&'a [f32]> {
    bias.map(|bias| {
        let expert = slot_expert[slot] as usize;
        &bias[expert * width..(expert + 1) * width]
    })
}

/// Per-expert projections have already added bias; grouped projections add it
/// here, including their existing +0 operation when an optional bias is absent.
/// Distinct static states keep that decision out of the element loop.
trait ActivationBias: Copy {
    fn value(self, linear: bool, index: usize, value: f32) -> f32;
}

#[derive(Clone, Copy)]
struct AppliedActivationBias;

impl ActivationBias for AppliedActivationBias {
    fn value(self, _linear: bool, _index: usize, value: f32) -> f32 {
        value
    }
}

#[derive(Clone, Copy)]
struct PendingActivationBias<'a> {
    fc1: Option<&'a [f32]>,
    linear: Option<&'a [f32]>,
}

impl ActivationBias for PendingActivationBias<'_> {
    fn value(self, linear: bool, index: usize, value: f32) -> f32 {
        value + if linear { self.linear } else { self.fc1 }.map_or(0.0, |bias| bias[index])
    }
}

#[inline]
fn gated_activation_row(
    output: &mut [f32],
    fc1: &[f32],
    fc3: Option<&[f32]>,
    inter: usize,
    attributes: &MoeAttributes,
    bias: impl ActivationBias,
) {
    let linear = fc3.unwrap_or(fc1);
    for (index, value) in output.iter_mut().enumerate() {
        let (g, l) = attributes.gated_pair_indices(index, inter, fc3.is_some());
        *value = attributes.swiglu(bias.value(false, g, fc1[g]), bias.value(true, l, linear[l]));
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_gated_activation(
    fc1_out: &[f32],
    gate_source: Option<&[f32]>,
    plan: &RoutingPlan,
    fc1_bias: Option<&[f32]>,
    fc3_bias: Option<&[f32]>,
    fc1_size: usize,
    inter: usize,
    attributes: &MoeAttributes,
    activated: &mut [f32],
) {
    for_each_row(activated, inter, |slot, row| {
        let fc1 = &fc1_out[slot * fc1_size..(slot + 1) * fc1_size];
        let fc3 = gate_source.map(|gate| &gate[slot * inter..(slot + 1) * inter]);
        let fc1_bias = expert_bias(fc1_bias, &plan.slot_expert, slot, fc1_size);
        let linear_bias = if fc3.is_some() {
            expert_bias(fc3_bias, &plan.slot_expert, slot, inter)
        } else {
            fc1_bias
        };
        gated_activation_row(
            row,
            fc1,
            fc3,
            inter,
            attributes,
            PendingActivationBias {
                fc1: fc1_bias,
                linear: linear_bias,
            },
        );
    });
}

/// Two exclusive banks, reused only after the previous phase's final read.
pub(super) struct MoeWorkspace<'a> {
    pub(super) input: ProjectionScratch<'a>,
    pub(super) projection: ProjectionScratch<'a>,
}
pub(super) struct DenseExpertWeights<'a> {
    pub(super) fc1: &'a [f32],
    pub(super) fc1_bias: Option<&'a [f32]>,
    pub(super) fc2: &'a [f32],
    pub(super) fc2_bias: Option<&'a [f32]>,
    pub(super) fc3: Option<&'a [f32]>,
    pub(super) fc3_bias: Option<&'a [f32]>,
}
impl MoeWorkspace<'_> {
    /// One bank layout shared by dense and compressed expert execution.
    /// The bound is routed rows; only whole-operator batching may multiply it.
    pub(super) fn bank_layouts(
        rows: usize,
        hidden: usize,
        inter: usize,
        attributes: &MoeAttributes,
        has_fc3: bool,
    ) -> Result<[std::alloc::Layout; 2]> {
        let invalid = || {
            EpError::KernelFailed(format!(
                "MoE expert workspace overflows for rows={rows}, hidden={hidden}, inter={inter}; reduce batch or projection dimensions"
            ))
        };
        let fc1 = attributes.checked_fc1_size(inter, "MoE expert workspace")?;
        let widths = if attributes.is_gated(has_fc3) {
            [
                hidden.max(inter),
                fc1.checked_add(if attributes.uses_separate_gate(has_fc3) {
                    inter
                } else {
                    0
                })
                .ok_or_else(invalid)?
                .max(hidden),
            ]
        } else {
            [hidden, inter]
        };
        let [a, b] = widths.map(|width| {
            std::alloc::Layout::array::<f32>(rows.checked_mul(width).ok_or_else(invalid)?)
                .map_err(|_| invalid())
        });
        Ok([a?, b?])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_dense_expert(
        &mut self,
        x: &[f32],
        row_indices: impl ExactSizeIterator<Item = usize>,
        weights: DenseExpertWeights<'_>,
        fc1_size: usize,
        hidden: usize,
        inter: usize,
        attributes: &MoeAttributes,
    ) -> Result<&[f32]> {
        let fc1 = DenseExpertProjection {
            weights: weights.fc1,
            out_features: fc1_size,
            in_features: hidden,
        };
        let fc2 = DenseExpertProjection {
            weights: weights.fc2,
            out_features: hidden,
            in_features: inter,
        };
        let fc3 = weights.fc3.map(|weights| DenseExpertProjection {
            weights,
            out_features: inter,
            in_features: hidden,
        });
        self.run_expert_projections(
            x,
            row_indices,
            &fc1,
            weights.fc1_bias,
            &fc2,
            weights.fc2_bias,
            fc3.as_ref(),
            weights.fc3_bias,
            attributes,
            |projection, input, rows, bias, output| {
                linear_grouped_into(
                    input,
                    rows,
                    projection.weights,
                    bias,
                    projection.out_features,
                    projection.in_features,
                    output,
                )
            },
        )
    }

    /// Each projection fills a caller bank; one exclusive decode lane may be
    /// reused by the callback. Returned expert output borrows only these banks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_expert_projections<P: ExpertProjection>(
        &mut self,
        x: &[f32],
        mut row_indices: impl ExactSizeIterator<Item = usize>,
        fc1_projection: &P,
        fc1_bias: Option<&[f32]>,
        fc2: &P,
        fc2_bias: Option<&[f32]>,
        fc3: Option<&P>,
        fc3_bias: Option<&[f32]>,
        attributes: &MoeAttributes,
        mut apply: impl FnMut(&P, &[f32], usize, Option<&[f32]>, &mut [f32]) -> Result<()>,
    ) -> Result<&[f32]> {
        let hidden = fc1_projection.in_features();
        let inter = fc2.in_features();
        let fc1_size = fc1_projection.out_features();
        let has_fc3 = fc3.is_some();
        let rows = row_indices.len();
        let input = if rows == 1 {
            let row = row_indices.next().expect("one routed row");
            let input = row
                .checked_mul(hidden)
                .and_then(|start| x.get(start..))
                .and_then(|tail| tail.get(..hidden));
            input.ok_or_else(|| EpError::KernelFailed(format!(
                "MoE expert input row {row} with hidden width {hidden} exceeds {} input values; validate routed row indices", x.len()
            )))?
        } else {
            self.input.gather_rows(x, hidden, row_indices)?
        };
        let separate = attributes.uses_separate_gate(fc3.is_some());
        let projections = self
            .projection
            .zeroed_prefix(rows * (fc1_size + if separate { inter } else { 0 }))?;
        let (fc1, fc3_output) = projections.split_at_mut(rows * fc1_size);
        apply(fc1_projection, input, rows, fc1_bias, fc1)?;
        #[cfg(test)]
        numerical_trace::record("fc1", input, rows, fc1_bias, fc1);
        let fc3 = if separate {
            apply(
                fc3.expect("validated separate FC3"),
                input,
                rows,
                fc3_bias,
                fc3_output,
            )?;
            #[cfg(test)]
            numerical_trace::record("fc3", input, rows, fc3_bias, fc3_output);
            Some(&*fc3_output)
        } else {
            None
        };
        if attributes.is_gated(has_fc3) {
            let activated = self.input.zeroed_prefix(rows * inter)?;
            // Keep the per-expert activation serial, as before.
            if inter != 0 {
                for (row, target) in activated.chunks_mut(inter).enumerate() {
                    gated_activation_row(
                        target,
                        &fc1[row * fc1_size..(row + 1) * fc1_size],
                        fc3.map(|linear| &linear[row * inter..(row + 1) * inter]),
                        inter,
                        attributes,
                        AppliedActivationBias,
                    );
                }
            }
            let output = self.projection.zeroed_prefix(rows * hidden)?;
            apply(fc2, activated, rows, fc2_bias, output)?;
            #[cfg(test)]
            numerical_trace::record("fc2", activated, rows, fc2_bias, output);
            Ok(output)
        } else {
            for value in fc1.iter_mut() {
                *value = activate(attributes.activation, *value);
            }
            let output = self.input.zeroed_prefix(rows * hidden)?;
            apply(fc2, fc1, rows, fc2_bias, output)?;
            #[cfg(test)]
            numerical_trace::record("fc2", fc1, rows, fc2_bias, output);
            Ok(output)
        }
    }
}

/// Portable single-token reference expert: plain scalar dot products, no GEMM,
/// no transposes. Production uses grouped GEMM projections at every row count;
/// this is kept as the independent oracle the tests compare against.
#[cfg(test)]
pub(super) fn run_expert(
    input: &[f32],
    fc1_weights: &[f32],
    fc1_bias: Option<&[f32]>,
    fc2_weights: &[f32],
    fc2_bias: Option<&[f32]>,
    fc3_weights: Option<&[f32]>,
    fc3_bias: Option<&[f32]>,
    fc1_size: usize,
    hidden: usize,
    inter: usize,
    attributes: &MoeAttributes,
) -> Vec<f32> {
    let mut fc1_out = linear(input, fc1_weights, fc1_bias, fc1_size, hidden);
    let activated = match attributes.activation {
        Activation::Swiglu => {
            let linear_part;
            let gate_part;
            if attributes.swiglu_fusion == 0 {
                gate_part = fc1_out;
                linear_part = linear(
                    input,
                    fc3_weights.expect("validated unfused swiglu FC3"),
                    fc3_bias,
                    inter,
                    hidden,
                );
            } else if attributes.swiglu_fusion == 1 {
                let mut gate = Vec::with_capacity(inter);
                let mut linear = Vec::with_capacity(inter);
                for pair in fc1_out.as_chunks::<2>().0 {
                    gate.push(pair[0]);
                    linear.push(pair[1]);
                }
                gate_part = gate;
                linear_part = linear;
            } else {
                linear_part = fc1_out.split_off(inter);
                gate_part = fc1_out;
            }
            gate_part
                .into_iter()
                .zip(linear_part)
                .map(|(g, l)| attributes.swiglu(g, l))
                .collect()
        }
        Activation::Silu if fc3_weights.is_some() => {
            let linear_part = linear(
                input,
                fc3_weights.expect("validated SiLU gated FC3"),
                fc3_bias,
                inter,
                hidden,
            );
            fc1_out
                .into_iter()
                .zip(linear_part)
                .map(|(g, l)| attributes.swiglu(g, l))
                .collect()
        }
        activation => {
            for value in &mut fc1_out {
                *value = activate(activation, *value);
            }
            fc1_out
        }
    };
    linear(&activated, fc2_weights, fc2_bias, hidden, inter)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_expert_grouped(
    input: &[f32],
    rows: usize,
    fc1_weights: &[f32],
    fc1_bias: Option<&[f32]>,
    fc2_weights: &[f32],
    fc2_bias: Option<&[f32]>,
    fc3_weights: Option<&[f32]>,
    fc3_bias: Option<&[f32]>,
    fc1_size: usize,
    hidden: usize,
    inter: usize,
    attributes: &MoeAttributes,
) -> Result<Vec<f32>> {
    let fc1 = DenseExpertProjection {
        weights: fc1_weights,
        out_features: fc1_size,
        in_features: hidden,
    };
    let fc2 = DenseExpertProjection {
        weights: fc2_weights,
        out_features: hidden,
        in_features: inter,
    };
    let fc3 = fc3_weights.map(|weights| DenseExpertProjection {
        weights,
        out_features: inter,
        in_features: hidden,
    });
    run_expert_projections(
        input,
        rows,
        &fc1,
        fc1_bias,
        &fc2,
        fc2_bias,
        fc3.as_ref(),
        fc3_bias,
        attributes,
        |projection, input, rows, bias| projection.apply(input, rows, bias),
    )
}

/// Projection geometry shared by dense and compressed expert execution.
/// The sequential apply callback may borrow one exclusive scratch buffer; each
/// result remains owned while subsequent projections overwrite that scratch.
pub(super) trait ExpertProjection {
    fn out_features(&self) -> usize;
    fn in_features(&self) -> usize;
}
struct DenseExpertProjection<'a> {
    weights: &'a [f32],
    out_features: usize,
    in_features: usize,
}
impl ExpertProjection for DenseExpertProjection<'_> {
    fn out_features(&self) -> usize {
        self.out_features
    }
    fn in_features(&self) -> usize {
        self.in_features
    }
}
#[cfg(test)]
impl DenseExpertProjection<'_> {
    fn apply(&self, input: &[f32], rows: usize, bias: Option<&[f32]>) -> Result<Vec<f32>> {
        linear_grouped(
            input,
            rows,
            self.weights,
            bias,
            self.out_features,
            self.in_features,
        )
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_expert_projections<P: ExpertProjection>(
    input: &[f32],
    rows: usize,
    fc1: &P,
    fc1_bias: Option<&[f32]>,
    fc2: &P,
    fc2_bias: Option<&[f32]>,
    fc3: Option<&P>,
    fc3_bias: Option<&[f32]>,
    attributes: &MoeAttributes,
    mut apply: impl FnMut(&P, &[f32], usize, Option<&[f32]>) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let fc1_size = fc1.out_features();
    let inter = fc2.in_features();
    // A single routed token used to fall through to `run_expert`'s scalar dot
    // loop. That loop is ~50x slower per MAC than the GEMM, and decode - one
    // token, top-k experts - is the shape that matters most, so the grouped
    // path now serves `rows == 1` too. `run_expert` is retained as the
    // portable reference the tests compare against.
    let mut fc1_out = apply(fc1, input, rows, fc1_bias)?;
    let activated = match attributes.activation {
        Activation::Swiglu => {
            let (gate_part, linear_part) = if attributes.swiglu_fusion == 0 {
                let linear = apply(
                    fc3.expect("validated unfused swiglu FC3"),
                    input,
                    rows,
                    fc3_bias,
                )?;
                (fc1_out, linear)
            } else {
                let mut gate = Vec::with_capacity(rows * inter);
                let mut linear = Vec::with_capacity(rows * inter);
                // A zero-width projection has no gate/linear values. Avoid
                // constructing a zero-sized chunk iterator; FC2 still runs for
                // every routed row and supplies its zero-K bias result.
                if fc1_size != 0 {
                    for row in fc1_out.chunks_exact(fc1_size) {
                        if attributes.swiglu_fusion == 1 {
                            for pair in row.as_chunks::<2>().0 {
                                gate.push(pair[0]);
                                linear.push(pair[1]);
                            }
                        } else {
                            gate.extend_from_slice(&row[..inter]);
                            linear.extend_from_slice(&row[inter..]);
                        }
                    }
                }
                (gate, linear)
            };
            gate_part
                .into_iter()
                .zip(linear_part)
                .map(|(g, l)| attributes.swiglu(g, l))
                .collect()
        }
        Activation::Silu if fc3.is_some() => {
            let linear_part = apply(
                fc3.expect("validated SiLU gated FC3"),
                input,
                rows,
                fc3_bias,
            )?;
            fc1_out
                .into_iter()
                .zip(linear_part)
                .map(|(g, l)| attributes.swiglu(g, l))
                .collect()
        }
        activation => {
            for value in &mut fc1_out {
                *value = activate(activation, *value);
            }
            fc1_out
        }
    };
    apply(fc2, &activated, rows, fc2_bias)
}

/// `output[rows, out_features] = input[rows, in_features] * weightsᵀ (+ bias)`.
///
/// Expert weights arrive as `[out_features, in_features]`, i.e. already
/// transposed relative to what a plain `A*B` GEMM wants. Both arms consume that
/// native `[n][k]` layout directly: MLAS via its `transB` flag, and the portable
/// path via [`gemm_bt`], whose dot-product inner loop is *contiguous along `k`*
/// for both operands. Neither materializes the `[in_features, out_features]`
/// copy the old portable path built - a 29 MiB strided scatter per call for a
/// Mixtral-sized expert, previously the single largest term in the operator.
#[cfg(test)]
fn linear_grouped(
    input: &[f32],
    rows: usize,
    weights_nk: &[f32],
    bias: Option<&[f32]>,
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>> {
    let mut output = vec![0.0f32; rows * out_features];
    linear_grouped_into(
        input,
        rows,
        weights_nk,
        bias,
        out_features,
        in_features,
        &mut output,
    )?;
    Ok(output)
}

/// The destination is an initialized zeroed prefix, including for a zero-K
/// projection. Both owned and workspace callers establish that invariant.
#[allow(clippy::too_many_arguments)]
fn linear_grouped_into(
    input: &[f32],
    rows: usize,
    weights_nk: &[f32],
    bias: Option<&[f32]>,
    out_features: usize,
    in_features: usize,
    output: &mut [f32],
) -> Result<()> {
    {
        gemm_bt(input, weights_nk, output, rows, in_features, out_features)?;
    }
    if let Some(bias) = bias.filter(|_| out_features != 0) {
        for row in output.chunks_exact_mut(out_features) {
            for (value, bias) in row.iter_mut().zip(bias) {
                *value += bias;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn linear(
    input: &[f32],
    weights: &[f32],
    bias: Option<&[f32]>,
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let mut output = vec![0.0; out_features];
    for o in 0..out_features {
        let mut sum = bias.map_or(0.0, |b| b[o]);
        for i in 0..in_features {
            sum += input[i] * weights[o * in_features + i];
        }
        output[o] = sum;
    }
    output
}

/// Dispatch-local routing metadata. Each call replaces all live entries while
/// retaining capacity; callers must consume/copy the borrowed selection before
/// routing the next row. Exactly min(k, logits.len()) entries are returned.
#[derive(Default)]
pub(super) struct RoutingScratch {
    indices: Vec<usize>,
    exponentials: Vec<f32>,
    selected: Vec<(usize, f32)>,
}

impl RoutingScratch {
    pub(super) fn weights(
        &mut self,
        logits: &[f32],
        aggregation_weights: Option<&[f32]>,
        k: usize,
        normalize: bool,
    ) -> Result<&mut [(usize, f32)]> {
        let n = logits.len();
        self.indices.resize(n, 0);
        self.exponentials
            .resize(if aggregation_weights.is_none() { n } else { 0 }, 0.);
        self.selected.resize(k.min(n), (0, 0.));
        RoutingBuffers::new(
            &mut self.indices,
            &mut self.exponentials,
            &mut self.selected,
        )
        .weights(logits, aggregation_weights, k, normalize)
    }
}

/// One routing algorithm over caller-owned storage. Owned and admitted callers
/// share score ordering, denominator order and every floating-point operation.
pub(super) struct RoutingBuffers<'a> {
    indices: &'a mut [usize],
    exponentials: &'a mut [f32],
    selected: &'a mut [(usize, f32)],
}
impl<'a> RoutingBuffers<'a> {
    pub(super) fn new(
        indices: &'a mut [usize],
        exponentials: &'a mut [f32],
        selected: &'a mut [(usize, f32)],
    ) -> Self {
        Self {
            indices,
            exponentials,
            selected,
        }
    }
    pub(super) fn weights(
        self,
        logits: &[f32],
        aggregation_weights: Option<&[f32]>,
        k: usize,
        normalize: bool,
    ) -> Result<&'a mut [(usize, f32)]> {
        let n = logits.len();
        let k = k.min(n);
        let exponentials = if aggregation_weights.is_none() { n } else { 0 };
        if self.indices.len() != n
            || self.exponentials.len() != exponentials
            || self.selected.len() != k
            || aggregation_weights.is_some_and(|w| w.len() != n)
        {
            return Err(error(format!(
                "routing storage/input lengths disagree: {n} logits, {} indices, {} exponentials (expected {exponentials}), {} selected routes (expected {k}), aggregation length {:?}; prepare complete routing storage and matching router weights before reading logits",
                self.indices.len(),
                self.exponentials.len(),
                self.selected.len(),
                aggregation_weights.map(<[f32]>::len)
            )));
        }
        for (i, index) in self.indices.iter_mut().enumerate() {
            *index = i;
        }
        self.indices
            .sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
        let indices = &self.indices[..k];
        if let Some(weights) = aggregation_weights {
            let denominator = if normalize {
                indices.iter().map(|&i| weights[i]).sum()
            } else {
                1.0
            };
            for (out, &i) in self.selected.iter_mut().zip(indices) {
                *out = (
                    i,
                    if denominator == 0.0 {
                        0.0
                    } else {
                        weights[i] / denominator
                    },
                );
            }
        } else {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for (out, &value) in self.exponentials.iter_mut().zip(logits) {
                *out = (value - max).exp();
            }
            let all_sum: f32 = self.exponentials.iter().sum();
            let denominator = if normalize {
                indices.iter().map(|&i| self.exponentials[i]).sum()
            } else {
                all_sum
            };
            for (out, &i) in self.selected.iter_mut().zip(indices) {
                *out = (i, self.exponentials[i] / denominator);
            }
        }
        Ok(self.selected)
    }
}

// Frozen pre-scratch algorithm: independent oracle for routing and the existing
// full-kernel expected-value tests, never a production compatibility surface.
#[cfg(test)]
pub(super) fn reference_routing_weights(
    logits: &[f32],
    aggregation_weights: Option<&[f32]>,
    k: usize,
    normalize: bool,
) -> Vec<(usize, f32)> {
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    indices.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    indices.truncate(k);
    if let Some(weights) = aggregation_weights {
        let denominator = if normalize {
            indices.iter().map(|&i| weights[i]).sum()
        } else {
            1.0
        };
        return indices
            .into_iter()
            .map(|i| {
                let weight = if denominator == 0.0 {
                    0.0
                } else {
                    weights[i] / denominator
                };
                (i, weight)
            })
            .collect();
    }

    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exponentials: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let all_sum: f32 = exponentials.iter().sum();
    let denominator = if normalize {
        indices.iter().map(|&i| exponentials[i]).sum()
    } else {
        all_sum
    };
    indices
        .into_iter()
        .map(|i| (i, exponentials[i] / denominator))
        .collect()
}

#[cfg(test)]
mod routing_scratch_tests;

fn activate(activation: Activation, value: f32) -> f32 {
    match activation {
        Activation::Relu => value.max(0.0),
        Activation::Gelu => tanh_gelu(value),
        Activation::Silu => value * sigmoid(value),
        Activation::Identity => value,
        Activation::Swiglu => unreachable!(),
    }
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn int_attr(node: &Node, name: &str, default: i64) -> Result<i64> {
    match node.attr(name) {
        Some(attr) => attr
            .as_int()
            .ok_or_else(|| error(format!("attribute {name} must be an integer"))),
        None => Ok(default),
    }
}

fn bool_attr(node: &Node, name: &str, default: bool) -> Result<bool> {
    match int_attr(node, name, i64::from(default))? {
        0 => Ok(false),
        1 => Ok(true),
        value => Err(error(format!(
            "attribute {name} must be 0 or 1, got {value}"
        ))),
    }
}

fn validate_bias(
    name: &str,
    inputs: &[TensorView],
    index: usize,
    experts: usize,
    width: usize,
) -> Result<()> {
    if let Some(view) = inputs.get(index).filter(|v| !v.is_absent()) {
        require_exact_shape(name, view.shape, &[experts, width])?;
    }
    Ok(())
}

fn require_shape(name: &str, shape: &[usize], rank: usize) -> Result<()> {
    if shape.len() != rank {
        return Err(error(format!(
            "{name} must be {rank}-D, got shape {shape:?}"
        )));
    }
    Ok(())
}

fn require_exact_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have shape {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("MoE: {}", message.into()))
}

#[cfg(test)]
mod activation_validation_tests;

#[cfg(test)]
mod tests;
