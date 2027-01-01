//! CPU parity oracle for `pkg.nxrt._private::BlockQuantizedMoE` (mixed-projection ABI).
//!
//! Each routed expert carries an independent native block-quantized format for
//! every projection: `fc1_format` (gate/up), `fc2_format` (down), and
//! `fc3_format` (the separate gate of an unfused SwiGLU / gated-GLU). This is a
//! hard requirement of real GLM-5.2 GGUF checkpoints, whose routed experts pack
//! `ffn_gate/up_exps` and `ffn_down_exps` at *different* qtypes and block widths
//! (e.g. `IQ1_S` gate/up with `IQ3_XXS` down). A single uniform format cannot
//! represent them.
//!
//! Every consumer — the schema/claim validator, this CPU oracle, and the CUDA
//! claim gate — derives its byte offsets, strides and decode parameters from one
//! property-typed `ProjectionLayout` contract (qtype, elements/block,
//! bytes/block, logical K/N, per-row and per-expert bank strides, expert count).
//! The GLM-5.2 IQ/K-quant/Q8 layouts are decoded by the CPU parity oracle.
//!
//! The expert's complete f32 projection set is cached when it fits the dense
//! cache budget. Otherwise, compressed rows are decoded into a bounded reusable tile
//! per worker shard and applied to every routed token in that expert group.
//! This bounds temporary decoded weight storage without introducing a second
//! routing or activation implementation. It is row-streamed f32 computation,
//! not an integer/quantized-domain dot product. Explicit q8_0 activation
//! arithmetic instead uses the shared integer-dot path for every FC and skips
//! dense-f32 cache admission, preserving its arithmetic independently of budgets.

use super::weight_cache::{WeightCache, WeightCacheStatus, WeightLoad, WeightSpec};
use smallvec::SmallVec;
use std::borrow::Cow;
#[cfg(test)]
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMetadata, TensorMut, TensorView, WorkspaceLayout,
    WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node, Shape};

use super::block_quantized_matmul::{
    BlockFormat, DenseWeightCacheKey, DenseWeightIdentity, DenseWeightLayout,
    decode_dense_weight_into,
};
use super::decoded_projection::ProjectionScratch;
use super::moe::{DenseExpertWeights, ExpertProjection, MoeAttributes, MoeWorkspace};
use super::packed_bytes::PackedByteSource;
use super::packed_projection::{PackedProjectionPlan, validate_format};
use super::{check_arity, write_dense_f32};
mod input_workspace;
use super::routing_workspace::RoutingArena;
use input_workspace::{MoeInputValues, MoeInputs};
use nxrt_ir::packed_arithmetic::ActivationArithmetic;

#[cfg(test)]
use super::moe::run_expert_grouped;

const OP: &str = "BlockQuantizedMoE";

pub static BLOCK_QUANT_MOE_CACHED_DENSE_TEST_HITS: AtomicUsize = AtomicUsize::new(0);
pub static BLOCK_QUANT_MOE_DENSE_EXPANSIONS: AtomicUsize = AtomicUsize::new(0);

const INPUT_NAMES: [&str; 9] = [
    "input",
    "router_logits",
    "fc1_experts_weights",
    "fc1_experts_bias",
    "fc2_experts_weights",
    "fc2_experts_bias",
    "fc3_experts_weights",
    "fc3_experts_bias",
    "router_weights",
];

#[cfg(test)]
static BLOCK_QUANTIZED_MOE_DENSE_F32_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Per-projection native block formats for one `BlockQuantizedMoE` node.
///
/// `fc1` (gate/up) and `fc2` (down) are always present; `fc3` (the separate gate
/// of an unfused SwiGLU / gated-GLU) is present exactly when the `fc3` weights
/// input is wired. The three formats are independent — this is the whole point
/// of the mixed-projection ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProjectionFormats {
    fc1: BlockFormat,
    fc2: BlockFormat,
    fc3: Option<BlockFormat>,
}

/// One property-typed packed-projection layout contract, shared by the claim
/// validator and the CPU oracle (and mirrored by the CUDA claim gate).
///
/// A packed projection tensor has shape `[experts, out_features, blocks_per_row,
/// block_bytes]` where `blocks_per_row = in_features / qk`. Partial native
/// blocks are rejected.
/// embedded per block (the IQ/MXFP4 formats are self-describing), so there is no
/// external scale or codebook tensor. Every byte offset the kernel touches is
/// derived from this contract, never recomputed ad hoc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProjectionLayout {
    format: BlockFormat,
    in_features: usize,
    out_features: usize,
    experts: usize,
}

impl ProjectionLayout {
    fn new(format: BlockFormat, out_features: usize, in_features: usize, experts: usize) -> Self {
        Self {
            format,
            in_features,
            out_features,
            experts,
        }
    }

    fn qk(&self) -> usize {
        self.format.qk()
    }

    fn block_bytes(&self) -> usize {
        self.format.block_bytes()
    }

    fn blocks_per_row(&self) -> usize {
        self.in_features.div_ceil(self.qk())
    }

    /// Packed tensor shape `[E, N, blocks_per_row, block_bytes]`.
    fn packed_shape(&self) -> [usize; 4] {
        [
            self.experts,
            self.out_features,
            self.blocks_per_row(),
            self.block_bytes(),
        ]
    }

    /// Bank stride of one packed output row, in bytes.
    fn row_stride_bytes(&self) -> Result<usize> {
        self.blocks_per_row()
            .checked_mul(self.block_bytes())
            .ok_or_else(|| error("packed row byte stride overflow"))
    }

    /// Bank stride of one expert (all its output rows), in bytes.
    fn expert_stride_bytes(&self) -> Result<usize> {
        self.out_features
            .checked_mul(self.row_stride_bytes()?)
            .ok_or_else(|| error("packed expert byte stride overflow"))
    }

    /// Total packed bytes across every expert.
    fn total_bytes(&self) -> Result<usize> {
        self.experts
            .checked_mul(self.expert_stride_bytes()?)
            .ok_or_else(|| error("packed projection byte count overflow"))
    }

    /// Byte range `start..end` used by independent test oracles.
    #[cfg(test)]
    fn expert_byte_range(&self, expert: usize) -> Result<std::ops::Range<usize>> {
        let stride = self.expert_stride_bytes()?;
        let start = expert
            .checked_mul(stride)
            .ok_or_else(|| error("expert byte offset overflow"))?;
        let end = start
            .checked_add(stride)
            .ok_or_else(|| error("expert byte range overflow"))?;
        Ok(start..end)
    }
}

pub struct BlockQuantizedMoEFactory {
    memory: crate::DerivedWeightMemory,
    cache_bytes: usize,
}

impl BlockQuantizedMoEFactory {
    pub(super) fn new(memory: crate::DerivedWeightMemory, cache_bytes: usize) -> Self {
        Self {
            memory,
            cache_bytes,
        }
    }
}

pub struct BlockQuantizedMoEKernel {
    arithmetic: ActivationArithmetic,
    attributes: MoeAttributes,
    formats: ProjectionFormats,
    constant_inputs: [bool; 9],
    weight_identities: [DenseWeightIdentity; 3],
    weight_cache: WeightCache<DenseWeightCacheKey>,
    prepared_projection: std::cell::Cell<Option<PackedProjectionPlan>>,
}

#[derive(Debug)]
struct ValidatedMetadata {
    arithmetic: ActivationArithmetic,
    attributes: MoeAttributes,
    formats: ProjectionFormats,
}

impl KernelFactory for BlockQuantizedMoEFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        shapes: &[nxrt_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        unsupported_reason(node, shapes, input_dtypes).map(|reason| reason.into_owned())
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let ValidatedMetadata {
            arithmetic,
            attributes,
            formats,
        } = validate_metadata(node, None)?;
        Ok(Box::new(BlockQuantizedMoEKernel {
            arithmetic,
            attributes,
            formats,
            constant_inputs: [false; 9],
            weight_identities: std::array::from_fn(|_| DenseWeightIdentity::default()),
            prepared_projection: std::cell::Cell::new(None),
            weight_cache: WeightCache::new(self.memory.clone(), self.cache_bytes),
        }))
    }
}

fn unsupported_reason(
    node: &Node,
    shapes: &[Shape],
    input_dtypes: &[DataType],
) -> Option<Cow<'static, str>> {
    validate_metadata(node, Some((shapes, input_dtypes)))
        .err()
        .map(|error| Cow::Owned(error.to_string()))
}

impl Kernel for BlockQuantizedMoEKernel {
    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        for (index, is_constant) in constant_inputs.iter().copied().enumerate().take(9) {
            self.constant_inputs[index] = is_constant;
        }
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        let dims = self.metadata_dimensions(inputs)?;
        // Shape metadata cannot establish whether each expert's trailing axes
        // are contiguous. Defer admission until actual layouts are bound, so a
        // contiguous bank never retains an unused compressed-weight copy lane.
        Ok(if dims.rows == 0 || dims.hidden == 0 {
            nxrt_ep_api::WorkspacePreparation::Ready(WorkspaceRequirement::NONE)
        } else {
            nxrt_ep_api::WorkspacePreparation::Deferred
        })
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        _outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        _output_metadata: &[nxrt_ep_api::OutputMetadata<'_>],
        cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        // Exclusive kernel ownership spans refinement, admission and launch.
        // A rejected preparation must never revive an earlier execution plan.
        self.prepared_projection.set(None);
        // Both Ready and Deferred metadata results are memoizable. Only an
        // uncached request repeats the metadata query; actual layouts and the
        // selected pool are refined afresh for every dispatch.
        let dims = if cached.is_none() {
            self.metadata_dimensions(metadata)?
        } else {
            validate_runtime_shapes(metadata, None, &self.attributes, self.formats)?
        };
        let plan = PackedProjectionPlan::for_current_pool(self.arithmetic);
        let packed_bytes = self.packed_lane_bytes(dims, inputs)?;
        let floating_layouts = if dims.rows == 0 || dims.hidden == 0 {
            [std::alloc::Layout::new::<()>(); 6]
        } else {
            MoeInputs::new(inputs, metadata)?.layouts()?
        };
        let layout = self.execution_workspace_layout(
            dims,
            plan,
            packed_bytes,
            floating_layouts,
            optional_input(inputs, 8).is_some(),
        )?;
        let requirement = WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(layout.bytes() as u64),
            alignment: layout.alignment(),
            ..WorkspaceRequirement::NONE
        };
        self.prepared_projection.set(Some(plan));
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            requirement,
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_prepared_experts(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.execute_prepared_experts(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl BlockQuantizedMoEKernel {
    fn metadata_dimensions(&self, inputs: &[TensorMetadata<'_>]) -> Result<Dimensions> {
        #[cfg(test)]
        WORKSPACE_METADATA_QUERIES.with(|queries| queries.set(queries.get() + 1));
        validate_runtime_shapes(inputs, None, &self.attributes, self.formats)
    }

    fn execution_workspace_layout(
        &self,
        dims: Dimensions,
        plan: PackedProjectionPlan,
        packed_bytes: usize,
        floating: [std::alloc::Layout; 6],
        has_router_weights: bool,
    ) -> Result<WorkspaceLayout<12>> {
        // A validated empty final output cannot consume projections or gathers.
        if dims.rows == 0 || dims.hidden == 0 {
            return WorkspaceLayout::new([std::alloc::Layout::new::<()>(); 12]);
        }
        // Experts and their projections execute serially. An expert receives a
        // row at most once, so total rows bound every group, independent of k.
        // Cover streamed fallback even when a dense resident set is available.
        let projection = plan.maximum_layout(
            dims.rows,
            [(dims.hidden, dims.fc1_size), (dims.inter, dims.hidden)]
                .into_iter()
                .chain(self.formats.fc3.map(|_| (dims.hidden, dims.inter))),
        )?;
        let [bank_a, bank_b] = MoeWorkspace::bank_layouts(
            dims.rows,
            dims.hidden,
            dims.inter,
            &self.attributes,
            self.formats.fc3.is_some(),
        )?;
        // The accumulator spans all serial experts and never aliases an FC
        // bank or decode lane. No region has an expert-count/top-k multiplier.
        let accumulated = dims.rows.checked_mul(dims.hidden).ok_or_else(|| {
            error("accumulator rows times hidden width overflow; reduce batch dimensions")
        })?;
        let accumulator = std::alloc::Layout::array::<f32>(accumulated).map_err(|_| {
            error("accumulator workspace exceeds addressable capacity; reduce batch dimensions")
        })?;
        let packed = std::alloc::Layout::array::<f32>(packed_bytes.div_ceil(4)).map_err(|_| {
            error("packed expert workspace exceeds addressable capacity; reduce projection dimensions")
        })?;
        let [input, logits, weights, fc1, fc2, fc3] = floating;
        WorkspaceLayout::new([
            projection,
            bank_a,
            bank_b,
            accumulator,
            packed,
            input,
            logits,
            weights,
            fc1,
            fc2,
            fc3,
            RoutingArena::layout(
                dims.rows,
                dims.experts,
                self.attributes.k,
                has_router_weights,
            )?,
        ])
    }

    fn packed_lane_bytes(&self, dims: Dimensions, inputs: &[TensorView]) -> Result<usize> {
        if dims.rows == 0 || dims.hidden == 0 {
            return Ok(0);
        }
        let mut maximum = 0;
        for (slot, format, out_features, in_features) in [
            (2, Some(self.formats.fc1), dims.fc1_size, dims.hidden),
            (4, Some(self.formats.fc2), dims.hidden, dims.inter),
            (6, self.formats.fc3, dims.inter, dims.hidden),
        ] {
            let Some(format) = format else { continue };
            let packed = inputs.get(slot).filter(|view| !view.is_absent()).ok_or_else(|| {
                error(format!("input {slot} ('{}') has metadata but no readable packed bank; bind Host weight storage before live workspace preparation", INPUT_NAMES[slot]))
            })?;
            // Validate descriptors without reading payloads. Lazy metadata is
            // never treated as a readable tensor or a fabricated dense layout.
            PackedByteSource::full(OP, packed)?;
            let layout = ProjectionLayout::new(format, out_features, in_features, dims.experts);
            let bytes = expert_byte_count(packed, &layout)?;
            if !PackedByteSource::expert_layout_is_dense(packed) {
                maximum = maximum.max(bytes);
            }
        }
        Ok(maximum)
    }

    fn execute_prepared_experts(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let projection_plan = self.prepared_projection.take();
        check_arity(OP, inputs, outputs, 5, 9, 1)?;
        if outputs[0].dtype != DataType::Float32 {
            return Err(error(format!(
                "output dtype {:?} unsupported; expected Float32",
                outputs[0].dtype
            )));
        }

        let metadata: [_; 9] = std::array::from_fn(|index| {
            inputs.get(index).map_or(
                TensorMetadata::new(DataType::Float32, &[], false),
                |input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()),
            )
        });
        let dimensions = validate_runtime_shapes(
            &metadata,
            Some(outputs[0].shape),
            &self.attributes,
            self.formats,
        )?;
        if dimensions.rows == 0 || dimensions.hidden == 0 {
            return write_dense_f32(&mut outputs[0], &[]);
        }
        let plan = projection_plan.ok_or_else(|| error(
            "execution plan is absent or consumed; call workspace_requirement_for_execution in the selected execution context before workspace admission and launch"
        ))?;
        let packed_bytes = self.packed_lane_bytes(dimensions, inputs)?;
        let floating = MoeInputs::new(inputs, &metadata)?;
        let layout = self.execution_workspace_layout(
            dimensions,
            plan,
            packed_bytes,
            floating.layouts()?,
            optional_input(inputs, 8).is_some(),
        )?;
        // SAFETY: one checked layout lends disjoint Host regions for this
        // dispatch. Neither short borrow nor a projection output escapes.
        let [
            mut scratch,
            bank_a,
            bank_b,
            mut accumulator,
            mut packed_lane,
            input_lane,
            logits_lane,
            weights_lane,
            fc1_lane,
            fc2_lane,
            fc3_lane,
            mut routing_lane,
        ] = unsafe {
            ProjectionScratch::bind_layout(
                "BlockQuantizedMoE execution workspace binding",
                layout,
                workspace,
            )?
        };
        let routing = RoutingArena::bind(
            dimensions.rows,
            dimensions.experts,
            self.attributes.k,
            optional_input(inputs, 8).is_some(),
            &mut routing_lane,
        )?;
        let mut expert_workspace = MoeWorkspace {
            input: bank_a,
            projection: bank_b,
        };
        let Dimensions {
            rows,
            hidden,
            experts,
            inter,
            fc1_size,
        } = dimensions;

        let mut input_lanes = [
            input_lane,
            logits_lane,
            weights_lane,
            fc1_lane,
            fc2_lane,
            fc3_lane,
        ];
        let MoeInputValues {
            input,
            router_logits,
            router_weights,
            fc1_bias,
            fc2_bias,
            fc3_bias,
        } = floating.read(&mut input_lanes)?;

        let tasks = routing.build(
            router_logits,
            router_weights,
            self.attributes.normalize_routing_weights,
        )?;
        let output = accumulator.zeroed_prefix(rows * hidden)?;
        // A dense resident set must fit as a whole: separately admitting
        // projections can evict an Arc still held by this expert call and
        // hide its live expansion outside the cache's resident-byte count.
        let dense_bytes = if self.arithmetic != ActivationArithmetic::Float32 {
            0
        } else {
            fc1_size
                .checked_mul(hidden)
                .and_then(|count| {
                    hidden
                        .checked_mul(inter)
                        .and_then(|down| count.checked_add(down))
                })
                .and_then(|count| {
                    if optional_input(inputs, 6).is_some() {
                        inter
                            .checked_mul(hidden)
                            .and_then(|up| count.checked_add(up))
                    } else {
                        Some(count)
                    }
                })
                .and_then(|count| count.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| error("expert dense resident-set byte count overflow"))?
        };
        let cache_budget = if tasks.is_empty() {
            0
        } else {
            self.weight_cache.byte_limit()
        };
        let use_dense =
            self.arithmetic == ActivationArithmetic::Float32 && dense_bytes <= cache_budget;
        let mut dense_experts = 0usize;
        let mut streamed_experts = 0usize;
        let mut grant_refusal = None;
        #[cfg(test)]
        let mut counted_dense = false;
        for expert_tasks in tasks.groups() {
            let expert = expert_tasks.expert();
            let dense = if use_dense {
                match self.dequantize_expert_group(
                    inputs,
                    expert,
                    Dimensions {
                        rows,
                        hidden,
                        experts,
                        inter,
                        fc1_size,
                    },
                    &mut packed_lane,
                )? {
                    WeightLoad::Ready(loaded) => {
                        #[cfg(test)]
                        if !counted_dense {
                            BLOCK_QUANTIZED_MOE_DENSE_F32_TEST_HITS.fetch_add(1, Ordering::Relaxed);
                            counted_dense = true;
                        }
                        dense_experts += 1;
                        Some(loaded.weights)
                    }
                    WeightLoad::Declined(reason) => {
                        grant_refusal = Some(reason);
                        None
                    }
                }
            } else {
                None
            };
            if dense.is_none() {
                streamed_experts += 1;
            }
            let expert_output = if let Some(weights) = dense {
                let fc1 = &weights[0];
                let fc2 = &weights[1];
                let fc3 = weights.get(2);
                expert_workspace.run_dense_expert(
                    input,
                    expert_tasks.iter().map(|task| task.row),
                    DenseExpertWeights {
                        fc1: fc1.as_slice(),
                        fc1_bias: fc1_bias
                            .map(|bias| &bias[expert * fc1_size..(expert + 1) * fc1_size]),
                        fc2: fc2.as_slice(),
                        fc2_bias: fc2_bias
                            .map(|bias| &bias[expert * hidden..(expert + 1) * hidden]),
                        fc3: fc3.map(|weight| weight.as_slice()),
                        fc3_bias: fc3_bias.map(|bias| &bias[expert * inter..(expert + 1) * inter]),
                    },
                    fc1_size,
                    hidden,
                    inter,
                    &self.attributes,
                )?
            } else {
                let fc1 = packed_projection(
                    &inputs[2],
                    self.formats.fc1,
                    expert,
                    fc1_size,
                    hidden,
                    experts,
                )?;
                let fc2 = packed_projection(
                    &inputs[4],
                    self.formats.fc2,
                    expert,
                    hidden,
                    inter,
                    experts,
                )?;
                let fc3 = optional_input(inputs, 6)
                    .map(|packed| {
                        packed_projection(
                            packed,
                            self.formats
                                .fc3
                                .ok_or_else(|| error("fc3 format missing for streamed expert"))?,
                            expert,
                            inter,
                            hidden,
                            experts,
                        )
                    })
                    .transpose()?;
                expert_workspace.run_expert_projections(
                    input,
                    expert_tasks.iter().map(|task| task.row),
                    &fc1,
                    fc1_bias.map(|bias| &bias[expert * fc1_size..(expert + 1) * fc1_size]),
                    &fc2,
                    fc2_bias.map(|bias| &bias[expert * hidden..(expert + 1) * hidden]),
                    fc3.as_ref(),
                    fc3_bias.map(|bias| &bias[expert * inter..(expert + 1) * inter]),
                    &self.attributes,
                    |projection, input, rows, bias, output| {
                        let packed = projection.source.read(&mut packed_lane)?;
                        plan.project(
                            projection.format,
                            packed,
                            input,
                            rows,
                            projection.in_features,
                            projection.out_features,
                            bias,
                            &mut scratch,
                            output,
                        )
                    },
                )?
            };
            for (grouped_row, task) in expert_tasks.iter().enumerate() {
                for feature in 0..hidden {
                    output[task.row * hidden + feature] +=
                        task.weight * expert_output[grouped_row * hidden + feature];
                }
            }
        }
        // One annotation describes the whole node; a mixed operation must not
        // report only the final expert's path.
        if self.arithmetic != ActivationArithmetic::Float32 {
            nxrt_ep_api::record_kernel_variant!(
                if self.arithmetic == ActivationArithmetic::Q8_0 {
                    "block_moe.q8_0"
                } else {
                    "block_moe.q8_k"
                },
                "{streamed_experts} compressed integer-dot expert sets; explicit {} activation arithmetic",
                self.arithmetic.name()
            );
        } else if streamed_experts == 0 {
            nxrt_ep_api::record_kernel_variant!(
                "block_moe.dense_resident_set",
                "{dense_experts} dense expert sets, {dense_bytes} bytes per set; cache budget {cache_budget} bytes"
            );
        } else {
            nxrt_ep_api::record_kernel_variant!(
                "block_moe.streamed_rows",
                "{streamed_experts} row-streamed and {dense_experts} dense expert sets; {dense_bytes} dense bytes per set, cache budget {cache_budget} bytes; last Host grant refusal: {grant_refusal:?}"
            );
        }
        write_dense_f32(&mut outputs[0], output)
    }

    fn dequantize_expert_group(
        &self,
        inputs: &[TensorView],
        expert: usize,
        dims: Dimensions,
        packed_lane: &mut ProjectionScratch<'_>,
    ) -> Result<WeightLoad> {
        let mut projections: SmallVec<_, 3> = smallvec::SmallVec::from([
            (2, dims.fc1_size, dims.hidden, self.formats.fc1, 1u8),
            (4, dims.hidden, dims.inter, self.formats.fc2, 2u8),
        ]);
        if optional_input(inputs, 6).is_some() {
            projections.push((
                6,
                dims.inter,
                dims.hidden,
                self.formats.fc3.ok_or_else(|| {
                    error("fc3_experts_weights present but fc3_format is missing")
                })?,
                3,
            ));
        }
        let mut sources: SmallVec<_, 3> = SmallVec::new();
        let mut keys: SmallVec<_, 3> = SmallVec::new();
        let mut sizes: SmallVec<_, 3> = SmallVec::new();
        for (slot, out_features, in_features, format, role) in projections {
            let packed = &inputs[slot];
            let layout = ProjectionLayout::new(format, out_features, in_features, dims.experts);
            expert_byte_count(packed, &layout)?;
            let source = PackedByteSource::expert(OP, packed, expert)?;
            let resolved = if self.constant_inputs[slot] {
                Some(self.weight_identities[usize::from(role - 1)].resolve(
                    packed,
                    format,
                    in_features,
                    out_features,
                    role,
                    Some(expert),
                    || source.digest(),
                )?)
            } else {
                None
            };
            let bytes = out_features
                .checked_mul(in_features)
                .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| error("dense expert projection byte count overflow"))?;
            keys.push(resolved);
            sizes.push(bytes);
            sources.push((source, format, out_features, in_features));
        }
        let specs: SmallVec<_, 3> = keys
            .iter()
            .zip(&sizes)
            .map(|(key, bytes)| match key.as_deref() {
                Some(key) => WeightSpec::cached(key),
                None => Ok(WeightSpec::transient(*bytes)),
            })
            .collect::<Result<SmallVec<_, 3>>>()?;
        let loaded = self.weight_cache.load_group(&specs, |index, output| {
            BLOCK_QUANT_MOE_DENSE_EXPANSIONS.fetch_add(1, Ordering::Relaxed);
            let (source, format, out_features, in_features) = &sources[index];
            let bytes = source.read(packed_lane)?;
            decode_dense_weight_into(
                *format,
                *in_features,
                *out_features,
                bytes,
                output,
                DenseWeightLayout::Nk,
            )
        })?;
        if let WeightLoad::Ready(loaded) = &loaded {
            for status in &loaded.statuses {
                if *status == WeightCacheStatus::Hit {
                    BLOCK_QUANT_MOE_CACHED_DENSE_TEST_HITS.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        Ok(loaded)
    }
}

#[derive(Clone, Copy)]
struct Dimensions {
    rows: usize,
    hidden: usize,
    experts: usize,
    inter: usize,
    fc1_size: usize,
}

fn validate_runtime_shapes(
    inputs: &[TensorMetadata<'_>],
    output_shape: Option<&[usize]>,
    attributes: &MoeAttributes,
    formats: ProjectionFormats,
) -> Result<Dimensions> {
    if !(5..=9).contains(&inputs.len()) {
        return Err(error(format!(
            "workspace metadata needs 5..=9 positional inputs, got {}; preserve absent optional slots",
            inputs.len()
        )));
    }
    for &index in &[0, 1, 2, 4] {
        if !inputs[index].present {
            return Err(error(format!(
                "required input {index} ('{}') is absent",
                INPUT_NAMES[index]
            )));
        }
    }
    for (index, input) in inputs.iter().enumerate().filter(|(_, input)| input.present) {
        require_dtype(
            index,
            input,
            if matches!(index, 2 | 4 | 6) {
                DataType::Uint8
            } else {
                DataType::Float32
            },
        )?;
    }
    let input_shape = inputs[0].shape;
    if !matches!(input_shape.len(), 2 | 3) {
        return Err(error(format!(
            "input must be [rows,H] or [B,S,H], got {input_shape:?}"
        )));
    }
    if let Some(output_shape) = output_shape
        && output_shape != input_shape
    {
        return Err(error(format!(
            "output shape {output_shape:?} must equal input shape {input_shape:?}"
        )));
    }
    let hidden = *input_shape.last().expect("validated non-empty input rank");
    let rows = checked_product(&input_shape[..input_shape.len() - 1], "input rows")?;
    require_exact_rank(1, inputs[1].shape, 2)?;
    if inputs[1].shape[0] != rows {
        return Err(error(format!(
            "router_logits rows {} must equal flattened input rows {rows}",
            inputs[1].shape[0]
        )));
    }
    let experts = inputs[1].shape[1];
    if attributes.k > experts {
        return Err(error(format!(
            "requires 0 < k <= num_experts, got k={} and num_experts={experts}",
            attributes.k
        )));
    }
    require_exact_rank(2, inputs[2].shape, 4)?;
    require_exact_rank(4, inputs[4].shape, 4)?;
    if inputs[2].shape[0] != experts || inputs[4].shape[0] != experts {
        return Err(error(format!(
            "expert weight counts must equal router num_experts {experts}"
        )));
    }
    if inputs[4].shape[1] != hidden {
        return Err(error(format!(
            "fc2_experts_weights must start [experts={experts}, H={hidden}], got {:?}",
            inputs[4].shape
        )));
    }
    let fc1_size = inputs[2].shape[1];
    let inter = if attributes.swiglu_fusion == 0 {
        fc1_size
    } else {
        if !fc1_size.is_multiple_of(2) {
            return Err(error(format!(
                "fused SwiGLU fc1_out must be even, got {fc1_size}"
            )));
        }
        fc1_size / 2
    };
    if inter == 0 {
        return Err(error("inferred inter dimension must be non-zero"));
    }
    let expected_fc1 = attributes.checked_fc1_size(inter, OP)?;
    if fc1_size != expected_fc1 {
        return Err(error(format!(
            "fc1_experts_weights dimension 1 must be {expected_fc1}, got {fc1_size}"
        )));
    }
    validate_packed_shape(
        2,
        inputs[2].shape,
        ProjectionLayout::new(formats.fc1, fc1_size, hidden, experts),
    )?;
    validate_packed_shape(
        4,
        inputs[4].shape,
        ProjectionLayout::new(formats.fc2, hidden, inter, experts),
    )?;
    validate_bias(inputs, 3, experts, fc1_size)?;
    validate_bias(inputs, 5, experts, hidden)?;

    let has_fc3 = optional_metadata(inputs, 6).is_some();
    if has_fc3 != formats.fc3.is_some() {
        return Err(error(
            "fc3_format must be present exactly when fc3_experts_weights is wired",
        ));
    }
    if attributes.uses_separate_gate(has_fc3) {
        let fc3 = optional_metadata(inputs, 6)
            .ok_or_else(|| error("unfused swiglu requires input 6 fc3_experts_weights"))?;
        let fc3_format = formats
            .fc3
            .ok_or_else(|| error("fc3_experts_weights requires the fc3_format attribute"))?;
        validate_packed_shape(
            6,
            fc3.shape,
            ProjectionLayout::new(fc3_format, inter, hidden, experts),
        )?;
        validate_bias(inputs, 7, experts, inter)?;
    } else {
        if has_fc3 {
            return Err(error(
                "fc3_experts_weights is only valid for unfused swiglu or silu gated-GLU",
            ));
        }
        if optional_metadata(inputs, 7).is_some() {
            return Err(error("fc3_experts_bias requires fc3_experts_weights"));
        }
    }
    if let Some(weights) = optional_metadata(inputs, 8)
        && weights.shape != [rows, experts]
    {
        return Err(error(format!(
            "router_weights must have shape [{rows}, {experts}], got {:?}",
            weights.shape
        )));
    }
    Ok(Dimensions {
        rows,
        hidden,
        experts,
        inter,
        fc1_size,
    })
}

fn validate_packed_shape(index: usize, shape: &[usize], layout: ProjectionLayout) -> Result<()> {
    if !layout.in_features.is_multiple_of(layout.qk()) {
        return Err(error(format!(
            "input {index} ('{}') has input width {} with a partial {:?} block tail; \
             full blocks of {} elements are required",
            INPUT_NAMES[index],
            layout.in_features,
            layout.format,
            layout.qk()
        )));
    }
    let expected = layout.packed_shape();
    if shape != expected {
        return Err(error(format!(
            "input {index} ('{}') must have shape {expected:?}, got {shape:?}",
            INPUT_NAMES[index]
        )));
    }
    Ok(())
}

struct PackedExpertProjection<'a> {
    source: PackedByteSource<'a>,
    format: BlockFormat,
    out_features: usize,
    in_features: usize,
}
impl ExpertProjection for PackedExpertProjection<'_> {
    fn out_features(&self) -> usize {
        self.out_features
    }
    fn in_features(&self) -> usize {
        self.in_features
    }
}

fn packed_projection<'a>(
    packed: &'a TensorView<'_>,
    format: BlockFormat,
    expert: usize,
    out_features: usize,
    in_features: usize,
    experts: usize,
) -> Result<PackedExpertProjection<'a>> {
    let layout = ProjectionLayout::new(format, out_features, in_features, experts);
    expert_byte_count(packed, &layout)?;
    Ok(PackedExpertProjection {
        source: PackedByteSource::expert(OP, packed, expert)?,
        format,
        out_features,
        in_features,
    })
}

fn expert_byte_count(packed: &TensorView, layout: &ProjectionLayout) -> Result<usize> {
    let expert_bytes = layout.expert_stride_bytes()?;
    let expected = layout.total_bytes()?;
    if packed.byte_size() != expected {
        return Err(error(format!(
            "packed projection contains {} bytes, expected {expected}",
            packed.byte_size()
        )));
    }
    Ok(expert_bytes)
}

fn dequantize_expert_slice(
    format: BlockFormat,
    packed: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>> {
    let elements = out_features
        .checked_mul(in_features)
        .ok_or_else(|| error("expert oracle weight element count overflow"))?;
    let mut output = vec![0.0; elements];
    decode_dense_weight_into(
        format,
        in_features,
        out_features,
        packed,
        &mut output,
        DenseWeightLayout::Nk,
    )?;
    Ok(output)
}

/// Decode one expert projection with the authoritative CPU GGUF decoder and
/// return row-major `[out_features, in_features]` values widened to f64.
///
/// This is an oracle/testing seam; production CPU execution retains its cached
/// f32 path.
#[doc(hidden)]
pub fn decode_expert_projection_f64(
    format: &str,
    packed: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f64>> {
    let format = BlockFormat::parse(format)?;
    dequantize_expert_slice(format, packed, out_features, in_features)
        .map(|values| values.into_iter().map(f64::from).collect())
}

fn validate_attributes(node: &Node) -> Result<()> {
    for name in node.attributes.keys() {
        if !matches!(
            name.as_str(),
            "k" | "activation_type"
                | "activation_arithmetic"
                | "normalize_routing_weights"
                | "swiglu_fusion"
                | "activation_alpha"
                | "activation_beta"
                | "swiglu_limit"
                | "fc1_format"
                | "fc2_format"
                | "fc3_format"
                | "block_layout_version"
        ) {
            return Err(error(format!(
                "attribute '{name}' is not part of the BlockQuantizedMoE ABI"
            )));
        }
    }
    Ok(())
}

fn parse_format_attr(node: &Node, name: &str) -> Result<BlockFormat> {
    node.attr(name)
        .ok_or_else(|| error(format!("missing required string attribute '{name}'")))?
        .as_str()
        .ok_or_else(|| error(format!("attribute '{name}' must be a UTF-8 string")))
        .and_then(BlockFormat::parse_projection)
}

fn optional_format_attr(node: &Node, name: &str) -> Result<Option<BlockFormat>> {
    match node.attr(name) {
        None => Ok(None),
        Some(attr) => attr
            .as_str()
            .ok_or_else(|| error(format!("attribute '{name}' must be a UTF-8 string")))
            .and_then(BlockFormat::parse_projection)
            .map(Some),
    }
}

/// Parse the per-projection formats. `fc3_format` must be present exactly when
/// the `fc3_experts_weights` input (index 6) is wired on the node.
fn parse_projection_formats(node: &Node) -> Result<ProjectionFormats> {
    let fc1 = parse_format_attr(node, "fc1_format")?;
    let fc2 = parse_format_attr(node, "fc2_format")?;
    let fc3_wired = node.inputs().get(6).is_some_and(Option::is_some);
    let fc3_attr = optional_format_attr(node, "fc3_format")?;
    match (fc3_wired, fc3_attr) {
        (true, Some(fc3)) => Ok(ProjectionFormats {
            fc1,
            fc2,
            fc3: Some(fc3),
        }),
        (true, None) => Err(error(
            "fc3_experts_weights is wired but the required fc3_format attribute is missing",
        )),
        (false, Some(_)) => Err(error(
            "fc3_format is only valid when fc3_experts_weights is wired",
        )),
        (false, None) => Ok(ProjectionFormats {
            fc1,
            fc2,
            fc3: None,
        }),
    }
}

fn validate_metadata(
    node: &Node,
    claim_metadata: Option<(&[Shape], &[DataType])>,
) -> Result<ValidatedMetadata> {
    validate_attributes(node)?;
    let attributes = MoeAttributes::from_block_quantized_node(node)?;

    let formats = parse_projection_formats(node)?;
    let arithmetic = ActivationArithmetic::from_node(node).map_err(error)?;
    for format in [Some(formats.fc1), Some(formats.fc2), formats.fc3]
        .into_iter()
        .flatten()
    {
        validate_format(arithmetic, format)?;
    }
    if let Some((shapes, dtypes)) = claim_metadata {
        validate_claim_metadata(node, shapes, dtypes, &attributes, formats).map_err(error)?;
    }
    Ok(ValidatedMetadata {
        arithmetic,
        attributes,
        formats,
    })
}

fn validate_claim_metadata(
    node: &Node,
    shapes: &[Shape],
    dtypes: &[DataType],
    attributes: &MoeAttributes,
    formats: ProjectionFormats,
) -> std::result::Result<(), String> {
    if !(5..=9).contains(&node.inputs().len()) {
        return Err(format!(
            "expected 5 to 9 positional inputs, got {}",
            node.inputs().len()
        ));
    }
    if node.outputs().len() != 1 {
        return Err(format!(
            "expected exactly 1 output, got {}",
            node.outputs().len()
        ));
    }
    if shapes.len() != node.inputs().len() || dtypes.len() != node.inputs().len() {
        return Err(format!(
            "claim metadata must cover all {} positional inputs (got {} shapes and {} dtypes)",
            node.inputs().len(),
            shapes.len(),
            dtypes.len()
        ));
    }
    for &index in &[0, 1, 2, 4] {
        if node.inputs()[index].is_none() {
            return Err(format!(
                "required input {index} ('{}') is omitted",
                INPUT_NAMES[index]
            ));
        }
    }
    for index in 0..node.inputs().len() {
        if node.inputs()[index].is_none() {
            if dtypes[index] != DataType::Undefined {
                return Err(format!(
                    "omitted input {index} ('{}') must use dtype Undefined",
                    INPUT_NAMES[index]
                ));
            }
            continue;
        }
        let expected = if matches!(index, 2 | 4 | 6) {
            DataType::Uint8
        } else {
            DataType::Float32
        };
        if dtypes[index] != expected {
            return Err(format!(
                "input {index} ('{}') dtype {:?} unsupported; expected {expected:?}",
                INPUT_NAMES[index], dtypes[index]
            ));
        }
    }
    if !matches!(shapes[0].len(), 2 | 3) {
        return Err(format!(
            "input 0 ('input') rank {} unsupported; expected 2 or 3",
            shapes[0].len()
        ));
    }
    if shapes[1].len() != 2 {
        return Err(format!(
            "input 1 ('router_logits') rank {} unsupported; expected 2",
            shapes[1].len()
        ));
    }
    for &index in &[2, 4] {
        if shapes[index].len() != 4 {
            return Err(format!(
                "input {index} ('{}') rank {} unsupported; expected 4",
                INPUT_NAMES[index],
                shapes[index].len()
            ));
        }
    }
    for &index in &[3, 5, 7, 8] {
        if node.inputs().get(index).is_some_and(Option::is_some) && shapes[index].len() != 2 {
            return Err(format!(
                "input {index} ('{}') rank {} unsupported; expected 2",
                INPUT_NAMES[index],
                shapes[index].len()
            ));
        }
    }
    if node.inputs().get(6).is_some_and(Option::is_some) && shapes[6].len() != 4 {
        return Err(format!(
            "input 6 ('fc3_experts_weights') rank {} unsupported; expected 4",
            shapes[6].len()
        ));
    }
    validate_partial_claim_shapes(node, shapes, attributes, formats)?;
    Ok(())
}

fn validate_partial_claim_shapes(
    node: &Node,
    shapes: &[Shape],
    attributes: &MoeAttributes,
    formats: ProjectionFormats,
) -> std::result::Result<(), String> {
    let hidden = shapes[0].last().and_then(|dim| dim.as_static());
    let experts = shapes[1][1].as_static();
    let rows = shapes[0][..shapes[0].len() - 1]
        .iter()
        .map(|dim| dim.as_static())
        .try_fold(Some(1usize), |rows, dim| match (rows, dim) {
            (Some(rows), Some(dim)) => rows
                .checked_mul(dim)
                .map(Some)
                .ok_or_else(|| "input row count overflow".to_string()),
            _ => Ok(None),
        })?;
    if let Some(experts) = experts
        && attributes.k > experts
    {
        return Err(format!("k={} exceeds num_experts={experts}", attributes.k));
    }
    check_static_axis(shapes, 1, 0, rows, "router_logits rows")?;
    require_same_static_axis(shapes, 2, 0, 1, 1, "fc1 expert count")?;
    require_same_static_axis(shapes, 4, 0, 1, 1, "fc2 expert count")?;
    if let (Some(fc2_hidden), Some(hidden)) = (shapes[4][1].as_static(), hidden)
        && fc2_hidden != hidden
    {
        return Err(format!(
            "fc2 output width {fc2_hidden} must equal hidden size {hidden}"
        ));
    }
    if let Some(block_bytes) = shapes[2][3].as_static()
        && block_bytes != formats.fc1.block_bytes()
    {
        return Err(format!(
            "fc1 block byte width {block_bytes} must equal {}",
            formats.fc1.block_bytes()
        ));
    }
    if let Some(block_bytes) = shapes[4][3].as_static()
        && block_bytes != formats.fc2.block_bytes()
    {
        return Err(format!(
            "fc2 block byte width {block_bytes} must equal {}",
            formats.fc2.block_bytes()
        ));
    }
    let fc1_size = shapes[2][1].as_static();
    let inter = fc1_size.and_then(|fc1_size| {
        if attributes.swiglu_fusion == 0 {
            Some(fc1_size)
        } else {
            (fc1_size % 2 == 0).then_some(fc1_size / 2)
        }
    });
    if attributes.swiglu_fusion != 0 && fc1_size.is_some() && inter.is_none() {
        return Err("fused SwiGLU fc1_out must be even".into());
    }
    if inter == Some(0) {
        return Err("inferred inter dimension must be non-zero".into());
    }
    check_static_packed_shape(shapes, 2, experts, fc1_size, hidden, formats.fc1)?;
    check_static_packed_shape(shapes, 4, experts, hidden, inter, formats.fc2)?;
    check_static_optional_shape(node, shapes, 3, experts, fc1_size)?;
    check_static_optional_shape(node, shapes, 5, experts, hidden)?;

    let has_fc3 = node.inputs().get(6).is_some_and(Option::is_some);
    if attributes.uses_separate_gate(has_fc3) {
        if !has_fc3 {
            return Err("unfused swiglu requires fc3_experts_weights".into());
        }
        let fc3_format = formats
            .fc3
            .ok_or_else(|| "fc3_experts_weights requires the fc3_format attribute".to_string())?;
        check_static_packed_shape(shapes, 6, experts, inter, hidden, fc3_format)?;
        check_static_optional_shape(node, shapes, 7, experts, inter)?;
    } else if has_fc3 || node.inputs().get(7).is_some_and(Option::is_some) {
        return Err("fc3 inputs are only valid for unfused swiglu or silu gated-GLU".into());
    }
    check_static_optional_shape(node, shapes, 8, rows, experts)?;
    Ok(())
}

fn check_static_packed_shape(
    shapes: &[Shape],
    index: usize,
    experts: Option<usize>,
    out_features: Option<usize>,
    in_features: Option<usize>,
    format: BlockFormat,
) -> std::result::Result<(), String> {
    if let Some(width) = in_features
        && !width.is_multiple_of(format.qk())
    {
        return Err(format!(
            "input {index} ('{}') input width {width} has a partial {:?} block tail; \
             full blocks of {} elements are required",
            INPUT_NAMES[index],
            format,
            format.qk()
        ));
    }
    check_static_axis(shapes, index, 0, experts, "expert count")?;
    check_static_axis(shapes, index, 1, out_features, "output width")?;
    check_static_axis(
        shapes,
        index,
        2,
        in_features.map(|width| width / format.qk()),
        "block count",
    )?;
    check_static_axis(
        shapes,
        index,
        3,
        Some(format.block_bytes()),
        "block byte width",
    )
}

fn check_static_optional_shape(
    node: &Node,
    shapes: &[Shape],
    index: usize,
    rows: Option<usize>,
    width: Option<usize>,
) -> std::result::Result<(), String> {
    if node.inputs().get(index).is_some_and(Option::is_some) {
        check_static_axis(shapes, index, 0, rows, "dimension 0")?;
        check_static_axis(shapes, index, 1, width, "dimension 1")?;
    }
    Ok(())
}

fn check_static_axis(
    shapes: &[Shape],
    index: usize,
    axis: usize,
    expected: Option<usize>,
    name: &str,
) -> std::result::Result<(), String> {
    if let (Some(actual), Some(expected)) = (shapes[index][axis].as_static(), expected)
        && actual != expected
    {
        return Err(format!(
            "input {index} ('{}') {name} {actual} must equal {expected}",
            INPUT_NAMES[index]
        ));
    }
    Ok(())
}

fn require_same_static_axis(
    shapes: &[Shape],
    left_input: usize,
    left_axis: usize,
    right_input: usize,
    right_axis: usize,
    name: &str,
) -> std::result::Result<(), String> {
    if let (Some(left), Some(right)) = (
        shapes[left_input][left_axis].as_static(),
        shapes[right_input][right_axis].as_static(),
    ) && left != right
    {
        return Err(format!("{name} {left} must equal {right}"));
    }
    Ok(())
}

fn validate_bias(
    inputs: &[TensorMetadata<'_>],
    index: usize,
    experts: usize,
    width: usize,
) -> Result<()> {
    if let Some(input) = optional_metadata(inputs, index)
        && input.shape != [experts, width]
    {
        return Err(error(format!(
            "{} must have shape [{experts}, {width}], got {:?}",
            INPUT_NAMES[index], input.shape
        )));
    }
    Ok(())
}

fn require_exact_rank(index: usize, shape: &[usize], expected: usize) -> Result<()> {
    if shape.len() != expected {
        return Err(error(format!(
            "input {index} ('{}') must have rank {expected}, got {shape:?}",
            INPUT_NAMES[index]
        )));
    }
    Ok(())
}

fn require_dtype(index: usize, input: &TensorMetadata<'_>, expected: DataType) -> Result<()> {
    if input.dtype != expected {
        return Err(error(format!(
            "input {index} ('{}') dtype {:?} unsupported; expected {expected:?}",
            INPUT_NAMES[index], input.dtype
        )));
    }
    Ok(())
}

fn optional_metadata<'a>(
    inputs: &'a [TensorMetadata<'a>],
    index: usize,
) -> Option<&'a TensorMetadata<'a>> {
    inputs.get(index).filter(|input| input.present)
}

fn optional_input<'a>(inputs: &'a [TensorView<'a>], index: usize) -> Option<&'a TensorView<'a>> {
    inputs.get(index).filter(|input| !input.is_absent())
}

fn checked_product(shape: &[usize], name: &str) -> Result<usize> {
    shape.iter().try_fold(1usize, |product, &dimension| {
        product
            .checked_mul(dimension)
            .ok_or_else(|| error(format!("{name} overflow")))
    })
}

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("{OP}: {}", message.into()))
}

// Test-only observation of actual metadata planning, scoped to the calling
// thread so unrelated parallel tests cannot turn a warm-cache check into noise.
#[cfg(test)]
thread_local! {
    static WORKSPACE_METADATA_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod numerical;

#[cfg(test)]
mod tests;
