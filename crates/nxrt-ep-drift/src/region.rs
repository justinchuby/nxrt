//! Compile static FP32 regions into one ML Drift graph.

pub(super) mod axis_layout;
pub(super) mod builder;
pub(crate) mod layout;
pub(crate) mod layout_shader;
pub(crate) mod matmul_shader;
mod plan;
mod projection;
mod rewrites;
pub(crate) mod spatial;
pub(crate) mod word_cast_shader;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId, as_static_shape};

use super::{
    ADD_CODE, Backend, DeviceGraph, DriftNode, LayoutOp, Lowering, SUB_CODE, SelectOp, WordLayout,
    bhwc, concat_shape, diagnostic, expand_bhwc, is_expand, layout_shape, matmul_shape, opcode,
};

static COMPILED_REGIONS: AtomicUsize = AtomicUsize::new(0);
static COMPILED_OPERATIONS: AtomicUsize = AtomicUsize::new(0);
static RESIDENT_INITIALIZERS: AtomicUsize = AtomicUsize::new(0);

/// Monotonic count of successfully compiled Drift region graphs.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_compiled_regions() -> usize {
    COMPILED_REGIONS.load(Ordering::Relaxed)
}

/// Monotonic count of original ONNX operations compiled into Drift regions.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_region_operations() -> usize {
    COMPILED_OPERATIONS.load(Ordering::Relaxed)
}

/// Monotonic count of initializer bindings compiled into Drift device graphs.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_resident_initializers() -> usize {
    RESIDENT_INITIALIZERS.load(Ordering::Relaxed)
}

pub(super) fn record_resident_initializers(count: usize) {
    RESIDENT_INITIALIZERS.fetch_add(count, Ordering::Relaxed);
}

pub(super) fn record_compiled_region(operations: usize, resident_initializers: usize) {
    COMPILED_REGIONS.fetch_add(1, Ordering::Relaxed);
    COMPILED_OPERATIONS.fetch_add(operations, Ordering::Relaxed);
    record_resident_initializers(resident_initializers);
}

use crate::drift::DRIFT_DOMAIN as DOMAIN;
const OP: &str = "Region";
const MATMUL: u32 = 9;
const RESHAPE: u32 = 10;
const TRANSPOSE: u32 = 11;
const SOFTMAX: u32 = 12;
const LOG_SOFTMAX: u32 = 57;
const HARDMAX: u32 = 58;
const LP_NORMALIZATION: u32 = 59;
const LRN_HEIGHT: u32 = 60;
const LRN_WIDTH: u32 = 61;
const LRN_CHANNELS: u32 = 62;
const MEAN_VARIANCE_NORMALIZATION: u32 = 63;
const SHRINK: u32 = 69;
const MEAN: u32 = 13;
const EXPAND: u32 = 14;
const CONCAT: u32 = 15;
const SLICE: u32 = 16;
const RMS: u32 = 17;
const SMALL_ATTENTION: u32 = 18;
const RECORD_WORDS: usize = 15;
// Source-only marker, expanded to existing Sigmoid and Mul wire records.
const SWISH: u32 = u32::MAX;

const FP32_REGION_INPUT: u32 = 0;
const I64_CAST_REGION_INPUT: u32 = 1;

#[repr(C)]
pub(super) struct RegionInput {
    shape: [i32; 4],
    storage: u32,
}

impl RegionInput {
    fn float(shape: [i32; 4]) -> Self {
        Self {
            shape,
            storage: FP32_REGION_INPUT,
        }
    }

    fn dtype(&self) -> DataType {
        if self.storage == I64_CAST_REGION_INPUT {
            DataType::Int64
        } else {
            DataType::Float32
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct RegionNode {
    node: DriftNode,
    output: [i32; 4],
    geometry: [i32; 8],
}

// ONNX carries the revision on the domain import after serialization.
pub(super) fn is_region(node: &Node, opset: u64) -> bool {
    crate::drift::rewrite::private_v1(node, OP, opset)
        && node.attributes.keys().all(|key| {
            matches!(
                key.as_str(),
                "instructions" | "output_slots" | "cast_imports"
            )
        })
        && ["instructions", "output_slots"]
            .iter()
            .all(|key| node.attr(key).and_then(Attribute::as_ints).is_some())
        && node
            .attr("cast_imports")
            .is_none_or(|a| a.as_ints().is_some())
}

struct Instruction {
    op: u32,
    first_operand: usize,
    bias: bool,
    output: [i32; 4],
    geometry: [i32; 8],
}

impl Instruction {
    fn arity(&self) -> usize {
        if self.op == COMPARE_SELECT_CODE {
            4
        } else if self.op == 42 {
            2 + usize::from(self.bias)
        } else if self.op <= 3 || matches!(self.op, MATMUL | CONCAT | SUB_CODE) {
            2
        } else {
            1
        }
    }
}

pub(super) fn constant_i64(graph: &Graph, parameter: ValueId) -> Option<Vec<i64>> {
    if !graph.is_constant_initializer(parameter) {
        return None;
    }
    let nxrt_ir::WeightRef::Inline(tensor) = graph.initializers().get(&parameter)? else {
        return None;
    };
    if tensor.dtype != DataType::Int64 || !matches!(tensor.dims.as_slice(), [0..=5]) {
        return None;
    }
    let values = nxrt_ir::read_vec_le::<i64>(&tensor.data).ok()?;
    (values.len() == tensor.dims[0]).then_some(values)
}

fn instruction(graph: &Graph, node: &Node) -> Option<Instruction> {
    if !node.overload.is_empty() || node.has_runtime_artifact() {
        return None;
    }
    let opset = graph.effective_opset(node)?;
    let fp32_shape = |id| {
        let value = graph.try_value(id)?;
        if value.dtype() != DataType::Float32 {
            return None;
        }
        as_static_shape(value.tensor_shape()?)
    };
    let output = fp32_shape(node.output_values().next()?)?;
    let geometry = expand_bhwc(&output)?;
    if crate::drift::rewrite::dense_call(graph, node, COMPARE_SELECT)
        && node.attributes.is_empty()
        && matches!(node.inputs(), [Some(_), Some(_), Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
    {
        let inputs = node
            .input_values()
            .map(fp32_shape)
            .collect::<Option<Vec<_>>>()?;
        let [a, b, t, f] = inputs.as_slice() else {
            return None;
        };
        for shape in &inputs {
            expand_bhwc(shape)?;
        }
        let condition = nxrt_ir::broadcast_shapes(a, b).ok()?;
        let result = nxrt_ir::broadcast_shapes(t, f).ok()?;
        if nxrt_ir::broadcast_shapes(&condition, &result).ok()? == output {
            return Some(Instruction {
                op: COMPARE_SELECT_CODE,
                first_operand: 0,
                bias: false,
                output: geometry,
                geometry: [0; 8],
            });
        }
        return None;
    }
    // Conversion can lift a reduction's axes into a private literal.
    // Only the data port is live when the axes prove a channel reduction.
    if node.op_type == "ReduceMean" && opset >= 18 {
        let spec = super::reduction::Reduction::for_node(node, opset)?;
        let [Some(data), Some(axes)] = node.inputs() else {
            return None;
        };
        let input = fp32_shape(*data)?;
        bhwc(&input)?;
        let axes = constant_i64(graph, *axes)?;
        let (mask, reduced, physical) = spec.graph_axes_collapsed(&input, Some(&axes)).ok()?;
        return (mask == 1 << 3 && physical == input && reduced == output).then_some(Instruction {
            op: MEAN,
            first_operand: 0,
            bias: false,
            output: geometry,
            geometry: [0; 8],
        });
    }
    if let Some(layout) = WordLayout::for_node(node, opset) {
        let (data, values) = match node.inputs() {
            [Some(data), Some(parameter)] => (*data, constant_i64(graph, *parameter)?),
            [Some(data)] => (*data, Vec::new()),
            _ => return None,
        };
        let input = fp32_shape(data)?;
        expand_bhwc(&input)?;
        return (layout.output_shape(&input, &values)? == output).then_some(Instruction {
            op: RESHAPE,
            first_operand: 0,
            bias: false,
            output: geometry,
            geometry: [0; 8],
        });
    }
    if is_expand(node, opset) {
        let [Some(data), Some(parameter)] = node.inputs() else {
            return None;
        };
        let input = fp32_shape(*data)?;
        expand_bhwc(&input)?;
        let target = constant_i64(graph, *parameter)?
            .into_iter()
            .map(usize::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()
            .ok()?;
        return (nxrt_ir::broadcast_shapes(&input, &target).ok()? == output).then_some(
            Instruction {
                op: EXPAND,
                first_operand: 0,
                bias: false,
                output: geometry,
                geometry: [0; 8],
            },
        );
    }
    if super::slice::is_slice(node, opset) {
        use nxrt_ep_api::slice::{slice_axes_steps, slice_plan};
        let [Some(data), Some(starts), Some(ends), rest @ ..] = node.inputs() else {
            return None;
        };
        let input = fp32_shape(*data)?;
        bhwc(&input)?;
        let starts = constant_i64(graph, *starts)?;
        let ends = constant_i64(graph, *ends)?;
        let optional = |index| match rest.get(index).copied().flatten() {
            Some(id) => constant_i64(graph, id).map(Some),
            None => Some(None),
        };
        let axes = optional(0)?;
        let steps = optional(1)?;
        let (axes, steps) = slice_axes_steps(starts.len(), axes.as_deref(), steps.as_deref());
        let plan = slice_plan(&input, &starts, &ends, &axes, &steps).ok()?;
        if !plan
            .iter()
            .map(|axis| axis.count)
            .eq(output.iter().copied())
        {
            return None;
        }
        let mut parameters = [0; 8];
        parameters[4..].fill(1);
        let leading = 4 - input.len();
        for (index, axis) in plan.iter().enumerate() {
            parameters[leading + index] = i32::try_from(axis.start).ok()?;
            parameters[4 + leading + index] = if axis.count == 1 {
                1
            } else {
                i32::try_from(axis.step).ok()?
            };
        }
        return Some(Instruction {
            op: SLICE,
            first_operand: 0,
            bias: false,
            output: geometry,
            geometry: parameters,
        });
    }
    let inputs = node
        .input_values()
        .map(fp32_shape)
        .collect::<Option<Vec<_>>>()?;
    if super::elementwise::swish_alpha(node, opset) == Some(1.0)
        && inputs.as_slice() == [output.clone()]
    {
        return Some(Instruction {
            op: SWISH,
            first_operand: 0,
            bias: false,
            output: geometry,
            geometry: [0; 8],
        });
    }
    // A 2D NCHW convolution already has the region's four physical axes.
    // Reuse the standalone decoder and emitter, including groups and padding.
    if node.op_type == "Conv" && inputs.first()?.len() == 4 {
        let conv = Conv2d::new(node, opset, &inputs)?;
        return (conv.output == output).then_some(Instruction {
            op: 42,
            first_operand: 0,
            bias: inputs.len() == 3,
            output: conv.output_bhwc,
            geometry: conv.geometry,
        });
    }
    if matches!(opcode(node, opset)?, Lowering::Concat) {
        let [left, right] = inputs.as_slice() else {
            return None;
        };
        let concat = concat_shape(node, &inputs)?;
        if output != concat.output {
            return None;
        }
        let (op, first_operand) = if left.contains(&0) {
            (RESHAPE, 1)
        } else if right.contains(&0) {
            (RESHAPE, 0)
        } else {
            (CONCAT, 0)
        };
        return Some(Instruction {
            op,
            first_operand,
            bias: false,
            output: geometry,
            geometry: [concat.axis, 0, 0, 0, 0, 0, 0, 0],
        });
    }
    for shape in &inputs {
        bhwc(shape)?;
    }
    match opcode(node, opset)? {
        Lowering::Elementwise { code, .. } => {
            let expected = match inputs.as_slice() {
                [input] => input.clone(),
                [left, right] => nxrt_ir::broadcast_shapes(left, right).ok()?,
                _ => return None,
            };
            (output == expected).then_some(Instruction {
                op: code,
                first_operand: 0,
                bias: false,
                output: geometry,
                geometry: [0; 8],
            })
        }
        Lowering::MatMul => {
            let matrix = matmul_shape(&inputs)?;
            (output == matrix.output).then_some(Instruction {
                op: MATMUL,
                first_operand: 0,
                bias: false,
                output: geometry,
                geometry: [
                    matrix.batch,
                    matrix.right_batch,
                    matrix.rows,
                    matrix.inner,
                    matrix.columns,
                    0,
                    0,
                    0,
                ],
            })
        }
        Lowering::Layout(op) => {
            let layout = layout_shape(op, node, opset, &inputs)?;
            let mut parameters = [0; 8];
            parameters[..4].copy_from_slice(&layout.permutation);
            let code = match layout.native_op {
                LayoutOp::Transpose => TRANSPOSE,
                LayoutOp::Softmax => SOFTMAX,
                LayoutOp::LogSoftmax => LOG_SOFTMAX,
                LayoutOp::Hardmax => HARDMAX,
                LayoutOp::LpNormalization => LP_NORMALIZATION,
                LayoutOp::LrnHeight => LRN_HEIGHT,
                LayoutOp::LrnWidth => LRN_WIDTH,
                LayoutOp::LrnChannels => LRN_CHANNELS,
                LayoutOp::Mean => MEAN,
                LayoutOp::MeanVarianceNormalization => MEAN_VARIANCE_NORMALIZATION,
                LayoutOp::Shrink => SHRINK,
            };
            (output == layout.output).then_some(Instruction {
                op: code,
                first_operand: 0,
                bias: false,
                output: geometry,
                geometry: parameters,
            })
        }
        _ => None,
    }
}

const CAST_VIEW: &str = "CastInt64View";
pub(super) const COMPARE_SELECT: &str = "CompareSelect";
const COMPARE_SELECT_CODE: u32 = 19;

mod rewrite;
pub(super) use rewrite::*;

mod program;
pub(super) use program::*;

mod algebra;
pub(super) use algebra::*;

mod normalization;
pub(super) use normalization::*;

mod activation;
pub(super) use activation::*;

mod half_conv;
pub(crate) use half_conv::*;

mod convolution;
pub(super) use convolution::*;

mod padding;
pub(super) use padding::*;

pub(super) struct Deconvolution {
    inputs: Vec<[i32; 4]>,
    output_bhwc: [i32; 4],
    output: Vec<usize>,
    geometry: [i32; 8],
}

impl Deconvolution {
    // A unit probe may be fully cropped. Cover both pads with the strided
    // input alone, leaving at least the effective kernel width as output.
    pub(super) fn representative_extent(node: &Node, axes: usize, axis: usize) -> Option<usize> {
        let Some(pads) = node.attr("pads") else {
            return Some(1);
        };
        let pads = pads.as_ints()?;
        if pads.len() != 2 * axes {
            return None;
        }
        let crop = usize::try_from(pads[axis])
            .ok()?
            .checked_add(usize::try_from(pads[axis + axes]).ok()?)?;
        let stride = match node.attr("strides") {
            None => 1,
            Some(value) => usize::try_from(*value.as_ints()?.get(axis)?)
                .ok()
                .filter(|&s| s > 0)?,
        };
        crop.div_ceil(stride).checked_add(1)
    }

    pub(super) fn new(node: &Node, shapes: &[Vec<usize>]) -> Option<Self> {
        if !matches!(node.outputs(), [Some(_)])
            || node.inputs().len() != shapes.len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let [input, weights, bias @ ..] = shapes else {
            return None;
        };
        if let ([b, c_in, in_len], [w_in, c_out_g, kw]) = (input.as_slice(), weights.as_slice()) {
            // 1D ConvTranspose promoted zero-copy to [B, C, 1, L].
            let mut strides = 1i32;
            let mut dilations = 1i32;
            let mut pads = [0i32, 0i32];
            let mut output_padding = 0i32;
            let mut groups = 1usize;
            for (key, value) in &node.attributes {
                match key.as_str() {
                    "auto_pad" if value.as_str() == Some("NOTSET") => {}
                    "group" => groups = usize::try_from(value.as_int()?).ok()?,
                    "kernel_shape" if value.as_ints()? == [*kw as i64] => {}
                    "strides" => [strides] = conv_attr::<1>(value, 1)?,
                    "dilations" => [dilations] = conv_attr::<1>(value, 1)?,
                    "pads" => pads = conv_attr::<2>(value, 0)?,
                    "output_padding" => [output_padding] = conv_attr::<1>(value, 0)?,
                    _ => return None,
                }
            }
            if groups == 0 || *w_in != *c_in || *c_in % groups != 0 || *c_out_g == 0 || *kw == 0 {
                return None;
            }
            if output_padding >= strides && output_padding >= dilations {
                return None;
            }
            let c_out = c_out_g.checked_mul(groups)?;
            if bias.len() > 1 || bias.first().is_some_and(|shape| shape != &[c_out]) {
                return None;
            }
            let eff_k = (*kw - 1).checked_mul(dilations as usize)?.checked_add(1)?;
            let base = (strides as usize)
                .checked_mul(in_len.checked_sub(1)?)?
                .checked_add(output_padding as usize)?
                .checked_add(eff_k)?;
            let out_len = base.checked_sub((pads[0] as usize).checked_add(pads[1] as usize)?)?;
            let mut inputs = vec![
                bhwc(&[*b, *c_in, 1, *in_len])?,
                bhwc(&[*w_in, *c_out_g, 1, *kw])?,
            ];
            if bias.len() == 1 {
                inputs.push(bhwc(&[c_out])?);
            }
            let output_bhwc = bhwc(&[*b, c_out, 1, out_len])?;
            return Some(Self {
                inputs,
                output_bhwc,
                output: vec![*b, c_out, out_len],
                geometry: [1, strides, 1, dilations, 0, pads[0], 0, pads[1]],
            });
        }
        let spec = nxrt_ir::conv::Transpose2d::parse(node).ok()?;
        let output = spec.output_shape(input, weights).ok()?;
        if bias.len() > 1 || bias.first().is_some_and(|shape| shape != &[output[1]]) {
            return None;
        }
        let output_bhwc = bhwc(&output)?;
        let [sh, sw] = spec.strides;
        let [pt, pl, pb, pr] = spec.pads;
        Some(Self {
            inputs: shapes
                .iter()
                .map(|shape| bhwc(shape))
                .collect::<Option<_>>()?,
            output_bhwc,
            output: output.to_vec(),
            geometry: [sh, sw, 1, 1, pt, pl, pb, pr],
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let output = self.output_bhwc;
        let mut program = RegionProgram::new(self.inputs);
        let conv = program.emit(56, 0, 1, output, self.geometry);
        let result = if shapes.len() == 3 {
            let bias = program.pointwise(RESHAPE, 2, 0, [1, output[1], 1, 1]);
            program.pointwise(0, conv, bias, output)
        } else {
            conv
        };
        Ok(program.compile_resident(backend, shapes, self.output, result))
    }
}

#[cfg(test)]
mod reduction_tests;

#[cfg(test)]
mod world_model_spatial_tests;

#[cfg(test)]
mod conv_region_tests;
