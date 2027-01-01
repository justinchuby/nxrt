//! Shape / data-movement op handlers. Faithful port of the C++ `ops/shape.cc` (+ `WhereOp` from
//! `ops/math.cc`): Gather, GatherElements, ScatterElements, Concat, Reshape, Transpose, Unsqueeze,
//! Squeeze, Flatten, Expand, Slice, Split (multi-output), Tile, Pad, Identity, Range, Shape, Size,
//! ConstantOfShape and Where.
//!
//! Shape/axes/indices operands (Reshape shape, Slice starts/ends/axes/steps, Pad pads, Expand/Tile
//! shape, ConstantOfShape/Range scalars) are read at translate time via `RawHost`/`read_ints`.
//! Live boundary parameters use guarded general traces; unguarded interior parameters stay eager.
//! View-op boundary outputs (transpose/slice/expand/split/gather) are forced
//! contiguous before the shared CopyOut memcpy. Zero-size results (Pad/Expand) are re-materialised as
//! clean zeros arrays rather than rejected to CPU.

use half::{bf16, f16};

use crate::engine::{MlxError, NodeDesc, Src, TranslationContext, dim_i32, mlx_dtype_from_onnx};
use crate::mlx::{Array, VectorArray};
use crate::registry::{
    ClaimResult, NodeView, OpRegistration, OpRegistry, ValueKind, is_int_index, is_mlx_float,
    is_mlx_numeric, is_movable, is_range_type,
};
use crate::sys::mlx;
use crate::sys::ort;
use crate::{deny, require};

// ---- small helpers -----------------------------------------------------------------------------

fn present(n: &NodeDesc, i: usize) -> bool {
    i < n.inputs.len() && n.inputs[i].source != Src::Absent
}

fn norm_axis(axis: i64, rank: i32) -> i32 {
    (if axis < 0 { axis + rank as i64 } else { axis }) as i32
}

fn clamp_i64(v: i64, lo: i64, hi: i64) -> i64 {
    v.max(lo).min(hi)
}

fn int_attr(n: &NodeDesc, name: &str, default: i64) -> i64 {
    n.ints.get(name).copied().unwrap_or(default)
}

/// Read an int32/int64 parameter input (shape/axes/starts/...) at translate time.
fn read_ints(ctx: &mut TranslationContext, n: &NodeDesc, i: usize) -> Result<Vec<i64>, MlxError> {
    ctx.read_ints_eval(&n.inputs[i])
}

fn read_list_input(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
    input_idx: usize,
) -> Result<(bool, Vec<i64>), MlxError> {
    if present(n, input_idx) {
        return Ok((true, read_ints(ctx, n, input_idx)?));
    }
    Ok((false, Vec::new()))
}

fn where_op(
    ctx: &mut TranslationContext,
    cond: mlx::mlx_array,
    x: mlx::mlx_array,
    y: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_where(res, cond, x, y, s) })
}

fn resize_src_coord(
    mode: &str,
    output_index: i64,
    scale: f64,
    input_len: i64,
    output_len: i64,
) -> f64 {
    match mode {
        "align_corners" => {
            if output_len == 1 {
                0.0
            } else {
                output_index as f64 * (input_len - 1) as f64 / (output_len - 1) as f64
            }
        }
        "asymmetric" => output_index as f64 / scale,
        "pytorch_half_pixel" if output_len == 1 => 0.0,
        _ => (output_index as f64 + 0.5) / scale - 0.5,
    }
}

fn resize_nearest_index(mode: &str, source: f64, input_len: i64) -> i32 {
    let index = match mode {
        "floor" => source.floor(),
        "ceil" => source.ceil(),
        "round_prefer_ceil" => (source + 0.5).floor(),
        _ => (source - 0.5).ceil(),
    } as i64;
    clamp_i64(index, 0, input_len - 1) as i32
}

/// Normalize + wrap negative gather indices into [0, dim) as int32 (the take/gather index dtype).
fn normalize_indices(
    ctx: &mut TranslationContext,
    indices: mlx::mlx_array,
    dim: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let idx = ctx.astype(indices, mlx::mlx_dtype__MLX_INT32)?;
    let dim_s = ctx.scalar_i32(dim);
    let zero_s = ctx.scalar_i32(0);
    let neg = ctx.binary(mlx::mlx_less, idx, zero_s)?;
    let wrapped = ctx.binary(mlx::mlx_add, idx, dim_s)?;
    where_op(ctx, neg, wrapped, idx)
}

mod indexing;
use indexing::*;

mod scatter_elements;
use scatter_elements::*;

fn compatible_shape(left: &[i64], right: &[i64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(&a, &b)| a < 0 || b < 0 || a == b)
}

mod transforms;
use transforms::*;

mod views;
use views::*;

mod slicing;
use slicing::*;

mod padding;
use padding::*;

mod generation;
use generation::*;

// ---- claim predicates --------------------------------------------------------------------------

fn movable_io(
    node: &NodeView,
) -> Option<(
    ort::ONNXTensorElementDataType,
    ort::ONNXTensorElementDataType,
)> {
    match (node.input_info(0), node.output_info(0)) {
        (Some(i), Some(o)) => Some((i.dtype, o.dtype)),
        _ => None,
    }
}

mod indexing_claims;
use indexing_claims::*;

mod view_claims;
use view_claims::*;

mod shape_claims;
pub(crate) use shape_claims::*;

fn shapeless(
    registry: &mut OpRegistry,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
) {
    registry.register_shapeless(OpRegistration {
        semantic_state: crate::registry::SemanticState::Stateless,
        domain: crate::registry::OpDomain::Onnx,
        op_type,
        handler,
        claim,
    });
}

fn shape_keyed(
    registry: &mut OpRegistry,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
    reason: &'static str,
) {
    registry.register_shape_keyed(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type,
            handler,
            claim,
        },
        reason,
    );
}

pub fn register(registry: &mut OpRegistry) {
    shapeless(registry, "Gather", gather_op, gather_like_claim);
    registry.register_eager(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "GatherND",
            handler: gathernd_op,
            claim: gathernd_claim,
        },
        "validates live GatherND indices before unchecked MLX gather reads",
    );
    shapeless(
        registry,
        "GatherElements",
        gather_elements_op,
        gather_like_claim,
    );
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "ScatterElements",
            handler: scatter_elements_op,
            claim: scatter_elements_claim,
        },
        |node| scatter_nd_compile_policy(&node.string_attr("reduction", "none")),
    );
    shape_keyed(
        registry,
        "CenterCropPad",
        center_crop_pad_op,
        center_crop_pad_claim,
        "emits MLX Slice and Pad, which lack Primitive::output_shapes in MLX 0.32.2",
    );
    shapeless(registry, "Compress", compress_op, compress_claim);
    shapeless(
        registry,
        "DepthToSpace",
        depth_to_space_op,
        depth_to_space_claim,
    );
    shapeless(registry, "EyeLike", eye_like_op, eye_like_claim);
    shapeless(
        registry,
        "ReverseSequence",
        reverse_sequence_op,
        reverse_sequence_claim,
    );
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "ScatterND",
            handler: scatter_nd_op,
            claim: scatter_nd_claim,
        },
        |node| scatter_nd_compile_policy(&node.string_attr("reduction", "none")),
    );
    shapeless(
        registry,
        "SpaceToDepth",
        space_to_depth_op,
        space_to_depth_claim,
    );
    shapeless(registry, "Concat", concat_op, concat_claim);
    shapeless(registry, "Reshape", reshape_op, reshape_claim);
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "Transpose",
            handler: transpose_op,
            claim: transpose_claim,
        },
        transpose_compile_shape_safety,
    );
    for op_type in ["Unsqueeze", "Squeeze"] {
        registry.register_shape_classified(
            OpRegistration {
                semantic_state: crate::registry::SemanticState::Stateless,
                domain: crate::registry::OpDomain::Onnx,
                op_type,
                handler: rank_change_op,
                claim: rank_change_claim,
            },
            rank_change_compile_shape_safety,
        );
    }
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "Flatten",
            handler: flatten_op,
            claim: flatten_claim,
        },
        flatten_compile_shape_safety,
    );
    shapeless(registry, "Expand", expand_op, expand_claim);
    shape_keyed(
        registry,
        "Slice",
        slice_op,
        slice_claim,
        crate::registry::MLX_SLICE_SHAPE_REASON,
    );
    shape_keyed(
        registry,
        "Split",
        split_op,
        split_claim,
        crate::registry::MLX_SPLIT_SHAPE_REASON,
    );
    registry.register_shapeless(OpRegistration {
        semantic_state: crate::registry::SemanticState::Stateless,
        domain: crate::registry::OpDomain::Onnx,
        op_type: "SplitToSequence",
        handler: split_to_sequence_op,
        claim: split_to_sequence_claim,
    });
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "Tile",
            handler: tile_op,
            claim: tile_claim,
        },
        tile_compile_shape_safety,
    );
    shape_keyed(
        registry,
        "Pad",
        pad_op,
        pad_claim,
        crate::registry::MLX_PAD_SHAPE_REASON,
    );
    shapeless(registry, "Identity", identity_op, identity_claim);
    shapeless(registry, "Range", range_op, range_claim);
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "Shape",
            handler: shape_op,
            claim: shape_claim,
        },
        metadata_compile_shape_safety,
    );
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "Size",
            handler: size_op,
            claim: size_claim,
        },
        metadata_compile_shape_safety,
    );
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::Onnx,
            op_type: "ConstantOfShape",
            handler: constant_of_shape_op,
            claim: constant_of_shape_claim,
        },
        constant_of_shape_compile_shape_safety,
    );
    shapeless(registry, "Where", where_handler, where_claim);
    shapeless(registry, "Resize", resize_op, resize_claim);
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod schema_contract_tests;

#[cfg(test)]
#[path = "shape/scatter_add_tests.rs"]
mod scatter_add_tests;
