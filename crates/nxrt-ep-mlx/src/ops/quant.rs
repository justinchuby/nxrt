//! Quantized / integer op handlers — the fp32 quant path used by the cpu-recipe decoder and the
//! ai.onnx integer/QLinear coverage. Faithful port of the C++ `ops/quant.cc`, `ops/quantize.cc` and
//! `ops/quant2.cc`:
//!
//!   * MatMulNBits — int2/int4/int8 block-quantized weight matmul, with implicit midpoint,
//!     packed uint8 or floating zero points and optional output bias. Dequant is
//!     w = (q - zp) * scale. For immutable weights and MLX-supported group sizes
//!     (32/64/128) the weight is repacked ONCE to MLX affine uint32 words + per-block scales/biases
//!     and run through `mlx_quantized_matmul` (weights stay compressed — the decode memory win).
//!     Larger blocks with constant, safe quantization parameters use native dequantization with
//!     repeated 128-element groups: up to 8 rows run an exact compressed GEMV (shapeless.rs,
//!     2/4/8 bits), larger row counts a dense matmul. Other block sizes or live/intermediate
//!     parameters use in-graph dequantization, preserving live dependencies during compiled replay.
//!   * GatherBlockQuantized — packed uint8 2/4/8-bit block-quantized gather + dequant along axis 0,
//!     with default (2^(bits-1)) or explicit packed `zero_points`.
//!   * QuantizeLinear — y = saturate(round(x / scale) + zero_point).
//!   * DequantizeLinear — y = (x - zero_point) * scale.
//!   * DynamicQuantizeLinear — compute affine uint8 scale + zero point from x's [min,0]..[max,0] range.
//!   * MatMulInteger         — (A - a_zp) @ (B - b_zp), exact int32 matrix products.
//!   * ConvInteger           — conv(x - x_zp, w - w_zp), int32 (exact via a small-accumulation gate).
//!   * QLinearMatMul         — dequant a,b -> matmul -> requantize to int8/uint8.
//!   * QLinearConv           — dequant x,w -> conv (+int32 bias) -> requantize to int8/uint8.
//!
//! Quantized weights arrive as constant initializers (surfaced as constant ctx inputs); the MatMulNBits
//! weight repack runs once and is cached on the Plan (keyed by weight name).

use std::os::raw::c_void;

use crate::engine::{MlxError, NodeDesc, Src, TranslationContext, packed4_signed};
use crate::mlx::metal::{self, Kernel};
use crate::mlx::{Array, VectorArray};
use crate::registry::{
    ClaimResult, CompileShapeSafety, NodeView, OpRegistration, OpRegistry, is_int_index,
    is_mlx_float,
};
use crate::sys::mlx;
use crate::sys::ort;
use crate::{deny, require};

// ---- small MLX helpers (each keeps + returns the raw result) -------------------------------------

fn mul(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_multiply, a, b)
}
fn sub(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_subtract, a, b)
}
fn add(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_add, a, b)
}
fn div(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    b: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.binary(mlx::mlx_divide, a, b)
}

/// round-half-to-even (matches ONNX / ORT CPU rounding).
fn round_e(ctx: &mut TranslationContext, a: mlx::mlx_array) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_round(res, a, 0, s) })
}

fn clip(
    ctx: &mut TranslationContext,
    a: mlx::mlx_array,
    lo: mlx::mlx_array,
    hi: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_clip(res, a, lo, hi, s) })
}

/// Full reduction to a scalar.
fn reduce_max(ctx: &mut TranslationContext, a: mlx::mlx_array) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_max(res, a, false, s) })
}
fn reduce_min(ctx: &mut TranslationContext, a: mlx::mlx_array) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_min(res, a, false, s) })
}

fn f32(ctx: &mut TranslationContext, v: f32) -> mlx::mlx_array {
    ctx.scalar_f32(v)
}

/// A kept 0-D uint32 scalar (bit masks / shift amounts for nibble unpacking).
fn u32_scalar(ctx: &mut TranslationContext, v: u32) -> mlx::mlx_array {
    let sh: [i32; 0] = [];
    ctx.keep(Array::from_data(
        &v as *const u32 as *const c_void,
        &sh,
        mlx::mlx_dtype__MLX_UINT32,
    ))
}

/// A node input slot is present (not an omitted optional).
fn present(n: &NodeDesc, i: usize) -> bool {
    i < n.inputs.len() && n.inputs[i].source != Src::Absent
}

/// Reshape a 1-D per-axis parameter (scale / zero point) of length L to a rank-`rank` shape that is 1
/// on every axis except `axis` (= L), so it broadcasts against the data tensor. Single-element
/// parameters are normalized to scalars so scalar inputs keep rank zero.
fn align_per_axis(
    ctx: &mut TranslationContext,
    param: mlx::mlx_array,
    rank: usize,
    axis: usize,
) -> Result<mlx::mlx_array, MlxError> {
    let len = ctx.size_of(param);
    if len == 1 {
        return ctx.reshape(param, &[]);
    }
    let mut shape = vec![1i32; rank.max(1)];
    let ax = axis.min(shape.len() - 1);
    shape[ax] = len as i32;
    ctx.reshape(param, &shape)
}

fn quant_axis(rank: usize, mut axis: i64) -> Option<usize> {
    if rank == 0 {
        return None;
    }
    let r = rank as i64;
    if axis < 0 {
        axis += r;
    }
    (0..r).contains(&axis).then_some(axis as usize)
}

fn node_quant_axis(n: &NodeDesc, rank: usize, per_tensor: bool) -> Result<usize, MlxError> {
    if per_tensor && n.ints.get("block_size").copied().unwrap_or(0) == 0 {
        return Ok(0);
    }
    quant_axis(rank, n.ints.get("axis").copied().unwrap_or(1)).ok_or_else(|| {
        format!(
            "{}: axis {} is outside [-{rank}, {}]",
            n.op_type,
            n.ints.get("axis").copied().unwrap_or(1),
            rank.saturating_sub(1)
        )
    })
}

/// Expand a validated blocked scale/zero-point tensor. The last block may overhang the input axis;
/// ONNX specifies that its unused elements are discarded.
fn align_quant_param(
    ctx: &mut TranslationContext,
    param: mlx::mlx_array,
    data_shape: &[i32],
    axis: usize,
    block_size: i64,
) -> Result<mlx::mlx_array, MlxError> {
    if block_size == 0 {
        let len = ctx.size_of(param);
        if len != 1 && data_shape.get(axis).copied() != i32::try_from(len).ok() {
            return Err("Q/DQ: per-axis parameter length must match the data axis".to_string());
        }
        return align_per_axis(ctx, param, data_shape.len(), axis);
    }

    let param_shape = ctx.shape_of(param);
    let block = i32::try_from(block_size)
        .map_err(|_| format!("QuantizeLinear: block_size {block_size} exceeds MLX limits"))?;
    let expanded_axis = param_shape[axis]
        .checked_mul(block)
        .ok_or_else(|| "QuantizeLinear: expanded block axis exceeds MLX limits".to_string())?;
    let mut grouped_shape = param_shape.clone();
    grouped_shape.insert(axis + 1, 1);
    let grouped = ctx.reshape(param, &grouped_shape)?;
    grouped_shape[axis + 1] = block;
    let grouped = ctx.emit(|res, s| unsafe {
        mlx::mlx_broadcast_to(res, grouped, grouped_shape.as_ptr(), grouped_shape.len(), s)
    })?;

    let mut expanded_shape = data_shape.to_vec();
    expanded_shape[axis] = expanded_axis;
    let expanded = ctx.reshape(grouped, &expanded_shape)?;
    if expanded_axis == data_shape[axis] {
        Ok(expanded)
    } else {
        ctx.slice(expanded, &vec![0; data_shape.len()], data_shape)
    }
}

pub(super) fn mlx_float_dtype(t: ort::ONNXTensorElementDataType) -> Option<mlx::mlx_dtype> {
    use ort::*;
    #[allow(non_upper_case_globals)]
    match t {
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => Some(mlx::mlx_dtype__MLX_FLOAT32),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => Some(mlx::mlx_dtype__MLX_FLOAT16),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 => Some(mlx::mlx_dtype__MLX_BFLOAT16),
        _ => None,
    }
}

fn quant_precision(
    ctx: &TranslationContext,
    n: &NodeDesc,
    scale: mlx::mlx_array,
) -> Result<mlx::mlx_dtype, MlxError> {
    let precision = n.ints.get("precision").copied().unwrap_or(0);
    let dtype = if precision == 0 {
        ctx.dtype_of(scale)
    } else {
        return mlx_float_dtype(precision as ort::ONNXTensorElementDataType).ok_or_else(|| {
            format!("QuantizeLinear: precision {precision} must be float32, float16, or bfloat16")
        });
    };
    match dtype {
        t if t == mlx::mlx_dtype__MLX_FLOAT32
            || t == mlx::mlx_dtype__MLX_FLOAT16
            || t == mlx::mlx_dtype__MLX_BFLOAT16 =>
        {
            Ok(t)
        }
        _ => Err("QuantizeLinear: scale dtype must be float32, float16, or bfloat16 when precision is omitted".to_string()),
    }
}

/// The integer range and MLX dtype for a quantized ONNX element type.
fn range_for(t: ort::ONNXTensorElementDataType) -> Option<(f32, f32, mlx::mlx_dtype)> {
    use ort::*;
    #[allow(non_upper_case_globals)]
    match t {
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 => Some((-128.0, 127.0, mlx::mlx_dtype__MLX_INT8)),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 => Some((0.0, 255.0, mlx::mlx_dtype__MLX_UINT8)),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 => Some((-32768.0, 32767.0, mlx::mlx_dtype__MLX_INT16)),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 => Some((0.0, 65535.0, mlx::mlx_dtype__MLX_UINT16)),
        _ => None,
    }
}

// ---- shared int4 unpack / block-broadcast helpers ------------------------------------------------

/// Gather rows `idx` (0-axis) of `src` → [BS, ...].
fn gather_rows(
    ctx: &mut TranslationContext,
    src: mlx::mlx_array,
    idx: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, src, idx, 0, s) })
}

/// Unpack the interleaved low/high int4 nibbles of a packed uint8 tensor [BS, P] into the flattened
/// int4 values [BS, 2P] (uint32): column order low(byte0), high(byte0), low(byte1), high(byte1), …
/// This is the nibble layout both the packed int4 weight `data` and the packed int4 `zero_points`
/// use along the quantize axis.
fn unpack_nibbles(
    ctx: &mut TranslationContext,
    packed_u8: mlx::mlx_array,
) -> Result<mlx::mlx_array, MlxError> {
    unpack_bits(ctx, packed_u8, 4)
}

fn unpack_bits(
    ctx: &mut TranslationContext,
    packed_u8: mlx::mlx_array,
    bits: i64,
) -> Result<mlx::mlx_array, MlxError> {
    let sh = ctx.shape_of(packed_u8);
    let bs = sh[0];
    let p = sh[1];
    let g32 = ctx.astype(packed_u8, mlx::mlx_dtype__MLX_UINT32)?;
    let mask = u32_scalar(ctx, (1 << bits) - 1);
    let mut pair = VectorArray::new();
    for lane in 0..(8 / bits) {
        let shift = u32_scalar(ctx, (lane * bits) as u32);
        let shifted = ctx.binary(mlx::mlx_right_shift, g32, shift)?;
        let value = ctx.binary(mlx::mlx_bitwise_and, shifted, mask)?;
        pair.append(value);
    }
    let stacked = ctx.emit(|res, s| unsafe { mlx::mlx_stack_axis(res, pair.as_raw(), 2, s) })?;
    drop(pair);
    ctx.reshape(stacked, &[bs, p * (8 / bits) as i32])
}

/// Broadcast a per-block float tensor [BS, nblocks] up to per-element [BS, nblocks*block]: element j
/// of a row picks its block value from block j/block.
fn broadcast_blocks(
    ctx: &mut TranslationContext,
    blocks: mlx::mlx_array,
    bs: i32,
    nblocks: i32,
    block: i32,
) -> Result<mlx::mlx_array, MlxError> {
    let r = ctx.reshape(blocks, &[bs, nblocks, 1])?;
    let bshape = [bs, nblocks, block];
    let b = ctx.emit(|res, s| unsafe {
        mlx::mlx_broadcast_to(res, r, bshape.as_ptr(), bshape.len(), s)
    })?;
    ctx.reshape(b, &[bs, nblocks * block])
}

// ---- MatMulNBits --------------------------------------------------------------------------------

/// The float dtype to run an in-graph dequant + dense matmul in: the activation's own float dtype
/// when it is fp16/bf16 (halving weight bytes + speeding the matmul), otherwise fp32.
fn compute_float_dtype(act_dt: mlx::mlx_dtype) -> mlx::mlx_dtype {
    if act_dt == mlx::mlx_dtype__MLX_FLOAT16 || act_dt == mlx::mlx_dtype__MLX_BFLOAT16 {
        act_dt
    } else {
        mlx::mlx_dtype__MLX_FLOAT32
    }
}

fn e4m3fn_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 3) & 0x0f;
    let mantissa = bits & 0x07;
    if exp == 0 {
        sign * (mantissa as f32) * 2.0f32.powi(-9)
    } else if exp == 0x0f && mantissa == 0x07 {
        f32::NAN
    } else {
        sign * (1.0 + (mantissa as f32) / 8.0) * 2.0f32.powi(exp as i32 - 7)
    }
}

fn e2m1_to_f32(bits: u8) -> f32 {
    const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let magnitude = MAGNITUDES[(bits & 0x07) as usize];
    if bits & 0x08 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn trim_block_values(
    ctx: &mut TranslationContext,
    values: mlx::mlx_array,
    rows: i32,
    columns: i32,
) -> Result<mlx::mlx_array, MlxError> {
    if ctx.shape_of(values)[1] == columns {
        return Ok(values);
    }
    let starts = [0, 0];
    let stops = [rows, columns];
    let strides = [1, 1];
    ctx.emit(|res, s| unsafe {
        mlx::mlx_slice(
            res,
            values,
            starts.as_ptr(),
            2,
            stops.as_ptr(),
            2,
            strides.as_ptr(),
            2,
            s,
        )
    })
}

fn constant_u8_as_f32(
    ctx: &mut TranslationContext,
    input: &crate::engine::TensorRef,
    shape: &[i32],
    decode: fn(u8) -> f32,
    key_suffix: &str,
) -> Result<mlx::mlx_array, MlxError> {
    let key = format!("{}#{key_suffix}", input.name);
    if let Some(cached) = ctx.cache_get(&key) {
        return Ok(cached);
    }
    ctx.build_cached(key, crate::resources::Class::Weights, |ctx| {
        let host = ctx.raw_host(input)?;
        let expected = shape.iter().map(|&d| d as usize).product::<usize>();
        if host.count != expected {
            return Err(format!(
                "{key_suffix}: initializer has {} elements, expected {expected}",
                host.count
            ));
        }
        let raw = unsafe { std::slice::from_raw_parts(host.data as *const u8, host.count) };
        let decoded: Vec<f32> = raw.iter().copied().map(decode).collect();
        let array = Array::from_data(
            decoded.as_ptr() as *const c_void,
            shape,
            mlx::mlx_dtype__MLX_FLOAT32,
        );
        Ok(array)
    })
}

mod block_matmul;
pub(super) use block_matmul::*;

mod nbits;
use nbits::*;

mod gather;
use gather::*;

mod linear;
pub(crate) use linear::*;

mod integer;
use integer::*;

mod packed_claims;
use packed_claims::*;

mod integer_claims;
use integer_claims::*;

mod qmoe;
use qmoe::*;

// ---- registration -------------------------------------------------------------------------------

fn shapeless(
    registry: &mut OpRegistry,
    domain: &'static str,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
) {
    registry.register_shapeless(OpRegistration {
        semantic_state: crate::registry::SemanticState::Stateless,
        domain: crate::registry::OpDomain::named(domain),
        op_type,
        handler,
        claim,
    });
}

fn shape_keyed(
    registry: &mut OpRegistry,
    domain: &'static str,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
    reason: &'static str,
) {
    registry.register_shape_keyed(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::named(domain),
            op_type,
            handler,
            claim,
        },
        reason,
    );
}

fn shape_classified(
    registry: &mut OpRegistry,
    domain: &'static str,
    op_type: &'static str,
    handler: crate::registry::OpHandler,
    claim: crate::registry::ClaimPredicate,
    classifier: crate::registry::CompileShapeClassifier,
) {
    registry.register_shape_classified(
        OpRegistration {
            semantic_state: crate::registry::SemanticState::Stateless,
            domain: crate::registry::OpDomain::named(domain),
            op_type,
            handler,
            claim,
        },
        classifier,
    );
}

pub fn register(registry: &mut OpRegistry) {
    shape_classified(
        registry,
        "com.microsoft",
        "MatMulBlockQuantizedFp4Weight",
        matmul_block_quantized_fp4_op,
        matmul_block_quantized_fp4_claim,
        block_quantized_fp4_compile_shape_safety,
    );
    shape_classified(
        registry,
        "com.microsoft",
        "MatMulBlockQuantizedFp8Weight",
        matmul_block_quantized_fp8_op,
        matmul_block_quantized_fp8_claim,
        block_quantized_fp8_compile_shape_safety,
    );
    // NXRT expert bodies carry the same packed projection contract in
    // private v1. Keep the upstream plugin entry and all geometry guards.
    for domain in [
        crate::registry::OpDomain::Exact(nxrt_ir::RUNTIME_DOMAIN, 1),
        crate::registry::OpDomain::Other("com.microsoft"),
    ] {
        registry.register_shape_classified(
            OpRegistration {
                semantic_state: crate::registry::SemanticState::Stateless,
                domain,
                op_type: "MatMulNBits",
                handler: matmulnbits_op,
                claim: matmulnbits_claim,
            },
            matmulnbits_compile_shape_safety,
        );
    }
    shape_keyed(
        registry,
        "com.microsoft",
        "QMoE",
        qmoe_op,
        qmoe_claim,
        crate::registry::MLX_SLICE_SHAPE_REASON,
    );
    shape_classified(
        registry,
        "com.microsoft",
        "GatherBlockQuantized",
        gather_block_quantized_op,
        gather_block_quantized_claim,
        gather_block_quantized_compile_shape_safety,
    );
    shape_classified(
        registry,
        "",
        "QuantizeLinear",
        quantize_linear_op,
        quantize_linear_claim,
        quantize_linear_compile_shape_safety,
    );
    shape_classified(
        registry,
        "",
        "DequantizeLinear",
        dequantize_linear_op,
        dequantize_linear_claim,
        dequantize_linear_compile_shape_safety,
    );
    shapeless(
        registry,
        "",
        "DynamicQuantizeLinear",
        dynamic_quantize_linear_op,
        dynamic_quantize_linear_claim,
    );
    shape_classified(
        registry,
        "",
        "MatMulInteger",
        matmul_integer_op,
        matmul_integer_claim,
        matmul_integer_compile_shape_safety,
    );
    shapeless(
        registry,
        "",
        "ConvInteger",
        conv_integer_op,
        conv_integer_claim,
    );
    shapeless(
        registry,
        "",
        "QLinearMatMul",
        qlinear_matmul_op,
        qlinear_matmul_claim,
    );
    shapeless(
        registry,
        "",
        "QLinearConv",
        qlinear_conv_op,
        qlinear_conv_claim,
    );
}

#[cfg(test)]
mod compile_shape_safety_tests;
