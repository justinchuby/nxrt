//! Batch-one bidirectional block-local self-attention using only standard ONNX.
//!
//! A block of `r` queries only needs its own `r` keys and the two neighboring
//! blocks. Within those three blocks a distance mask enforces the inclusive
//! window. Scores are `[1, heads, blocks, r, 3*r]`, not `[1, heads, seq, seq]`;
//! K/V are gathered once per block, not once per query.
use crate::{
    MobiusError, Result,
    builder::{Input, OpBuilder, Value},
};
use nxrt_ir::Attribute;

pub(super) struct WindowGeometry {
    pub radius: usize,
    pub heads: usize,
    pub head_width: usize,
    pub max_sequence_length: usize,
    pub query_scale: f32,
}

impl WindowGeometry {
    fn validate(&self) -> Result<i64> {
        let Self {
            radius,
            heads,
            head_width,
            max_sequence_length,
            query_scale,
        } = *self;
        if radius == 0
            || heads == 0
            || head_width == 0
            || max_sequence_length == 0
            || !query_scale.is_finite()
            || query_scale <= 0.
        {
            return Err(MobiusError::InvalidArgument(format!(
                "local-window attention needs positive geometry and finite query scale; radius={radius}, heads={heads}, head_width={head_width}, max_sequence_length={max_sequence_length}, query_scale={query_scale}"
            )));
        }
        // Bound each major temporary (scores or a blocked K/V tensor) before
        // building the graph. The request's length guard enforces this bound.
        const MAX_TEMP_ELEMENTS: usize = 64 * 1024 * 1024;
        let blocks = max_sequence_length.div_ceil(radius);
        let largest = blocks
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(radius))
            .and_then(|n| n.checked_mul(3))
            .and_then(|n| n.checked_mul(radius.max(head_width)));
        if largest.is_none_or(|n| n > MAX_TEMP_ELEMENTS) {
            return Err(MobiusError::InvalidArgument(format!(
                "local-window attention at max_sequence_length={max_sequence_length}, radius={radius}, heads={heads}, head_width={head_width} exceeds {MAX_TEMP_ELEMENTS} Float32 elements per attention temporary; lower the context limit or use smaller window geometry"
            )));
        }
        Ok(radius as i64)
    }
}

fn unsqueeze(op: &mut OpBuilder<'_>, value: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[value.into(), Input::Ints(axes)], &[])
}

fn gather(op: &mut OpBuilder<'_>, value: &Value, indices: Input<'_>, axis: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[value.into(), indices],
        &[("axis", Attribute::Int(axis))],
    )
}

fn in_bounds(op: &mut OpBuilder<'_>, indices: &Value, length: &Value) -> Result<(Value, Value)> {
    let nonnegative = op.onnx("GreaterOrEqual", &[indices.into(), Input::I64(0)], &[])?;
    let below = op.onnx("Less", &[indices.into(), length.into()], &[])?;
    let valid = op.onnx("And", &[(&nonnegative).into(), (&below).into()], &[])?;
    let safe = op.onnx(
        "Where",
        &[(&valid).into(), indices.into(), Input::I64(0)],
        &[],
    )?;
    Ok((valid, safe))
}

fn checked_inputs(
    op: &mut OpBuilder<'_>,
    query: &Value,
    mask: &Value,
    max_length: i64,
) -> Result<(Value, Value)> {
    // The binary mask and its length depend only on the original mask.
    // Validate each layer's own query length against that shared length.
    let (mask_length, keep) = op.memo_pair(mask, b"local_window/binary_mask".to_vec(), |op| {
        let mask_shape = op.shape(mask)?;
        let mask_length = gather(op, &mask_shape, Input::I64(1), 0)?;
        let keep = op.with_scope("require_binary_local_attention_mask", |op| {
            let zero = op.onnx("Equal", &[mask.into(), Input::I64(0)], &[])?;
            let one = op.onnx("Equal", &[mask.into(), Input::I64(1)], &[])?;
            let binary = op.onnx("Or", &[(&zero).into(), (&one).into()], &[])?;
            // In particular, do not interpret a merged global selection (2) as local.
            let indices = op.onnx(
                "Where",
                &[(&binary).into(), mask.into(), Input::I64(2)],
                &[],
            )?;
            let mapped = op.onnx("Gather", &[Input::Ints(&[0, 1]), (&indices).into()], &[])?;
            op.onnx("Equal", &[(&mapped).into(), Input::I64(1)], &[])
        })?;
        Ok((mask_length, keep))
    })?;
    let length = op.with_scope(
        format!("require_mask_shape_and_sequence_length_1_to_{max_length}"),
        |op| {
            let q_shape = op.shape(query)?;
            let q_length = gather(op, &q_shape, Input::I64(2), 0)?;
            let same = op.onnx("Equal", &[(&q_length).into(), (&mask_length).into()], &[])?;
            let positive = op.onnx("Greater", &[(&q_length).into(), Input::I64(0)], &[])?;
            let bounded = op.onnx(
                "LessOrEqual",
                &[(&q_length).into(), Input::I64(max_length)],
                &[],
            )?;
            let valid = op.onnx("And", &[(&positive).into(), (&bounded).into()], &[])?;
            let valid = op.onnx("And", &[(&same).into(), (&valid).into()], &[])?;
            // An invalid request selects the first out-of-range index of [length].
            let index = op.onnx(
                "Where",
                &[(&valid).into(), Input::I64(0), Input::I64(1)],
                &[],
            )?;
            let length = unsqueeze(op, &q_length, &[0])?;
            gather(op, &length, (&index).into(), 0)
        },
    )?;
    Ok((length, keep))
}

/// Return Float32 `[1, heads, sequence, head_width]` context. A masked query
/// has zero attention probabilities, not a zero hidden state: the caller still
/// applies the output projection, its bias, and the residual/normalization.
pub(super) fn context(
    op: &mut OpBuilder<'_>,
    [query, key, value]: [&Value; 3],
    mask: &Value,
    geometry: WindowGeometry,
) -> Result<Value> {
    let r = geometry.validate()?;
    let (length, keep) = checked_inputs(op, query, mask, geometry.max_sequence_length as i64)?;
    let starts = op.onnx(
        "Range",
        &[Input::I64(0), (&length).into(), Input::I64(r)],
        &[],
    )?;
    let query_lanes = op.onnx("Range", &[Input::I64(0), Input::I64(r), Input::I64(1)], &[])?;
    let key_lanes = op.onnx(
        "Range",
        &[Input::I64(-r), Input::I64(2 * r), Input::I64(1)],
        &[],
    )?;
    let starts = unsqueeze(op, &starts, &[1])?;
    let query_indices = op.add(&starts, &query_lanes)?;
    let key_indices = op.add(&starts, &key_lanes)?;
    let (query_valid, query_indices) = in_bounds(op, &query_indices, &length)?;
    let (key_valid, key_indices) = in_bounds(op, &key_indices, &length)?;

    let query_lanes = unsqueeze(op, &query_lanes, &[1])?;
    let distance = op.sub(&query_lanes, &key_lanes)?;
    let distance = op.onnx("Abs", &[(&distance).into()], &[])?;
    let band = op.onnx("LessOrEqual", &[(&distance).into(), Input::I64(r)], &[])?;
    let key_valid = unsqueeze(op, &key_valid, &[1])?;
    let in_window = op.onnx("And", &[(&band).into(), (&key_valid).into()], &[])?;

    let query = gather(op, query, (&query_indices).into(), 2)?;
    let query = op.onnx(
        "Mul",
        &[(&query).into(), Input::F32(geometry.query_scale)],
        &[],
    )?;
    let key = gather(op, key, (&key_indices).into(), 2)?;
    let key_t = op.transpose(&key, &[0, 1, 2, 4, 3])?;
    let scores = op.matmul(&query, &key_t)?;
    let key_keep = gather(op, &keep, (&key_indices).into(), 1)?;
    let key_keep = unsqueeze(op, &key_keep, &[1, 3])?;
    let key_bias = op.onnx(
        "Where",
        &[(&key_keep).into(), Input::F32(0.), Input::F32(f32::MIN)],
        &[],
    )?;
    let scores = op.add(&scores, &key_bias)?;
    let scores = op.onnx(
        "Where",
        &[
            (&in_window).into(),
            (&scores).into(),
            Input::F32(f32::NEG_INFINITY),
        ],
        &[],
    )?;
    let probs = op.onnx(
        "Softmax",
        &[(&scores).into()],
        &[("axis", Attribute::Int(-1))],
    )?;

    let query_keep = gather(op, &keep, (&query_indices).into(), 1)?;
    let query_keep = op.onnx("And", &[(&query_keep).into(), (&query_valid).into()], &[])?;
    let query_keep = unsqueeze(op, &query_keep, &[1, 4])?;
    let probs = op.onnx(
        "Where",
        &[(&query_keep).into(), (&probs).into(), Input::F32(0.)],
        &[],
    )?;
    let value = gather(op, value, (&key_indices).into(), 2)?;
    let context = op.matmul(&probs, &value)?;
    let flat = op.reshape_to(
        &context,
        &[1, geometry.heads as i64, -1, geometry.head_width as i64],
    )?;
    let length = unsqueeze(op, &length, &[0])?;
    op.onnx(
        "Slice",
        &[
            (&flat).into(),
            Input::Ints(&[0]),
            (&length).into(),
            Input::Ints(&[2]),
        ],
        &[],
    )
}
