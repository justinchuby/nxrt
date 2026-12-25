use super::invalid;
use crate::{
    Result,
    builder::{Input, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, TensorData};

pub(super) fn encoder_lengths(op: &mut OpBuilder<'_>, mel_mask: &Value) -> Result<Value> {
    let lengths = op.onnx(
        "ReduceSum",
        &[mel_mask.into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let lengths = op.onnx("Add", &[(&lengths).into(), Input::I64(1)], &[])?;
    op.onnx("Div", &[(&lengths).into(), Input::I64(2)], &[])
}

pub(super) fn prefix_mask(
    op: &mut OpBuilder<'_>,
    lengths: &Value,
    positions: usize,
) -> Result<Value> {
    let size = i64::try_from(positions).map_err(|_| invalid("mask length exceeds Int64"))?;
    let bytes = positions
        .checked_mul(8)
        .ok_or_else(|| invalid("mask position table exceeds addressable bytes"))?;
    op.check_inline_budget(bytes)?;
    let values = (0..size).flat_map(i64::to_le_bytes).collect();
    let offsets = op.constant(&TensorData::from_raw(
        DataType::Int64,
        vec![positions],
        values,
    ))?;
    op.onnx("Less", &[(&offsets).into(), lengths.into()], &[])
}
