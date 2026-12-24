use crate::{
    Result,
    builder::{Input, OpBuilder, Value},
};
use nxrt_ir::Attribute;

pub(super) fn normalize_rows(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let norms = op.onnx("ReduceL2", &[x.into(), Input::Ints(&[-1])], &[])?;
    let denom = op.onnx("Max", &[(&norms).into(), Input::F32(1e-12)], &[])?;
    op.div(x, &denom)
}

pub(super) fn squared_row_norms(
    op: &mut OpBuilder<'_>,
    x: &Value,
    keepdims: bool,
) -> Result<Value> {
    let squares = op.mul(x, x)?;
    op.onnx(
        "ReduceSum",
        &[(&squares).into(), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(i64::from(keepdims)))],
    )
}
