use crate::{
    Result,
    builder::{Input, OpBuilder, Value},
};
use nxrt_ir::DataType;

/// Evaluate an align-corners, border-clamped bilinear table at integer target coordinates.
/// Coordinates and extents broadcast across frame/patch axes.
pub(super) fn interpolate(
    op: &mut OpBuilder<'_>,
    table: &Value,
    side: i64,
    row: (&Value, &Value),
    col: (&Value, &Value),
) -> Result<Value> {
    fn taps(
        op: &mut OpBuilder<'_>,
        (coordinate, extent): (&Value, &Value),
        side: i64,
    ) -> Result<([Value; 2], [Value; 2])> {
        let last = op.onnx("Sub", &[extent.into(), Input::I64(1)], &[])?;
        let coordinate = op.onnx("Min", &[coordinate.into(), (&last).into()], &[])?;
        let denominator = op.onnx("Max", &[(&last).into(), Input::I64(1)], &[])?;
        let denominator = op.cast(&denominator, DataType::Float32)?;
        let coordinate = op.cast(&coordinate, DataType::Float32)?;
        let numerator = op.onnx(
            "Mul",
            &[(&coordinate).into(), Input::F32((side - 1) as f32)],
            &[],
        )?;
        let source = op.div(&numerator, &denominator)?;
        let floor = op.unary("Floor", &source)?;
        let alpha = op.sub(&source, &floor)?;
        let beta = op.onnx("Sub", &[Input::F32(1.0), (&alpha).into()], &[])?;
        let lo = op.cast(&floor, DataType::Int64)?;
        let hi = op.onnx("Add", &[(&lo).into(), Input::I64(1)], &[])?;
        let hi = op.onnx("Min", &[(&hi).into(), Input::I64(side - 1)], &[])?;
        Ok(([lo, hi], [beta, alpha]))
    }

    let (rows, h_weights) = taps(op, row, side)?;
    let (cols, w_weights) = taps(op, col, side)?;
    let mut terms = Vec::with_capacity(4);
    for (row, wy) in rows.iter().zip(h_weights.iter()) {
        let row = op.onnx("Mul", &[row.into(), Input::I64(side)], &[])?;
        for (col, wx) in cols.iter().zip(w_weights.iter()) {
            let index = op.add(&row, col)?;
            let entry = op.onnx("Gather", &[table.into(), (&index).into()], &[])?;
            let weight = op.mul(wy, wx)?;
            let weight = op.onnx("Unsqueeze", &[(&weight).into(), Input::Ints(&[-1])], &[])?;
            terms.push(op.mul(&entry, &weight)?);
        }
    }
    let low = op.add(&terms[0], &terms[1])?;
    let high = op.add(&terms[2], &terms[3])?;
    op.add(&low, &high)
}
