//! Packed spatial pooling for vision patches with explicit XY coordinates.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub enum PositionPooling {
    Average(NonZeroUsize),
    /// Bypass coordinate pooling and select only the zeroed padding rows.
    KeepZeroedPadding,
}

pub struct PositionPool {
    pub hidden: NonZeroUsize,
    pub pooling: PositionPooling,
    pub dtype: DataType,
}

impl PositionPool {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let patches = graph.symbol("patches")?;
        let states = graph.input(
            "patch_hidden_states",
            self.dtype,
            vec![batch, patches, self.hidden.get().into()],
        )?;
        let xy = graph.input(
            "pixel_position_ids",
            DataType::Int64,
            vec![batch, patches, 2.into()],
        )?;
        let packed = self.forward(&mut graph.ops(), &states, &xy)?;
        graph.output("last_hidden_state", &packed)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        states: &Value,
        xy: &Value,
    ) -> Result<Value> {
        let packed = self.forward_float(op, states, xy)?;
        op.cast(&packed, self.dtype)
    }

    pub(super) fn forward_float(
        &self,
        op: &mut OpBuilder<'_>,
        states: &Value,
        xy: &Value,
    ) -> Result<Value> {
        if !matches!(
            self.dtype,
            DataType::Float32 | DataType::BFloat16 | DataType::Float16
        ) {
            return Err(MobiusError::InvalidArgument(
                "spatial pool requires Float32, BFloat16, or Float16 patch states".into(),
            ));
        }
        let hidden = i64::try_from(self.hidden.get())
            .map_err(|_| MobiusError::InvalidArgument("spatial pool width exceeds Int64".into()))?;
        let gather = |op: &mut crate::builder::OpBuilder<'_>, x: &Value, axis, index| {
            op.onnx(
                "Gather",
                &[x.into(), Input::I64(index)],
                &[("axis", Attribute::Int(axis))],
            )
        };
        let x = gather(op, xy, -1, 0)?;
        let y = gather(op, xy, -1, 1)?;
        let x_negative = op.onnx("Equal", &[(&x).into(), Input::I64(-1)], &[])?;
        let y_negative = op.onnx("Equal", &[(&y).into(), Input::I64(-1)], &[])?;
        let padding = op.onnx("And", &[(&x_negative).into(), (&y_negative).into()], &[])?;
        let padding_rows = op.onnx("Unsqueeze", &[(&padding).into(), Input::Ints(&[-1])], &[])?;
        let states = op.cast(states, DataType::Float32)?;
        let states = op.onnx(
            "Where",
            &[(&padding_rows).into(), Input::F32(0.), (&states).into()],
            &[],
        )?;
        let PositionPooling::Average(kernel) = self.pooling else {
            return scaled_packed_rows(op, &states, &padding, hidden);
        };
        let area = kernel
            .get()
            .checked_pow(2)
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "spatial pool requires a kernel area fitting Int64".into(),
                )
            })?;
        let kernel = kernel.get() as i64;
        let x = op.onnx("Max", &[(&x).into(), Input::I64(0)], &[])?;
        let y = op.onnx("Max", &[(&y).into(), Input::I64(0)], &[])?;
        let extent = op.onnx("ReduceMax", &[(&x).into(), Input::Ints(&[1])], &[])?;
        let extent = op.onnx("Add", &[(&extent).into(), Input::I64(1)], &[])?;
        let columns = op.onnx("Div", &[(&extent).into(), Input::I64(kernel)], &[])?;
        let x = op.onnx("Div", &[(&x).into(), Input::I64(kernel)], &[])?;
        let y = op.onnx("Div", &[(&y).into(), Input::I64(kernel)], &[])?;
        let row = op.mul(&y, &columns)?;
        let index = op.add(&row, &x)?;
        let index = op.onnx("Unsqueeze", &[(&index).into(), Input::Ints(&[-1])], &[])?;
        let shape = op.shape(&states)?;
        let count = gather(op, &shape, 0, 1)?;
        let count = op.onnx("Div", &[(&count).into(), Input::I64(area)], &[])?;
        let slots = op.onnx(
            "Range",
            &[Input::I64(0), (&count).into(), Input::I64(1)],
            &[],
        )?;
        let membership = op.onnx("Equal", &[(&index).into(), (&slots).into()], &[])?;
        let weights = op.cast(&membership, DataType::Float32)?;
        let weights = op.onnx(
            "Mul",
            &[(&weights).into(), Input::F32(1. / area as f32)],
            &[],
        )?;
        let weights = op.transpose(&weights, &[0, 2, 1])?;
        let pooled = op.matmul(&weights, &states)?;
        let pooled = op.cast(&pooled, self.dtype)?;
        let pooled = op.cast(&pooled, DataType::Float32)?;
        let membership = op.cast(&membership, DataType::Int64)?;
        let occupied = op.onnx(
            "ReduceMax",
            &[(&membership).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let occupied = op.cast(&occupied, DataType::Bool)?;
        scaled_packed_rows(op, &pooled, &occupied, hidden)
    }
}

fn scaled_packed_rows(
    op: &mut OpBuilder<'_>,
    rows: &Value,
    selected: &Value,
    hidden: i64,
) -> Result<Value> {
    let rows = op.onnx(
        "Mul",
        &[rows.into(), Input::F32((hidden as f64).sqrt() as f32)],
        &[],
    )?;
    let rows = op.reshape_to(&rows, &[-1, hidden])?;
    let selected = op.reshape_to(selected, &[-1])?;
    op.onnx(
        "Compress",
        &[(&rows).into(), (&selected).into()],
        &[("axis", Attribute::Int(0))],
    )
}
