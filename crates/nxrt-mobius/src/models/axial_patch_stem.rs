//! Project RGB patch rows and add learned separable XY position embeddings.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct AxialPatchStem {
    pub projection: Linear,
    pub positions: Parameter,
    pub dtype: DataType,
}

impl AxialPatchStem {
    pub fn forward(&self, op: &mut OpBuilder<'_>, pixels: Value, xy: &Value) -> Result<Value> {
        let width = self.projection.output_width();
        let [2, rows, channels] = *self.positions.binding().logical_shape.as_slice() else {
            return Err(MobiusError::InvalidArgument(
                "axial patch table must have shape [2, position_rows, hidden]".into(),
            ));
        };
        if rows == 0
            || channels != width
            || !matches!(
                self.dtype,
                DataType::Float32 | DataType::BFloat16 | DataType::Float16
            )
        {
            return Err(MobiusError::InvalidArgument("axial patch table must match the projection width and use supported floating precision".into()));
        }
        let gather = |op: &mut OpBuilder<'_>, x: &Value, axis, index| {
            op.onnx(
                "Gather",
                &[x.into(), Input::I64(index)],
                &[("axis", Attribute::Int(axis))],
            )
        };
        let table = read_parameter(op, &self.positions, self.dtype)?;
        let mut embeddings = Vec::with_capacity(2);
        let mut pads = Vec::with_capacity(2);
        for axis in 0..2 {
            let ids = gather(op, xy, -1, axis)?;
            pads.push(op.onnx("Equal", &[(&ids).into(), Input::I64(-1)], &[])?);
            let ids = op.onnx("Max", &[(&ids).into(), Input::I64(0)], &[])?;
            let axis_table = gather(op, &table, 0, axis)?;
            embeddings.push(op.onnx("Gather", &[(&axis_table).into(), (&ids).into()], &[])?);
        }
        let positional = op.add(&embeddings[0], &embeddings[1])?;
        let padding = op.onnx("And", &[(&pads[0]).into(), (&pads[1]).into()], &[])?;
        let padding = op.onnx("Unsqueeze", &[(&padding).into(), Input::Ints(&[-1])], &[])?;
        let zero = op.onnx(
            "Cast",
            &[Input::F32(0.)],
            &[("to", Attribute::Int(self.dtype as i64))],
        )?;
        let positional = op.onnx(
            "Where",
            &[(&padding).into(), (&zero).into(), (&positional).into()],
            &[],
        )?;
        let pixels = op.onnx("Sub", &[(&pixels).into(), Input::F32(0.5)], &[])?;
        let pixels = op.onnx("Mul", &[(&pixels).into(), Input::F32(2.)], &[])?;
        let pixels = op.cast(&pixels, self.dtype)?;
        let patches = self.projection.forward(op, pixels)?;
        op.add(&patches, &positional)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let patches = graph.symbol("patches")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![batch, patches, self.projection.input_width().into()],
        )?;
        let xy = graph.input(
            "pixel_position_ids",
            DataType::Int64,
            vec![batch, patches, 2.into()],
        )?;
        let x = self.forward(&mut graph.ops(), pixels, &xy)?;
        graph.output("patch_embeddings", &x)?;
        graph.finish()
    }
}
