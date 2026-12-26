//! Random Fourier point and box embeddings for an image mask decoder.

use super::absolute_seq2seq::{dimension, unsqueeze};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};

#[derive(Clone, Copy)]
pub enum SparsePrompts {
    Points,
    Boxes,
    PointsAndBoxes,
}

pub struct FourierSparsePrompts {
    pub image_side: usize,
    pub grid_side: usize,
    pub width: usize,
    pub fourier: Parameter,
    pub labels: Parameter,
    pub not_a_point: Parameter,
    pub no_mask: Parameter,
}

impl FourierSparsePrompts {
    pub fn build(&self, prompts: SparsePrompts, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let [sparse, dense] = self.embed_inputs(&mut graph, prompts)?;
        graph.output("sparse_embeddings", &sparse)?;
        graph.output("dense_embeddings", &dense)?;
        graph.finish()
    }

    pub(super) fn embed_inputs(
        &self,
        graph: &mut GraphBuilder,
        prompts: SparsePrompts,
    ) -> Result<[Value; 2]> {
        let sparse = self.sparse_inputs(graph, prompts)?;
        let dense = self.absent_mask(&mut graph.ops(), &sparse)?;
        Ok([sparse, dense])
    }

    pub(super) fn absent_mask(&self, op: &mut OpBuilder<'_>, batched: &Value) -> Result<Value> {
        let grid = i64::try_from(self.grid_side)
            .ok()
            .filter(|&side| side > 0)
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "Fourier prompts require a positive Int64 image grid".into(),
                )
            })?;
        let width = i64::try_from(self.width).map_err(|_| {
            MobiusError::InvalidArgument("Fourier prompt width must fit ONNX Int64".into())
        })?;
        let shape = Self::batch_shape(op, batched, &[width, grid, grid])?;
        let no_mask = read_parameter(op, &self.no_mask, DataType::Float32)?;
        let no_mask = op.reshape_to(&no_mask, &[1, width, 1, 1])?;
        op.onnx("Expand", &[(&no_mask).into(), (&shape).into()], &[])
    }

    pub(super) fn sparse_inputs(
        &self,
        graph: &mut GraphBuilder,
        prompts: SparsePrompts,
    ) -> Result<Value> {
        let dim = |n| {
            i64::try_from(n).ok().filter(|&v| v > 0).ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "Fourier prompts require positive image, grid and channel extents within Int64"
                        .into(),
                )
            })
        };
        dim(self.width)?;
        dim(self.image_side)?;
        let batch = graph.symbol("batch")?;
        let sets = graph.symbol("prompt_sets")?;
        let points = if matches!(
            prompts,
            SparsePrompts::Points | SparsePrompts::PointsAndBoxes
        ) {
            let count = graph.symbol("points")?;
            Some((
                graph.input(
                    "input_points",
                    DataType::Float32,
                    vec![batch, sets, count, 2.into()],
                )?,
                graph.input("input_labels", DataType::Int64, vec![batch, sets, count])?,
            ))
        } else {
            None
        };
        let boxes = if matches!(
            prompts,
            SparsePrompts::Boxes | SparsePrompts::PointsAndBoxes
        ) {
            Some(graph.input(
                "input_boxes",
                DataType::Float32,
                vec![batch, sets, 4.into()],
            )?)
        } else {
            None
        };
        let mut op = graph.ops();
        let matrix = read_parameter(&mut op, &self.fourier, DataType::Float32)?;
        let table = read_parameter(&mut op, &self.labels, DataType::Float32)?;
        let missing = read_parameter(&mut op, &self.not_a_point, DataType::Float32)?;
        let mut parts = Vec::new();
        if let Some((coords, labels)) = points {
            let coords = shift(&mut op, &coords)?;
            let (coords, labels) = if boxes.is_none() {
                (
                    pad_points(&mut op, &coords)?,
                    op.onnx(
                        "Pad",
                        &[
                            (&labels).into(),
                            Input::Ints(&[0, 0, 0, 0, 0, 1]),
                            Input::I64(-1),
                        ],
                        &[],
                    )?,
                )
            } else {
                (coords, labels)
            };
            parts.push(self.embed(&mut op, &coords, &labels, &matrix, &table, &missing)?);
        }
        if let Some(boxes) = boxes {
            let corners = op.reshape_to(&boxes, &[0, 0, 2, 2])?;
            let corners = shift(&mut op, &corners)?;
            let corners = pad_points(&mut op, &corners)?;
            let labels = op.constant(&TensorData::from_raw(
                DataType::Int64,
                vec![3],
                [2i64, 3, -1]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            ))?;
            parts.push(self.embed(&mut op, &corners, &labels, &matrix, &table, &missing)?);
        }
        if parts.len() == 1 {
            Ok(parts.remove(0))
        } else {
            op.onnx(
                "Concat",
                &parts.iter().map(Input::from).collect::<Vec<_>>(),
                &[("axis", Attribute::Int(2))],
            )
        }
    }

    pub(super) fn absent_points(&self, op: &mut OpBuilder<'_>, batched: &Value) -> Result<Value> {
        let width = i64::try_from(self.width).map_err(|_| {
            MobiusError::InvalidArgument("Fourier prompt width must fit ONNX Int64".into())
        })?;
        // The source inserts one no-point row and appends its point-only padding row.
        let shape = Self::batch_shape(op, batched, &[1, 2, width])?;
        let missing = read_parameter(op, &self.not_a_point, DataType::Float32)?;
        op.onnx("Expand", &[(&missing).into(), (&shape).into()], &[])
    }

    fn batch_shape(op: &mut OpBuilder<'_>, input: &Value, tail: &[i64]) -> Result<Value> {
        let batch = dimension(op, input, 0)?;
        let batch = unsqueeze(op, &batch, &[0])?;
        op.onnx(
            "Concat",
            &[(&batch).into(), Input::Ints(tail)],
            &[("axis", Attribute::Int(0))],
        )
    }

    fn embed(
        &self,
        op: &mut OpBuilder<'_>,
        coordinates: &Value,
        labels: &Value,
        matrix: &Value,
        table: &Value,
        missing: &Value,
    ) -> Result<Value> {
        let coords = op.onnx(
            "Div",
            &[coordinates.into(), Input::F32(self.image_side as f32)],
            &[],
        )?;
        let encoded = encode_fourier(op, &coords, matrix)?;
        let label_is = |op: &mut OpBuilder<'_>, label| {
            let v = op.onnx("Equal", &[labels.into(), Input::I64(label)], &[])?;
            unsqueeze(op, &v, &[-1])
        };
        let absent = label_is(op, -1)?;
        let padded = label_is(op, -10)?;
        let encoded = op.onnx(
            "Where",
            &[(&absent).into(), missing.into(), (&encoded).into()],
            &[],
        )?;
        let encoded = op.onnx(
            "Where",
            &[(&padded).into(), Input::F32(0.), (&encoded).into()],
            &[],
        )?;
        let keep = op.onnx("GreaterOrEqual", &[labels.into(), Input::I64(0)], &[])?;
        let keep = unsqueeze(op, &keep, &[-1])?;
        let ids = op.onnx("Max", &[labels.into(), Input::I64(0)], &[])?;
        let offset = op.onnx("Gather", &[table.into(), (&ids).into()], &[])?;
        let offset = op.onnx(
            "Where",
            &[(&keep).into(), (&offset).into(), Input::F32(0.)],
            &[],
        )?;
        op.add(&encoded, &offset)
    }
}

pub(super) fn encode_fourier(
    op: &mut OpBuilder<'_>,
    coords: &Value,
    matrix: &Value,
) -> Result<Value> {
    let coords = op.onnx("Mul", &[coords.into(), Input::F32(2.)], &[])?;
    let coords = op.onnx("Sub", &[(&coords).into(), Input::F32(1.)], &[])?;
    let phases = op.matmul(&coords, matrix)?;
    let phases = op.onnx(
        "Mul",
        &[(&phases).into(), Input::F32(std::f32::consts::TAU)],
        &[],
    )?;
    let sin = op.unary("Sin", &phases)?;
    let cos = op.unary("Cos", &phases)?;
    op.onnx(
        "Concat",
        &[(&sin).into(), (&cos).into()],
        &[("axis", Attribute::Int(-1))],
    )
}

fn shift(op: &mut OpBuilder<'_>, coords: &Value) -> Result<Value> {
    op.onnx("Add", &[coords.into(), Input::F32(0.5)], &[])
}

fn pad_points(op: &mut OpBuilder<'_>, coords: &Value) -> Result<Value> {
    op.onnx(
        "Pad",
        &[coords.into(), Input::Ints(&[0, 0, 0, 0, 0, 0, 1, 0])],
        &[],
    )
}
