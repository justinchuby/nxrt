//! One full count mask supplies query ranks, packed segment starts and mapping.
use super::{CompressionCountLayout, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, TensorData};
pub struct CompressionQueryBoundaries {
    layout: CompressionCountLayout,
}
pub struct CompressionQueryInputs {
    pub scores: Value,
    /// Full nondecreasing count rows. A jump above one starts a new segment
    /// at the new positive count minus one. Packed negative padding is consecutive.
    pub boundary_counts: Value,
}
pub struct CompressionQueryOutputs {
    pub query_counts: Value,
    pub sequence_starts: Value,
    pub full_boundaries: Value,
}
fn fill(op: &mut OpBuilder<'_>, shape: &Value, value: i64) -> Result<Value> {
    op.onnx(
        "ConstantOfShape",
        &[shape.into()],
        &[(
            "value",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                value.to_le_bytes().to_vec(),
            )),
        )],
    )
}
/// Compute one suffix for all aligned tables. An explicit endpoint keeps
/// an empty query empty (a negative start of -0 would select every row).
struct QueryTail {
    start: Value,
    end: Value,
    shape: Value,
}
impl QueryTail {
    fn new(op: &mut OpBuilder<'_>, scores: &Value, table: &Value) -> Result<Self> {
        let shape = op.shape_span(scores, 0..2)?;
        let length = op.shape_span(scores, 1..2)?;
        let end = op.shape_span(table, 1..2)?;
        let start = op.sub(&end, &length)?;
        Ok(Self { shape, start, end })
    }
    fn select(&self, op: &mut OpBuilder<'_>, value: &Value) -> Result<Value> {
        let rows = op.onnx(
            "Slice",
            &[
                value.into(),
                (&self.start).into(),
                (&self.end).into(),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        // Retain the runtime element-count check for a short dynamic mask.
        op.reshape(&rows, &self.shape)
    }
}
// The canonical contiguous decoder emits exactly [0, 1, ..., history + query].
pub(super) fn contiguous_query_boundaries(
    op: &mut OpBuilder<'_>,
    scores: &Value,
    full: Value,
) -> Result<CompressionQueryOutputs> {
    let tail = QueryTail::new(op, scores, &full)?;
    let counts = tail.select(op, &full)?;
    let starts = fill(op, &tail.shape, 0)?;
    Ok(CompressionQueryOutputs {
        query_counts: counts,
        sequence_starts: starts,
        full_boundaries: full,
    })
}

impl CompressionQueryBoundaries {
    pub fn new(layout: CompressionCountLayout) -> Self {
        Self { layout }
    }
}
impl Module for CompressionQueryBoundaries {
    type Inputs = CompressionQueryInputs;
    type Outputs = CompressionQueryOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        let scores = op.type_info(&input.scores)?.cloned();
        let counts = op.type_info(&input.boundary_counts)?.cloned();
        let (Some(scores), Some(counts)) = (scores, counts) else {
            return Err(invalid(
                "compression query boundaries require actual scores/counts rank contracts",
            ));
        };
        if scores.dtype != DataType::Float32
            || scores.rank() != 3
            || scores.shape[1].as_const() == Some(0)
            || counts.dtype != DataType::Int64
        {
            return Err(invalid(
                "compression boundaries expects F32 scores[B,positive_queries,pools] and full INT64 count mask",
            ));
        }
        let count_axis = match self.layout {
            CompressionCountLayout::Batched
                if counts.rank() == 2 && counts.shape[0] == scores.shape[0] =>
            {
                1
            }
            CompressionCountLayout::Packed
                if counts.rank() == 1 && scores.shape[0].as_const() == Some(1) =>
            {
                0
            }
            _ => {
                return Err(invalid(
                    "compression boundaries count layout must match scores batch; packed rank1 has B=1",
                ));
            }
        };
        if let (Some(l), Some(s)) = (
            counts.shape[count_axis].as_const(),
            scores.shape[1].as_const(),
        ) && l <= s
        {
            return Err(invalid(
                "full compression boundary mask needs at least queries+1 entries",
            ));
        }
        let full = if self.layout == CompressionCountLayout::Packed {
            op.onnx(
                "Unsqueeze",
                &[(&input.boundary_counts).into(), Input::Ints(&[0])],
                &[],
            )?
        } else {
            input.boundary_counts
        };
        let next = op.onnx(
            "Slice",
            &[
                (&full).into(),
                Input::Ints(&[1]),
                Input::Ints(&[i64::MAX]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let previous = op.onnx(
            "Slice",
            &[
                (&full).into(),
                Input::Ints(&[0]),
                Input::Ints(&[-1]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let increments = op.sub(&next, &previous)?;
        let jumps = op.onnx("Greater", &[(&increments).into(), Input::I64(1)], &[])?;
        let minus_one = op.onnx("Sub", &[(&next).into(), Input::I64(1)], &[])?;
        let markers = op.onnx(
            "Where",
            &[(&jumps).into(), (&minus_one).into(), Input::I64(0)],
            &[],
        )?;
        // Count segment boundaries in physical order. Monotonic counts make
        // this the same ordinal as a cumulative histogram by count, while the
        // scan geometry follows the input shape even when count values have gaps.
        let updates = op.cast(&jumps, DataType::Int64)?;
        let ordinal = op.onnx("CumSum", &[(&updates).into(), Input::I64(1)], &[])?;
        let full_shape = op.shape(&full)?;
        let start_table = fill(op, &full_shape, 0)?;
        let start_table = op.onnx(
            "ScatterElements",
            &[(&start_table).into(), (&ordinal).into(), (&markers).into()],
            &[
                ("axis", Attribute::Int(1)),
                ("reduction", Attribute::String(b"add".to_vec())),
            ],
        )?;
        let starts = op.onnx(
            "GatherElements",
            &[(&start_table).into(), (&ordinal).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        // All three tables cover adjacent pairs of the same boundary array.
        let tail = QueryTail::new(op, &input.scores, &next)?;
        let increments = tail.select(op, &increments)?;
        let counts = tail.select(op, &next)?;
        let starts = tail.select(op, &starts)?;
        let valid = op.onnx("Greater", &[(&increments).into(), Input::I64(0)], &[])?;
        let counts = op.onnx(
            "Where",
            &[(&valid).into(), (&counts).into(), Input::I64(0)],
            &[],
        )?;
        Ok(CompressionQueryOutputs {
            query_counts: counts,
            sequence_starts: starts,
            full_boundaries: full,
        })
    }
}
