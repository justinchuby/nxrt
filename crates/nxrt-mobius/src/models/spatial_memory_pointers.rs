//! Project selected mask tokens and pack temporal pointers for spatial attention.

use super::{absolute_seq2seq::unsqueeze, two_way_spatial_attention::SpatialFeedForward};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::num::NonZeroUsize;

const FLOAT: DataType = DataType::Float32;

pub struct SpatialPointerProjection {
    pub projection: SpatialFeedForward,
    pub absent: Parameter,
}

impl SpatialPointerProjection {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("spatial_pointer_projection");
        let batch = graph.symbol("batch")?;
        let token = graph.input(
            "mask_token",
            FLOAT,
            vec![batch, self.projection.input.input_width().into()],
        )?;
        let score = graph.input("object_score_logits", FLOAT, vec![batch, 1.into()])?;
        let object = self.forward(&mut graph.ops(), token, &score)?;
        graph.output("object_pointer", &object)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        token: Value,
        score: &Value,
    ) -> Result<Value> {
        let token = self.projection.forward(op, token)?;
        apply_presence(op, &token, score, &self.absent)
    }
}

/// Apply an independent mask-derived presence decision to a projected pointer.
pub fn build_pointer_gate(
    width: NonZeroUsize,
    absent: &Parameter,
    limits: Limits,
) -> Result<Graph> {
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("spatial_pointer_gate");
    let batch = graph.symbol("batch")?;
    let pointer = graph.input(
        "decoded_object_pointer",
        FLOAT,
        vec![batch, width.get().into()],
    )?;
    let score = graph.input(
        "object_score_logits",
        FLOAT,
        vec![batch, 1.into(), 1.into()],
    )?;
    let pointer = gate_pointer(&mut graph.ops(), &pointer, &score, absent)?;
    graph.output("object_pointer", &pointer)?;
    graph.finish()
}

pub(super) fn gate_pointer(
    op: &mut OpBuilder<'_>,
    pointer: &Value,
    score: &Value,
    absent: &Parameter,
) -> Result<Value> {
    let score = squeeze_prompt(op, score)?;
    apply_presence(op, pointer, &score, absent)
}

pub(super) fn squeeze_prompt(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    op.onnx("Squeeze", &[x.into(), Input::Ints(&[1])], &[])
}

pub(super) fn presence_gate(op: &mut OpBuilder<'_>, score: &Value) -> Result<(Value, Value)> {
    op.memo_pair(score, b"spatial/pointer_gate".to_vec(), |op| {
        let visible = op.onnx("Greater", &[score.into(), Input::F32(0.)], &[])?;
        let gate = op.cast(&visible, FLOAT)?;
        Ok((visible, gate))
    })
}

fn apply_presence(
    op: &mut OpBuilder<'_>,
    pointer: &Value,
    score: &Value,
    absent: &Parameter,
) -> Result<Value> {
    let (_, visible) = presence_gate(op, score)?;
    let invisible = op.onnx("Sub", &[Input::F32(1.), (&visible).into()], &[])?;
    let absent = read_parameter(op, absent, FLOAT)?;
    let actual = op.mul(&visible, pointer)?;
    let fallback = op.mul(&invisible, &absent)?;
    op.add(&actual, &fallback)
}

pub struct SpatialPointerPacking {
    pub width: NonZeroUsize,
    pub memory_width: NonZeroUsize,
    pub temporal_projection: Option<Linear>,
}

impl SpatialPointerPacking {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.width.get();
        let mem = self.memory_width.get();
        if !width.is_multiple_of(mem)
            || (self.temporal_projection.is_some() && !width.is_multiple_of(2))
        {
            return Err(MobiusError::InvalidArgument(
                "pointer width must be a multiple of memory width and even when temporal positions are enabled".into(),
            ));
        }
        let to_extent = |n| {
            i64::try_from(n).map_err(|_| {
                MobiusError::InvalidArgument("spatial pointer extent exceeds ONNX Int64".into())
            })
        };
        let splits = to_extent(width / mem)?;
        let extent = to_extent(mem)?;
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("spatial_pointer_packing");
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("pointer_frames")?;
        let pointers = graph.input("frame_pointers", FLOAT, vec![frames, batch, width.into()])?;
        let offsets = if self.temporal_projection.is_some() {
            Some(graph.input("normalized_temporal_offsets", FLOAT, vec![frames])?)
        } else {
            None
        };
        let mut op = graph.ops();
        let b = op.shape_span(&pointers, 1..2)?;
        let shape = op.onnx(
            "Concat",
            &[Input::Ints(&[-1]), (&b).into(), Input::Ints(&[extent])],
            &[("axis", Attribute::Int(0))],
        )?;
        let pointers = op.reshape_to(&pointers, &[0, 0, splits, extent])?;
        let pointers = op.transpose(&pointers, &[0, 2, 1, 3])?;
        let packed = op.reshape(&pointers, &shape)?;
        let positions =
            if let (Some(offsets), Some(projection)) = (offsets, &self.temporal_projection) {
                let source_shape = op.shape(&pointers)?;
                let sine = temporal_phase(&mut op, &offsets, width / 2)?;
                let projected = projection.forward(&mut op, sine)?;
                let projected = unsqueeze(&mut op, &projected, &[1, 2])?;
                let projected = op.onnx(
                    "Expand",
                    &[(&projected).into(), (&source_shape).into()],
                    &[],
                )?;
                op.onnx("Reshape", &[(&projected).into(), (&shape).into()], &[])?
            } else {
                let shape = op.shape(&packed)?;
                op.onnx("ConstantOfShape", &[(&shape).into()], &[])?
            };
        graph.output("object_pointers", &packed)?;
        graph.output("pointer_positions", &positions)?;
        graph.finish()
    }
}

fn temporal_phase(op: &mut OpBuilder<'_>, offsets: &Value, half: usize) -> Result<Value> {
    let bytes = half.checked_mul(4).ok_or_else(|| {
        MobiusError::InvalidArgument("pointer temporal frequencies exceed inline limits".into())
    })?;
    op.check_inline_budget(bytes)?;
    let scales = (0..half)
        .flat_map(|i| {
            10_000_f32
                .powf((2 * (i / 2)) as f32 / half as f32)
                .to_le_bytes()
        })
        .collect();
    let scales = op.constant(&TensorData::from_raw(FLOAT, vec![half], scales))?;
    let offsets = unsqueeze(op, offsets, &[1])?;
    let phases = op.div(&offsets, &scales)?;
    let sin = op.unary("Sin", &phases)?;
    let cos = op.unary("Cos", &phases)?;
    op.onnx(
        "Concat",
        &[(&sin).into(), (&cos).into()],
        &[("axis", Attribute::Int(1))],
    )
}
