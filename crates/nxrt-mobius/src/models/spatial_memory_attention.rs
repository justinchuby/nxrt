//! Attend from the current raster to spatial frame memory and unrotated pointers.

use super::{
    absolute_seq2seq::{dimension, unsqueeze},
    dense::{Rotary, RotaryLayout},
    spatial_prompt_encoder::PromptAttention,
    tiled_patch_transformer::axial_tables,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    nn::{Activation, LayerNorm, Linear},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

const FLOAT: DataType = DataType::Float32;

pub struct SpatialMemoryAttentionLayer {
    pub self_attention: PromptAttention,
    pub cross_attention: PromptAttention,
    pub norms: [LayerNorm; 3],
    pub expansion: Linear,
    pub contraction: Linear,
    pub activation: Activation,
}

pub struct SpatialMemoryAttention {
    pub grid: [usize; 2],
    pub width: NonZeroUsize,
    pub memory_width: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub head_size: NonZeroUsize,
    pub theta: f32,
    pub layers: Vec<SpatialMemoryAttentionLayer>,
    pub output_norm: LayerNorm,
}

struct AttentionRows {
    values: Value,
    keys: Value,
}

fn concat(op: &mut OpBuilder<'_>, args: &[Input<'_>], axis: i64) -> Result<Value> {
    op.onnx("Concat", args, &[("axis", Attribute::Int(axis))])
}

impl SpatialMemoryAttention {
    pub fn build(&self, with_pointers: bool, limits: Limits) -> Result<Graph> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "spatial memory attention needs a nonempty Int64 grid, head width divisible by four, and positive finite theta".into(),
        )
        };
        let [h, w] = self.grid;
        let pixels = h
            .checked_mul(w)
            .filter(|&p| p > 0 && i64::try_from(p).is_ok())
            .ok_or_else(invalid)?;
        let head = i64::try_from(self.head_size.get()).map_err(|_| invalid())?;
        let heads = i64::try_from(self.heads.get()).map_err(|_| invalid())?;
        let width = i64::try_from(self.width.get()).map_err(|_| invalid())?;
        let memory_width = i64::try_from(self.memory_width.get()).map_err(|_| invalid())?;
        if head % 4 != 0 || !self.theta.is_finite() || self.theta <= 0. || self.layers.is_empty() {
            return Err(invalid());
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("spatial_memory_attention");
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("memory_frames")?;
        let image_shape = vec![pixels.into(), batch, self.width.get().into()];
        let image = graph.input("vision_features", FLOAT, image_shape.clone())?;
        let positions = graph.input("vision_positions", FLOAT, image_shape)?;
        let spatial_shape = vec![frames, pixels.into(), batch, self.memory_width.get().into()];
        let memory = graph.input("memory_features", DataType::BFloat16, spatial_shape.clone())?;
        let memory_positions = graph.input("memory_positions", FLOAT, spatial_shape)?;
        let pointer_inputs = if with_pointers {
            let pointers = graph.symbol("pointer_rows")?;
            let shape = vec![pointers, batch, self.memory_width.get().into()];
            Some([
                graph.input("object_pointers", FLOAT, shape.clone())?,
                graph.input("pointer_positions", FLOAT, shape)?,
            ])
        } else {
            None
        };
        let mut op = graph.ops();
        let positions = op.onnx("Mul", &[(&positions).into(), Input::F32(0.1)], &[])?;
        let image = op.add(&image, &positions)?;
        let mut x = op.transpose(&image, &[1, 0, 2])?;
        let batch_rep = dimension(&mut op, &x, 0)?;
        let batch_rep = unsqueeze(&mut op, &batch_rep, &[0])?;
        let frames = dimension(&mut op, &memory, 0)?;
        let frame_rep = unsqueeze(&mut op, &frames, &[0])?;
        let spatial_reps = concat(
            &mut op,
            &[(&batch_rep).into(), (&frame_rep).into(), Input::Ints(&[1])],
            0,
        )?;
        let image_reps = concat(&mut op, &[(&batch_rep).into(), Input::Ints(&[1, 1])], 0)?;
        let [cos, sin] = axial_tables(&mut op, self.grid, self.head_size.get(), self.theta, 1.)?;
        let tile = |op: &mut OpBuilder<'_>, reps: &Value| {
            Ok::<_, MobiusError>([
                op.onnx("Tile", &[(&cos).into(), reps.into()], &[])?,
                op.onnx("Tile", &[(&sin).into(), reps.into()], &[])?,
            ])
        };
        let image_phases = tile(&mut op, &image_reps)?;
        let memory_phases = tile(&mut op, &spatial_reps)?;
        let memory = op.cast(&memory, FLOAT)?;
        let spatial = |op: &mut OpBuilder<'_>, x: &Value| {
            let x = op.transpose(x, &[2, 0, 1, 3])?;
            op.reshape_to(&x, &[0, -1, memory_width])
        };
        let values = spatial(&mut op, &memory)?;
        let positions = spatial(&mut op, &memory_positions)?;
        let memory = AttentionRows {
            keys: op.add(&values, &positions)?,
            values,
        };
        let pointers = pointer_inputs
            .map(|[values, positions]| {
                let values = op.transpose(&values, &[1, 0, 2])?;
                let positions = op.transpose(&positions, &[1, 0, 2])?;
                Ok::<_, MobiusError>(AttentionRows {
                    keys: op.add(&values, &positions)?,
                    values,
                })
            })
            .transpose()?;
        let rotate = |op: &mut OpBuilder<'_>, x: &Value, [cos, sin]: &[Value; 2]| {
            Rotary::apply_phases(
                op,
                x,
                cos,
                sin,
                self.heads.get(),
                head,
                RotaryLayout::AdjacentPairs,
            )
        };
        for (i, layer) in self.layers.iter().enumerate() {
            x = op.with_scope(format!("layers/{i}"), |op| {
                let z = layer.norms[0].forward(op, x.clone())?;
                let a = &layer.self_attention;
                let q = a.query.forward(op, z.clone())?;
                let q = rotate(op, &q, &image_phases)?;
                let k = a.key.forward(op, z.clone())?;
                let k = rotate(op, &k, &image_phases)?;
                let v = a.value.forward(op, z)?;
                let y = op.packed_attention(&q, &k, &v, heads, None)?;
                let y = a.output.forward(op, y)?;
                let x = op.add(&x, &y)?;
                let z = layer.norms[1].forward(op, x.clone())?;
                let a = &layer.cross_attention;
                let q = a.query.forward(op, z)?;
                let q = rotate(op, &q, &image_phases)?;
                let k = a.key.forward(op, memory.keys.clone())?;
                let mut k = rotate(op, &k, &memory_phases)?;
                let mut v = a.value.forward(op, memory.values.clone())?;
                if let Some(pointers) = &pointers {
                    let pk = a.key.forward(op, pointers.keys.clone())?;
                    let pv = a.value.forward(op, pointers.values.clone())?;
                    k = concat(op, &[(&k).into(), (&pk).into()], 1)?;
                    v = concat(op, &[(&v).into(), (&pv).into()], 1)?;
                }
                let y = op.packed_attention(&q, &k, &v, heads, None)?;
                let y = a.output.forward(op, y)?;
                let x = op.add(&x, &y)?;
                let z = layer.norms[2].forward(op, x.clone())?;
                let z = layer.expansion.forward(op, z)?;
                let z = layer.activation.forward(op, z)?;
                let z = layer.contraction.forward(op, z)?;
                op.add(&x, &z)
            })?;
        }
        let x = self.output_norm.forward(&mut op, x)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = op.reshape_to(&x, &[0, width, h as i64, w as i64])?;
        graph.output("conditioned_features", &x)?;
        graph.finish()
    }
}
