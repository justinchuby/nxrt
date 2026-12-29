//! Disjoint raster patches with periodic learned position embeddings.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct TiledPatchStem {
    pub image: [usize; 3],
    pub patch: NonZeroUsize,
    pub position_side: NonZeroUsize,
    pub weight: Parameter,
    pub positions: Parameter,
}

impl TiledPatchStem {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let [c, h, w] = self.image;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![batch, c.into(), h.into(), w.into()],
        )?;
        let x = self.forward(&mut graph.ops(), &pixels)?;
        graph.output("patch_embeddings", &x)?;
        graph.finish()
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, pixels: &Value) -> Result<Value> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "tiled patch stem needs positive Int64 image geometry and matching Float32 patch and square position tensors".into(),
        )
        };
        let [c, h, w] = self.image;
        let p = self.patch.get();
        let s = self.position_side.get();
        let [height, width] = [h / p, w / p];
        let rows = height.checked_mul(width).ok_or_else(invalid)?;
        let [hidden, _, _, _] = *self.weight.binding().logical_shape.as_slice() else {
            return Err(invalid());
        };
        let table = s.checked_mul(s).ok_or_else(invalid)?;
        if [c, h, w, p, s, hidden, rows, table]
            .into_iter()
            .any(|n| n == 0 || i64::try_from(n).is_err())
            || self.weight.binding().logical_shape != [hidden, c, p, p]
            || self.positions.binding().logical_shape != [1, table, hidden]
            || [&self.weight, &self.positions]
                .iter()
                .any(|v| v.binding().storage_dtype != DataType::Float32)
        {
            return Err(invalid());
        }
        let p = p as i64;
        let weight = read_parameter(op, &self.weight, DataType::Float32)?;
        let x = op.onnx(
            "Conv",
            &[pixels.into(), (&weight).into()],
            &[("strides", Attribute::Ints(vec![p; 2]))],
        )?;
        let x = op.reshape_to(&x, &[0, hidden as i64, rows as i64])?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let pos = read_parameter(op, &self.positions, DataType::Float32)?;
        if [height, width] == [s, s] {
            return op.add(&x, &pos);
        }
        let grid = op.reshape_to(&pos, &[1, s as i64, s as i64, hidden as i64])?;
        let mut indices = |extent: usize| {
            let seq = op.onnx(
                "Range",
                &[Input::I64(0), Input::I64(extent as i64), Input::I64(1)],
                &[],
            )?;
            op.onnx("Mod", &[(&seq).into(), Input::I64(s as i64)], &[])
        };
        let h = indices(height)?;
        let w = if height == width {
            h.clone()
        } else {
            indices(width)?
        };
        let mut select = |x: &Value, seq: &Value, axis| {
            op.onnx(
                "Gather",
                &[x.into(), seq.into()],
                &[("axis", Attribute::Int(axis))],
            )
        };
        let grid = select(&grid, &h, 1)?;
        let grid = select(&grid, &w, 2)?;
        let pos = op.reshape_to(&grid, &[1, rows as i64, hidden as i64])?;
        op.add(&x, &pos)
    }
}
