//! Padded patch projection with a learned position row and a shared offset.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};

#[derive(Clone, Copy)]
pub struct OffsetPatchGrid {
    image: [usize; 3],
    patch: [i64; 2],
    padding: i64,
    grid: [usize; 2],
    rows: i64,
}

impl OffsetPatchGrid {
    pub fn new(image: [usize; 3], patch: [usize; 2], padding: usize) -> Result<Self> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "padded patch projection must produce the nonempty position grid of the unpadded image".into()
        )
        };
        if image
            .into_iter()
            .chain(patch)
            .any(|n| n == 0 || i64::try_from(n).is_err())
        {
            return Err(invalid());
        }
        let [_, h, w] = image;
        let [ph, pw] = patch;
        let extra = padding.checked_mul(2).ok_or_else(invalid)?;
        let [gh, gw] = [h / ph, w / pw];
        if gh == 0
            || gw == 0
            || h.checked_add(extra)
                .filter(|n| i64::try_from(*n).is_ok())
                .map(|n| n / ph)
                != Some(gh)
            || w.checked_add(extra)
                .filter(|n| i64::try_from(*n).is_ok())
                .map(|n| n / pw)
                != Some(gw)
        {
            return Err(invalid());
        }
        let rows = gh
            .checked_mul(gw)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(invalid)?
            - 1;
        Ok(Self {
            image,
            patch: patch.map(|n| n as i64),
            padding: padding as i64,
            grid: [gh, gw],
            rows,
        })
    }

    pub fn grid_shape(self) -> [usize; 2] {
        self.grid
    }

    pub fn position_rows(self) -> usize {
        (self.rows + 1) as usize
    }
}

pub struct OffsetPatchStem {
    pub grid: OffsetPatchGrid,
    pub weight: Parameter,
    pub bias: Parameter,
    pub positions: Parameter,
}

impl OffsetPatchStem {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let pixels = self.input(&mut graph)?;
        let embeddings = self.forward(&mut graph.ops(), &pixels)?;
        graph.output("patch_embeddings", &embeddings)?;
        graph.finish()
    }

    pub(super) fn input(&self, graph: &mut GraphBuilder) -> Result<Value> {
        let batch = graph.symbol("batch")?;
        let [c, h, w] = self.grid.image;
        graph.input(
            "pixel_values",
            DataType::Float32,
            vec![batch, c.into(), h.into(), w.into()],
        )
    }

    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, pixels: &Value) -> Result<Value> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "offset patch stem requires Float32 convolution weight, bias, and one position row per patch plus the shared offset".into()
        )
        };
        let [hidden] = self.bias.binding().logical_shape.as_slice() else {
            return Err(invalid());
        };
        let [ph, pw] = self.grid.patch;
        let [channels, _, _] = self.grid.image;
        let width = i64::try_from(*hidden)
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(invalid)?;
        if self.weight.binding().logical_shape != [*hidden, channels, ph as usize, pw as usize]
            || self.positions.binding().logical_shape != [1, self.grid.position_rows(), *hidden]
            || [&self.weight, &self.bias, &self.positions]
                .iter()
                .any(|p| p.binding().storage_dtype != DataType::Float32)
        {
            return Err(invalid());
        }
        let dtype = DataType::Float32;
        let weight = read_parameter(op, &self.weight, dtype)?;
        let bias = read_parameter(op, &self.bias, dtype)?;
        let positions = read_parameter(op, &self.positions, dtype)?;
        let x = op.onnx(
            "Conv",
            &[pixels.into(), (&weight).into(), (&bias).into()],
            &[
                ("strides", Attribute::Ints(vec![ph, pw])),
                ("pads", Attribute::Ints(vec![self.grid.padding; 4])),
            ],
        )?;
        let x = op.reshape_to(&x, &[0, width, self.grid.rows])?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let mut slice = |start, end| {
            op.onnx(
                "Slice",
                &[
                    (&positions).into(),
                    Input::Ints(&[start]),
                    Input::Ints(&[end]),
                    Input::Ints(&[1]),
                ],
                &[],
            )
        };
        let patch = slice(1, self.grid.rows + 1)?;
        let offset = slice(0, 1)?;
        let x = op.add(&x, &patch)?;
        op.add(&x, &offset)
    }
}
