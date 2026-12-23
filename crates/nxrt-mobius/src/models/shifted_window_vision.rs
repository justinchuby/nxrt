//! Fixed-resolution image classification with local shifted-window attention.

use super::spatial_conv::{parameter, shaped_parameter};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::collections::{BTreeMap, btree_map::Entry};

const FLOAT: DataType = DataType::Float32;
const MAX_SPATIAL_SIDE: usize = 1024;
const MAX_TENSOR_ELEMENTS: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy)]
pub struct WindowSize(usize);

impl WindowSize {
    pub fn new(side: usize) -> Result<Self> {
        if !(1..=16).contains(&side) {
            return Err(invalid(format!("window side {side} must be in 1..=16")));
        }
        Ok(Self(side))
    }

    pub fn side(self) -> usize {
        self.0
    }

    pub fn tokens(self) -> usize {
        self.0 * self.0
    }

    pub fn bias_rows(self) -> usize {
        (2 * self.0 - 1).pow(2)
    }

    /// Gather indices in [query, key] row-major order, with row displacement
    /// as the major coordinate and column displacement as the minor coordinate.
    pub fn relative_position_indices(self) -> impl Iterator<Item = i64> {
        let w = self.0 as i64;
        (0..w * w).flat_map(move |q| {
            (0..w * w).map(move |k| (q / w - k / w + w - 1) * (2 * w - 1) + q % w - k % w + w - 1)
        })
    }
}

pub struct AffineNorm {
    pub weight: String,
    pub bias: String,
    pub epsilon: f32,
}

pub struct PatchStem {
    pub size: [usize; 2],
    pub channels: usize,
    pub width: usize,
    pub weight: String,
    pub bias: String,
    pub norm: AffineNorm,
}

pub struct WindowBlock {
    pub shift: usize,
    pub pre_attention: AffineNorm,
    pub qkv: [LinearWeights; 3],
    pub relative_bias: String,
    pub out: LinearWeights,
    pub pre_mlp: AffineNorm,
    pub expand: LinearWeights,
    pub contract: LinearWeights,
}

pub struct PatchMerge {
    pub norm: AffineNorm,
    pub reduction: LinearWeights,
}

pub struct WindowStage {
    pub heads: usize,
    pub blocks: Vec<WindowBlock>,
    pub merge: Option<PatchMerge>,
}

pub struct ShiftedWindowClassifier {
    /// `[height, width]` of the original batch-one NCHW input.
    pub image: [usize; 2],
    pub window: WindowSize,
    pub stem: PatchStem,
    pub stages: Vec<WindowStage>,
    pub activation: Activation,
    pub final_norm: AffineNorm,
    pub classifier: LinearWeights,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("shifted-window vision: {message}"))
}

fn bounded(name: &str, dims: &[usize]) -> Result<()> {
    if dims.contains(&0)
        || dims
            .iter()
            .try_fold(1usize, |n, &axis| n.checked_mul(axis))
            .is_none_or(|n| n > MAX_TENSOR_ELEMENTS)
    {
        return Err(invalid(format!(
            "{name} shape {dims:?} must have positive dimensions and at most {MAX_TENSOR_ELEMENTS} elements"
        )));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Grid {
    h: usize,
    w: usize,
    channels: usize,
}

impl Grid {
    fn shape(self) -> [i64; 4] {
        [1, self.h as i64, self.w as i64, self.channels as i64]
    }
}

struct Windows {
    grid: Grid,
    size: WindowSize,
    rows: usize,
    cols: usize,
    heads: usize,
}

fn gather(op: &mut OpBuilder<'_>, x: &Value, indices: Input<'_>, axis: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[x.into(), indices],
        &[("axis", Attribute::Int(axis))],
    )
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axis: i64) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(&[axis])], &[])
}

fn pad_end(op: &mut OpBuilder<'_>, x: Value, ends: [i64; 4]) -> Result<Value> {
    if ends == [0; 4] {
        return Ok(x);
    }
    let [a, b, c, d] = ends;
    op.onnx(
        "Pad",
        &[(&x).into(), Input::Ints(&[0, 0, 0, 0, a, b, c, d])],
        &[],
    )
}

fn slice_spatial(
    op: &mut OpBuilder<'_>,
    x: &Value,
    starts: [i64; 2],
    ends: [i64; 2],
    step: i64,
) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            x.into(),
            Input::Ints(&starts),
            Input::Ints(&ends),
            Input::Ints(&[1, 2]),
            Input::Ints(&[step, step]),
        ],
        &[],
    )
}

impl Windows {
    fn new(grid: Grid, size: WindowSize, heads: usize) -> Result<Self> {
        let rows = grid.h.div_ceil(size.side());
        let cols = grid.w.div_ceil(size.side());
        let tokens = size.tokens();
        bounded("padded features", &[rows, cols, tokens, grid.channels])?;
        bounded("window attention", &[rows, cols, heads, tokens, tokens])?;
        Ok(Self {
            grid,
            size,
            rows,
            cols,
            heads,
        })
    }

    fn padded(&self) -> Grid {
        Grid {
            h: self.rows * self.size.side(),
            w: self.cols * self.size.side(),
            channels: self.grid.channels,
        }
    }

    fn window_shape(&self) -> [i64; 3] {
        [
            (self.rows * self.cols) as i64,
            self.size.tokens() as i64,
            self.grid.channels as i64,
        ]
    }

    fn shift(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        shift: usize,
        reverse: bool,
    ) -> Result<Value> {
        if shift == 0 {
            return Ok(x);
        }
        let pad = self.padded();
        let indices = |axis| {
            let offset = if reverse { axis - shift } else { shift };
            (0..axis)
                .map(|p| ((p + offset) % axis) as i64)
                .collect::<Vec<_>>()
        };
        let x = gather(op, &x, Input::Ints(&indices(pad.h)), 1)?;
        gather(op, &x, Input::Ints(&indices(pad.w)), 2)
    }

    fn partition(&self, op: &mut OpBuilder<'_>, x: Value, shift: usize) -> Result<Value> {
        let p = self.padded();
        let x = pad_end(
            op,
            x,
            [0, (p.h - self.grid.h) as i64, (p.w - self.grid.w) as i64, 0],
        )?;
        let x = self.shift(op, x, shift, false)?;
        let s = self.size.side() as i64;
        let x = op.reshape_to(
            &x,
            &[
                1,
                self.rows as i64,
                s,
                self.cols as i64,
                s,
                p.channels as i64,
            ],
        )?;
        let x = op.transpose(&x, &[0, 1, 3, 2, 4, 5])?;
        op.reshape_to(&x, &self.window_shape())
    }

    fn reverse(&self, op: &mut OpBuilder<'_>, x: &Value, shift: usize) -> Result<Value> {
        let s = self.size.side() as i64;
        let p = self.padded();
        let x = op.reshape_to(
            x,
            &[
                1,
                self.rows as i64,
                self.cols as i64,
                s,
                s,
                p.channels as i64,
            ],
        )?;
        let x = op.transpose(&x, &[0, 1, 3, 2, 4, 5])?;
        let x = op.reshape_to(&x, &p.shape())?;
        let x = self.shift(op, x, shift, true)?;
        if p.h == self.grid.h && p.w == self.grid.w {
            Ok(x)
        } else {
            slice_spatial(op, &x, [0, 0], [self.grid.h as i64, self.grid.w as i64], 1)
        }
    }

    fn mask(&self, op: &mut OpBuilder<'_>, shift: usize) -> Result<Value> {
        let p = self.padded();
        let s = self.size.side();
        let region = |pos, extent| i64::from(pos >= extent - s) + i64::from(pos >= extent - shift);
        // Label the three regions of each padded axis before pairing window tokens.
        // Only cyclic wrap is masked: zero-padded pixels are not an extra mask class.
        let mut labels = Vec::with_capacity(p.h * p.w * 8);
        for r in 0..self.rows {
            for c in 0..self.cols {
                for y in 0..s {
                    for x in 0..s {
                        let label = 3 * region(r * s + y, p.h) + region(c * s + x, p.w);
                        labels.extend_from_slice(&label.to_le_bytes());
                    }
                }
            }
        }
        let labels = op.constant(&TensorData::from_raw(
            DataType::Int64,
            vec![self.rows * self.cols, self.size.tokens()],
            labels,
        ))?;
        let query = unsqueeze(op, &labels, 2)?;
        let key = unsqueeze(op, &labels, 1)?;
        let same = op.onnx("Equal", &[(&query).into(), (&key).into()], &[])?;
        let mask = op.onnx(
            "Where",
            &[(&same).into(), Input::F32(0.), Input::F32(-100.)],
            &[],
        )?;
        unsqueeze(op, &mask, 1)
    }
}

impl ShiftedWindowClassifier {
    pub fn pixel_dimensions(&self) -> (usize, usize) {
        (self.image[1], self.image[0])
    }

    fn norm(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        n: &AffineNorm,
        width: usize,
    ) -> Result<Value> {
        LayerNorm::new(
            shaped_parameter(&self.tensors, &n.weight, &[width])?,
            Some(shaped_parameter(&self.tensors, &n.bias, &[width])?),
            n.epsilon,
            FLOAT,
        )?
        .forward(op, x)
    }

    fn linear(
        &self,
        weights: &LinearWeights,
        input: usize,
        output: Option<usize>,
    ) -> Result<Linear> {
        if weights.scale.is_some() {
            return Err(invalid(format!(
                "{:?} must have plain affine storage",
                weights.weight
            )));
        }
        let w = parameter(&self.tensors, &weights.weight)?;
        let b = weights
            .bias
            .as_ref()
            .map(|name| parameter(&self.tensors, name))
            .transpose()?;
        let linear = Linear::new(w, b, FLOAT)?;
        if linear.input_width() != input || output.is_some_and(|out| linear.output_width() != out) {
            return Err(invalid(format!(
                "{:?} has geometry {} -> {}, expected input {input} and output {output:?}",
                weights.weight,
                linear.input_width(),
                linear.output_width()
            )));
        }
        Ok(linear)
    }

    fn stem(&self, op: &mut OpBuilder<'_>, input: Value, grid: Grid) -> Result<Value> {
        let [ph, pw] = self.stem.size;
        let w = shaped_parameter(
            &self.tensors,
            &self.stem.weight,
            &[grid.channels, self.stem.channels, ph, pw],
        )?;
        let b = shaped_parameter(&self.tensors, &self.stem.bias, &[grid.channels])?;
        let w = read_parameter(op, &w, FLOAT)?;
        let b = read_parameter(op, &b, FLOAT)?;
        let x = pad_end(
            op,
            input,
            [
                0,
                0,
                (grid.h * ph - self.image[0]) as i64,
                (grid.w * pw - self.image[1]) as i64,
            ],
        )?;
        let x = op.onnx(
            "Conv",
            &[(&x).into(), (&w).into(), (&b).into()],
            &[("strides", Attribute::Ints(vec![ph as i64, pw as i64]))],
        )?;
        let x = op.transpose(&x, &[0, 2, 3, 1])?;
        self.norm(op, x, &self.stem.norm, grid.channels)
    }

    fn block(
        &self,
        op: &mut OpBuilder<'_>,
        residual: &Value,
        windows: &Windows,
        block: &WindowBlock,
        relative_index: &Value,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let width = windows.grid.channels;
        let heads = windows.heads;
        let head_dim = width / heads;
        let x = self.norm(op, residual.clone(), &block.pre_attention, width)?;
        let x = windows.partition(op, x, block.shift)?;
        let [n, t, _] = windows.window_shape();
        let mut project = |weights: &LinearWeights, perm: &[i64]| {
            let y = self
                .linear(weights, width, Some(width))?
                .forward(op, x.clone())?;
            let y = op.reshape_to(&y, &[n, t, heads as i64, head_dim as i64])?;
            op.transpose(&y, perm)
        };
        let q = project(&block.qkv[0], &[0, 2, 1, 3])?;
        let k = project(&block.qkv[1], &[0, 2, 3, 1])?;
        let v = project(&block.qkv[2], &[0, 2, 1, 3])?;
        let scores = op.matmul(&q, &k)?;
        let scores = op.onnx(
            "Mul",
            &[
                (&scores).into(),
                Input::F32((head_dim as f64).powf(-0.5) as f32),
            ],
            &[],
        )?;
        let bias = shaped_parameter(
            &self.tensors,
            &block.relative_bias,
            &[self.window.bias_rows(), heads],
        )?;
        let bias = read_parameter(op, &bias, FLOAT)?;
        let bias = gather(op, &bias, relative_index.into(), 0)?;
        let bias = op.transpose(&bias, &[2, 0, 1])?;
        let bias = if let Some(mask) = mask {
            op.add(&bias, mask)?
        } else {
            bias
        };
        let scores = op.add(&scores, &bias)?;
        let probs = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let y = op.matmul(&probs, &v)?;
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        let y = op.reshape_to(&y, &windows.window_shape())?;
        let y = self
            .linear(&block.out, width, Some(width))?
            .forward(op, y)?;
        let y = windows.reverse(op, &y, block.shift)?;
        let x = op.add(residual, &y)?;
        let y = self.norm(op, x.clone(), &block.pre_mlp, width)?;
        let expand = self.linear(&block.expand, width, None)?;
        let inner = expand.output_width();
        bounded("MLP features", &[windows.grid.h, windows.grid.w, inner])?;
        let y = expand.forward(op, y)?;
        let y = self.activation.forward(op, y)?;
        let y = self
            .linear(&block.contract, inner, Some(width))?
            .forward(op, y)?;
        op.add(&x, &y)
    }

    fn merge(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        grid: Grid,
        merge: &PatchMerge,
    ) -> Result<(Value, Grid)> {
        let h = grid.h.div_ceil(2);
        let w = grid.w.div_ceil(2);
        let width = grid.channels * 4;
        bounded("patch merge input", &[h, w, width])?;
        let ends = [(2 * h) as i64, (2 * w) as i64];
        let x = pad_end(op, x, [0, (grid.h % 2) as i64, (grid.w % 2) as i64, 0])?;
        // The stored reduction consumes (row, column) offsets 00, 10, 01, 11.
        let p00 = slice_spatial(op, &x, [0, 0], ends, 2)?;
        let p10 = slice_spatial(op, &x, [1, 0], ends, 2)?;
        let p01 = slice_spatial(op, &x, [0, 1], ends, 2)?;
        let p11 = slice_spatial(op, &x, [1, 1], ends, 2)?;
        let x = op.onnx(
            "Concat",
            &[(&p00).into(), (&p10).into(), (&p01).into(), (&p11).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let x = self.norm(op, x, &merge.norm, width)?;
        let reduction = self.linear(&merge.reduction, width, None)?;
        let channels = reduction.output_width();
        bounded("patch merge output", &[h, w, channels])?;
        Ok((reduction.forward(op, x)?, Grid { h, w, channels }))
    }

    /// Returns the classified graph and number of output rows.
    pub fn build(&self, limits: Limits) -> Result<(Graph, usize)> {
        if self
            .image
            .into_iter()
            .chain(self.stem.size)
            .any(|d| !(1..=MAX_SPATIAL_SIDE).contains(&d))
            || self.stages.is_empty()
            || self.stages.iter().any(|stage| stage.blocks.is_empty())
        {
            return Err(invalid(format!(
                "expected nonempty stages and image/patch sides in 1..={MAX_SPATIAL_SIDE}; got image {:?} and patches {:?}",
                self.image, self.stem.size
            )));
        }
        let [height, width] = self.image;
        let [ph, pw] = self.stem.size;
        let grid = Grid {
            h: height.div_ceil(ph),
            w: width.div_ceil(pw),
            channels: self.stem.width,
        };
        bounded(
            "padded pixels",
            &[grid.h * ph, grid.w * pw, self.stem.channels],
        )?;
        bounded("stem features", &[grid.h, grid.w, grid.channels])?;
        let mut graph = GraphBuilder::new(limits);
        let input = graph.input(
            "pixel_values",
            FLOAT,
            vec![
                1usize.into(),
                self.stem.channels.into(),
                height.into(),
                width.into(),
            ],
        )?;
        let (logits, labels) = graph.ops().with_scope("shifted_window", |op| {
            let tokens = self.window.tokens();
            let relative_index = op.constant(&TensorData::from_raw(
                DataType::Int64,
                vec![tokens, tokens],
                self.window
                    .relative_position_indices()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            ))?;
            let mut x = self.stem(op, input, grid)?;
            let mut grid = grid;
            for (i, stage) in self.stages.iter().enumerate() {
                (x, grid) = op.with_scope(format!("stage/{i}"), |op| {
                    if stage.heads == 0 || !grid.channels.is_multiple_of(stage.heads) {
                        return Err(invalid(format!(
                            "stage {i}: {} channels must divide evenly into {} positive heads",
                            grid.channels, stage.heads
                        )));
                    }
                    let windows = Windows::new(grid, self.window, stage.heads)?;
                    let mut masks = BTreeMap::new();
                    for (j, block) in stage.blocks.iter().enumerate() {
                        if block.shift >= self.window.side() {
                            return Err(invalid(format!(
                                "stage {i} block {j}: shift {} must be smaller than window side {}",
                                block.shift,
                                self.window.side()
                            )));
                        }
                        if block.shift != 0
                            && let Entry::Vacant(slot) = masks.entry(block.shift)
                        {
                            slot.insert(windows.mask(op, block.shift)?);
                        }
                        x = op.with_scope(format!("block/{j}"), |op| {
                            self.block(
                                op,
                                &x,
                                &windows,
                                block,
                                &relative_index,
                                masks.get(&block.shift),
                            )
                        })?;
                    }
                    match &stage.merge {
                        Some(merge) => self.merge(op, x, grid, merge),
                        None => Ok((x, grid)),
                    }
                })?;
            }
            let x = self.norm(op, x, &self.final_norm, grid.channels)?;
            let pooled = op.onnx(
                "ReduceMean",
                &[(&x).into(), Input::Ints(&[1, 2])],
                &[("keepdims", Attribute::Int(0))],
            )?;
            let classifier = self.linear(&self.classifier, grid.channels, None)?;
            Ok((classifier.forward(op, pooled)?, classifier.output_width()))
        })?;
        graph.output("logits", &logits)?;
        Ok((graph.finish()?, labels))
    }
}
