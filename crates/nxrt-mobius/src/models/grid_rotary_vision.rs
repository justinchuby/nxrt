//! Packed patch transformer with axial rotary embeddings and frame-local attention.
pub mod affine_frame_block;
pub mod class_frame_tower;
pub mod downsample;
pub mod frame_encoder;
pub mod frame_prelude;
pub mod hybrid;
pub mod patch_merger;
pub mod patch_positions;
pub mod patch_projection;
pub mod segmented;
pub mod tapped_frame_tower;

use super::{
    grid_rotary_positions::interpolate,
    spatial_conv::{parameter, shaped_parameter},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, read_parameter, split_last, unit_rms_norm},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::collections::BTreeMap;

const F32: DataType = DataType::Float32;

#[derive(Clone, Copy, Debug)]
pub struct GridRotaryLayout {
    pub patch_width: usize,
    pub hidden_width: usize,
    pub output_width: usize,
    pub heads: usize,
    pub spatial_merge: usize,
}

impl GridRotaryLayout {
    /// Validate the tensor shapes and values before handing them to the graph.
    /// The budget is the maximum element count in one padded attention-score tensor.
    /// Returns the number of merged feature rows.
    pub fn validate_inputs(
        &self,
        patch_shape: [usize; 2],
        grid_thw: &[[i64; 3]],
        max_attention_elements: usize,
    ) -> Result<usize> {
        let [rows, width] = patch_shape;
        if self.spatial_merge == 0
            || self.heads == 0
            || self.patch_width == 0
            || width != self.patch_width
            || rows == 0
            || rows > i32::MAX as usize
            || grid_thw.is_empty()
        {
            return Err(invalid(format!(
                "flattened_patches shape {patch_shape:?} and grid_thw must describe nonempty patches with width {} and at most {} rows",
                self.patch_width,
                i32::MAX
            )));
        }
        let mut total = 0usize;
        let mut frames = 0usize;
        let mut max_area = 0usize;
        for (index, &[t, h, w]) in grid_thw.iter().enumerate() {
            let positive = |n: i64| usize::try_from(n).ok().filter(|&n| n > 0);
            let (Some(t), Some(h), Some(w)) = (positive(t), positive(h), positive(w)) else {
                return Err(invalid(format!(
                    "grid_thw row {index} must have positive representable extents, got [{t}, {h}, {w}]"
                )));
            };
            if !h.is_multiple_of(self.spatial_merge) || !w.is_multiple_of(self.spatial_merge) {
                return Err(invalid(format!(
                    "grid_thw row {index} has {h}x{w} patches; both spatial extents must be divisible by merge size {}",
                    self.spatial_merge
                )));
            }
            let area = h
                .checked_mul(w)
                .ok_or_else(|| invalid(format!("grid_thw row {index} frame area overflows")))?;
            total = area
                .checked_mul(t)
                .and_then(|n| total.checked_add(n))
                .filter(|&n| n <= rows)
                .ok_or_else(|| {
                    invalid(format!(
                        "grid_thw through row {index} requires more than the supplied {rows} flattened patches"
                    ))
                })?;
            // Each frame has at least one patch, so frames cannot exceed total.
            frames += t;
            max_area = max_area.max(area);
        }
        if total != rows {
            return Err(invalid(format!(
                "grid_thw describes {total} patches but flattened_patches has {rows} rows"
            )));
        }
        if frames
            .checked_mul(self.heads)
            .and_then(|n| n.checked_mul(max_area))
            .and_then(|n| n.checked_mul(max_area))
            .is_none_or(|n| n > max_attention_elements)
        {
            return Err(invalid(format!(
                "padded attention for {frames} frames, {} heads and {max_area} patches per frame exceeds the {max_attention_elements}-element budget; split the vision batch or reduce its grid",
                self.heads
            )));
        }
        Ok(total / (self.spatial_merge * self.spatial_merge))
    }
}

pub struct GridRotaryNorm {
    pub weight: String,
    pub bias: String,
}

pub enum GridRotaryActivation {
    QuickGelu,
    Standard(Activation),
}

impl GridRotaryActivation {
    pub(super) fn forward_source(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        dtype: DataType,
    ) -> Result<Value> {
        let y = match self {
            Self::QuickGelu => {
                let gate = op.onnx("Mul", &[(&x).into(), 1.702f32.into()], &[])?;
                let gate = round_source(op, gate, dtype)?;
                let gate = op.unary("Sigmoid", &gate)?;
                let gate = round_source(op, gate, dtype)?;
                op.mul(&x, &gate)?
            }
            Self::Standard(activation) => activation.forward(op, x)?,
        };
        round_source(op, y, dtype)
    }
}

pub struct GridRotaryBlock {
    pub attention_norm: GridRotaryNorm,
    pub qkv: LinearWeights,
    pub attention_out: LinearWeights,
    pub mlp_norm: GridRotaryNorm,
    pub mlp_in: LinearWeights,
    pub mlp_out: LinearWeights,
}

pub struct GridRotaryMerger {
    pub norm: GridRotaryNorm,
    pub mlp_in: LinearWeights,
    pub mlp_out: LinearWeights,
}

/// Original biased patch projection and square learned position table.
pub struct GridRotaryPositioned {
    pub patch_bias: String,
    pub positions: String,
    pub side: usize,
}

pub struct GridRotaryVision {
    pub layout: GridRotaryLayout,
    /// Row-major patch projection; its binding can declare an original higher-rank storage shape.
    pub patch_weight: String,
    pub block_activation: GridRotaryActivation,
    pub norm_epsilon: f32,
    pub rotary_theta: f32,
    pub dtype: DataType,
    pub blocks: Vec<GridRotaryBlock>,
    pub merger: GridRotaryMerger,
    pub tensors: BTreeMap<String, TensorBinding>,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("packed grid vision: {message}"))
}

fn dim(n: usize) -> Result<i64> {
    i64::try_from(n)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid(format!("dimension {n} must be positive and fit Int64")))
}

fn gather(op: &mut OpBuilder<'_>, x: &Value, indices: Input<'_>, axis: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[x.into(), indices],
        &[("axis", Attribute::Int(axis))],
    )
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(axes)], &[])
}

fn reduce_all(op: &mut OpBuilder<'_>, name: &str, x: &Value) -> Result<Value> {
    op.onnx(name, &[x.into()], &[("keepdims", Attribute::Int(0))])
}

fn range(op: &mut OpBuilder<'_>, end: &Value) -> Result<Value> {
    op.onnx("Range", &[Input::I64(0), end.into(), Input::I64(1)], &[])
}

pub(super) fn round_source(op: &mut OpBuilder<'_>, x: Value, dtype: DataType) -> Result<Value> {
    if dtype == F32 {
        return Ok(x);
    }
    let rounded = op.cast(&x, dtype)?;
    op.cast(&rounded, F32)
}

fn linear_source(
    op: &mut OpBuilder<'_>,
    layer: &Linear,
    x: Value,
    dtype: DataType,
) -> Result<Value> {
    let x = layer.forward(op, x)?;
    round_source(op, x, dtype)
}

/// RMS normalization that casts the normalized rows before applying the scale.
pub struct AxialRmsNorm {
    pub weight: Parameter,
    pub epsilon: f32,
}

impl AxialRmsNorm {
    fn forward_source(&self, op: &mut OpBuilder<'_>, x: Value, dtype: DataType) -> Result<Value> {
        let x = unit_rms_norm(op, &x, self.epsilon)?;
        let x = round_source(op, x, dtype)?;
        let scale = read_parameter(op, &self.weight, F32)?;
        let x = op.mul(&x, &scale)?;
        round_source(op, x, dtype)
    }
}

pub struct GatedVisionMlp {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    pub activation: Activation,
    pub clamp: Option<f32>,
}

impl GatedVisionMlp {
    fn forward_source(&self, op: &mut OpBuilder<'_>, x: Value, dtype: DataType) -> Result<Value> {
        let gate = linear_source(op, &self.gate, x.clone(), dtype)?;
        let up = linear_source(op, &self.up, x, dtype)?;
        let (gate, up) = if let Some(limit) = self.clamp {
            if !limit.is_finite() || limit <= 0. {
                return Err(invalid(format!(
                    "gated vision clamp {limit} must be finite and positive"
                )));
            }
            let gate = op.onnx(
                "Clip",
                &[(&gate).into(), Input::Missing, Input::F32(limit)],
                &[],
            )?;
            let up = op.onnx(
                "Clip",
                &[(&up).into(), Input::F32(-limit), Input::F32(limit)],
                &[],
            )?;
            (round_source(op, gate, dtype)?, round_source(op, up, dtype)?)
        } else {
            (gate, up)
        };
        let gate = self.activation.forward(op, gate)?;
        let gate = round_source(op, gate, dtype)?;
        let product = op.mul(&gate, &up)?;
        let product = round_source(op, product, dtype)?;
        linear_source(op, &self.down, product, dtype)
    }
}

struct FrameGeometry {
    padded_indices: Value,
    compact_indices: Value,
    keep_keys: Value,
    keep_values: Value,
    cos: Value,
    sin: Value,
    positions: Option<PositionCoordinates>,
}

struct PositionCoordinates {
    row: Value,
    col: Value,
    height: Value,
    width: Value,
}

impl FrameGeometry {
    fn new(
        op: &mut OpBuilder<'_>,
        grid: &Value,
        merge: i64,
        head: i64,
        theta: f32,
        learned: bool,
    ) -> Result<Self> {
        let t = gather(op, grid, Input::I64(0), 1)?;
        let h = gather(op, grid, Input::I64(1), 1)?;
        let w = gather(op, grid, Input::I64(2), 1)?;
        let area = op.mul(&h, &w)?;
        let volume = op.mul(&t, &area)?;
        let frame_end = op.onnx("CumSum", &[(&t).into(), Input::I64(0)], &[])?;
        let patch_end = op.onnx("CumSum", &[(&volume).into(), Input::I64(0)], &[])?;
        let media_frame_start = op.sub(&frame_end, &t)?;
        let media_patch_start = op.sub(&patch_end, &volume)?;
        let frame_count = reduce_all(op, "ReduceSum", &t)?;
        let frames = range(op, &frame_count)?;
        let frame_column = unsqueeze(op, &frames, &[1])?;
        // Counting completed media yields the media row for each packed frame.
        let prior_media = op.onnx(
            "GreaterOrEqual",
            &[(&frame_column).into(), (&frame_end).into()],
            &[],
        )?;
        let prior_media = op.cast(&prior_media, DataType::Int64)?;
        let media = op.onnx(
            "ReduceSum",
            &[(&prior_media).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let frame_area = gather(op, &area, (&media).into(), 0)?;
        let frame_width = gather(op, &w, (&media).into(), 0)?;
        let first_frame = gather(op, &media_frame_start, (&media).into(), 0)?;
        let first_patch = gather(op, &media_patch_start, (&media).into(), 0)?;
        let local_frame = op.sub(&frames, &first_frame)?;
        let frame_offset = op.mul(&local_frame, &frame_area)?;
        let frame_start = op.add(&first_patch, &frame_offset)?;
        let frame_start = unsqueeze(op, &frame_start, &[1])?;
        let longest = reduce_all(op, "ReduceMax", &area)?;
        let patch = range(op, &longest)?;
        let frame_area = unsqueeze(op, &frame_area, &[1])?;
        let valid = op.onnx("Less", &[(&patch).into(), (&frame_area).into()], &[])?;
        let packed = op.add(&frame_start, &patch)?;
        let padded_indices = op.onnx(
            "Where",
            &[(&valid).into(), (&packed).into(), (&frame_start).into()],
            &[],
        )?;
        let flat_valid = op.reshape_to(&valid, &[-1])?;
        let nonzero = op.unary("NonZero", &flat_valid)?;
        let compact_indices = op.onnx("Squeeze", &[(&nonzero).into(), Input::Ints(&[0])], &[])?;
        let keep_keys = unsqueeze(op, &valid, &[1, 2])?;
        let keep_values = unsqueeze(op, &valid, &[1, 3])?;

        // Input rows are block-major: block row, block column, then row/column within each block.
        let merge_area = merge * merge;
        let block = op.onnx("Div", &[(&patch).into(), merge_area.into()], &[])?;
        let within = op.onnx("Mod", &[(&patch).into(), merge_area.into()], &[])?;
        let inner_h = op.onnx("Div", &[(&within).into(), merge.into()], &[])?;
        let inner_w = op.onnx("Mod", &[(&within).into(), merge.into()], &[])?;
        let blocks_w = op.onnx("Div", &[(&frame_width).into(), merge.into()], &[])?;
        let blocks_w = unsqueeze(op, &blocks_w, &[1])?;
        let block_h = op.div(&block, &blocks_w)?;
        let block_w = op.onnx("Mod", &[(&block).into(), (&blocks_w).into()], &[])?;
        let block_h = op.onnx("Mul", &[(&block_h).into(), merge.into()], &[])?;
        let block_w = op.onnx("Mul", &[(&block_w).into(), merge.into()], &[])?;
        let pos_h = op.add(&block_h, &inner_h)?;
        let pos_w = op.add(&block_w, &inner_w)?;

        let quarter = head / 4;
        let bytes = usize::try_from(quarter)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("axial rotary frequencies exceed the inline byte budget"))?;
        op.check_inline_budget(bytes)?;
        let inv_freq = TensorData::from_raw(
            F32,
            vec![quarter as usize],
            (0..quarter)
                .flat_map(|i| (1.0 / theta.powf(i as f32 / quarter as f32)).to_le_bytes())
                .collect(),
        );
        let inv_freq = op.constant(&inv_freq)?;
        let mut angles = |position: &Value| {
            let position = op.cast(position, F32)?;
            let position = unsqueeze(op, &position, &[2])?;
            op.mul(&position, &inv_freq)
        };
        let h_phase = angles(&pos_h)?;
        let w_phase = angles(&pos_w)?;
        let frequencies = op.onnx(
            "Concat",
            &[
                (&h_phase).into(),
                (&w_phase).into(),
                (&h_phase).into(),
                (&w_phase).into(),
            ],
            &[("axis", Attribute::Int(-1))],
        )?;
        let frequencies = unsqueeze(op, &frequencies, &[1])?;
        let cos = op.unary("Cos", &frequencies)?;
        let sin = op.unary("Sin", &frequencies)?;
        let positions = if learned {
            let frame_height = gather(op, &h, (&media).into(), 0)?;
            Some(PositionCoordinates {
                row: pos_h,
                col: pos_w,
                height: unsqueeze(op, &frame_height, &[1])?,
                width: unsqueeze(op, &frame_width, &[1])?,
            })
        } else {
            None
        };
        Ok(Self {
            padded_indices,
            compact_indices,
            keep_keys,
            keep_values,
            cos,
            sin,
            positions,
        })
    }

    fn rotate(&self, op: &mut OpBuilder<'_>, x: &Value, head: i64) -> Result<Value> {
        let halves = split_last(op, x, &[(head / 2) as usize; 2])?;
        let neg = op.unary("Neg", &halves[1])?;
        let rotated = op.onnx(
            "Concat",
            &[(&neg).into(), (&halves[0]).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let direct = op.mul(x, &self.cos)?;
        let cross = op.mul(&rotated, &self.sin)?;
        op.add(&direct, &cross)
    }

    fn split_qkv(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        heads: i64,
        head: i64,
    ) -> Result<[Value; 3]> {
        let packed = gather(op, x, (&self.padded_indices).into(), 0)?;
        let qkv = op.reshape_to(&packed, &[0, 0, 3, heads, head])?;
        let mut field = |i: i64| {
            let x = gather(op, &qkv, i.into(), 2)?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        Ok([field(0)?, field(1)?, field(2)?])
    }

    fn attend(
        &self,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [Value; 3],
        head: i64,
        hidden: i64,
        dtype: DataType,
    ) -> Result<Value> {
        let q = self.rotate(op, &q, head)?;
        let q = round_source(op, q, dtype)?;
        let k = self.rotate(op, &k, head)?;
        let k = round_source(op, k, dtype)?;
        let k = op.transpose(&k, &[0, 1, 3, 2])?;
        let score = op.matmul(&q, &k)?;
        let score = round_source(op, score, dtype)?;
        let scale = (head as f64).sqrt().recip() as f32;
        let score = op.onnx("Mul", &[(&score).into(), scale.into()], &[])?;
        let score = round_source(op, score, dtype)?;
        let score = op.onnx(
            "Where",
            &[
                (&self.keep_keys).into(),
                (&score).into(),
                f32::NEG_INFINITY.into(),
            ],
            &[],
        )?;
        let probability = op.onnx(
            "Softmax",
            &[(&score).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let probability = round_source(op, probability, dtype)?;
        let v = op.onnx(
            "Where",
            &[(&self.keep_values).into(), (&v).into(), 0.0f32.into()],
            &[],
        )?;
        let y = op.matmul(&probability, &v)?;
        let y = round_source(op, y, dtype)?;
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        let y = op.reshape_to(&y, &[-1, hidden])?;
        gather(op, &y, (&self.compact_indices).into(), 0)
    }
}

impl GridRotaryVision {
    /// Implement the original floating storage/output boundaries while accumulating in Float32.
    fn round(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        round_source(op, x, self.dtype)
    }

    fn norm(&self, op: &mut OpBuilder<'_>, x: Value, norm: &GridRotaryNorm) -> Result<Value> {
        let dims = [self.layout.hidden_width];
        let norm = LayerNorm::new(
            shaped_parameter(&self.tensors, &norm.weight, &dims)?,
            Some(shaped_parameter(&self.tensors, &norm.bias, &dims)?),
            self.norm_epsilon,
            F32,
        )?;
        let x = norm.forward(op, x)?;
        self.round(op, x)
    }

    fn linear(&self, op: &mut OpBuilder<'_>, x: Value, weights: &LinearWeights) -> Result<Value> {
        if weights.scale.is_some() {
            return Err(invalid(format!(
                "{:?} has an unsupported projection scale; provide the original affine projection",
                weights.weight
            )));
        }
        let linear = Linear::new(
            parameter(&self.tensors, &weights.weight)?,
            weights
                .bias
                .as_deref()
                .map(|name| parameter(&self.tensors, name))
                .transpose()?,
            F32,
        )?;
        let x = linear.forward(op, x)?;
        self.round(op, x)
    }

    fn attention(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        block: &GridRotaryBlock,
        geometry: &FrameGeometry,
        head: i64,
    ) -> Result<Value> {
        let qkv = self.linear(op, x, &block.qkv)?;
        let qkv = geometry.split_qkv(op, &qkv, dim(self.layout.heads)?, head)?;
        let y = geometry.attend(op, qkv, head, dim(self.layout.hidden_width)?, self.dtype)?;
        self.linear(op, y, &block.attention_out)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        self.build_with_positions(None, limits)
    }

    pub fn build_positioned(
        &self,
        positioned: &GridRotaryPositioned,
        limits: Limits,
    ) -> Result<Graph> {
        self.build_with_positions(Some(positioned), limits)
    }

    fn build_with_positions(
        &self,
        positioned: Option<&GridRotaryPositioned>,
        limits: Limits,
    ) -> Result<Graph> {
        let layout = self.layout;
        let width = dim(layout.hidden_width)?;
        let heads = dim(layout.heads)?;
        let merge = dim(layout.spatial_merge)?;
        let head = width / heads;
        if width % heads != 0
            || head == 0
            || head % 4 != 0
            || !self.rotary_theta.is_finite()
            || self.rotary_theta <= 0.0
            || !matches!(
                self.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
            || self.blocks.is_empty()
        {
            return Err(invalid(
                "requires positive axial head width divisible by four, finite positive theta, supported float dtype and nonempty blocks",
            ));
        }
        let merged_width = width
            .checked_mul(merge)
            .and_then(|n| n.checked_mul(merge))
            .ok_or_else(|| invalid("merged patch width exceeds Int64"))?;
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("grid_rotary_vision");
        let patches = graph.symbol("patches")?;
        let items = graph.symbol("media_items")?;
        let pixels = graph.input(
            "flattened_patches",
            F32,
            vec![patches, layout.patch_width.into()],
        )?;
        let grid = graph.input("grid_thw", DataType::Int64, vec![items, 3usize.into()])?;
        let (hidden, merged) = graph.ops().with_scope("visual", |op| {
            let geometry = FrameGeometry::new(
                op,
                &grid,
                merge,
                head,
                self.rotary_theta,
                positioned.is_some(),
            )?;
            let patch = LinearWeights {
                weight: self.patch_weight.clone(),
                bias: positioned.map(|p| p.patch_bias.clone()),
                scale: None,
            };
            let pixels = self.round(op, pixels)?;
            let mut x = self.linear(op, pixels, &patch)?;
            if let Some(positioned) = positioned {
                let coords = geometry
                    .positions
                    .as_ref()
                    .ok_or_else(|| invalid("learned position geometry is missing"))?;
                let rows = positioned
                    .side
                    .checked_mul(positioned.side)
                    .ok_or_else(|| {
                        invalid("learned position table row count exceeds the platform limit")
                    })?;
                let table = shaped_parameter(
                    &self.tensors,
                    &positioned.positions,
                    &[rows, layout.hidden_width],
                )?;
                let table = read_parameter(op, &table, F32)?;
                let position = interpolate(
                    op,
                    &table,
                    dim(positioned.side)?,
                    (&coords.row, &coords.height),
                    (&coords.col, &coords.width),
                )?;
                let position = op.reshape_to(&position, &[-1, width])?;
                let position = gather(op, &position, (&geometry.compact_indices).into(), 0)?;
                let position = self.round(op, position)?;
                let positioned = op.add(&x, &position)?;
                x = self.round(op, positioned)?;
            }
            for (index, block) in self.blocks.iter().enumerate() {
                x = op.with_scope(format!("blocks/{index}"), |op| {
                    let attn_input = self.norm(op, x.clone(), &block.attention_norm)?;
                    let attn = self.attention(op, attn_input, block, &geometry, head)?;
                    let x = op.add(&x, &attn)?;
                    let x = self.round(op, x)?;
                    let y = self.norm(op, x.clone(), &block.mlp_norm)?;
                    let y = self.linear(op, y, &block.mlp_in)?;
                    let y = self.block_activation.forward_source(op, y, self.dtype)?;
                    let y = self.linear(op, y, &block.mlp_out)?;
                    let x = op.add(&x, &y)?;
                    self.round(op, x)
                })?;
            }
            let merged = self.norm(op, x.clone(), &self.merger.norm)?;
            let merged = op.reshape_to(&merged, &[-1, merged_width])?;
            let merged = self.linear(op, merged, &self.merger.mlp_in)?;
            let merged = Activation::GeluErf.forward(op, merged)?;
            let merged = self.round(op, merged)?;
            let merged = self.linear(op, merged, &self.merger.mlp_out)?;
            if self.dtype == F32 {
                Ok((x, merged))
            } else {
                Ok((op.cast(&x, self.dtype)?, op.cast(&merged, self.dtype)?))
            }
        })?;
        graph.output("last_hidden_state", &hidden)?;
        graph.output("pooler_output", &merged)?;
        graph.finish()
    }
}
