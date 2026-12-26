//! Packed axial vision transformer with separately supplied frame and window segments.
use super::{
    AxialRmsNorm, F32, GatedVisionMlp, dim, gather, invalid, linear_source,
    patch_merger::AxialPatchMerger, patch_projection::VideoPatchProjection, round_source,
    unsqueeze,
};
use crate::{
    Result,
    builder::{GraphBuilder, Limits, OpBuilder, Value},
    models::dense::{Rotary, RotaryLayout},
    nn::{Linear, split_last},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};

#[derive(Clone, Copy)]
pub enum PackedAttentionPrecision {
    Source,
    Float32,
}

pub(super) struct PackedAttention {
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dtype: DataType,
    pub group_ids: Option<Value>,
    pub precision: PackedAttentionPrecision,
}

impl PackedAttention {
    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        qkv: &Value,
        cos: &Value,
        sin: &Value,
        keep: &Value,
    ) -> Result<Value> {
        let kv_width = self.kv_heads * (self.width / self.heads);
        let parts = split_last(op, qkv, &[self.width, kv_width, kv_width])?;
        self.forward_projected(op, [&parts[0], &parts[1], &parts[2]], cos, sin, keep)
    }

    pub(super) fn forward_projected(
        &self,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [&Value; 3],
        cos: &Value,
        sin: &Value,
        keep: &Value,
    ) -> Result<Value> {
        let head = self.width / self.heads;
        let (h, d, heads, kv_heads) = (
            dim(self.width)?,
            dim(head)?,
            dim(self.heads)?,
            dim(self.kv_heads)?,
        );
        let rotate = |op: &mut OpBuilder<'_>, part: &Value, heads| {
            let z = unsqueeze(op, part, &[0])?;
            let z = Rotary::apply_phases(op, &z, cos, sin, heads, d, RotaryLayout::SplitHalves)?;
            round_source(op, z, self.dtype)
        };
        let to_heads = |op: &mut OpBuilder<'_>, z: &Value, heads| {
            let z = op.reshape_to(z, &[-1, heads, d])?;
            op.transpose(&z, &[1, 0, 2])
        };
        let q = rotate(op, q, self.heads)?;
        let k = rotate(op, k, self.kv_heads)?;
        let q = to_heads(op, &q, heads)?;
        let mut k = to_heads(op, &k, kv_heads)?;
        let mut v = to_heads(op, v, kv_heads)?;
        if let Some(ids) = &self.group_ids {
            k = gather(op, &k, ids.into(), 0)?;
            v = gather(op, &v, ids.into(), 0)?;
        }
        let k = op.transpose(&k, &[0, 2, 1])?;
        let score_dtype = match self.precision {
            PackedAttentionPrecision::Source => self.dtype,
            PackedAttentionPrecision::Float32 => F32,
        };
        let score = op.matmul(&q, &k)?;
        let score = round_source(op, score, score_dtype)?;
        let scale = (head as f64).sqrt().recip() as f32;
        let score = op.onnx("Mul", &[(&score).into(), scale.into()], &[])?;
        let score = round_source(op, score, score_dtype)?;
        let score = op.onnx(
            "Where",
            &[keep.into(), (&score).into(), f32::NEG_INFINITY.into()],
            &[],
        )?;
        let prob = op.onnx(
            "Softmax",
            &[(&score).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let prob = round_source(op, prob, score_dtype)?;
        let y = op.matmul(&prob, &v)?;
        let y = round_source(op, y, self.dtype)?;
        let y = op.transpose(&y, &[1, 0, 2])?;
        op.reshape_to(&y, &[-1, h])
    }
}

pub(super) fn same_segment(op: &mut OpBuilder<'_>, ids: &Value) -> Result<Value> {
    let column = unsqueeze(op, ids, &[1])?;
    op.onnx("Equal", &[(&column).into(), ids.into()], &[])
}

pub(super) fn axial_factors(
    op: &mut OpBuilder<'_>,
    positions: &Value,
    head: usize,
    theta: f64,
) -> Result<(Value, Value)> {
    let quarter = head / 4;
    op.check_inline_budget(
        quarter
            .checked_mul(4)
            .ok_or_else(|| invalid("rotary table size overflows"))?,
    )?;
    let freq = TensorData::from_raw(
        F32,
        vec![quarter],
        (0..quarter)
            .flat_map(|i| (theta.powf(-(i as f64) / quarter as f64) as f32).to_le_bytes())
            .collect(),
    );
    let freq = op.constant(&freq)?;
    let positions = op.cast(positions, F32)?;
    let positions = unsqueeze(op, &positions, &[-1])?;
    let phase = op.mul(&positions, &freq)?;
    let phase = op.reshape_to(&phase, &[-1, dim(head / 2)?])?;
    Ok((op.unary("Cos", &phase)?, op.unary("Sin", &phase)?))
}

pub struct SegmentedAxialBlock {
    pub attention_norm: AxialRmsNorm,
    pub qkv: Linear,
    pub attention_out: Linear,
    pub ffn_norm: AxialRmsNorm,
    pub ffn: GatedVisionMlp,
    pub windowed: bool,
}

pub struct SegmentedAxialTower {
    pub stem: VideoPatchProjection,
    pub heads: usize,
    pub kv_heads: usize,
    pub theta: f64,
    pub blocks: Vec<SegmentedAxialBlock>,
    pub merger: AxialPatchMerger,
}

impl SegmentedAxialTower {
    /// Input permutation maps window-order rows to original processor rows.
    /// The pooled permutation maps original blocks back to window-order blocks.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.stem.hidden_width();
        let dtype = self.stem.dtype();
        if self.heads == 0
            || self.kv_heads == 0
            || !width.is_multiple_of(self.heads)
            || !self.heads.is_multiple_of(self.kv_heads)
            || self.blocks.is_empty()
            || !self.theta.is_finite()
            || self.theta <= 0.
            || width != self.merger.hidden
            || dtype != self.merger.dtype
        {
            return Err(invalid(
                "segmented axial tower needs compatible head, stem and merger geometry and positive theta",
            ));
        }
        let head = width / self.heads;
        if head == 0 || !head.is_multiple_of(4) {
            return Err(invalid(
                "segmented axial tower head width must be a positive multiple of four",
            ));
        }
        let (h, g) = (dim(width)?, dim(self.merger.group)?);
        let mut graph = GraphBuilder::new(limits);
        let rows = graph.symbol("packed_patches")?;
        let merged = graph.symbol("merged_patches")?;
        let pixels = graph.input(
            "pixel_values",
            F32,
            vec![rows, self.stem.patch_width().into()],
        )?;
        let perm = graph.input("patch_order", DataType::Int64, vec![rows])?;
        let positions = graph.input("position_yx", DataType::Int64, vec![rows, 2.into()])?;
        let frames = graph.input("frame_ids", DataType::Int64, vec![rows])?;
        let windows = graph.input("window_ids", DataType::Int64, vec![rows])?;
        let restore = graph.input("merged_source_order", DataType::Int64, vec![merged])?;
        let op = &mut graph.ops();
        let x = self.stem.forward(op, pixels)?;
        let x = gather(op, &x, (&perm).into(), 0)?;
        let mut x = op.cast(&x, F32)?;
        let (cos, sin) = axial_factors(op, &positions, head, self.theta)?;
        let cos = unsqueeze(op, &cos, &[0])?;
        let sin = unsqueeze(op, &sin, &[0])?;
        let frame_mask = self
            .blocks
            .iter()
            .any(|b| !b.windowed)
            .then(|| same_segment(op, &frames))
            .transpose()?;
        let window_mask = self
            .blocks
            .iter()
            .any(|b| b.windowed)
            .then(|| same_segment(op, &windows))
            .transpose()?;
        let heads = dim(self.heads)?;
        let kv_heads = dim(self.kv_heads)?;
        let group_ids = if heads == kv_heads {
            None
        } else {
            let ids = op.onnx("Range", &[0i64.into(), heads.into(), 1i64.into()], &[])?;
            Some(op.onnx("Div", &[(&ids).into(), (heads / kv_heads).into()], &[])?)
        };
        let attention = PackedAttention {
            width,
            heads: self.heads,
            kv_heads: self.kv_heads,
            dtype,
            group_ids,
            precision: PackedAttentionPrecision::Source,
        };
        for (i, b) in self.blocks.iter().enumerate() {
            let keep = if b.windowed {
                &window_mask
            } else {
                &frame_mask
            };
            let keep = keep
                .as_ref()
                .ok_or_else(|| invalid("attention block lacks its segment mask"))?;
            x = op.with_scope(format!("blocks/{i}"), |op| {
                let z = b.attention_norm.forward_source(op, x.clone(), dtype)?;
                let qkv = linear_source(op, &b.qkv, z, dtype)?;
                let y = attention.forward(op, &qkv, &cos, &sin, keep)?;
                let y = linear_source(op, &b.attention_out, y, dtype)?;
                let x = op.add(&x, &y)?;
                let x = round_source(op, x, dtype)?;
                let z = b.ffn_norm.forward_source(op, x.clone(), dtype)?;
                let y = b.ffn.forward_source(op, z, dtype)?;
                let x = op.add(&x, &y)?;
                round_source(op, x, dtype)
            })?;
        }
        let x = op.cast(&x, dtype)?;
        let grouped = op.reshape_to(&x, &[-1, g, h])?;
        let y = self.merger.forward(op, grouped)?;
        let y = gather(op, &y, (&restore).into(), 0)?;
        graph.output("last_hidden_state", &x)?;
        graph.output("pooler_output", &y)?;
        graph.finish()
    }
}
