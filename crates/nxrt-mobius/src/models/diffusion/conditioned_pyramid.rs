//! Time-modulated bottlenecks with learned resampling on both residual paths.
use super::{
    GroupNorm, SpatialContext, TimeEmbedding,
    attention::{raster_rows, restore_raster},
    invalid, unsqueeze,
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
    models::{
        spatial_feature_pyramid::PyramidConvolution as Conv,
        spatial_prompt_encoder::PromptAttention,
    },
    nn::{Activation, LayerNorm, Linear, ProjectionPair, read_parameter},
};
use nxrt_ir::{Attribute, DataType};
use std::collections::BTreeMap;

pub struct Modulation {
    pub channels: usize,
    pub projection: ProjectionPair,
}
pub enum Sampling {
    Up([Conv; 2]),
    Down([Conv; 2]),
}
pub struct Bottleneck {
    pub projections: Vec<(Modulation, Conv)>,
    pub shortcut: Option<Conv>,
    pub sampling: Option<Sampling>,
}
pub struct AttentionBlock {
    pub input: Modulation,
    pub attention: PromptAttention,
    pub output: Modulation,
    pub feed_forward: [Parameter; 2],
}
pub struct Stage {
    pub spatial: Option<AttentionBlock>,
    pub layers: Vec<(Bottleneck, Option<AttentionBlock>, Bottleneck)>,
}
pub struct Pyramid {
    pub groups: usize,
    pub head_width: usize,
    pub time: TimeEmbedding,
    pub encoder: Linear,
    pub norm: LayerNorm,
    pub pool: PromptAttention,
    pub input: Conv,
    pub down: Vec<Stage>,
    pub up: Vec<Stage>,
    pub final_norm: GroupNorm,
    pub output: Conv,
}

struct Condition {
    time: Value,
    text: Value,
    bias: Value,
    groups: i64,
    head_width: usize,
    // GroupNormalization requires affine vectors even when affine=false.
    identity: BTreeMap<usize, [Value; 2]>,
}
impl Condition {
    fn normalize(&mut self, op: &mut OpBuilder<'_>, m: &Modulation, x: &Value) -> Result<Value> {
        let c = m.channels;
        let [ones, zeros] = match self.identity.entry(c) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                let mut vector =
                    |n| op.onnx("Expand", &[Input::F32(n), Input::Ints(&[c as i64])], &[]);
                e.insert([vector(1.)?, vector(0.)?])
            }
        };
        let y = op.onnx(
            "GroupNormalization",
            &[x.into(), (&*ones).into(), (&*zeros).into()],
            &[
                ("num_groups", Attribute::Int(self.groups)),
                ("epsilon", Attribute::Float(1e-5)),
            ],
        )?;
        let (scale, shift) = m.projection.forward(op, self.time.clone())?;
        let scale = op.onnx("Add", &[(&scale).into(), Input::F32(1.)], &[])?;
        let scale = unsqueeze(op, &scale, &[2, 3])?;
        let shift = unsqueeze(op, &shift, &[2, 3])?;
        let y = op.mul(&y, &scale)?;
        op.add(&y, &shift)
    }
    fn residual(&mut self, op: &mut OpBuilder<'_>, block: &Bottleneck, x: Value) -> Result<Value> {
        let mut y = x.clone();
        for (j, (m, conv)) in block.projections.iter().enumerate() {
            y = self.normalize(op, m, &y)?;
            y = Activation::Silu.forward(op, y)?;
            if let (1, Some(Sampling::Up(pair))) = (j, &block.sampling) {
                y = pair[0].strided(op, &y, true, 0, 2)?;
            }
            y = conv.strided(op, &y, false, i64::from(j == 1 || j == 2), 1)?;
            if let (2, Some(Sampling::Down(pair))) = (j, &block.sampling) {
                y = pair[0].strided(op, &y, false, 0, 2)?;
            }
        }
        let mut skip = x;
        if let Some(Sampling::Up(pair)) = &block.sampling {
            skip = pair[1].strided(op, &skip, true, 0, 2)?;
        }
        if let Some(conv) = &block.shortcut {
            skip = conv.strided(op, &skip, false, 0, 1)?;
        }
        if let Some(Sampling::Down(pair)) = &block.sampling {
            skip = pair[1].strided(op, &skip, false, 0, 2)?;
        }
        op.add(&skip, &y)
    }
    fn attention(
        &mut self,
        op: &mut OpBuilder<'_>,
        a: &AttentionBlock,
        x: Value,
        cross: bool,
    ) -> Result<Value> {
        let c = a.input.channels;
        let y = self.normalize(op, &a.input, &x)?;
        let (q, shape) = raster_rows(op, &y, c)?;
        let (kv, mask) = if cross {
            (&self.text, Some(&self.bias))
        } else {
            (&q, None)
        };
        let y = a
            .attention
            .forward(op, [&q, kv, kv], (c / self.head_width) as i64, mask)?;
        let y = restore_raster(op, &y, &shape)?;
        let x = op.add(&x, &y)?;
        let mut y = self.normalize(op, &a.output, &x)?;
        for (j, p) in a.feed_forward.iter().enumerate() {
            if j == 1 {
                y = Activation::Silu.forward(op, y)?;
            }
            let w = read_parameter(op, p, DataType::Float32)?;
            y = op.onnx("Conv", &[(&y).into(), (&w).into()], &[])?;
        }
        op.add(&x, &y)
    }
    fn stage(
        &mut self,
        op: &mut OpBuilder<'_>,
        s: &Stage,
        mut x: Value,
        up: bool,
    ) -> Result<Value> {
        if !up && let Some(a) = &s.spatial {
            x = self.attention(op, a, x, false)?;
        }
        for (before, cross, after) in &s.layers {
            x = self.residual(op, before, x)?;
            if let Some(a) = cross {
                x = self.attention(op, a, x, true)?;
            }
            x = self.residual(op, after, x)?;
        }
        if up && let Some(a) = &s.spatial {
            x = self.attention(op, a, x, false)?;
        }
        Ok(x)
    }
}
impl Pyramid {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        [sample, timestep, text, bias]: [Value; 4],
    ) -> Result<Value> {
        if self.down.is_empty()
            || self.down.len() != self.up.len()
            || self.head_width == 0
            || self.groups == 0
        {
            return Err(invalid("invalid conditioned pyramid geometry"));
        }
        let time = self.time.forward(op, timestep)?;
        let text = self.encoder.forward(op, text)?;
        let text = self.norm.forward(op, text)?;
        // The query averages all rows. Only keys receive the padding mask.
        let mean = op.onnx(
            "ReduceMean",
            &[(&text).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let width = self.pool.query.output_width();
        let pool = self.pool.forward(
            op,
            [&mean, &text, &text],
            (width / self.head_width) as i64,
            Some(&bias),
        )?;
        let pool = op.reshape_to(&pool, &[-1, width as i64])?;
        let time = op.add(&time, &pool)?;
        let mut cond = Condition {
            time: Activation::Silu.forward(op, time)?,
            text,
            bias,
            groups: self.groups as i64,
            head_width: self.head_width,
            identity: BTreeMap::new(),
        };
        let mut y = self.input.strided(op, &sample, false, 1, 1)?;
        let mut skips = Vec::new();
        for (j, s) in self.down.iter().enumerate() {
            y = cond.stage(op, s, y, false)?;
            if j + 1 < self.down.len() {
                skips.push(y.clone());
            }
        }
        for (j, s) in self.up.iter().enumerate() {
            if j > 0 {
                let skip = skips.pop().ok_or_else(|| invalid("missing pyramid skip"))?;
                y = op.onnx(
                    "Concat",
                    &[(&y).into(), (&skip).into()],
                    &[("axis", Attribute::Int(1))],
                )?;
            }
            y = cond.stage(op, s, y, true)?;
        }
        let y = self
            .final_norm
            .forward(op, ctx, &y, self.time.features.width)?;
        let y = Activation::Silu.forward(op, y)?;
        self.output.strided(op, &y, false, 1, 1)
    }
}
