//! Volumetric patch projection with full or frame-group causal attention.
use super::super::{StreamAttention, TimeEmbedding, attend};
use super::*;
use crate::models::dense::RotaryLayout;

pub struct VideoBlock {
    pub table: Parameter,
    pub attention: StreamAttention,
    pub cross_norm: Option<LayerNorm>,
    pub cross: StreamAttention,
    pub ff: Mlp,
}
/// One residual injection after a selected backbone block.
pub struct ControlStage {
    pub layer: usize,
    pub block: VideoBlock,
    pub output: Linear,
}

pub struct VideoControl {
    pub channels: usize,
    pub frames: usize,
    pub projection: [Parameter; 2],
    pub input: Linear,
    pub stages: Vec<ControlStage>,
}

pub struct VideoTransformer {
    pub control: Option<VideoControl>,
    pub batch: usize,
    pub extent: [usize; 3],
    pub patch: [usize; 3],
    pub channels: usize,
    pub output_channels: usize,
    pub text_width: usize,
    pub heads: usize,
    pub epsilon: f32,
    pub frame_group: Option<usize>,
    pub projection: [Parameter; 2],
    pub time: TimeEmbedding,
    pub modulation: Linear,
    pub text: Mlp,
    pub blocks: Vec<VideoBlock>,
    pub table: Parameter,
    pub output: Linear,
}

fn rows(op: &mut OpBuilder<'_>, v: &Value, start: i64, end: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            v.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[1]),
        ],
        &[],
    )
}

// The tokens of one frame group see the same prefix, including the entire
// current group. Share projected K/V and avoid a quadratic causal mask.
fn prefix_attention(
    op: &mut OpBuilder<'_>,
    [q, k, v]: [Value; 3],
    heads: usize,
    tokens: i64,
    group: i64,
) -> Result<Value> {
    if tokens == group {
        return attend(op, &q, &k, &v, heads, heads, None);
    }
    let mut outputs = Vec::new();
    for start in (0..tokens).step_by(group as usize) {
        let end = start + group;
        let query = rows(op, &q, start, end)?;
        let (keys, values) = if end == tokens {
            (k.clone(), v.clone())
        } else {
            (rows(op, &k, 0, end)?, rows(op, &v, 0, end)?)
        };
        outputs.push(attend(op, &query, &keys, &values, heads, heads, None)?);
    }
    let inputs = outputs.iter().map(Input::from).collect::<Vec<_>>();
    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])
}

impl VideoTransformer {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let d = self.output.input_width();
        let b = self.batch;
        let bad = || invalid("invalid video patch, frame group or attention geometry");
        if self.blocks.is_empty()
            || self.heads == 0
            || !d.is_multiple_of(self.heads)
            || self.patch.contains(&0)
            || self
                .extent
                .iter()
                .zip(self.patch)
                .any(|(n, p)| !n.is_multiple_of(p))
        {
            return Err(bad());
        }
        for c in [self.channels, self.output_channels, d]
            .into_iter()
            .chain(self.control.as_ref().map(|c| c.channels))
        {
            let size = self
                .extent
                .into_iter()
                .chain([b, c, 4])
                .try_fold(1usize, usize::checked_mul)
                .ok_or_else(bad)?;
            if size == 0 || size > i64::MAX as usize {
                return Err(bad());
            }
        }
        let grid = std::array::from_fn(|i| self.extent[i] / self.patch[i]);
        let [f, h, w] = grid;
        let group = self.frame_group.unwrap_or(f);
        if group == 0 || !f.is_multiple_of(group) {
            return Err(bad());
        }
        if let Some(c) = &self.control
            && (c.frames == 0
                || c.frames > self.extent[0]
                || !c.frames.is_multiple_of(self.patch[0])
                || c.channels == 0
                || c.stages.is_empty()
                || c.stages.iter().any(|s| s.layer >= self.blocks.len())
                || c.stages.windows(2).any(|p| p[0].layer >= p[1].layer))
        {
            return Err(invalid(
                "expected aligned video control frames and increasing in-range injection layers",
            ));
        }
        let mut g = GraphBuilder::new(limits);
        let s = g.symbol("tokens")?;
        let [frames, height, width] = self.extent;
        let x = g.input(
            "sample",
            F,
            vec![
                b.into(),
                self.channels.into(),
                frames.into(),
                height.into(),
                width.into(),
            ],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), s, self.text_width.into()],
        )?;
        let t = g.input("timestep", F, vec![b.into()])?;
        let inputs = if let Some(c) = &self.control {
            let z = g.input(
                "control_hidden_states",
                F,
                vec![
                    b.into(),
                    c.channels.into(),
                    c.frames.into(),
                    height.into(),
                    width.into(),
                ],
            )?;
            let scales = g.input(
                "control_hidden_states_scale",
                F,
                vec![c.stages.len().into()],
            )?;
            Some((c, z, scales))
        } else {
            None
        };
        let op = &mut g.ops();
        let rope = VolumeRotation::new(
            op,
            b,
            grid,
            [1.; 3],
            self.heads,
            d / self.heads,
            RotaryLayout::AdjacentPairs,
        )?;
        let [pt, ph, pw] = self.patch.map(|n| n as i64);
        let project =
            |op: &mut OpBuilder<'_>, x: Value, projection: &[Parameter; 2]| -> Result<Value> {
                let weight = read_parameter(op, &projection[0], F)?;
                let bias = read_parameter(op, &projection[1], F)?;
                let y = op.onnx(
                    "Conv",
                    &[(&x).into(), (&weight).into(), (&bias).into()],
                    &[("strides", Attribute::Ints(vec![pt, ph, pw]))],
                )?;
                let y = op.reshape_to(&y, &[0, 0, -1])?;
                op.transpose(&y, &[0, 2, 1])
            };
        let mut x = project(op, x, &self.projection)?;
        let mut control = if let Some((c, z, scales)) = inputs {
            let mut z = project(op, z, &c.projection)?;
            // Short clips are padded after the biased patch projection.
            let pad = (f - c.frames / self.patch[0]) * h * w;
            if pad > 0 {
                z = op.onnx(
                    "Pad",
                    &[
                        (&z).into(),
                        Input::Ints(&[0, pad as i64]),
                        Input::F32(0.),
                        Input::Ints(&[1]),
                    ],
                    &[],
                )?;
            }
            let z = c.input.forward(op, z)?;
            Some((
                op.add(&z, &x)?,
                scales,
                c.stages.iter().enumerate().peekable(),
            ))
        } else {
            None
        };
        let text = self.text.forward(op, text)?;
        let time = self.time.forward(op, t)?;
        let active = Activation::Silu.forward(op, time.clone())?;
        let params = self.modulation.forward(op, active)?;
        let params = op.reshape_to(&params, &[0, 6, d as i64])?;
        let apply = |op: &mut OpBuilder<'_>, block: &VideoBlock, mut x: Value| -> Result<Value> {
            let [shift, scale, gate, ff_shift, ff_scale, ff_gate] =
                table(op, &block.table, &params, d, false)?;
            let y = affine(op, &x, &shift, &scale, self.epsilon)?;
            let [q, k, v] = block.attention.project(op, y.clone(), y)?;
            let q = rope.apply(op, q)?;
            let k = rope.apply(op, k)?;
            let y = prefix_attention(
                op,
                [q, k, v],
                self.heads,
                (f * h * w) as i64,
                (group * h * w) as i64,
            )?;
            let y = block.attention.projection.output.forward(op, y)?;
            x = residual(op, &x, &gate, y)?;
            let query = match &block.cross_norm {
                Some(norm) => norm.forward(op, x.clone())?,
                None => x.clone(),
            };
            let [q, k, v] = block.cross.project(op, query, text.clone())?;
            let y = attend(op, &q, &k, &v, self.heads, self.heads, None)?;
            let y = block.cross.projection.output.forward(op, y)?;
            x = op.add(&x, &y)?;
            let y = affine(op, &x, &ff_shift, &ff_scale, self.epsilon)?;
            let y = block.ff.forward(op, y)?;
            residual(op, &x, &ff_gate, y)
        };
        // Only retain the current control state. Each stage consumes the previous
        // control state, never the updated backbone or the previous scaled hint.
        for (i, block) in self.blocks.iter().enumerate() {
            x = apply(op, block, x)?;
            if let Some((state, scales, stages)) = &mut control
                && let Some((index, stage)) = stages.next_if(|(_, stage)| stage.layer == i)
            {
                *state = apply(op, &stage.block, state.clone())?;
                let hint = stage.output.forward(op, state.clone())?;
                let scale = op.onnx(
                    "Gather",
                    &[(&*scales).into(), Input::I64(index as i64)],
                    &[],
                )?;
                x = residual(op, &x, &scale, hint)?;
            }
        }
        let time = unsqueeze(op, &time, &[1])?;
        let [shift, scale] = table(op, &self.table, &time, d, false)?;
        let y = affine(op, &x, &shift, &scale, self.epsilon)?;
        let y = self.output.forward(op, y)?;
        let c = self.output_channels as i64;
        let y = op.reshape_to(&y, &[0, f as i64, h as i64, w as i64, pt, ph, pw, c])?;
        let y = op.transpose(&y, &[0, 7, 1, 4, 2, 5, 3, 6])?;
        let y = op.reshape_to(&y, &[0, c, frames as i64, height as i64, width as i64])?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
