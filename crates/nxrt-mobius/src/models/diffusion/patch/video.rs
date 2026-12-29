//! Volumetric patch projection with full or frame-group causal attention.
use super::super::{StreamAttention, TimeEmbedding, attend};
use super::*;
use crate::nn::RmsNorm;
pub mod animation;
mod dual;
pub use dual::{DualTime, History};

pub struct ImageCondition {
    pub width: usize,
    pub text_tokens: usize,
    pub paired_positions: Option<(usize, Parameter)>,
    pub input_norm: LayerNorm,
    pub projection: Mlp,
    pub output_norm: LayerNorm,
}
pub struct ImageMemory {
    pub key: Linear,
    pub value: Linear,
    pub norm: RmsNorm,
}

pub struct VideoBlock {
    pub image: Option<ImageMemory>,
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
    pub temporal_stride: usize,
    pub image: Option<ImageCondition>,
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
    ends: impl Iterator<Item = i64>,
    padding: i64,
) -> Result<Value> {
    let mut outputs = Vec::new();
    let mut start = 0;
    for end in ends {
        if start == 0 && end == tokens && padding == 0 {
            return attend(op, &q, &k, &v, heads, heads, None);
        }
        let query = rows(op, &q, start, end)?;
        let (keys, values) = if end == tokens {
            if padding > 0 {
                let mut pad = |x: &Value| {
                    op.onnx(
                        "Pad",
                        &[
                            x.into(),
                            Input::Ints(&[0, padding]),
                            Input::F32(0.),
                            Input::Ints(&[1]),
                        ],
                        &[],
                    )
                };
                (pad(&k)?, pad(&v)?)
            } else {
                (k.clone(), v.clone())
            }
        } else {
            (rows(op, &k, 0, end)?, rows(op, &v, 0, end)?)
        };
        start = end;
        outputs.push(attend(op, &query, &keys, &values, heads, heads, None)?);
    }
    let inputs = outputs.iter().map(Input::from).collect::<Vec<_>>();
    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])
}

impl VideoTransformer {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        self.build_inner(limits, None, None)
    }
    pub fn build_dual(&self, limits: Limits, dual: &DualTime) -> Result<Graph> {
        if self.patch[0] != 1
            || self.patch[1] != self.patch[2]
            || self.frame_group.is_some()
            || self.control.is_some()
        {
            return Err(invalid(
                "dual time requires per-frame square patches without control blocks",
            ));
        }
        self.build_inner(limits, Some(dual), None)
    }
    pub fn build_animation(
        &self,
        limits: Limits,
        animation: &animation::Animation,
    ) -> Result<Graph> {
        self.build_inner(limits, None, Some(animation))
    }
    fn build_inner(
        &self,
        limits: Limits,
        dual: Option<&DualTime>,
        animation: Option<&animation::Animation>,
    ) -> Result<Graph> {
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
        let schedule = dual.map(|m| m.schedule(grid)).transpose()?;
        let compressed = schedule.as_ref().map_or(0, |s| s.compressed);
        let output_frames = schedule
            .as_ref()
            .map_or(self.extent[0], |s| s.output_frames);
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
        let s = if let Some(image) = self.image.as_ref().filter(|_| dual.is_none()) {
            image.text_tokens.into()
        } else {
            g.symbol("tokens")?
        };
        let image = if let Some(image) = &self.image {
            let (batch, tokens) = if let Some((len, _)) = &image.paired_positions {
                if *len == 0 || !len.is_multiple_of(2) {
                    return Err(invalid("paired images need an even position count"));
                }
                (b.checked_mul(2).ok_or_else(bad)?, (*len / 2).into())
            } else {
                (b, g.symbol("image_tokens")?)
            };
            let states = g.input(
                "encoder_hidden_states_image",
                F,
                vec![batch.into(), tokens, image.width.into()],
            )?;
            Some((image, states))
        } else {
            None
        };
        let [frames, height, width] = self.extent;
        let mut shape = vec![
            b.into(),
            self.channels.into(),
            frames.into(),
            height.into(),
            width.into(),
        ];
        if dual.is_some() {
            shape.swap(1, 2);
        }
        let x = g.input("sample", F, shape)?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), s, self.text_width.into()],
        )?;
        let tshape = if dual.is_some() {
            vec![b.into(), frames.into()]
        } else {
            vec![b.into()]
        };
        let t = g.input("timestep", F, tshape.clone())?;
        let delta = dual
            .map(|m| g.input("r_timestep", F, tshape).map(|r| (m, r)))
            .transpose()?;
        let animation = animation.map(|a| a.inputs(&mut g, self)).transpose()?;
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
            if compressed > 0 {
                rotary::Coordinates::CompressedPrefix(compressed)
            } else {
                rotary::Coordinates::StridedTime(self.temporal_stride)
            },
            self.heads,
            d / self.heads,
        )?;
        let mut x = if dual.is_some() {
            op.transpose(&x, &[0, 2, 1, 3, 4])?
        } else {
            x
        };
        let prefix = if let Some(proj) = dual
            .and_then(|m| m.history.as_ref())
            .and_then(|h| h.projection.as_ref())
        {
            let [past, current] = op
                .onnx_multi(
                    "Split",
                    2,
                    &[
                        (&x).into(),
                        Input::Ints(&[compressed as i64, (frames - compressed) as i64]),
                    ],
                    &[("axis", Attribute::Int(2))],
                )?
                .try_into()
                .map_err(|_| bad())?;
            x = current;
            Some(project(
                op,
                past,
                [&proj[0], &proj[1]],
                [1, 2 * self.patch[1], 2 * self.patch[2]],
            )?)
        } else {
            None
        };
        let mut x = project(
            op,
            x,
            [&self.projection[0], &self.projection[1]],
            self.patch,
        )?;
        let face = if let Some((a, pose, pixels)) = animation {
            let offset = project(op, pose, [&a.pose[0], &a.pose[1]], self.patch)?;
            let offset = animation::prepend(op, &offset, 1, (h * w) as i64)?;
            x = op.add(&x, &offset)?;
            Some((a, a.encode(op, pixels, self)?))
        } else {
            None
        };
        if let Some(past) = prefix {
            x = op.onnx(
                "Concat",
                &[(&past).into(), (&x).into()],
                &[("axis", Attribute::Int(1))],
            )?;
        }
        let mut control = if let Some((c, z, scales)) = inputs {
            let mut z = project(op, z, [&c.projection[0], &c.projection[1]], self.patch)?;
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
        let mut text = self.text.forward(op, text)?;
        let mut image = if let Some((image, mut states)) = image {
            if let Some((len, param)) = &image.paired_positions {
                let pos = read_parameter(op, param, F)?;
                states = op.reshape_to(&states, &[b as i64, *len as i64, image.width as i64])?;
                states = op.add(&states, &pos)?;
            }
            let y = image.input_norm.forward(op, states)?;
            let y = image.projection.forward(op, y)?;
            Some(image.output_norm.forward(op, y)?)
        } else {
            None
        };
        let (time, params) = if let Some((m, r)) = delta {
            if let Some(states) = image.take() {
                text = op.onnx(
                    "Concat",
                    &[(&states).into(), (&text).into()],
                    &[("axis", Attribute::Int(1))],
                )?;
            }
            m.condition(op, self, t, r, compressed)?
        } else {
            let time = self.time.forward(op, t)?;
            let active = Activation::Silu.forward(op, time.clone())?;
            let params = self.modulation.forward(op, active)?;
            let params = op.reshape_to(&params, &[0, 6, d as i64])?;
            (unsqueeze(op, &time, &[1])?, params)
        };
        // Broadcast per-frame modulation over spatial rows. Keep the shared
        // single-timestep path and attention projections in their original layout.
        let span = if schedule.is_none() {
            1
        } else if compressed == 0 {
            h * w
        } else {
            h * w / 4
        };
        let grouped = [0, -1, span as i64, d as i64];
        let flat = [0, -1, d as i64];
        // Affine modulation and its gated residual read the same grouped view.
        let group_view = |op: &mut OpBuilder<'_>, x: &Value| {
            let mut key = b"video.grouped".to_vec();
            key.extend_from_slice(&grouped[2].to_le_bytes());
            key.extend_from_slice(&grouped[3].to_le_bytes());
            op.memo_value(x, key, |op| op.reshape_to(x, &grouped))
        };
        let modulate = |op: &mut OpBuilder<'_>, x: &Value, shift: &Value, scale: &Value| {
            if span == 1 {
                return affine(op, x, shift, scale, self.epsilon);
            }
            let x = group_view(op, x)?;
            let shift = unsqueeze(op, shift, &[2])?;
            let scale = unsqueeze(op, scale, &[2])?;
            let y = affine(op, &x, &shift, &scale, self.epsilon)?;
            op.reshape_to(&y, &flat)
        };
        let gated = |op: &mut OpBuilder<'_>, x: &Value, gate: &Value, y: Value| {
            if span == 1 {
                return residual(op, x, gate, y);
            }
            let x = group_view(op, x)?;
            let y = op.reshape_to(&y, &grouped)?;
            let gate = unsqueeze(op, gate, &[2])?;
            let y = residual(op, &x, &gate, y)?;
            op.reshape_to(&y, &flat)
        };
        let apply = |op: &mut OpBuilder<'_>, block: &VideoBlock, mut x: Value| -> Result<Value> {
            let [shift, scale, gate, ff_shift, ff_scale, ff_gate] =
                table(op, &block.table, &params, d, false)?;
            let y = modulate(op, &x, &shift, &scale)?;
            let [q, k, v] = block.attention.project(op, y.clone(), y)?;
            let q = rope.apply(op, q)?;
            let k = rope.apply(op, k)?;
            let y = if let Some(s) = &schedule {
                prefix_attention(
                    op,
                    [q, k, v],
                    self.heads,
                    *s.ends.last().ok_or_else(bad)?,
                    s.ends.iter().copied(),
                    s.padding,
                )?
            } else {
                let tokens = (f * h * w) as i64;
                let step = group * h * w;
                prefix_attention(
                    op,
                    [q, k, v],
                    self.heads,
                    tokens,
                    (step as i64..=tokens).step_by(step),
                    0,
                )?
            };
            let y = block.attention.projection.output.forward(op, y)?;
            x = gated(op, &x, &gate, y)?;
            x = block.condition(op, x, &text, image.as_ref(), self.heads)?;
            let y = modulate(op, &x, &ff_shift, &ff_scale)?;
            let y = block.ff.forward(op, y)?;
            gated(op, &x, &ff_gate, y)
        };
        // Only retain the current control state. Each stage consumes the previous
        // control state, never the updated backbone or the previous scaled hint.
        for (i, block) in self.blocks.iter().enumerate() {
            x = apply(op, block, x)?;
            if let Some((a, context)) = &face
                && i.is_multiple_of(a.interval)
            {
                x = a.inject(op, self, i, x, context)?;
            }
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

        let [shift, scale] = table(op, &self.table, &time, d, false)?;
        let y = modulate(op, &x, &shift, &scale)?;
        let y = if let Some(s) = &schedule {
            let end = *s.ends.last().ok_or_else(bad)?;
            if output_frames != frames {
                rows(op, &y, end - (output_frames * h * w) as i64, end)?
            } else {
                y
            }
        } else {
            y
        };
        let y = self.output.forward(op, y)?;
        let y = restore(
            op,
            y,
            [output_frames, height, width],
            self.patch,
            self.output_channels,
        )?;
        let y = if dual.is_some() {
            op.transpose(&y, &[0, 2, 1, 3, 4])?
        } else {
            y
        };
        g.output("noise_pred", &y)?;
        g.finish()
    }
}

pub(in crate::models::diffusion) fn project<const N: usize>(
    op: &mut OpBuilder<'_>,
    x: Value,
    projection: [&Parameter; 2],
    patch: [usize; N],
) -> Result<Value> {
    let strides = patch.map(|n| n as i64);
    let weight = read_parameter(op, projection[0], F)?;
    // OIHW spatial kernels and flattened OI(T,H,W) projections use the
    // same channel-major order. Reshape the weight instead of the patches.
    let weight = match (N, projection[0].binding().logical_shape.len()) {
        (3, 2 | 4) => op.reshape_to(&weight, &[0, -1, strides[0], strides[1], strides[2]])?,
        (2, 4) | (3, 5) => weight,
        _ => {
            return Err(invalid(
                "expected flattened, spatial or volumetric patch weights",
            ));
        }
    };
    let bias = read_parameter(op, projection[1], F)?;
    let y = op.onnx(
        "Conv",
        &[(&x).into(), (&weight).into(), (&bias).into()],
        &[("strides", Attribute::Ints(strides.to_vec()))],
    )?;
    let y = op.reshape_to(&y, &[0, 0, -1])?;
    op.transpose(&y, &[0, 2, 1])
}
pub(in crate::models::diffusion) fn restore(
    op: &mut OpBuilder<'_>,
    y: Value,
    extent: [usize; 3],
    patch: [usize; 3],
    channels: usize,
) -> Result<Value> {
    let c = channels as i64;
    let [frames, height, width] = extent;
    let [pt, ph, pw] = patch.map(|n| n as i64);
    let [f, h, w] = std::array::from_fn(|i| extent[i] / patch[i]);
    let y = op.reshape_to(&y, &[0, f as i64, h as i64, w as i64, pt, ph, pw, c])?;
    let y = op.transpose(&y, &[0, 7, 1, 4, 2, 5, 3, 6])?;
    let y = op.reshape_to(&y, &[0, c, frames as i64, height as i64, width as i64])?;
    Ok(y)
}

impl VideoBlock {
    pub(in crate::models::diffusion) fn condition(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        text: &Value,
        image: Option<&Value>,
        heads: usize,
    ) -> Result<Value> {
        let query = match &self.cross_norm {
            Some(norm) => norm.forward(op, x.clone())?,
            None => x.clone(),
        };
        let [q, k, v] = self.cross.project(op, query, text.clone())?;
        let y = attend(op, &q, &k, &v, heads, heads, None)?;
        // Image and caption have separate softmax denominators, but
        // share the normalized query and final output projection.
        let y = match (&self.image, image) {
            (Some(mem), Some(states)) => {
                let k = mem.key.forward(op, states.clone())?;
                let k = mem.norm.forward(op, k)?;
                let v = mem.value.forward(op, states.clone())?;
                let extra = attend(op, &q, &k, &v, heads, heads, None)?;
                op.add(&y, &extra)?
            }
            (None, None) => y,
            _ => {
                return Err(invalid(
                    "image memory and projected states must be supplied together",
                ));
            }
        };
        let y = self.cross.projection.output.forward(op, y)?;
        op.add(&x, &y)
    }
}
