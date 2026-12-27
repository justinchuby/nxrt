//! Positive-feature attention and gated spatial feed-forward layers.
use super::*;
use crate::{models::diffusion::StreamAttention, nn::RmsNorm};

/// Keep contractions linear in sequence length, including the denominator.
fn positive_attention(
    op: &mut OpBuilder<'_>,
    a: &StreamAttention,
    x: &Value,
    heads: usize,
    width: usize,
    rotation: Option<&VolumeRotation>,
) -> Result<Value> {
    let size = (width / heads) as i64;
    let [q, k, v] = a.project(op, x.clone(), x.clone())?;
    let q = op.onnx("Relu", &[(&q).into()], &[])?;
    let k = op.onnx("Relu", &[(&k).into()], &[])?;
    let split = |op: &mut OpBuilder<'_>, x: &Value, perm: &[i64]| -> Result<Value> {
        let y = op.reshape_to(x, &[0, 0, heads as i64, size])?;
        op.transpose(&y, perm)
    };
    let v = split(op, &v, &[0, 2, 1, 3])?;
    let (q, k, v, denominator) = if let Some(rot) = rotation {
        // Rotary phases apply only to the numerator. Sum the positive keys
        // over tokens before the dot product with the unrotated queries.
        let sum = op.onnx("ReduceSum", &[(&k).into(), Input::Ints(&[1])], &[])?;
        let sum = split(op, &sum, &[0, 2, 3, 1])?;
        let raw = split(op, &q, &[0, 2, 1, 3])?;
        let denom = op.matmul(&raw, &sum)?;
        (rot.apply(op, q)?, rot.apply(op, k)?, v, Some(denom))
    } else {
        // With no rotation, fold the denominator into an extra value channel.
        let v = op.onnx(
            "Pad",
            &[
                (&v).into(),
                Input::Ints(&[0, 0, 0, 0, 0, 0, 0, 1]),
                Input::F32(1.),
            ],
            &[],
        )?;
        (q, k, v, None)
    };
    let q = split(op, &q, &[0, 2, 1, 3])?;
    let k = split(op, &k, &[0, 2, 3, 1])?;
    let state = op.matmul(&k, &v)?;
    let y = op.matmul(&q, &state)?;
    let (num, den) = if let Some(den) = denominator {
        (y, den)
    } else {
        let parts = split_last(op, &y, &[size as usize, 1])?;
        (parts[0].clone(), parts[1].clone())
    };
    let denom = op.onnx("Add", &[(&den).into(), Input::F32(1e-15)], &[])?;
    let y = op.div(&num, &denom)?;
    let y = op.transpose(&y, &[0, 2, 1, 3])?;
    let y = op.reshape_to(&y, &[0, 0, width as i64])?;
    a.projection.output.forward(op, y)
}

pub struct GatedSpatialConv {
    pub expand: [Parameter; 2],
    pub depthwise: [Parameter; 2],
    pub point: Parameter,
    pub temporal: Option<Parameter>,
}
impl GatedSpatialConv {
    fn apply(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        [frames, h, w]: [usize; 3],
        d: usize,
    ) -> Result<Value> {
        let x = if frames > 1 {
            op.reshape_to(x, &[-1, (h * w) as i64, d as i64])?
        } else {
            x.clone()
        };
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = op.reshape_to(&x, &[0, 0, h as i64, w as i64])?;
        let conv = |op: &mut OpBuilder<'_>,
                    x: Value,
                    [k, b]: &[Parameter; 2],
                    attrs: &[(&str, Attribute)]|
         -> Result<Value> {
            let k = read_parameter(op, k, F)?;
            let b = read_parameter(op, b, F)?;
            op.onnx("Conv", &[(&x).into(), (&k).into(), (&b).into()], attrs)
        };
        let x = conv(op, x, &self.expand, &[])?;
        let x = Activation::Silu.forward(op, x)?;
        let [groups] = self.depthwise[1].binding().logical_shape.as_slice() else {
            return Err(invalid("expected a depthwise bias vector"));
        };
        if *groups == 0 || !groups.is_multiple_of(2) || *groups > i64::MAX as usize {
            return Err(invalid("invalid gated convolution channel count"));
        }
        let groups = *groups as i64;
        let x = conv(
            op,
            x,
            &self.depthwise,
            &[
                ("pads", Attribute::Ints(vec![1; 4])),
                ("group", Attribute::Int(groups)),
            ],
        )?;
        let parts = op.onnx_multi(
            "Split",
            2,
            &[(&x).into(), Input::Ints(&[groups / 2, groups / 2])],
            &[("axis", Attribute::Int(1))],
        )?;
        let gate = Activation::Silu.forward(op, parts[1].clone())?;
        let x = op.mul(&parts[0], &gate)?;
        let k = read_parameter(op, &self.point, F)?;
        let x = op.onnx("Conv", &[(&x).into(), (&k).into()], &[])?;
        if let Some(kernel) = &self.temporal {
            let k = read_parameter(op, kernel, F)?;
            let x = op.reshape_to(&x, &[-1, frames as i64, d as i64, (h * w) as i64])?;
            let x = op.transpose(&x, &[0, 2, 1, 3])?;
            let z = op.onnx(
                "Conv",
                &[(&x).into(), (&k).into()],
                &[("pads", Attribute::Ints(vec![1, 0, 1, 0]))],
            )?;
            let x = op.add(&x, &z)?;
            let x = op.transpose(&x, &[0, 2, 3, 1])?;
            return op.reshape_to(&x, &[0, -1, d as i64]);
        }
        let x = op.reshape_to(&x, &[0, d as i64, -1])?;
        op.transpose(&x, &[0, 2, 1])
    }
}

pub struct LinearPatchLayer {
    pub attention: StreamAttention,
    pub table: Parameter,
    pub cross: StreamAttention,
    pub ff: GatedSpatialConv,
}
pub struct VideoAxis {
    pub frames: usize,
    pub patch: usize,
    pub patch_timesteps: bool,
}

pub struct LinearPatchTransformer {
    pub video: Option<VideoAxis>,
    pub grid: PatchGrid,
    pub heads: usize,
    pub cross_heads: usize,
    pub epsilon: f32,
    pub tokens: usize,
    pub channels: usize,
    pub caption: Mlp,
    pub norm: RmsNorm,
    pub time: Mlp,
    pub guidance: Option<Mlp>,
    pub modulation: Linear,
    pub layers: Vec<LinearPatchLayer>,
    pub output_table: Parameter,
    pub output: Linear,
}
impl LinearPatchTransformer {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let grid = &self.grid;
        let b = grid.batch;
        let d = grid.width;
        let [h, w] = grid.extent;
        let p = grid.patch;
        let bad = || invalid("invalid linear patch geometry");
        let (frames, pt) = self.video.as_ref().map_or((1, 1), |v| (v.frames, v.patch));
        let area = p
            .checked_mul(p)
            .and_then(|n| n.checked_mul(pt))
            .ok_or_else(bad)?;
        if frames == 0
            || pt == 0
            || !frames.is_multiple_of(pt)
            || self
                .layers
                .iter()
                .any(|l| l.ff.temporal.is_some() != self.video.is_some())
            || (self.video.is_some() && !matches!(grid.positions, PatchPositions::None))
        {
            return Err(bad());
        }
        if [
            b,
            d,
            h,
            w,
            p,
            grid.channels,
            self.tokens,
            self.channels,
            self.heads,
            self.cross_heads,
            self.layers.len(),
            self.output.output_width(),
        ]
        .contains(&0)
            || !d.is_multiple_of(self.heads)
            || !d.is_multiple_of(self.cross_heads)
            || !h.is_multiple_of(p)
            || !w.is_multiple_of(p)
            || !self.output.output_width().is_multiple_of(area)
            || !matches!(grid.positions, PatchPositions::None)
                && !matches!(grid.positions,PatchPositions::Spatial{interpolation} if h==w && d.is_multiple_of(4) && interpolation.is_finite() && interpolation>0.)
        {
            return Err(bad());
        }
        let out = self.output.output_width() / area;
        for dims in [
            [b, frames, h, w, grid.channels.max(out).max(d)],
            [b, self.tokens, self.channels.max(d), 1, 1],
        ] {
            dims.into_iter()
                .try_fold(4usize, usize::checked_mul)
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(bad)?;
        }
        let mut g = GraphBuilder::new(limits);
        let mut shape = vec![b.into(), grid.channels.into(), h.into(), w.into()];
        if self.video.is_some() {
            shape.insert(2, frames.into());
        }
        let x = g.input("sample", F, shape)?;
        let per_patch = self.video.as_ref().is_some_and(|v| v.patch_timesteps);
        let patches = (frames / pt) * (h / p) * (w / p);
        let time_shape = if per_patch {
            vec![b.into(), patches.into()]
        } else {
            vec![b.into()]
        };
        let time = g.input("timestep", F, time_shape.clone())?;
        let guidance = self
            .guidance
            .as_ref()
            .map(|m| -> Result<_> { Ok((m, g.input("guidance", F, time_shape)?)) })
            .transpose()?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), self.tokens.into(), self.channels.into()],
        )?;
        let mask = g.input(
            "encoder_attention_mask",
            F,
            vec![b.into(), self.tokens.into()],
        )?;
        let op = &mut g.ops();
        let mask = caption_bias(op, &mask)?;
        let extent = [frames / pt, h / p, w / p];
        let (mut x, rotation) = if self.video.is_some() {
            let x = video::project(op, x, [&grid.kernel, &grid.bias], [pt, p, p])?;
            let rot = VolumeRotation::new(
                op,
                b,
                extent,
                rotary::Coordinates::StridedTime(1),
                self.heads,
                d / self.heads,
            )?;
            (x, Some(rot))
        } else {
            (grid.embed(op, x)?, None)
        };
        let features = TimeFeatures {
            width: 256,
            frequency_shift: 0.,
            max_period: 10000.,
            cosine_first: true,
        };
        let encode = |op: &mut OpBuilder<'_>, input: Value| -> Result<Value> {
            let input = if per_patch {
                op.reshape_to(&input, &[-1])?
            } else {
                input
            };
            features.forward(op, input)
        };
        let t = encode(op, time)?;
        let mut emb = self.time.forward(op, t)?;
        if let Some((m, input)) = guidance {
            let f = encode(op, input)?;
            let y = m.forward(op, f)?;
            emb = op.add(&emb, &y)?;
        }
        let rows = if per_patch {
            op.reshape_to(&emb, &[b as i64, -1, 1, d as i64])?
        } else {
            unsqueeze(op, &emb, &[1])?
        };
        let [shift, scale] = table(op, &self.output_table, &rows, d, false)?;
        let emb = Activation::Silu.forward(op, emb)?;
        let params = self.modulation.forward(op, emb)?;
        let params = if per_patch {
            op.reshape_to(&params, &[b as i64, -1, 6, d as i64])?
        } else {
            op.reshape_to(&params, &[0, 6, d as i64])?
        };
        let text = self.caption.forward(op, text)?;
        let text = self.norm.forward(op, text)?;
        for layer in &self.layers {
            let [s, a, g, fs, fa, fg] = table(op, &layer.table, &params, d, false)?;
            let y = affine(op, &x, &s, &a, self.epsilon)?;
            let y = positive_attention(op, &layer.attention, &y, self.heads, d, rotation.as_ref())?;
            x = residual(op, &x, &g, y)?;
            let qkv = layer.cross.project(op, x.clone(), text.clone())?;
            let y = layer.cross.projection.attend_projected(
                op,
                qkv,
                self.cross_heads as i64,
                Some(&mask),
            )?;
            x = op.add(&x, &y)?;
            let y = affine(op, &x, &fs, &fa, self.epsilon)?;
            let y = layer.ff.apply(op, &y, extent, d)?;
            x = residual(op, &x, &fg, y)?;
        }
        let y = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, y)?;
        let y = if self.video.is_some() {
            video::restore(op, y, [frames, h, w], [pt, p, p], out)?
        } else {
            grid.restore(op, y, out)?
        };
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
