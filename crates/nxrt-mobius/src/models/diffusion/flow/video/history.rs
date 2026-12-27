//! Multi-resolution history with edge replication for partial patches.
use super::*;

pub struct PackedHistory {
    pub image: [Linear; 2],
    pub image_tokens: usize,
    /// Current, clean, 2x, 4x frame positions, in input order.
    pub indices: [Vec<i64>; 4],
    pub kernels: [[Parameter; 2]; 3],
}

const STRIDES: [usize; 4] = [1, 1, 2, 4];
const PORTS: [&str; 3] = ["latents_clean", "latents_history_2x", "latents_history_4x"];
impl PackedHistory {
    fn tokens(&self, i: usize, h: usize, w: usize) -> Option<usize> {
        let stride = STRIDES[i];
        self.indices[i]
            .len()
            .div_ceil(stride)
            .checked_mul(h.div_ceil(stride))?
            .checked_mul(w.div_ceil(stride))
    }
    pub(super) fn count<const N: usize>(&self, model: &JointVideo<N>) -> Result<usize> {
        let JointGrid {
            rows: h,
            columns: w,
            ..
        } = model.grid;
        let bad = || invalid("invalid packed frame geometry");
        if N != 3
            || model.patch != [1, 2, 2]
            || self.indices[0].len() != model.frames
            || self.image_tokens == 0
            || self.indices.iter().any(Vec::is_empty)
        {
            return Err(bad());
        }
        (1..4)
            .try_fold(0usize, |n, i| n.checked_add(self.tokens(i, h, w)?))
            .ok_or_else(bad)
    }
    pub(super) fn inputs<const N: usize>(
        &self,
        g: &mut GraphBuilder,
        model: &JointVideo<N>,
        text: &mut Value,
    ) -> Result<Vec<Value>> {
        let JointGrid {
            batch: b,
            rows: h,
            columns: w,
            ..
        } = model.grid;
        let vision = g.input(
            "image_embeds",
            F,
            vec![
                b.into(),
                self.image_tokens.into(),
                self.image[0].input_width().into(),
            ],
        )?;
        let vision = mlp(&mut g.ops(), &self.image, vision, Activation::Silu)?;
        *text = g.ops().onnx(
            "Concat",
            &[(&vision).into(), (&*text).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let mut history = Vec::with_capacity(3);
        for i in (0..3).rev() {
            let s = STRIDES[i + 1];
            let patch = [s, s * 2, s * 2];
            let size = [self.indices[i + 1].len(), h * 2, w * 2];
            let mut x = g.input(
                PORTS[i],
                F,
                vec![
                    b.into(),
                    model.channels.into(),
                    size[0].into(),
                    size[1].into(),
                    size[2].into(),
                ],
            )?;
            let [t, y, z] =
                std::array::from_fn(|j| ((patch[j] - size[j] % patch[j]) % patch[j]) as i64);
            if [t, y, z] != [0; 3] {
                x = g.ops().onnx(
                    "Pad",
                    &[(&x).into(), Input::Ints(&[0, 0, 0, 0, 0, 0, 0, t, y, z])],
                    &[("mode", Attribute::String(b"edge".to_vec()))],
                )?;
            }
            let [weight, bias] = &self.kernels[i];
            history.push(project(&mut g.ops(), x, [weight, bias], patch)?);
        }
        Ok(history)
    }
    pub(super) fn attention<const N: usize>(
        &self,
        op: &mut OpBuilder<'_>,
        model: &JointVideo<N>,
        seq: usize,
        text: usize,
    ) -> Result<JointAttention> {
        let JointGrid {
            rows: h,
            columns: w,
            ..
        } = model.grid;
        let mut spans = Vec::new();
        let mut start = text;
        for i in (0..4).rev() {
            let n = self
                .tokens(i, h, w)
                .ok_or_else(|| invalid("history token overflow"))?;
            spans.push((start..start + n, STRIDES[i], &self.indices[i]));
            start += n;
        }
        model.grid.phase_attention(
            op,
            F,
            model.theta,
            seq,
            |token| {
                let mut points = [[0.; 4]; 3];
                for (range, s, indices) in &spans {
                    if range.contains(&token) {
                        let j = token - range.start;
                        let cols = w.div_ceil(*s);
                        let rows = h.div_ceil(*s);
                        for k in 0..*s {
                            let t = j / cols / rows * s + k;
                            points[0][k] = indices[t.min(indices.len() - 1)] as f64;
                            points[1][k] = (j / cols % rows * s + k).min(h - 1) as f64;
                            points[2][k] = (j % cols * s + k).min(w - 1) as f64;
                        }
                        return (points, *s);
                    }
                }
                (points, 1)
            },
            |(points, count), axis, freq| {
                // Each axis is separable. Average the phases along just that
                // dimension, retaining the attenuation from pooling.
                let (mut sin, mut cos) = (0., 0.);
                for x in &points[axis][..*count] {
                    let (s, c) = (x * freq).sin_cos();
                    sin += s;
                    cos += c;
                }
                (sin / *count as f64, cos / *count as f64)
            },
        )
    }
}
