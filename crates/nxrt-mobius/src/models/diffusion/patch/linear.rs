//! Positive-feature attention and gated spatial feed-forward layers.
use super::*;
use crate::nn::RmsNorm;

/// Fold the denominator into one extra value channel. Both contractions
/// have linear cost in sequence length, even at high spatial resolutions.
fn positive_attention(
    op: &mut OpBuilder<'_>,
    a: &PromptAttention,
    x: &Value,
    heads: usize,
    width: usize,
) -> Result<Value> {
    let size = (width / heads) as i64;
    let mut project = |layer: &Linear, perm: &[i64]| -> Result<Value> {
        let y = layer.forward(op, x.clone())?;
        let y = op.reshape_to(&y, &[0, 0, heads as i64, size])?;
        op.transpose(&y, perm)
    };
    let q = project(&a.query, &[0, 2, 1, 3])?;
    let k = project(&a.key, &[0, 2, 3, 1])?;
    let v = project(&a.value, &[0, 2, 1, 3])?;
    let q = op.onnx("Relu", &[(&q).into()], &[])?;
    let k = op.onnx("Relu", &[(&k).into()], &[])?;
    let v = op.onnx(
        "Pad",
        &[
            (&v).into(),
            Input::Ints(&[0, 0, 0, 0, 0, 0, 0, 1]),
            Input::F32(1.),
        ],
        &[],
    )?;
    let state = op.matmul(&k, &v)?;
    let y = op.matmul(&q, &state)?;
    let parts = split_last(op, &y, &[size as usize, 1])?;
    let denom = op.onnx("Add", &[(&parts[1]).into(), Input::F32(1e-15)], &[])?;
    let y = op.div(&parts[0], &denom)?;
    let y = op.transpose(&y, &[0, 2, 1, 3])?;
    let y = op.reshape_to(&y, &[0, 0, width as i64])?;
    a.output.forward(op, y)
}

pub struct GatedSpatialConv {
    pub expand: [Parameter; 2],
    pub depthwise: [Parameter; 2],
    pub point: Parameter,
}
impl GatedSpatialConv {
    fn apply(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        [h, w]: [usize; 2],
        d: usize,
    ) -> Result<Value> {
        let x = op.transpose(x, &[0, 2, 1])?;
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
        let x = op.reshape_to(&x, &[0, d as i64, -1])?;
        op.transpose(&x, &[0, 2, 1])
    }
}

pub struct LinearPatchLayer {
    pub attention: PromptAttention,
    pub caption: CaptionBlock,
    pub ff: GatedSpatialConv,
}
pub struct LinearPatchTransformer {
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
        let area = p.checked_mul(p).ok_or_else(bad)?;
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
            [b, h, w, grid.channels.max(out).max(d)],
            [b, self.tokens, self.channels.max(d), 1],
        ] {
            dims.into_iter()
                .try_fold(4usize, usize::checked_mul)
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(bad)?;
        }
        let mut g = GraphBuilder::new(limits);
        let x = g.input(
            "sample",
            F,
            vec![b.into(), grid.channels.into(), h.into(), w.into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let guidance = self
            .guidance
            .as_ref()
            .map(|m| -> Result<_> { Ok((m, g.input("guidance", F, vec![b.into()])?)) })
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
        let mut x = grid.embed(op, x)?;
        let features = TimeFeatures {
            width: 256,
            frequency_shift: 0.,
            max_period: 10000.,
            cosine_first: true,
        };
        let t = features.forward(op, time)?;
        let mut emb = self.time.forward(op, t)?;
        if let Some((m, input)) = guidance {
            let f = features.forward(op, input)?;
            let y = m.forward(op, f)?;
            emb = op.add(&emb, &y)?;
        }
        let rows = unsqueeze(op, &emb, &[1])?;
        let [shift, scale] = table(op, &self.output_table, &rows, d, false)?;
        let emb = Activation::Silu.forward(op, emb)?;
        let params = self.modulation.forward(op, emb)?;
        let params = op.reshape_to(&params, &[0, 6, d as i64])?;
        let text = self.caption.forward(op, text)?;
        let text = self.norm.forward(op, text)?;
        for layer in &self.layers {
            let [s, a, g, fs, fa, fg] = table(op, &layer.caption.table, &params, d, false)?;
            let y = affine(op, &x, &s, &a, self.epsilon)?;
            let y = positive_attention(op, &layer.attention, &y, self.heads, d)?;
            x = residual(op, &x, &g, y)?;
            let y = layer.caption.attention.forward(
                op,
                [&x, &text, &text],
                self.cross_heads as i64,
                Some(&mask),
            )?;
            x = op.add(&x, &y)?;
            let y = affine(op, &x, &fs, &fa, self.epsilon)?;
            let y = layer.ff.apply(op, &y, [h / p, w / p], d)?;
            x = residual(op, &x, &fg, y)?;
        }
        let y = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, y)?;
        let y = grid.restore(op, y, out)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
