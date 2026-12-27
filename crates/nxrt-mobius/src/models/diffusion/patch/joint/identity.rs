//! Multiscale identity conditioning for joint video transformers.
use super::*;

pub struct Perceiver {
    pub context: LayerNorm,
    pub latent: LayerNorm,
    pub query: Linear,
    pub kv: Linear,
    pub output: Linear,
    pub heads: usize,
}
impl Perceiver {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        context: &Value,
        x: &Value,
        include_latents: bool,
    ) -> Result<Value> {
        let ctx = self.context.forward(op, context.clone())?;
        let x = self.latent.forward(op, x.clone())?;
        let ctx = if include_latents {
            join(op, &ctx, &x)?
        } else {
            ctx
        };
        let q = self.query.forward(op, x)?;
        let kv = self.kv.forward(op, ctx)?;
        let w = self.query.output_width();
        let [k, v] = split_last(op, &kv, &[w, w])?
            .try_into()
            .map_err(|_| invalid("invalid Perceiver KV"))?;
        let y = attention(op, [q, k, v], self.heads, None)?;
        self.output.forward(op, y)
    }
}
pub struct Mapping {
    pub stages: [(Linear, LayerNorm); 2],
    pub output: Linear,
}
impl Mapping {
    fn forward(&self, op: &mut OpBuilder<'_>, mut x: Value) -> Result<Value> {
        for (linear, norm) in &self.stages {
            x = linear.forward(op, x)?;
            x = norm.forward(op, x)?;
            x = op.unary("LeakyRelu", &x)?;
        }
        self.output.forward(op, x)
    }
}
pub struct Identity {
    pub vision_tokens: usize,
    pub queries: usize,
    pub id_tokens: usize,
    pub id: Mapping,
    pub vision: Vec<Mapping>,
    pub latents: Parameter,
    pub projection: Parameter,
    pub layers: Vec<(Perceiver, LayerNorm, Mlp)>,
    pub cross: Vec<Perceiver>,
    pub interval: usize,
    pub scale: f32,
}
impl Identity {
    pub(super) fn extract(&self, g: &mut GraphBuilder, b: usize, depth: usize) -> Result<Value> {
        let d = self.id.stages[0].0.output_width();
        let n = self.vision_tokens;
        if [
            d,
            n,
            self.id_tokens,
            self.queries,
            self.vision.len(),
            self.layers.len(),
            self.interval,
        ]
        .contains(&0)
            || !self.layers.len().is_multiple_of(self.vision.len())
            || !depth.is_multiple_of(self.interval)
            || depth / self.interval != self.cross.len()
            || !self.scale.is_finite()
            || [
                b,
                n.max(self.queries).max(self.id_tokens),
                d.max(self.id.stages[0].0.input_width()),
            ]
            .into_iter()
            .try_fold(4usize, usize::checked_mul)
            .is_none_or(|v| v > isize::MAX as usize)
        {
            return Err(invalid("invalid identity dimensions or injection schedule"));
        }
        let id = g.input(
            "id_cond",
            F,
            vec![b.into(), self.id.stages[0].0.input_width().into()],
        )?;
        let vision = (0..self.vision.len())
            .map(|i| {
                g.input(
                    &format!("id_vit_hidden_{i}"),
                    F,
                    vec![b.into(), n.into(), d.into()],
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let op = &mut g.ops();
        let id = self.id.forward(op, id)?;
        let id = op.reshape_to(&id, &[0, self.id_tokens as i64, d as i64])?;
        let q = read_parameter(op, &self.latents, F)?;
        let q = if b == 1 {
            q
        } else {
            op.onnx(
                "Expand",
                &[
                    (&q).into(),
                    Input::Ints(&[b as i64, self.queries as i64, d as i64]),
                ],
                &[],
            )?
        };
        let mut x = join(op, &q, &id)?;
        let groups = self
            .layers
            .chunks_exact(self.layers.len() / self.vision.len());
        for ((mapping, v), layers) in self.vision.iter().zip(vision).zip(groups) {
            let v = mapping.forward(op, v)?;
            let ctx = join(op, &id, &v)?;
            for (attn, norm, ff) in layers {
                let y = attn.forward(op, &ctx, &x, true)?;
                x = op.add(&x, &y)?;
                let y = norm.forward(op, x.clone())?;
                let y = ff.forward(op, y)?;
                x = op.add(&x, &y)?;
            }
        }
        let x = op.onnx(
            "Slice",
            &[
                (&x).into(),
                Input::Ints(&[0]),
                Input::Ints(&[self.queries as i64]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        // Source parameter already has [vision_width, context_width] layout.
        let w = read_parameter(op, &self.projection, F)?;
        op.matmul(&x, &w)
    }
    pub(super) fn inject(
        &self,
        op: &mut OpBuilder<'_>,
        index: usize,
        features: &Value,
        x: Value,
    ) -> Result<Value> {
        if !index.is_multiple_of(self.interval) {
            return Ok(x);
        }
        let y = self.cross[index / self.interval].forward(op, features, &x, false)?;
        let y = op.onnx("Mul", &[(&y).into(), Input::F32(self.scale)], &[])?;
        op.add(&x, &y)
    }
}
