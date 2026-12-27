//! RMS-normalized image refiners with gated residuals and optional text injection.
use super::super::{patch::PatchGrid, unsqueeze};
use super::*;
use crate::{
    builder::Parameter,
    nn::{GatedMlp, LayerNorm, read_parameter},
};
use nxrt_ir::TensorData;

pub struct Projection {
    pub stream: AttentionStream,
    pub output: Linear,
}
impl Projection {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        attn: &JointAttention,
        x: Value,
        memory: Option<&Value>,
    ) -> Result<Value> {
        let parts = attn.project_from(op, &self.stream, &x, memory.unwrap_or(&x))?;
        let y = attn.attend_projected(op, parts)?;
        self.output.forward(op, y)
    }
}
pub struct Injection {
    pub bundle: usize,
    pub norm: [RmsNorm; 2],
    pub attention: Projection,
    pub gate: Parameter,
}
pub struct Refiner<A = Projection> {
    pub modulation: Option<Linear>,
    pub attention: A,
    pub attn_norm: [RmsNorm; 2],
    pub injection: Option<Box<Injection>>,
    pub mlp: GatedMlp,
    pub ff_norm: [RmsNorm; 2],
}
struct Memory {
    attention: JointAttention,
    bundles: Value,
}
impl Memory {
    fn get(&self, op: &mut OpBuilder<'_>, index: usize) -> Result<Value> {
        op.onnx(
            "Gather",
            &[(&self.bundles).into(), Input::I64(index as i64)],
            &[("axis", Attribute::Int(1))],
        )
    }
}
fn scale(op: &mut OpBuilder<'_>, x: Value, s: &Value) -> Result<Value> {
    let factor = op.onnx("Add", &[s.into(), Input::F32(1.)], &[])?;
    op.mul(&x, &factor)
}

impl Refiner {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        attn: &JointAttention,
        x: Value,
        time: &Value,
        indices: Option<&Value>,
        memory: Option<&Memory>,
    ) -> Result<Value> {
        self.forward_with(op, x, time, indices, memory, |op, y| {
            self.attention.forward(op, attn, y, None)
        })
    }
}
impl<A> Refiner<A> {
    fn forward_with(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        time: &Value,
        indices: Option<&Value>,
        memory: Option<&Memory>,
        attend: impl FnOnce(&mut OpBuilder<'_>, Value) -> Result<Value>,
    ) -> Result<Value> {
        let params = if let Some(layer) = &self.modulation {
            let params = layer.forward(op, time.clone())?;
            let d = layer.output_width() / 4;
            let vectors: [Value; 4] = split_last(op, &params, &[d; 4])?
                .try_into()
                .map_err(|_| invalid("invalid modulation"))?;
            Some(vectors)
        } else {
            None
        };
        let select = |op: &mut OpBuilder<'_>, v: &Value| {
            let Some(indices) = indices else {
                return Ok(v.clone());
            };
            op.onnx(
                "Gather",
                &[v.into(), indices.into()],
                &[("axis", Attribute::Int(1))],
            )
        };
        // Apply nonlinearities before broadcasting. Select each vector only at
        // its use so attention does not keep four full sequence tensors live.
        let apply = |op: &mut OpBuilder<'_>, x: Value, index: usize| {
            let Some(v) = &params else { return Ok(x) };
            let param = &v[index];
            let factor = op.onnx("Add", &[param.into(), Input::F32(1.)], &[])?;
            let factor = select(op, &factor)?;
            op.mul(&x, &factor)
        };
        let gated_add = |op: &mut OpBuilder<'_>, x: &Value, y: Value, index: usize| {
            let Some(v) = &params else {
                return op.add(x, &y);
            };
            let gate = op.unary("Tanh", &v[index])?;
            let gate = select(op, &gate)?;
            residual(op, x, &gate, y)
        };
        let y = self.attn_norm[0].forward(op, x.clone())?;
        let y = apply(op, y, 0)?;
        let y = attend(op, y)?;
        let y = self.attn_norm[1].forward(op, y)?;
        x = gated_add(op, &x, y, 1)?;
        if let Some(layer) = &self.injection {
            let memory = memory.ok_or_else(|| invalid("expected injection memory"))?;
            let text = memory.get(op, layer.bundle)?;
            let y = layer.norm[0].forward(op, x.clone())?;
            let y = layer
                .attention
                .forward(op, &memory.attention, y, Some(&text))?;
            let y = layer.norm[1].forward(op, y)?;
            let gate = read_parameter(op, &layer.gate, F)?;
            let gate = op.unary("Tanh", &gate)?;
            x = residual(op, &x, &gate, y)?;
        }
        let y = self.ff_norm[0].forward(op, x.clone())?;
        let y = apply(op, y, 2)?;
        let y = self.mlp.forward(op, y)?;
        let y = self.ff_norm[1].forward(op, y)?;
        gated_add(op, &x, y, 3)
    }
}

pub struct ResamplerLayer {
    pub cross: Projection,
    pub local: Projection,
    pub mlp: GatedMlp,
    pub norms: [RmsNorm; 3],
}

pub struct ResampledFlow {
    pub grid: JointGrid,
    pub patches: PatchGrid,
    pub contexts: Vec<[usize; 2]>,
    pub base: f64,
    pub time: TimeEmbedding,
    pub time_scale: f32,
    pub caption_width: usize,
    pub queries: Parameter,
    /// Valid query count for every possible unpadded caption length.
    pub counts: Vec<usize>,
    pub resampler: Vec<ResamplerLayer>,
    pub norm: RmsNorm,
    pub refiners: Vec<Refiner>,
    pub layers: Vec<Refiner>,
    pub final_scale: Linear,
    pub output: Linear,
}

fn join(op: &mut OpBuilder<'_>, a: &Value, b: &Value) -> Result<Value> {
    op.onnx(
        "Concat",
        &[a.into(), b.into()],
        &[("axis", Attribute::Int(1))],
    )
}

impl ResampledFlow {
    fn resample(
        &self,
        op: &mut OpBuilder<'_>,
        memory: &Memory,
        mask: &Value,
        count: usize,
    ) -> Result<(Value, Value)> {
        let lengths = op.onnx("ReduceSum", &[mask.into(), Input::Ints(&[1])], &[])?;
        let lengths = op.cast(&lengths, DataType::Int64)?;
        let table = self.counts.iter().map(|&v| v as i64).collect::<Vec<_>>();
        let limits = op.onnx("Gather", &[Input::Ints(&table), (&lengths).into()], &[])?;
        let ids = (0..count as i64).collect::<Vec<_>>();
        let valid = op.onnx("Less", &[Input::Ints(&ids), (&limits).into()], &[])?;
        let local = JointAttention {
            phases: None,
            mask: Some(unsqueeze(op, &valid, &[1, 2])?),
            heads: self.grid.heads,
            width: memory.attention.width,
        };
        let q = read_parameter(op, &self.queries, F)?;
        let q = slice_axis(op, &q, 0, count as i64, 0)?;
        let mut x = op.onnx(
            "Expand",
            &[
                (&q).into(),
                Input::Ints(&[
                    self.grid.batch as i64,
                    count as i64,
                    self.patches.width as i64,
                ]),
            ],
            &[],
        )?;
        let text = memory.get(op, 0)?;
        for layer in &self.resampler {
            let y = layer.norms[0].forward(op, x.clone())?;
            let y = layer.cross.forward(op, &memory.attention, y, Some(&text))?;
            x = op.add(&x, &y)?;
            let y = layer.norms[1].forward(op, x.clone())?;
            let y = layer.local.forward(op, &local, y, None)?;
            x = op.add(&x, &y)?;
            let y = layer.norms[2].forward(op, x.clone())?;
            let y = layer.mlp.forward(op, y)?;
            x = op.add(&x, &y)?;
        }
        Ok((self.norm.forward(op, x)?, valid))
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = self.grid;
        let b = grid.batch;
        let p = self.patches.patch;
        let c = self.patches.channels;
        let d = self.patches.width;
        let [capacity, _] = self.queries.binding().logical_shape.as_slice() else {
            return Err(invalid("invalid latent queries"));
        };
        let n = *self
            .counts
            .last()
            .filter(|&&v| v > 0 && v <= *capacity)
            .ok_or_else(|| invalid("invalid query count"))?;
        let mut planes = vec![[grid.rows, grid.columns]];
        planes.extend_from_slice(&self.contexts);
        let len = |[r, w]: [usize; 2]| {
            r.checked_mul(w)
                .filter(|&v| v > 0)
                .ok_or_else(|| invalid("invalid image plane"))
        };
        let target = len(planes[0])?;
        let total = planes.iter().try_fold(n, |s, &hw| {
            s.checked_add(len(hw)?)
                .ok_or_else(|| invalid("too many tokens"))
        })?;
        let mut attention = grid.attention_at(&mut g.ops(), F, self.base, total, |i| {
            if i < n {
                return [(i + 1) as i64, 0, 0, 0];
            }
            let mut j = i - n;
            for (k, &[r, w]) in planes.iter().enumerate() {
                if j < r * w {
                    return [(capacity + 1 + k) as i64, (j / w) as i64, (j % w) as i64, 0];
                }
                j -= r * w;
            }
            unreachable!("checked plane extents")
        })?;
        let mut images = Vec::new();
        for (i, &[r, w]) in planes.iter().enumerate() {
            let name = if i == 0 {
                "sample".to_owned()
            } else {
                format!("context_latents_{}", i - 1)
            };
            images.push(g.input(
                &name,
                F,
                vec![b.into(), c.into(), (r * p).into(), (w * p).into()],
            )?);
        }
        let bundles = 1 + self.layers.iter().filter(|l| l.injection.is_some()).count();
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![
                b.into(),
                bundles.into(),
                grid.text.into(),
                self.caption_width.into(),
            ],
        )?;
        let mask = g.input(
            "encoder_attention_mask",
            F,
            vec![b.into(), grid.text.into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let op = &mut g.ops();
        let valid = op.cast(&mask, DataType::Bool)?;
        let memory = Memory {
            attention: JointAttention {
                mask: Some(unsqueeze(op, &valid, &[1, 2])?),
                phases: None,
                heads: grid.heads,
                width: attention.width,
            },
            bundles: text,
        };
        let (gist, valid) = self.resample(op, &memory, &mask, n)?;
        let visible = op.onnx(
            "Expand",
            &[Input::F32(1.), Input::Ints(&[b as i64, (total - n) as i64])],
            &[],
        )?;
        let visible = op.cast(&visible, DataType::Bool)?;
        let visible = join(op, &valid, &visible)?;
        attention.mask = Some(unsqueeze(op, &visible, &[1, 2])?);
        let scaled = op.onnx("Mul", &[(&time).into(), Input::F32(self.time_scale)], &[])?;
        let times = op.onnx(
            "Concat",
            &[
                (&scaled).into(),
                Input::Tensor(&TensorData::from_raw(F, vec![1], vec![0; 4])),
            ],
            &[("axis", Attribute::Int(0))],
        )?;
        let times = self.time.forward(op, times)?;
        let noisy = slice_axis(op, &times, 0, b as i64, 0)?;
        let clean = slice_axis(op, &times, b as i64, b as i64 + 1, 0)?;
        let clean = op.onnx(
            "Expand",
            &[(&clean).into(), Input::Ints(&[b as i64, d.min(256) as i64])],
            &[],
        )?;
        let clean = unsqueeze(op, &clean, &[1])?;
        let noisy = unsqueeze(op, &noisy, &[1])?;
        let cond = join(op, &clean, &noisy)?;
        op.check_inline_budget(total * 8)?;
        let roles = (0..total)
            .flat_map(|i| i64::from((n..n + target).contains(&i)).to_le_bytes())
            .collect();
        let roles = op.constant(&TensorData::from_raw(DataType::Int64, vec![total], roles))?;
        let projection = self.patches.projection(op)?;
        let images = images
            .into_iter()
            .zip(planes)
            .map(|(x, [r, w])| self.patches.project_grid(op, &projection, x, r * w))
            .collect::<Result<Vec<_>>>()?;
        let mut x = if let [target] = images.as_slice() {
            target.clone()
        } else {
            let inputs = images.iter().map(Input::from).collect::<Vec<_>>();
            op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])?
        };
        let truncate = |op: &mut OpBuilder<'_>, v: &Value| slice(op, v, n as i64, i64::MAX);
        let [cos, sin] = attention
            .phases
            .as_ref()
            .ok_or_else(|| invalid("missing phases"))?;
        let image_attn = JointAttention {
            phases: Some([truncate(op, cos)?, truncate(op, sin)?]),
            mask: None,
            heads: grid.heads,
            width: attention.width,
        };
        let (image_time, image_roles) = if self.contexts.is_empty() {
            (&noisy, None)
        } else {
            (&cond, Some(slice_axis(op, &roles, n as i64, i64::MAX, 0)?))
        };
        for block in &self.refiners {
            x = block.forward(
                op,
                &image_attn,
                x,
                image_time,
                image_roles.as_ref(),
                Some(&memory),
            )?;
        }
        x = join(op, &gist, &x)?;
        for block in &self.layers {
            x = block.forward(op, &attention, x, &cond, Some(&roles), Some(&memory))?;
        }
        let x = slice(op, &x, n as i64, (n + target) as i64)?;
        let cond = Activation::Silu.forward(op, noisy)?;
        let y = final_projection(op, x, cond, &self.final_scale, &self.output)?;
        let [r, w, c, p] = [grid.rows, grid.columns, c, p].map(|v| v as i64);
        let y = op.reshape_to(&y, &[0, r, w, c, p, p])?;
        let y = op.transpose(&y, &[0, 3, 1, 4, 2, 5])?;
        let y = op.reshape_to(&y, &[0, c, r * p, w * p])?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}

fn final_projection(
    op: &mut OpBuilder<'_>,
    x: Value,
    time: Value,
    linear: &Linear,
    output: &Linear,
) -> Result<Value> {
    let x = LayerNorm::without_affine(1e-6, F)?.forward(op, x)?;
    let factor = linear.forward(op, time)?;
    let y = scale(op, x, &factor)?;
    output.forward(op, y)
}

mod padded;
pub use padded::{Alignment, PaddedFlow};

mod mixed;
pub use mixed::{MixedAttention, MixedFlow};
pub mod packed;
