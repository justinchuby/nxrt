//! Globally modulated audio blocks with optional local conditioning.
use super::*;
use crate::nn::{RmsNorm, split_last};
use nxrt_ir::TensorData;

pub struct NormalizedAttention {
    pub queries: Linear,
    pub context: Option<Linear>,
    pub output: Linear,
    pub query_norm: RmsNorm,
    pub key_norm: RmsNorm,
}

struct Phases {
    cos: Value,
    sin: Value,
}

impl NormalizedAttention {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        text: Option<&Value>,
        heads: usize,
        phases: Option<&Phases>,
    ) -> Result<Value> {
        let width = self.output.input_width();
        if width == 0
            || !width.is_multiple_of(heads)
            || !self.queries.output_width().is_multiple_of(width)
        {
            return Err(invalid("invalid normalized attention width"));
        }
        let head = width / heads;
        let q = self.queries.forward(op, x)?;
        let (count, parts) = match (&self.context, text) {
            (Some(kv), Some(text)) => {
                let count = self.queries.output_width() / width;
                if !(1..=2).contains(&count) {
                    return Err(invalid("expected one or two cross-attention paths"));
                }
                let k = kv.forward(op, text.clone())?;
                let mut parts = split_last(op, &q, &vec![width; count])?;
                parts.extend(split_last(op, &k, &vec![width; count + 1])?);
                (count, parts)
            }
            (None, None) => {
                let len = self.queries.output_width() / width;
                if !matches!(len, 3 | 5) {
                    return Err(invalid("expected three or five self-attention projections"));
                }
                (len / 2, split_last(op, &q, &vec![width; len])?)
            }
            _ => return Err(invalid("inconsistent cross-attention inputs")),
        };

        let normalize = |op: &mut OpBuilder<'_>, x: &Value, norm: &RmsNorm| -> Result<Value> {
            let x = op.reshape_to(x, &[0, 0, heads as i64, head as i64])?;
            let x = norm.forward(op, x)?;
            let x = op.reshape_to(&x, &[0, 0, width as i64])?;
            if let Some(p) = phases {
                Rotary::apply_phases(
                    op,
                    &x,
                    &p.cos,
                    &p.sin,
                    heads,
                    (head / 2) as i64,
                    RotaryLayout::SplitHalves,
                )
            } else {
                Ok(x)
            }
        };
        let mut branch = |i: usize| -> Result<Value> {
            let q = normalize(op, &parts[i], &self.query_norm)?;
            let k = normalize(op, &parts[i + count], &self.key_norm)?;
            attend(op, &q, &k, &parts[count * 2], heads, heads, None)
        };
        let y = branch(0)?;
        let y = if count == 2 {
            let other = branch(1)?;
            op.onnx("Sub", &[(&y).into(), (&other).into()], &[])?
        } else {
            y
        };
        self.output.forward(op, y)
    }
}

pub struct AdaptiveBlock {
    pub norms: [RmsNorm; 3],
    pub attention: NormalizedAttention,
    pub cross: NormalizedAttention,
    pub local: Option<Mlp>,
    pub modulation: Parameter,
    pub ff: AudioFeedForward,
}

pub struct AdaptiveAudio {
    pub heads: usize,
    pub channels: usize,
    pub global_width: usize,
    pub text_width: usize,
    pub local_width: Option<usize>,
    pub input: AudioProjection,
    pub output: AudioProjection,
    pub time_width: usize,
    pub time: Mlp,
    pub global: Mlp,
    pub text: Mlp,
    pub modulate: Mlp,
    pub padding: Parameter,
    pub frequencies: Parameter,
    pub memory: Option<Parameter>,
    pub blocks: Vec<AdaptiveBlock>,
}

pub(super) fn normalized(
    op: &mut OpBuilder<'_>,
    norm: &RmsNorm,
    x: &Value,
    scale: &Value,
    shift: &Value,
) -> Result<Value> {
    let x = norm.forward(op, x.clone())?;
    let dtype = op.type_info(scale)?.map_or(F, |info| info.dtype);
    let one = op.float_scalar(1., dtype)?;
    let scale = op.add(scale, &one)?;
    let x = op.mul(&x, &scale)?;
    op.add(&x, shift)
}

fn gated(op: &mut OpBuilder<'_>, x: &Value, y: Value, gate: &Value) -> Result<Value> {
    let gate = op.onnx("Sub", &[Input::F32(1.), gate.into()], &[])?;
    let gate = op.unary("Sigmoid", &gate)?;
    super::super::patch::residual(op, x, &gate, y)
}

fn time_features(op: &mut OpBuilder<'_>, t: &Value, width: usize) -> Result<Value> {
    let half = width / 2;
    op.check_inline_budget(half * 4)?;
    let low = 0.5f32.ln();
    let step = 10000f32.ln() - low;
    let bytes = (0..half)
        .flat_map(|i| {
            let ramp = i as f32 / (half - 1).max(1) as f32;
            (ramp * step + low).exp().to_le_bytes()
        })
        .collect();
    let freq = op.constant(&TensorData::from_raw(F, vec![half], bytes))?;
    let t = unsqueeze(op, t, &[1])?;
    let angle = op.mul(&t, &freq)?;
    let angle = op.onnx(
        "Mul",
        &[(&angle).into(), Input::F32(std::f32::consts::TAU)],
        &[],
    )?;
    let cos = op.unary("Cos", &angle)?;
    let sin = op.unary("Sin", &angle)?;
    concatenate(op, &cos, &sin, 1)
}

impl AdaptiveAudio {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let d = self.input.linear.output_width();
        if self.heads == 0
            || !d.is_multiple_of(self.heads)
            || !(d / self.heads).is_multiple_of(4)
            || self.blocks.is_empty()
            || !(2..=65536).contains(&self.time_width)
            || !self.time_width.is_multiple_of(2)
        {
            return Err(invalid("invalid adaptive audio geometry"));
        }
        let mut g = GraphBuilder::new(limits);
        let b = g.symbol("batch")?;
        let frames = g.symbol("frames")?;
        let tokens = g.symbol("tokens")?;
        let x = g.input("sample", F, vec![b, self.channels.into(), frames])?;
        let t = g.input("timestep", F, vec![b])?;
        let global = g.input("global_hidden_states", F, vec![b, self.global_width.into()])?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b, tokens, self.text_width.into()],
        )?;
        let mask = g.input("encoder_attention_mask", F, vec![b, tokens])?;
        let local = self
            .local_width
            .map(|w| g.input("local_add_cond", F, vec![b, w.into(), frames]))
            .transpose()?;
        let op = &mut g.ops();
        let local = local.map(|x| op.transpose(&x, &[0, 2, 1])).transpose()?;
        let mask = op.cast(&mask, DataType::Bool)?;
        let mask = unsqueeze(op, &mask, &[2])?;
        let pad = read_parameter(op, &self.padding, F)?;
        let text = op.onnx(
            "Where",
            &[(&mask).into(), (&text).into(), (&pad).into()],
            &[],
        )?;
        let text = self.text.forward(op, text)?;
        let features = time_features(op, &t, self.time_width)?;
        let time = self.time.forward(op, features)?;
        let global = self.global.forward(op, global)?;
        let emb = op.add(&global, &time)?;
        let modulation = self.modulate.forward(op, emb)?;
        let mut x = self.input.encode(op, x)?;
        let mut prefix = 0;
        if let Some(memory) = &self.memory {
            let [count, width] = memory.binding().logical_shape.as_slice() else {
                return Err(invalid("expected a memory matrix"));
            };
            if *width != d || *count == 0 {
                return Err(invalid("incompatible memory matrix"));
            }
            prefix = i64::try_from(*count).map_err(|_| invalid("too many memory rows"))?;
            let memory = read_parameter(op, memory, F)?;
            let batch = op.onnx("Shape", &[(&x).into()], &[("end", Attribute::Int(1))])?;
            let shape = op.onnx(
                "Concat",
                &[(&batch).into(), Input::Ints(&[prefix, d as i64])],
                &[("axis", Attribute::Int(0))],
            )?;
            let memory = op.onnx("Expand", &[(&memory).into(), (&shape).into()], &[])?;
            x = concatenate(op, &memory, &x, 1)?;
        }
        let pos = positions(op, &x)?;
        let pos = op.cast(&pos, F)?;
        let pos = unsqueeze(op, &pos, &[2])?;
        let freq = read_parameter(op, &self.frequencies, F)?;
        let angle = op.mul(&pos, &freq)?;
        let phases = Phases {
            cos: op.unary("Cos", &angle)?,
            sin: op.unary("Sin", &angle)?,
        };
        for layer in &self.blocks {
            let bias = read_parameter(op, &layer.modulation, F)?;
            let controls = op.add(&modulation, &bias)?;
            let controls = unsqueeze(op, &controls, &[1])?;
            let [scale, shift, gate, scale_ff, shift_ff, gate_ff]: [Value; 6] =
                split_last(op, &controls, &[d; 6])?
                    .try_into()
                    .map_err(|_| invalid("expected six audio controls"))?;
            let norm = normalized(op, &layer.norms[0], &x, &scale, &shift)?;
            let y = layer
                .attention
                .forward(op, norm, None, self.heads, Some(&phases))?;
            x = gated(op, &x, y, &gate)?;
            let norm = layer.norms[1].forward(op, x.clone())?;
            let y = layer
                .cross
                .forward(op, norm, Some(&text), self.heads, None)?;
            x = op.add(&x, &y)?;
            match (&layer.local, &local) {
                (Some(project), Some(sequence)) => {
                    let y = project.forward(op, sequence.clone())?;
                    let y = if prefix > 0 {
                        op.onnx(
                            "Pad",
                            &[(&y).into(), Input::Ints(&[0, prefix, 0, 0, 0, 0])],
                            &[],
                        )?
                    } else {
                        y
                    };
                    x = op.add(&x, &y)?;
                }
                (None, None) => {}
                _ => return Err(invalid("inconsistent local audio conditioning")),
            }
            let norm = normalized(op, &layer.norms[2], &x, &scale_ff, &shift_ff)?;
            let y = layer.ff.forward(op, norm)?;
            x = gated(op, &x, y, &gate_ff)?;
        }
        if prefix > 0 {
            x = audio_rows(op, &x, prefix)?;
        }
        let y = self.output.decode(op, x)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
