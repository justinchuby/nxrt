//! Repeated spatial stages shared by the Stable Cascade prior and decoder.
use super::{
    TimeFeatures,
    attention::{raster_rows, restore_raster},
    invalid, unsqueeze,
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
    functional::layer_norm_last_axis,
    models::{
        convnext::global_response,
        spatial_feature_pyramid::{PyramidConvolution as Conv, channels_last},
        spatial_prompt_encoder::PromptAttention,
    },
    nn::{Activation, Linear, ProjectionPair, read_parameter},
};
use nxrt_ir::{Attribute, DataType};

pub enum Block {
    Residual {
        depth: Conv,
        pad: i64,
        expand: Linear,
        gamma: Parameter,
        beta: Parameter,
        reduce: Linear,
    },
    Time(Vec<ProjectionPair>),
    Attention {
        map: Linear,
        attention: Box<PromptAttention>,
        heads: i64,
        joint: bool,
    },
}
pub enum Sampling {
    Strided(Conv),
    Project(Conv, Option<[i64; 2]>),
}
pub struct Stage {
    pub channels: usize,
    pub blocks: Vec<Block>,
    pub repeats: Vec<Conv>,
    pub sampling: Option<Sampling>,
}
pub struct Cascade {
    pub time: TimeFeatures,
    pub conditioning: usize,
    pub pooled: Linear,
    pub context: Option<[Linear; 2]>,
    pub patch: i64,
    pub input: Conv,
    pub maps: Vec<([Conv; 2], bool)>,
    pub down: Vec<Stage>,
    pub up: Vec<Stage>,
    pub output: Conv,
}
pub struct Inputs {
    pub sample: Value,
    pub ratios: Vec<Value>,
    pub pooled: Value,
    pub context: Option<[Value; 2]>,
    pub maps: Vec<Value>,
}
fn norm(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    layer_norm_last_axis(op, x, Input::F32(1.), None, 1e-6)
}
fn spatial_norm(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let y = channels_last(op, x)?;
    let y = norm(op, &y)?;
    op.transpose(&y, &[0, 3, 1, 2])
}
fn resize(op: &mut OpBuilder<'_>, x: &Value, size: &[i64; 2]) -> Result<Value> {
    op.onnx(
        "Resize",
        &[x.into(), Input::Missing, Input::Missing, Input::Ints(size)],
        &[
            ("axes", Attribute::Ints(vec![2, 3])),
            ("mode", Attribute::String(b"linear".to_vec())),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"align_corners".to_vec()),
            ),
        ],
    )
}
fn cat(op: &mut OpBuilder<'_>, a: &Value, b: &Value, axis: i64) -> Result<Value> {
    op.onnx(
        "Concat",
        &[a.into(), b.into()],
        &[("axis", Attribute::Int(axis))],
    )
}
enum Condition {
    None,
    Time(Value, Value),
    Joint(Value),
    Cross(Value, Value),
}
impl Block {
    fn condition(
        &self,
        op: &mut OpBuilder<'_>,
        times: &[Value],
        clip: &Value,
    ) -> Result<Condition> {
        Ok(match self {
            Block::Residual { .. } => Condition::None,
            Block::Attention {
                map,
                attention,
                joint,
                ..
            } => {
                let context = map.forward(op, clip.clone())?;
                // Joint attention includes evolving spatial rows. Only pure
                // cross-attention can reuse projected K/V across repeats.
                if *joint {
                    Condition::Joint(context)
                } else {
                    Condition::Cross(
                        attention.key.forward(op, context.clone())?,
                        attention.value.forward(op, context)?,
                    )
                }
            }
            Block::Time(projections) => {
                if projections.len() != times.len() {
                    return Err(invalid("time condition count mismatch"));
                }
                let mut pairs = projections.iter().zip(times);
                let (p, t) = pairs.next().ok_or_else(|| invalid("missing timestep"))?;
                let (mut a, mut b) = p.forward(op, t.clone())?;
                for (p, t) in pairs {
                    let (s, t) = p.forward(op, t.clone())?;
                    a = op.add(&a, &s)?;
                    b = op.add(&b, &t)?;
                }
                let a = op.onnx("Add", &[(&a).into(), Input::F32(1.)], &[])?;
                let a = unsqueeze(op, &a, &[2, 3])?;
                let b = unsqueeze(op, &b, &[2, 3])?;
                Condition::Time(a, b)
            }
        })
    }
}
impl Stage {
    fn sample(&self, op: &mut OpBuilder<'_>, x: Value, up: bool) -> Result<Value> {
        let Some(s) = &self.sampling else {
            return Ok(x);
        };
        let mut y = spatial_norm(op, &x)?;
        match s {
            Sampling::Strided(k) => k.strided(op, &y, up, 0, 2),
            Sampling::Project(k, size) => {
                if !up {
                    y = k.strided(op, &y, false, 0, 1)?;
                }
                if let Some(size) = size {
                    y = resize(op, &y, size)?;
                }
                if up {
                    y = k.strided(op, &y, false, 0, 1)?;
                }
                Ok(y)
            }
        }
    }
    fn run(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        skip: Option<&Value>,
        times: &[Value],
        clip: &Value,
    ) -> Result<Value> {
        let c = self.channels;
        // Repeats share all timestep and CLIP projections within a stage.
        let conditions = self
            .blocks
            .iter()
            .map(|b| b.condition(op, times, clip))
            .collect::<Result<Vec<_>>>()?;
        // A repeated residual block consumes the same encoder skip each time.
        let skip = match (self.blocks.first(), skip) {
            (Some(Block::Residual { .. }), Some(skip)) => Some(channels_last(op, skip)?),
            _ => None,
        };
        for repeat in 0..=self.repeats.len() {
            if repeat > 0 {
                x = self.repeats[repeat - 1].strided(op, &x, false, 0, 1)?;
            }
            for (j, b) in self.blocks.iter().enumerate() {
                match (b, &conditions[j]) {
                    (
                        Block::Residual {
                            depth,
                            pad,
                            expand,
                            gamma,
                            beta,
                            reduce,
                        },
                        Condition::None,
                    ) => {
                        let w = read_parameter(op, &depth.weight, DataType::Float32)?;
                        let bias = read_parameter(op, &depth.bias, DataType::Float32)?;
                        let y = op.onnx(
                            "Conv",
                            &[(&x).into(), (&w).into(), (&bias).into()],
                            &[
                                ("group", Attribute::Int(c as i64)),
                                ("pads", Attribute::Ints(vec![*pad; 4])),
                            ],
                        )?;
                        let y = op.transpose(&y, &[0, 2, 3, 1])?;
                        let mut y = norm(op, &y)?;
                        if let (0, Some(skip)) = (j, &skip) {
                            y = cat(op, &y, skip, 3)?;
                        }
                        let y = expand.forward(op, y)?;
                        let y = Activation::GeluErf.forward(op, y)?;
                        let scale = read_parameter(op, gamma, DataType::Float32)?;
                        let bias = read_parameter(op, beta, DataType::Float32)?;
                        let y = global_response(op, y, scale, bias, &[1, 2])?;
                        let y = reduce.forward(op, y)?;
                        let y = op.transpose(&y, &[0, 3, 1, 2])?;
                        x = op.add(&x, &y)?;
                    }
                    (Block::Time(_), Condition::Time(a, b)) => {
                        x = op.mul(&x, a)?;
                        x = op.add(&x, b)?;
                    }
                    (
                        Block::Attention {
                            attention, heads, ..
                        },
                        condition,
                    ) => {
                        let (rows, shape) = raster_rows(op, &x, c)?;
                        let q = norm(op, &rows)?;
                        let y = match condition {
                            Condition::Joint(mapped) => {
                                let kv = cat(op, &q, mapped, 1)?;
                                attention.forward(op, [&q, &kv, &kv], *heads, None)?
                            }
                            Condition::Cross(k, v) => {
                                let query = attention.query.forward(op, q)?;
                                attention.attend_projected(
                                    op,
                                    [query, k.clone(), v.clone()],
                                    *heads,
                                    None,
                                )?
                            }
                            _ => return Err(invalid("inconsistent Cascade conditioning")),
                        };
                        let y = restore_raster(op, &y, &shape)?;
                        x = op.add(&x, &y)?;
                    }
                    _ => return Err(invalid("inconsistent Cascade conditioning")),
                }
            }
        }
        Ok(x)
    }
}
impl Cascade {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        inputs: Inputs,
        [h, w]: [i64; 2],
    ) -> Result<Value> {
        let mut times = Vec::new();
        for ratio in inputs.ratios {
            let r = op.onnx("Mul", &[(&ratio).into(), Input::F32(10000.)], &[])?;
            times.push(self.time.forward(op, r)?);
        }
        let d = self.conditioning;
        let pooled = self.pooled.forward(op, inputs.pooled)?;
        let mut clip = op.reshape_to(&pooled, &[0, -1, d as i64])?;
        match (&self.context, inputs.context) {
            (Some([text, image]), Some([t, i])) => {
                let t = text.forward(op, t)?;
                let i = image.forward(op, i)?;
                let i = op.reshape_to(&i, &[0, -1, d as i64])?;
                clip = cat(op, &t, &clip, 1)?;
                clip = cat(op, &clip, &i, 1)?;
            }
            (None, None) => {}
            _ => return Err(invalid("CLIP context mismatch")),
        }
        let clip = norm(op, &clip)?;
        let clip = Activation::Silu.forward(op, clip)?;
        let p = self.patch;
        let mut x = inputs.sample;
        if p > 1 {
            x = op.reshape_to(&x, &[0, -1, h, p, w, p])?;
            x = op.transpose(&x, &[0, 1, 3, 5, 2, 4])?;
            x = op.reshape_to(&x, &[0, -1, h, w])?;
        }
        if self.down.is_empty() {
            return Err(invalid("empty cascade"));
        }
        x = self.input.strided(op, &x, false, 0, 1)?;
        x = spatial_norm(op, &x)?;
        if self.maps.len() != inputs.maps.len() || self.down.len() != self.up.len() {
            return Err(invalid("cascade stage or map count mismatch"));
        }
        for (([first, last], before), mut y) in self.maps.iter().zip(inputs.maps) {
            if *before {
                y = resize(op, &y, &[h, w])?;
            }
            y = first.strided(op, &y, false, 0, 1)?;
            y = Activation::GeluErf.forward(op, y)?;
            y = last.strided(op, &y, false, 0, 1)?;
            y = spatial_norm(op, &y)?;
            if !before {
                y = resize(op, &y, &[h, w])?;
            }
            x = op.add(&x, &y)?;
        }
        let mut skips = Vec::new();
        for stage in &self.down {
            x = stage.sample(op, x, false)?;
            x = stage.run(op, x, None, &times, &clip)?;
            skips.push(x.clone());
        }
        for (i, (stage, skip)) in self.up.iter().zip(skips.iter().rev()).enumerate() {
            x = stage.run(op, x, (i > 0).then_some(skip), &times, &clip)?;
            x = stage.sample(op, x, true)?;
        }
        x = spatial_norm(op, &x)?;
        x = self.output.strided(op, &x, false, 0, 1)?;
        if p > 1 {
            x = op.reshape_to(&x, &[0, -1, p, p, h, w])?;
            x = op.transpose(&x, &[0, 1, 4, 2, 5, 3])?;
            x = op.reshape_to(&x, &[0, -1, h * p, w * p])?;
        }
        Ok(x)
    }
}
