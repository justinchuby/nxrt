//! Pose patches and frame-local face attention on a video backbone.
use super::*;

pub struct MotionConv {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
    pub channels: usize,
    pub kernel: usize,
}
pub struct Animation {
    pub pose: [Parameter; 2],
    pub pose_channels: usize,
    pub frames: usize,
    pub size: usize,
    pub chunk: usize,
    pub input: MotionConv,
    pub residuals: Vec<[MotionConv; 3]>,
    pub output: MotionConv,
    pub network: Vec<Linear>,
    pub synthesis: Parameter,
    pub dimensions: [usize; 2],
    pub temporal: [[Parameter; 2]; 3],
    pub heads: usize,
    pub projection: Linear,
    pub padding: Parameter,
    pub interval: usize,
    pub adapters: Vec<StreamAttention>,
}
pub(super) fn prepend(op: &mut OpBuilder<'_>, x: &Value, axis: i64, n: i64) -> Result<Value> {
    op.onnx(
        "Pad",
        &[
            x.into(),
            Input::Ints(&[n, 0]),
            Input::F32(0.),
            Input::Ints(&[axis]),
        ],
        &[],
    )
}
fn slice(op: &mut OpBuilder<'_>, x: &Value, axis: i64, start: i64, end: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            x.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[axis]),
        ],
        &[],
    )
}
fn scale(op: &mut OpBuilder<'_>, x: &Value, a: f32) -> Result<Value> {
    let mut key = b"animation.scale".to_vec();
    key.extend_from_slice(&a.to_bits().to_le_bytes());
    op.memo_value(x, key, |op| op.onnx("Mul", &[x.into(), Input::F32(a)], &[]))
}
fn cat(op: &mut OpBuilder<'_>, a: &Value, b: &Value, axis: i64) -> Result<Value> {
    op.onnx(
        "Concat",
        &[a.into(), b.into()],
        &[("axis", Attribute::Int(axis))],
    )
}
impl MotionConv {
    fn forward(&self, op: &mut OpBuilder<'_>, mut x: Value, down: bool) -> Result<Value> {
        let c = self.channels as i64;
        if down {
            // Separable [1,3,3,1] filter on each channel before decimation.
            let bytes = [1., 3., 3., 1.]
                .into_iter()
                .flat_map(|a| {
                    [1., 3., 3., 1.]
                        .into_iter()
                        .flat_map(move |b| (a * b / 64f32).to_le_bytes())
                })
                .collect();
            let k = op.constant(&TensorData::from_raw(F, vec![1, 1, 4, 4], bytes))?;
            let mut key = b"animation.filter".to_vec();
            key.extend_from_slice(&c.to_le_bytes());
            let k = if c == 1 {
                k
            } else {
                op.memo_value(&k, key, |op| {
                    op.onnx("Expand", &[(&k).into(), Input::Ints(&[c, 1, 4, 4])], &[])
                })?
            };
            let pad = (self.kernel as i64 + 1) / 2;
            x = op.onnx(
                "Conv",
                &[(&x).into(), (&k).into()],
                &[
                    ("group", Attribute::Int(c)),
                    ("pads", Attribute::Ints(vec![pad; 4])),
                ],
            )?;
        }
        let w = read_parameter(op, &self.weight, F)?;
        let w = scale(
            op,
            &w,
            1. / ((self.channels * self.kernel * self.kernel) as f32).sqrt(),
        )?;
        let bias = self
            .bias
            .as_ref()
            .map(|p| read_parameter(op, p, F))
            .transpose()?;
        let pad = i64::from(!down && self.kernel == 3);
        let stride = if down { 2 } else { 1 };
        let y = op.onnx(
            "Conv",
            &[
                (&x).into(),
                (&w).into(),
                bias.as_ref().map_or(Input::Missing, Input::Value),
            ],
            &[
                ("pads", Attribute::Ints(vec![pad; 4])),
                ("strides", Attribute::Ints(vec![stride; 2])),
            ],
        )?;
        if bias.is_none() {
            return Ok(y);
        }
        let y = op.onnx(
            "LeakyRelu",
            &[(&y).into()],
            &[("alpha", Attribute::Float(0.2))],
        )?;
        scale(op, &y, std::f32::consts::SQRT_2)
    }
}

// Apply reduced Q to motion coefficients without forming a diagonal batch
// or a square Q. Reflectors use the same sign convention as LAPACK geqrf.
fn synthesize(
    op: &mut OpBuilder<'_>,
    x: Value,
    weight: &Parameter,
    [rows, cols]: [usize; 2],
) -> Result<Value> {
    let w = read_parameter(op, weight, F)?;
    let mut w = op.onnx("Add", &[(&w).into(), Input::F32(1e-8)], &[])?;
    let mut vectors = Vec::new();
    for j in 0..cols.min(rows - 1) {
        let column = slice(op, &w, 1, 0, 1)?;
        let top = slice(op, &column, 0, 0, 1)?;
        let tail = slice(op, &column, 0, 1, i64::MAX)?;
        let norm = op.onnx("ReduceL2", &[(&column).into()], &[])?;
        let negative = op.onnx("Less", &[(&top).into(), Input::F32(0.)], &[])?;
        let sign = op.onnx(
            "Where",
            &[(&negative).into(), Input::F32(-1.), Input::F32(1.)],
            &[],
        )?;
        let offset = op.mul(&norm, &sign)?;
        let first = op.add(&top, &offset)?;
        let v = cat(op, &first, &tail, 0)?;
        let length = op.onnx("ReduceL2", &[(&v).into()], &[])?;
        let active = op.onnx("ReduceL2", &[(&tail).into()], &[])?;
        let active = op.onnx("Greater", &[(&active).into(), Input::F32(0.)], &[])?;
        let denom = op.onnx(
            "Where",
            &[(&active).into(), (&length).into(), Input::F32(1.)],
            &[],
        )?;
        let v = op.onnx("Div", &[(&v).into(), (&denom).into()], &[])?;
        let v = op.onnx(
            "Where",
            &[(&active).into(), (&v).into(), Input::F32(0.)],
            &[],
        )?;
        if j + 1 < cols {
            let rest = slice(op, &w, 1, 1, i64::MAX)?;
            let vt = reflector_row(op, &v)?;
            let proj = op.onnx("MatMul", &[(&vt).into(), (&rest).into()], &[])?;
            let proj = scale(op, &proj, 2.)?;
            let delta = op.mul(&v, &proj)?;
            let next = op.onnx("Sub", &[(&rest).into(), (&delta).into()], &[])?;
            w = slice(op, &next, 0, 1, i64::MAX)?;
        }
        vectors.push(if j == 0 {
            v
        } else {
            prepend(op, &v, 0, j as i64)?
        });
    }
    let mut y = op.onnx(
        "Pad",
        &[
            (&x).into(),
            Input::Ints(&[0, (rows - cols) as i64]),
            Input::F32(0.),
            Input::Ints(&[1]),
        ],
        &[],
    )?;
    for v in vectors.iter().rev() {
        let proj = op.onnx("MatMul", &[(&y).into(), v.into()], &[])?;
        let proj = scale(op, &proj, 2.)?;
        let vt = reflector_row(op, v)?;
        let delta = op.mul(&proj, &vt)?;
        y = op.onnx("Sub", &[(&y).into(), (&delta).into()], &[])?;
    }
    Ok(y)
}

impl Animation {
    pub(super) fn inputs<'a>(
        &'a self,
        g: &mut GraphBuilder,
        m: &VideoTransformer,
    ) -> Result<(&'a Self, Value, Value)> {
        let [t, h, w] = m.extent;
        let b = m.batch;
        let [rows, cols] = self.dimensions;
        if t < 2
            || self.frames.div_ceil(4) != t - 1
            || m.patch[0] != 1
            || self.interval == 0
            || !m.blocks.len().is_multiple_of(self.interval)
            || self.adapters.len() != m.blocks.len() / self.interval
            || self.heads == 0
            || self.chunk == 0
            || cols == 0
            || cols > rows
            || self.size < 4
            || !self.size.is_power_of_two()
            || self.pose_channels == 0
            || m.control.is_some()
            || m.frame_group.is_some()
            || [b, self.frames, 3, self.size, self.size, 4]
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .is_none_or(|n| n > i64::MAX as usize)
        {
            return Err(invalid("invalid motion, pose or frame adapter dimensions"));
        }
        let pose = g.input(
            "pose_hidden_states",
            F,
            vec![
                b.into(),
                self.pose_channels.into(),
                (t - 1).into(),
                h.into(),
                w.into(),
            ],
        )?;
        let pixels = g.input(
            "face_pixel_values",
            F,
            vec![
                b.into(),
                3.into(),
                self.frames.into(),
                self.size.into(),
                self.size.into(),
            ],
        )?;
        Ok((self, pose, pixels))
    }
    fn motion(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let mut x = self.input.forward(op, x, false)?;
        for [first, last, skip] in &self.residuals {
            let y = first.forward(op, x.clone(), false)?;
            let y = last.forward(op, y, true)?;
            let s = skip.forward(op, x, true)?;
            x = op.add(&s, &y)?;
            x = scale(op, &x, std::f32::consts::FRAC_1_SQRT_2)?;
        }
        x = self.output.forward(op, x, false)?;
        x = op.reshape_to(&x, &[0, -1])?;
        for linear in &self.network {
            x = scale(op, &x, 1. / (linear.input_width() as f32).sqrt())?;
            x = linear.forward(op, x)?;
        }
        Ok(x)
    }
    pub(super) fn encode(
        &self,
        op: &mut OpBuilder<'_>,
        pixels: Value,
        m: &VideoTransformer,
    ) -> Result<Value> {
        let b = m.batch as i64;
        let t = m.extent[0] as i64 - 1;
        let d = m.output.input_width() as i64;
        let size = self.size as i64;
        let pixels = op.transpose(&pixels, &[0, 2, 1, 3, 4])?;
        let pixels = op.reshape_to(&pixels, &[-1, 3, size, size])?;
        let total = m.batch * self.frames;
        let mut batches = Vec::new();
        for start in (0..total).step_by(self.chunk) {
            let end = start.saturating_add(self.chunk).min(total);
            let x = if total <= self.chunk {
                pixels.clone()
            } else {
                slice(op, &pixels, 0, start as i64, end as i64)?
            };
            batches.push(self.motion(op, x)?);
        }
        let x = op.onnx(
            "Concat",
            &batches.iter().map(Input::Value).collect::<Vec<_>>(),
            &[("axis", Attribute::Int(0))],
        )?;
        let x = synthesize(op, x, &self.synthesis, self.dimensions)?;
        let mut x = op.reshape_to(&x, &[b, self.frames as i64, -1])?;
        let norm = LayerNorm::without_affine(1e-6, F)?;
        for (i, [weight, bias]) in self.temporal.iter().enumerate() {
            x = op.transpose(&x, &[0, 2, 1])?;
            // Causal edge replication, including the initial frame.
            let first = slice(op, &x, 2, 0, 1)?;
            let prefix = cat(op, &first, &first, 2)?;
            x = cat(op, &prefix, &x, 2)?;
            let w = read_parameter(op, weight, F)?;
            let bias = read_parameter(op, bias, F)?;
            x = op.onnx(
                "Conv",
                &[(&x).into(), (&w).into(), (&bias).into()],
                &[("strides", Attribute::Ints(vec![if i == 0 { 1 } else { 2 }]))],
            )?;
            if i == 0 {
                x = op.reshape_to(
                    &x,
                    &[-1, self.projection.input_width() as i64, self.frames as i64],
                )?;
            }
            x = op.transpose(&x, &[0, 2, 1])?;
            x = norm.forward(op, x)?;
            x = Activation::Silu.forward(op, x)?;
        }
        let y = self.projection.forward(op, x)?;
        let y = op.reshape_to(&y, &[b, self.heads as i64, t, d])?;
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        let p = read_parameter(op, &self.padding, F)?;
        let p = op.onnx("Expand", &[(&p).into(), Input::Ints(&[b, t, 1, d])], &[])?;
        let y = cat(op, &y, &p, 2)?;
        let y = prepend(op, &y, 1, 1)?;
        let y = op.reshape_to(&y, &[b * (t + 1), -1, d])?;
        LayerNorm::without_affine(m.epsilon, F)?.forward(op, y)
    }
    pub(super) fn inject(
        &self,
        op: &mut OpBuilder<'_>,
        m: &VideoTransformer,
        i: usize,
        x: Value,
        context: &Value,
    ) -> Result<Value> {
        let d = m.output.input_width() as i64;
        let q = LayerNorm::without_affine(m.epsilon, F)?.forward(op, x.clone())?;
        let q = op.reshape_to(&q, &[(m.batch * m.extent[0]) as i64, -1, d])?;
        let y = self.adapters[i / self.interval].spatial_forward(
            op,
            [&q, context],
            m.heads as i64,
            None,
        )?;
        let y = op.reshape_to(&y, &[m.batch as i64, -1, d])?;
        op.add(&x, &y)
    }
}

fn reflector_row(op: &mut OpBuilder<'_>, v: &Value) -> Result<Value> {
    op.memo_value(v, b"animation.reflector_row".to_vec(), |op| {
        op.transpose(v, &[1, 0])
    })
}
