//! Framewise gated delta recurrence. The reverse state excludes the current
//! frame, so its update appears exactly once in the combined prediction.
use super::*;

pub struct Delta {
    pub key_filter: Parameter,
    pub beta: Linear,
    pub gate: Linear,
    pub dt: Parameter,
    pub log_rate: Parameter,
}

fn split_frames(op: &mut OpBuilder<'_>, x: &Value, frames: usize) -> Result<Vec<Value>> {
    op.onnx_multi(
        "Split",
        frames,
        &[x.into(), Input::Ints(&vec![1; frames])],
        &[("axis", Attribute::Int(2))],
    )
}

// Store the numerator transposed so both scans have the same left update.
// S[t] = decay[t] * (S[t-1] - Kᵀ beta K S[t-1]) + U[t].
fn scan(
    op: &mut OpBuilder<'_>,
    key: &Value,
    values: &Value,
    decay: &[Value],
    query: &Value,
    beta: &Value,
) -> Result<Value> {
    let frames = decay.len();
    let kt = op.transpose(key, &[0, 1, 2, 4, 3])?;
    let write = op.matmul(&kt, values)?;
    if decay.is_empty() {
        return op.matmul(query, &write);
    }
    let weighted = op.mul(key, beta)?;
    let gram = op.matmul(&kt, &weighted)?;
    let gram = split_frames(op, &gram, frames)?;
    let updates = split_frames(op, &write, frames)?;
    let step = |op: &mut OpBuilder<'_>, s: &Value, i: usize| -> Result<Value> {
        let loss = op.matmul(&gram[i], s)?;
        let state = op.sub(s, &loss)?;
        let state = op.mul(&state, &decay[i])?;
        op.add(&state, &updates[i])
    };
    let mut states = Vec::with_capacity(frames);
    let mut forward = updates[0].clone();
    states.push(forward.clone());
    for i in 1..frames {
        forward = step(op, &forward, i)?;
        states.push(forward.clone());
    }
    let mut future = updates[frames - 1].clone();
    for i in (0..frames - 1).rev() {
        states[i] = op.add(&states[i], &future)?;
        if i > 0 {
            future = step(op, &future, i)?;
        }
    }
    let inputs = states.iter().map(Input::from).collect::<Vec<_>>();
    let state = op.onnx("Concat", &inputs, &[("axis", Attribute::Int(2))])?;
    op.matmul(query, &state)
}

impl Delta {
    // Mirror only the kernel, keeping the center tap once. This avoids
    // reversing, convolving and reversing an entire clip a second time.
    pub(super) fn filter(
        &self,
        op: &mut OpBuilder<'_>,
        key: &Value,
        layout: &Layout,
    ) -> Result<Value> {
        let [channels, 1, size] = self.key_filter.binding().logical_shape.as_slice() else {
            return Err(invalid("invalid temporal key filter"));
        };
        if *channels != layout.width || !(1..=1024).contains(size) {
            return Err(invalid("invalid temporal key channels or taps"));
        }
        let k = read_parameter(op, &self.key_filter, F)?;
        let radius = *size as i64 - 1;
        let indices = (0..=radius).chain((0..radius).rev()).collect::<Vec<_>>();
        let k = op.onnx(
            "Gather",
            &[(&k).into(), Input::Ints(&indices)],
            &[("axis", Attribute::Int(2))],
        )?;
        let k = unsqueeze(op, &k, &[3])?;
        let d = *channels as i64;
        let x = op.reshape_to(key, &[0, layout.frames as i64, -1, d])?;
        let x = op.transpose(&x, &[0, 3, 1, 2])?;
        let x = op.onnx(
            "Conv",
            &[(&x).into(), (&k).into()],
            &[
                ("group", Attribute::Int(d)),
                ("pads", Attribute::Ints(vec![radius, 0, radius, 0])),
            ],
        )?;
        let x = op.transpose(&x, &[0, 2, 3, 1])?;
        op.reshape_to(&x, &[0, -1, d])
    }
    pub(super) fn apply(
        &self,
        op: &mut OpBuilder<'_>,
        layout: &Layout,
        x: &Value,
        [q, k, v]: [Value; 3],
        rot: &VolumeRotation,
    ) -> Result<Value> {
        let f = layout.frames as i64;
        let d = layout.width as i64;
        let h = layout.heads as i64;
        let s = layout.spatial as i64;
        let split = |op: &mut OpBuilder<'_>, x: &Value| -> Result<Value> {
            let x = op.reshape_to(x, &[0, f, s, h, -1])?;
            op.transpose(&x, &[0, 3, 1, 2, 4])
        };
        let beta = self.beta.forward(op, x.clone())?;
        let beta = op.onnx("Sigmoid", &[(&beta).into()], &[])?;
        let beta = split(op, &beta)?;
        // One frame has no preceding or following state to decay. Both
        // scans then read only their own update.
        let decay = if layout.frames == 1 {
            Vec::new()
        } else {
            let x = op.reshape_to(x, &[0, f, s, d])?;
            let mean = op.onnx(
                "ReduceMean",
                &[(&x).into(), Input::Ints(&[2])],
                &[("keepdims", Attribute::Int(0))],
            )?;
            let gate = self.gate.forward(op, mean)?;
            let dt = read_parameter(op, &self.dt, F)?;
            let gate = op.add(&gate, &dt)?;
            let gate = op.onnx("Softplus", &[(&gate).into()], &[])?;
            let rate = read_parameter(op, &self.log_rate, F)?;
            let rate = op.onnx("Exp", &[(&rate).into()], &[])?;
            let decay = op.mul(&rate, &gate)?;
            let decay = op.onnx("Neg", &[(&decay).into()], &[])?;
            let decay = op.onnx("Exp", &[(&decay).into()], &[])?;
            let decay = op.transpose(&decay, &[0, 2, 1])?;
            let decay = unsqueeze(op, &decay, &[3, 4])?;
            split_frames(op, &decay, layout.frames)?
        };
        let q = op.onnx("Relu", &[(&q).into()], &[])?;
        let k = op.onnx("Relu", &[(&k).into()], &[])?;
        let scale = ((d / h) as f32 * s as f32).sqrt().recip();
        let k = op.onnx("Mul", &[(&k).into(), Input::F32(scale)], &[])?;
        let qr = rot.apply(op, q.clone())?;
        let kr = rot.apply(op, k.clone())?;
        let qr = split(op, &qr)?;
        let kr = split(op, &kr)?;
        let v = split(op, &v)?;
        let q = split(op, &q)?;
        let k = split(op, &k)?;
        let weighted = op.mul(&v, &beta)?;
        let num = scan(op, &kr, &weighted, &decay, &qr, &beta)?;
        let den = scan(op, &k, &beta, &decay, &q, &beta)?;
        let den = op.onnx("Add", &[(&den).into(), Input::F32(1e-8)], &[])?;
        let y = op.div(&num, &den)?;
        let y = op.transpose(&y, &[0, 2, 3, 1, 4])?;
        op.reshape_to(&y, &[0, -1, d])
    }
}
