//! Waveform synthesis with weight-normalized filters and log-scale Snake activations.
use super::*;
use crate::functional::{ConvGeometry, conv};
use crate::models::audio_convolution::{normalized_kernel, snake};

pub struct Filter {
    pub direction: Parameter,
    pub magnitude: Parameter,
    pub bias: Option<Parameter>,
}

pub struct LogSnake {
    pub alpha: Parameter,
    pub beta: Parameter,
}

pub struct Residual {
    pub first: LogSnake,
    pub dilated: Filter,
    pub second: LogSnake,
    pub pointwise: Filter,
}

pub struct Upsample {
    pub activation: LogSnake,
    pub convolution: Filter,
    pub stride: usize,
    pub residuals: [Residual; 3],
}

pub struct Decoder {
    pub input: Filter,
    pub blocks: Vec<Upsample>,
    pub activation: LogSnake,
    pub output: Filter,
}

impl Filter {
    fn kernel(&self, op: &mut OpBuilder<'_>) -> Result<Value> {
        let w = read_parameter(op, &self.direction, F)?;
        let g = read_parameter(op, &self.magnitude, F)?;
        normalized_kernel(op, &w, &g)
    }

    fn apply(&self, op: &mut OpBuilder<'_>, x: &Value, dilation: i64) -> Result<Value> {
        let w = self.kernel(op)?;
        let b = self
            .bias
            .as_ref()
            .map(|b| read_parameter(op, b, F))
            .transpose()?;
        let [_, _, k] = *self.direction.binding().logical_shape.as_slice() else {
            return Err(invalid("expected a rank-three audio kernel"));
        };
        if !matches!(k, 1 | 7) {
            return Err(invalid("expected a pointwise or seven-tap audio kernel"));
        }
        let pad = (k as i64 / 2) * dilation;
        conv(
            op,
            x,
            &w,
            b.as_ref(),
            ConvGeometry {
                strides: &[1],
                dilations: &[dilation],
                pads_begin: &[pad],
                pads_end: &[pad],
                groups: 1,
            },
        )
    }
}

impl LogSnake {
    fn apply(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let a = read_parameter(op, &self.alpha, F)?;
        let b = read_parameter(op, &self.beta, F)?;
        let a = op.unary("Exp", &a)?;
        let b = op.unary("Exp", &b)?;
        snake(op, x, &a, &b)
    }
}

const DILATIONS: [i64; 3] = [1, 3, 9];

impl Upsample {
    fn apply(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let stride = i64::try_from(self.stride).map_err(|_| invalid("audio stride exceeds i64"))?;
        if stride < 2
            || self
                .convolution
                .direction
                .binding()
                .logical_shape
                .get(2)
                .copied()
                != self.stride.checked_mul(2)
        {
            return Err(invalid("expected a transposed kernel twice the stride"));
        }
        let x = self.activation.apply(op, x)?;
        let w = self.convolution.kernel(op)?;
        let b = read_parameter(
            op,
            self.convolution
                .bias
                .as_ref()
                .ok_or_else(|| invalid("missing upsampling bias"))?,
            F,
        )?;
        // Odd strides intentionally produce length * stride - 1.
        let mut x = op.onnx(
            "ConvTranspose",
            &[(&x).into(), (&w).into(), (&b).into()],
            &[
                ("strides", Attribute::Ints(vec![stride])),
                (
                    "pads",
                    Attribute::Ints(vec![self.stride.div_ceil(2) as i64; 2]),
                ),
            ],
        )?;
        for (unit, dilation) in self.residuals.iter().zip(DILATIONS) {
            let y = unit.first.apply(op, &x)?;
            let y = unit.dilated.apply(op, &y, dilation)?;
            let y = unit.second.apply(op, &y)?;
            let y = unit.pointwise.apply(op, &y, 1)?;
            x = op.add(&x, &y)?;
        }
        Ok(x)
    }
}

impl Decoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let [_, width, 7] = *self.input.direction.binding().logical_shape.as_slice() else {
            return Err(invalid("expected a seven-tap decoder input"));
        };
        let mut g = GraphBuilder::new(limits);
        let frames = g.symbol("latent_frames")?;
        let x = g.input("latent", F, vec![1usize.into(), width.into(), frames])?;
        let mut op = g.ops();
        let mut x = self.input.apply(&mut op, &x, 1)?;
        for block in &self.blocks {
            x = block.apply(&mut op, &x)?;
        }
        let x = self.activation.apply(&mut op, &x)?;
        let x = self.output.apply(&mut op, &x, 1)?;
        g.output("audio", &x)?;
        g.finish()
    }
}

/// Select the latent frames needed by an already validated, half-open PCM
/// window. The strides are in encoder order, from waveform to latent.
pub fn synthesis_window(limits: Limits, channels: usize, strides: &[usize]) -> Result<Graph> {
    // Walk backwards from the final seven-tap convolution. Each residual
    // adds three samples per dilation on either side. A transposed filter
    // spans 2*stride taps with ceil(stride/2) padding. Rounding the needed
    // context up covers both boundaries, including odd-stride shortening.
    let mut halo = 3i64;
    let mut hop = 1i64;
    for &stride in strides {
        let stride = i64::try_from(stride)
            .ok()
            .filter(|s| (2..=256).contains(s))
            .ok_or_else(|| invalid("expected audio stride in 2..=256"))?;
        hop = hop
            .checked_mul(stride)
            .ok_or_else(|| invalid("audio hop length exceeds int64"))?;
        let context = halo + 3 * DILATIONS.iter().sum::<i64>() + (stride + 1) / 2;
        halo = (context + stride - 1) / stride;
    }
    halo += 3; // Input convolution.
    let mut g = GraphBuilder::new(limits);
    let frames = g.symbol("latent_frames")?;
    let latent = g.input("latent", F, vec![1.into(), channels.into(), frames])?;
    let start = g.input("start", DataType::Int64, vec![])?;
    let end = g.input("end", DataType::Int64, vec![])?;
    let mut op = g.ops();
    let first = op.onnx("Div", &[(&start).into(), Input::I64(hop)], &[])?;
    let first = op.onnx("Sub", &[(&first).into(), Input::I64(halo)], &[])?;
    let first = op.onnx("Max", &[(&first).into(), Input::I64(0)], &[])?;
    let last = op.onnx("Sub", &[(&end).into(), Input::I64(1)], &[])?;
    let last = op.onnx("Div", &[(&last).into(), Input::I64(hop)], &[])?;
    let stop = op.onnx("Add", &[(&last).into(), Input::I64(halo + 1)], &[])?;
    let offset = op.onnx("Mul", &[(&first).into(), Input::I64(hop)], &[])?;
    let start = op.onnx("Sub", &[(&start).into(), (&offset).into()], &[])?;
    let end = op.onnx("Sub", &[(&end).into(), (&offset).into()], &[])?;
    let first = op.reshape_to(&first, &[1])?;
    let stop = op.reshape_to(&stop, &[1])?;
    let slice = op.onnx(
        "Slice",
        &[
            (&latent).into(),
            (&first).into(),
            (&stop).into(),
            Input::Ints(&[2]),
        ],
        &[],
    )?;
    g.output("frames", &slice)?;
    g.output("local_start", &start)?;
    g.output("local_end", &end)?;
    g.finish()
}
