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
        for (unit, dilation) in self.residuals.iter().zip([1, 3, 9]) {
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
