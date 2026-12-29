//! Joint and unified image blocks with learned caption-prefix tokens.
use super::super::patch::{PatchGrid, shifted_scale};
use super::{
    multimodal::{RasterInputs, raster_inputs},
    *,
};
use crate::{
    builder::Parameter,
    nn::{GatedMlp, read_parameter},
};

pub struct GatedStream {
    pub modulation: Linear,
    pub attention: AttentionStream,
    pub output: Linear,
    pub ff: GatedMlp,
}
impl GatedStream {
    fn prepare(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        cond: &Value,
    ) -> Result<(Value, [Value; 6])> {
        let params = modulate::<6>(op, &self.modulation, cond, self.output.output_width())?;
        let norm = affine(op, x, &params[0], &params[1], 1e-5)?;
        Ok((norm, params))
    }
    fn finish(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        attended: Value,
        params: [Value; 6],
    ) -> Result<Value> {
        let [_, _, gate, shift, scale, ff_gate] = params;
        let y = self.output.forward(op, attended)?;
        let y = residual(op, &x, &gate, y)?;
        let y = affine(op, &y, &shift, &scale, 1e-5)?;
        let y = self.ff.forward(op, y)?;
        // Attention changes the MLP input. Both residuals originate at x.
        residual(op, &x, &ff_gate, y)
    }
}

pub struct RegisterFlow {
    pub grid: PatchGrid,
    pub heads: usize,
    pub text_tokens: usize,
    pub registers: Parameter,
    pub context: Linear,
    pub time: TimeEmbedding,
    pub joint: Vec<[GatedStream; 2]>,
    pub single: Vec<GatedStream>,
    pub final_modulation: Linear,
    pub output: Linear,
}
impl RegisterFlow {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        self.predict(limits, false)
    }
    /// Consume pre-cropped positional rows from the request's spatial stage.
    pub fn build_spatial(&self, limits: Limits) -> Result<Graph> {
        self.predict(limits, true)
    }
    fn predict(&self, limits: Limits, spatial: bool) -> Result<Graph> {
        let [1, n, width] = self.registers.binding().logical_shape.as_slice() else {
            return Err(invalid("expected rank-three register tokens"));
        };
        let grid = &self.grid;
        let d = grid.width;
        if *n == 0 || *width != d || self.joint.is_empty() {
            return Err(invalid("invalid register width or empty joint stack"));
        }
        let mut g = GraphBuilder::new(limits);
        let RasterInputs {
            batch,
            attention,
            positions,
            x,
            text,
            channels,
            ..
        } = raster_inputs(
            &mut g,
            grid,
            self.heads,
            (self.text_tokens, *n),
            spatial,
            &self.context,
            &self.output,
        )?;
        let t = g.input("timestep", F, vec![batch])?;
        let op = &mut g.ops();
        let (mut image, restore) = grid.embed_positions(op, x, positions)?;
        let text = self.context.forward(op, text)?;
        let regs = read_parameter(op, &self.registers, F)?;
        let regs = if spatial {
            let rows = op.shape(&t)?;
            let dims = super::super::policy::concatenate_dims(
                op,
                &[(&rows).into(), Input::Ints(&[*n as i64, d as i64])],
            )?;
            op.onnx("Expand", &[(&regs).into(), (&dims).into()], &[])?
        } else if grid.batch == 1 {
            regs
        } else {
            op.onnx(
                "Expand",
                &[
                    (&regs).into(),
                    Input::Ints(&[grid.batch as i64, *n as i64, d as i64]),
                ],
                &[],
            )?
        };
        let join = |op: &mut OpBuilder<'_>, a: &Value, b: &Value| {
            op.onnx(
                "Concat",
                &[a.into(), b.into()],
                &[("axis", Attribute::Int(1))],
            )
        };
        let mut text = join(op, &regs, &text)?;
        let length;
        let split = if spatial {
            length = sequence_extent(op, &text)?;
            TextBoundary::Runtime(&length)
        } else {
            TextBoundary::Fixed((self.text_tokens + n) as i64)
        };
        let time = op.onnx("Mul", &[(&t).into(), Input::F32(1000.)], &[])?;
        let time = self.time.forward(op, time)?;
        let cond = Activation::Silu.forward(op, time)?;
        for [caption, pixels] in &self.joint {
            let (txt, tp) = caption.prepare(op, &text, &cond)?;
            let (img, ip) = pixels.prepare(op, &image, &cond)?;
            let joint = attention.forward(
                op,
                &pixels.attention,
                &img,
                Some((&caption.attention, &txt)),
            )?;
            let left = split.part(op, &joint, true)?;
            let right = split.part(op, &joint, false)?;
            text = caption.finish(op, text, left, tp)?;
            image = pixels.finish(op, image, right, ip)?;
        }
        if !self.single.is_empty() {
            let mut x = join(op, &text, &image)?;
            for stream in &self.single {
                let (norm, params) = stream.prepare(op, &x, &cond)?;
                let y = attention.forward(op, &stream.attention, &norm, None)?;
                x = stream.finish(op, x, y, params)?;
            }
            image = split.part(op, &x, false)?;
        }
        let [scale, shift] = modulate(op, &self.final_modulation, &cond, d)?;
        let y = shifted_scale(op, &image, &shift, &scale)?;
        let y = self.output.forward(op, y)?;
        let y = if let Some(shape) = restore {
            grid.restore_spatial(op, y, &shape)?
        } else {
            grid.restore(op, y, channels)?
        };
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
