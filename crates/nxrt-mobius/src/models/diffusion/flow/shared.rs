//! Joint streams with depth-shared modulation and packed parallel projections.
use super::*;

pub struct ParallelBlock {
    pub projection: Linear,
    pub norms: HeadNorm,
    pub output: Linear,
}

pub struct SharedFlow {
    pub grid: JointGrid<4>,
    pub rotary_base: f64,
    pub image: Linear,
    pub text: Linear,
    pub time: TimeEmbedding,
    pub guidance: Option<TimeEmbedding>,
    pub dual_modulation: [Linear; 2],
    pub single_modulation: Linear,
    pub dual: Vec<DualBlock<()>>,
    pub single: Vec<ParallelBlock>,
    pub final_modulation: Linear,
    pub output: Linear,
}

impl SharedFlow {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = self.grid;
        let attn = grid.positioned_attention(
            &mut g.ops(),
            F,
            self.rotary_base,
            JointPositions::StationaryText,
        )?;
        let d = attn.heads * attn.width as usize;
        let b = grid.batch;
        let image = g.input(
            "sample",
            F,
            vec![
                b.into(),
                (grid.rows * grid.columns).into(),
                self.image.input_width().into(),
            ],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), grid.text.into(), self.text.input_width().into()],
        )?;
        let cond = time_condition(
            &mut g,
            b.into(),
            b,
            &self.time,
            self.guidance.as_ref(),
            true,
        )?;
        let op = &mut g.ops();
        let mut image = self.image.forward(op, image)?;
        let mut text = self.text.forward(op, text)?;
        let cond = Activation::Silu.forward(op, cond)?;
        let split = grid.text as i64;
        let params = [
            modulate(op, &self.dual_modulation[0], &cond, d)?,
            modulate(op, &self.dual_modulation[1], &cond, d)?,
        ];
        for block in &self.dual {
            [text, image] = block.forward(
                op,
                &attn,
                [text, image],
                params.clone(),
                split,
                &FlowActivation::SwiGluGateFirst,
            )?;
        }
        let [shift, scale, gate] = modulate(op, &self.single_modulation, &cond, d)?;
        let mut x = op.onnx(
            "Concat",
            &[(&text).into(), (&image).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        for block in &self.single {
            let norm = affine(op, &x, &shift, &scale, 1e-6)?;
            let y = block.projection.forward(op, norm)?;
            let ff = block
                .output
                .input_width()
                .checked_sub(d)
                .filter(|&n| n > 0 && n <= usize::MAX / 2)
                .ok_or_else(|| invalid("invalid parallel projection"))?;
            let [q, k, v, mlp]: [Value; 4] = split_last(op, &y, &[d, d, d, 2 * ff])?
                .try_into()
                .map_err(|_| invalid("expected QKV and MLP"))?;
            let norms = Some(&block.norms);
            let q = attn.prepare(op, q, norms, Some(0))?;
            let k = attn.prepare(op, k, norms, Some(1))?;
            let v = attn.prepare(op, v, None, None)?;
            let attended = attn.attend_projected(op, [q, k, v])?;
            let up = FlowActivation::SwiGluGateFirst.apply(op, mlp, ff)?;
            let joined = op.onnx(
                "Concat",
                &[(&attended).into(), (&up).into()],
                &[("axis", Attribute::Int(2))],
            )?;
            let y = block.output.forward(op, joined)?;
            x = residual(op, &x, &gate, y)?;
        }
        let image = slice(op, &x, split, i64::MAX)?;
        let [scale, shift] = modulate(op, &self.final_modulation, &cond, d)?;
        let image = affine(op, &image, &shift, &scale, 1e-6)?;
        let prediction = self.output.forward(op, image)?;
        g.output("noise_pred", &prediction)?;
        g.finish()
    }
}
