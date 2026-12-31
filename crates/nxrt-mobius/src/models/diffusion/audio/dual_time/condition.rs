//! Bidirectional conditioning for a single unpadded clip.
use super::*;

pub struct ConditionBlock {
    pub input_norm: RmsNorm,
    pub attention: GroupedAttention,
    pub mlp_norm: RmsNorm,
    pub mlp: GatedMlp,
    pub windowed: bool,
}

pub struct ConditionTower {
    pub input: Linear,
    pub blocks: Vec<ConditionBlock>,
    pub norm: RmsNorm,
}

pub struct AudioConditions {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f64,
    pub window: usize,
    pub dtype: DataType,
    pub caption: Linear,
    pub lyric: ConditionTower,
    pub timbre: ConditionTower,
    pub silence: Parameter,
    pub reference_frames: usize,
}

impl AudioConditions {
    fn encode(
        &self,
        op: &mut OpBuilder<'_>,
        tower: &ConditionTower,
        x: Value,
        pos: Value,
    ) -> Result<Value> {
        let mut x = tower.input.forward(op, x)?;
        let layout = AttentionLayout::new(
            op,
            &pos,
            self.dtype,
            [self.heads, self.kv_heads, self.head_dim],
            self.theta,
            self.window,
        )?;
        for block in &tower.blocks {
            let y = block.input_norm.forward(op, x.clone())?;
            let y = layout.forward(op, &block.attention, y, None, block.windowed)?;
            x = op.add(&x, &y)?;
            let y = block.mlp_norm.forward(op, x.clone())?;
            let y = block.mlp.forward(op, y)?;
            x = op.add(&x, &y)?;
        }
        tower.norm.forward(op, x)
    }

    /// The learned silence bank supplies both a fixed reference for the
    /// timbre tower and a repeating source for the requested frame count.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let channels = self.timbre.input.input_width();
        let [1, capacity, width] = *self.silence.binding().logical_shape.as_slice() else {
            return Err(invalid("expected silence [1, frames, channels]"));
        };
        if channels != width
            || self.reference_frames == 0
            || self.reference_frames > capacity
            || capacity > i64::MAX as usize
        {
            return Err(invalid(
                "silence bank must cover the full reference window and match the latent width",
            ));
        }
        let mut g = GraphBuilder::new(limits);
        let mut input = |name: &str, axis: &str, width: usize| {
            let n = g.symbol(axis)?;
            g.input(name, F, vec![1usize.into(), n, width.into()])
        };
        let text = input("text_hidden_states", "tokens", self.caption.input_width())?;
        let lyric = input(
            "lyric_hidden_states",
            "lyrics",
            self.lyric.input.input_width(),
        )?;
        let noise = input("noise", "frames", channels)?;
        let op = &mut g.ops();
        let text = op.cast(&text, self.dtype)?;
        let text = self.caption.forward(op, text)?;
        let lyric = op.cast(&lyric, self.dtype)?;
        let pos = positions(op, &lyric)?;
        let lyric = self.encode(op, &self.lyric, lyric, pos)?;
        let bank = read_parameter(op, &self.silence, self.dtype)?;
        let reference = op.onnx(
            "Slice",
            &[
                (&bank).into(),
                Input::Ints(&[0]),
                Input::Ints(&[self.reference_frames as i64]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let frames = self.reference_frames as i64;
        let rows = op.onnx(
            "Range",
            &[Input::I64(0), Input::I64(frames), Input::I64(1)],
            &[],
        )?;
        let pos = op.reshape_to(&rows, &[1, frames])?;
        let timbre = self.encode(op, &self.timbre, reference, pos)?;
        let first = op.onnx(
            "Gather",
            &[(&timbre).into(), Input::Ints(&[0])],
            &[("axis", Attribute::Int(1))],
        )?;
        // With no padding and one reference the stable packing order is
        // lyrics, pooled reference, caption. No sort or one-hot scatter.
        let packed = op.onnx(
            "Concat",
            &[(&lyric).into(), (&first).into(), (&text).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let packed = op.cast(&packed, F)?;
        let rows = sequence_positions(op, &noise)?;
        let indices = op.onnx("Mod", &[(&rows).into(), Input::I64(capacity as i64)], &[])?;
        let source = op.onnx(
            "Gather",
            &[(&bank).into(), (&indices).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let source = op.cast(&source, F)?;
        let shape = op.shape(&noise)?;
        let mask = op.onnx("Expand", &[Input::F32(1.), (&shape).into()], &[])?;
        let context = concatenate(op, &source, &mask, 2)?;
        g.output("encoder_hidden_states", &packed)?;
        g.output("context_latents", &context)?;
        g.finish()
    }
}
