//! Compact modality streams with interleaved three-axis split-half RoPE.
use super::*;

pub struct PackedRefiner {
    pub batch: usize,
    /// Text, reference patches, target patches.
    pub lengths: [usize; 3],
    pub segmented: bool,
    pub token_time: bool,
    pub heads: usize,
    pub sections: [usize; 3],
    pub base: f32,
    pub image: Linear,
    pub text_norm: RmsNorm,
    pub text: Linear,
    pub reference: Option<Linear>,
    pub image_indicator: Parameter,
    pub reference_indicator: Option<Parameter>,
    pub time: TimeEmbedding,
    pub condition: Linear,
    pub blocks: Vec<Refiner>,
    pub modulation: Linear,
    pub output: Linear,
}

fn indicator(op: &mut OpBuilder<'_>, table: &Parameter) -> Result<[Value; 2]> {
    let table = read_parameter(op, table, F)?;
    let mut row = |i| op.onnx("Gather", &[(&table).into(), Input::I64(i)], &[]);
    Ok([row(0)?, row(1)?])
}

impl PackedRefiner {
    fn attention(&self, g: &mut GraphBuilder, length: usize) -> Result<JointAttention> {
        let b = self.batch;
        let d = self.image.output_width();
        if self.heads == 0
            || !d.is_multiple_of(self.heads)
            || !(d / self.heads).is_multiple_of(2)
            || !self.base.is_finite()
            || self.base <= 1.
        {
            return Err(invalid("invalid packed rotary geometry"));
        }
        let half = d / self.heads / 2;
        if half == 0 || self.sections[1] > half.saturating_add(1) / 3 || self.sections[2] > half / 3
        {
            return Err(invalid("rotary sections exceed head width"));
        }
        let pos = g.input(
            "position_ids",
            DataType::Int64,
            vec![b.into(), length.into(), 3usize.into()],
        )?;
        let mask = if self.segmented {
            let ids = g.input(
                "segment_ids",
                DataType::Int64,
                vec![b.into(), length.into()],
            )?;
            let op = &mut g.ops();
            let q = unsqueeze(op, &ids, &[2])?;
            let k = unsqueeze(op, &ids, &[1])?;
            let eq = op.onnx("Equal", &[(&q).into(), (&k).into()], &[])?;
            Some(unsqueeze(op, &eq, &[1])?)
        } else {
            None
        };
        let op = &mut g.ops();
        // Frequencies advance across the whole head. The spatial sections
        // override every third time coordinate until their own limit.
        op.check_inline_budget(
            half.checked_mul(12)
                .ok_or_else(|| invalid("rotary size overflow"))?,
        )?;
        let axes: Vec<_> = (0..half)
            .map(|i| {
                let axis = i % 3;
                if i / 3 < self.sections[axis] {
                    axis as i64
                } else {
                    0
                }
            })
            .collect();
        let pos = op.onnx(
            "Gather",
            &[(&pos).into(), Input::Ints(&axes)],
            &[("axis", Attribute::Int(2))],
        )?;
        let pos = op.cast(&pos, F)?;
        let bytes = (0..half)
            .flat_map(|i| self.base.powf(i as f32 / half as f32).recip().to_le_bytes())
            .collect();
        let freq = op.constant(&TensorData::from_raw(F, vec![half], bytes))?;
        let phase = op.mul(&pos, &freq)?;
        Ok(JointAttention {
            mask,
            phases: Some([op.unary("Cos", &phase)?, op.unary("Sin", &phase)?]),
            heads: self.heads,
            width: (2 * half) as i64,
        })
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let b = self.batch;
        let [t, r, n] = self.lengths;
        let length = t
            .checked_add(r)
            .and_then(|v| v.checked_add(n))
            .filter(|&v| v <= i64::MAX as usize)
            .ok_or_else(|| invalid("packed sequence too long"))?;
        if [b, t, n].contains(&0)
            || self.blocks.is_empty()
            || self.reference.is_some() != (r > 0)
            || (r > 0 && self.reference_indicator.is_none())
        {
            return Err(invalid("invalid packed stream lengths"));
        }
        let attention = self.attention(&mut g, length)?;
        let mut input = |name, count: usize, layer: &Linear| {
            g.input(
                name,
                F,
                vec![b.into(), count.into(), layer.input_width().into()],
            )
        };
        let text = input("encoder_hidden_states", t, &self.text)?;
        let reference = self
            .reference
            .as_ref()
            .map(|layer| input("reference_hidden_states", r, layer))
            .transpose()?;
        let image = input("hidden_states", n, &self.image)?;
        let time_shape = if self.token_time {
            vec![b.into(), length.into()]
        } else {
            vec![b.into()]
        };
        let time = g.input("timestep", F, time_shape)?;
        let op = &mut g.ops();
        let time = if self.token_time {
            op.reshape_to(&time, &[-1])?
        } else {
            time
        };
        let time = op.onnx("Mul", &[(&time).into(), Input::F32(10000.)], &[])?;
        let time = self.time.forward(op, time)?;
        let time = self.condition.forward(op, time)?;
        let time = Activation::Silu.forward(op, time)?;
        let time = op.reshape_to(&time, &[b as i64, -1, self.condition.output_width() as i64])?;

        let [other, image_id] = indicator(op, &self.image_indicator)?;
        let text = self.text_norm.forward(op, text)?;
        let text = self.text.forward(op, text)?;
        let mut text = op.add(&text, &other)?;
        let image = self.image.forward(op, image)?;
        let mut image = op.add(&image, &image_id)?;
        if let Some(table) = &self.reference_indicator {
            let [none, id] = indicator(op, table)?;
            text = op.add(&text, &none)?;
            image = op.add(&image, &none)?;
            if let (Some(layer), Some(rows)) = (&self.reference, reference) {
                let rows = layer.forward(op, rows)?;
                let rows = op.add(&rows, &other)?;
                let rows = op.add(&rows, &id)?;
                text = join(op, &text, &rows)?;
            }
        }
        let mut x = join(op, &text, &image)?;
        for block in &self.blocks {
            x = block.forward_with(op, x, &time, None, None, |op, y| {
                let y = attention.split_half_attention(op, &block.attention.stream, &y)?;
                block.attention.output.forward(op, y)
            })?;
        }
        let time = Activation::Silu.forward(op, time)?;
        let prediction = final_projection(op, x, time, &self.modulation, &self.output)?;
        g.output("noise_pred", &prediction)?;
        g.finish()
    }
}
