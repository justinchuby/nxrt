//! A residual network produces all flow modulation parameters in parallel.
use super::*;
use crate::models::diffusion::{TimeFeatures, unsqueeze};
use nxrt_ir::TensorData;

pub struct DistilledFlow {
    pub grid: JointGrid,
    pub image: Linear,
    pub text: Linear,
    pub input: Linear,
    pub layers: Vec<(RmsNorm, [Linear; 2])>,
    pub modulation: Linear,
    pub dual: Vec<DualBlock<()>>,
    pub single: Vec<SingleBlock<()>>,
    pub output: Linear,
}

impl DistilledFlow {
    fn parameters(&self, op: &mut OpBuilder<'_>, time: Value) -> Result<Vec<Value>> {
        let count = self.single.len() * 3 + self.dual.len() * 12 + 2;
        let b = self.grid.batch as i64;
        let width = self.input.input_width() / 4;
        let features = |width| TimeFeatures {
            width,
            frequency_shift: 0.,
            max_period: 10000.,
            cosine_first: true,
        };
        let scaled = op.onnx("Mul", &[(&time).into(), Input::F32(1000.)], &[])?;
        let time = features(width).forward(op, scaled)?;
        // Guidance is fixed at zero, so cosine channels are one and sine channels zero.
        op.check_inline_budget((count + width) * 4)?;
        let ones = (0..width)
            .flat_map(|i| f32::from(i < width / 2).to_le_bytes())
            .collect();
        let zero = op.constant(&TensorData::from_raw(F, vec![1, width], ones))?;
        let positions = (0..count)
            .flat_map(|i| (i as f32 * 1000.).to_le_bytes())
            .collect();
        let ids = op.constant(&TensorData::from_raw(F, vec![count], positions))?;
        let indices = features(width * 2).forward(op, ids)?;
        let indices = unsqueeze(op, &indices, &[0])?;
        let time = unsqueeze(op, &time, &[1])?;
        let mut expand = |x: &Value, w: usize| {
            op.onnx(
                "Expand",
                &[x.into(), Input::Ints(&[b, count as i64, w as i64])],
                &[],
            )
        };
        let t = expand(&time, width)?;
        let z = expand(&zero, width)?;
        let ids = expand(&indices, width * 2)?;
        let x = op.onnx(
            "Concat",
            &[(&t).into(), (&z).into(), (&ids).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let mut x = self.input.forward(op, x)?;
        for (norm, [up, down]) in &self.layers {
            let y = norm.forward(op, x.clone())?;
            let y = up.forward(op, y)?;
            let y = Activation::Silu.forward(op, y)?;
            let y = down.forward(op, y)?;
            x = op.add(&x, &y)?;
        }
        let params = self.modulation.forward(op, x)?;
        op.onnx_multi(
            "Split",
            count,
            &[(&params).into()],
            &[
                ("axis", Attribute::Int(1)),
                ("num_outputs", Attribute::Int(count as i64)),
            ],
        )
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let mut attention = self.grid.attention(&mut g.ops(), F)?;
        let grid = self.grid;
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
        let time = g.input("timestep", F, vec![b.into()])?;
        let mask = g.input(
            "encoder_attention_mask",
            F,
            vec![b.into(), grid.text.into()],
        )?;
        let op = &mut g.ops();
        // Only image predictions escape this graph. Padded queries cannot
        // affect them when padded keys stay hidden at every layer.
        let visible = op.onnx(
            "Expand",
            &[
                Input::F32(1.),
                Input::Ints(&[b as i64, (grid.rows * grid.columns) as i64]),
            ],
            &[],
        )?;
        let mask = op.onnx(
            "Concat",
            &[(&mask).into(), (&visible).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let mask = op.cast(&mask, DataType::Bool)?;
        attention.mask = Some(unsqueeze(op, &mask, &[1, 2])?);
        let params = self.parameters(op, time)?;
        let mut image = self.image.forward(op, image)?;
        let mut text = self.text.forward(op, text)?;
        // Slots are ordered by single blocks, image blocks, text blocks, then final shift/scale.
        let (single, rest) = params.split_at(3 * self.single.len());
        let (img, rest) = rest.split_at(6 * self.dual.len());
        let (txt, end) = rest.split_at(img.len());
        let split = grid.text as i64;
        let act = FlowActivation::GeluTanh;
        for ((block, t), i) in self
            .dual
            .iter()
            .zip(txt.as_chunks::<6>().0)
            .zip(img.as_chunks::<6>().0)
        {
            [text, image] = block.forward(
                op,
                &attention,
                [text, image],
                [t.clone(), i.clone()],
                split,
                &act,
            )?;
        }
        let mut x = op.onnx(
            "Concat",
            &[(&text).into(), (&image).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        for (block, p) in self.single.iter().zip(single.as_chunks::<3>().0) {
            x = block.forward(op, &attention, x, p.clone(), &act)?;
        }
        let image = slice(op, &x, split, i64::MAX)?;
        let image = affine(op, &image, &end[0], &end[1], 1e-6)?;
        let prediction = self.output.forward(op, image)?;
        g.output("noise_pred", &prediction)?;
        g.finish()
    }
}
