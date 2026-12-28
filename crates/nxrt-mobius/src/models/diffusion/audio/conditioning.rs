//! Project masked T5 features and absolute clip boundaries once per request.
use super::*;

pub struct NumberEmbedding {
    pub frequencies: Parameter,
    pub projection: Linear,
}

impl NumberEmbedding {
    fn embed(&self, op: &mut OpBuilder<'_>, time: &Value) -> Result<Value> {
        let freq = read_parameter(op, &self.frequencies, F)?;
        let t = op.reshape_to(time, &[1, 1, 1])?;
        let phase = op.mul(&t, &freq)?;
        let angle = op.onnx(
            "Mul",
            &[(&phase).into(), Input::F32(std::f32::consts::TAU)],
            &[],
        )?;
        let sin = op.unary("Sin", &angle)?;
        let cos = op.unary("Cos", &angle)?;
        let features = op.onnx(
            "Concat",
            &[(&t).into(), (&sin).into(), (&cos).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let one = self.projection.forward(op, features)?;
        concatenate(op, &one, &one, 0)
    }
}

pub struct AudioConditioning {
    pub text: Option<Linear>,
    pub start: NumberEmbedding,
    pub end: NumberEmbedding,
    pub min: f32,
    pub max: f32,
}

impl AudioConditioning {
    pub fn build(
        &self,
        limits: Limits,
        length: usize,
        rate: usize,
        dtype: DataType,
    ) -> Result<Graph> {
        let d = self.start.projection.output_width();
        if rate == 0
            || length == 0
            || !(self.max > self.min && (self.max - self.min).is_finite())
            || self.end.projection.output_width() != d
            || self.text.as_ref().is_some_and(|p| p.output_width() != d)
        {
            return Err(invalid(
                "inconsistent audio conditioning dimensions or range",
            ));
        }
        let mut g = GraphBuilder::new(limits);
        let width = self.text.as_ref().map_or(d, Linear::input_width);
        let mut row = |name| g.input(name, dtype, vec![1.into(), length.into(), width.into()]);
        let negative = row("negative")?;
        let positive = row("positive")?;
        let mask = g.input("mask", DataType::Int64, vec![2.into(), length.into()])?;
        let present = g.input("negative_present", DataType::Bool, vec![])?;
        let start = g.input("start", DataType::Int64, vec![])?;
        let end = g.input("end", DataType::Int64, vec![])?;
        let mut op = g.ops();
        let hidden = concatenate(&mut op, &negative, &positive, 0)?;
        let hidden = op.cast(&hidden, F)?;
        let text = match &self.text {
            Some(p) => p.forward(&mut op, hidden)?,
            None => hidden,
        };
        let mask = unsqueeze(&mut op, &mask, &[2])?;
        let mask = op.cast(&mask, F)?;
        let text = op.mul(&text, &mask)?;
        let mut normalize = |sample: &Value| -> Result<Value> {
            let sample = op.cast(sample, F)?;
            let seconds = op.onnx("Div", &[(&sample).into(), Input::F32(rate as f32)], &[])?;
            let clamped = op.onnx(
                "Clip",
                &[
                    (&seconds).into(),
                    Input::F32(self.min),
                    Input::F32(self.max),
                ],
                &[],
            )?;
            let offset = op.onnx("Sub", &[(&clamped).into(), Input::F32(self.min)], &[])?;
            op.onnx(
                "Div",
                &[(&offset).into(), Input::F32(self.max - self.min)],
                &[],
            )
        };
        let a = normalize(&start)?;
        let b = normalize(&end)?;
        let a = self.start.embed(&mut op, &a)?;
        let b = self.end.embed(&mut op, &b)?;
        let global = concatenate(&mut op, &a, &b, 2)?;
        let context = op.onnx(
            "Concat",
            &[(&text).into(), (&a).into(), (&b).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        // An omitted negative prompt has zero cross-attention context, but
        // both branches always receive the same global timing features.
        let row = op.onnx("Equal", &[Input::Ints(&[0, 1]), Input::I64(1)], &[])?;
        let keep = op.onnx("Or", &[(&present).into(), (&row).into()], &[])?;
        let keep = op.reshape_to(&keep, &[2, 1, 1])?;
        let context = op.onnx(
            "Where",
            &[(&keep).into(), (&context).into(), Input::F32(0.)],
            &[],
        )?;
        g.output("context", &context)?;
        g.output("global", &global)?;
        g.finish()
    }
}
