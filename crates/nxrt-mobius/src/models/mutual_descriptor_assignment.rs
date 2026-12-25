//! Dual-softmax matching with reciprocal confidence.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    nn::Linear,
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct MutualDescriptorAssignment {
    pub projection: Linear,
    pub matchability: Linear,
    pub threshold: f32,
}

impl MutualDescriptorAssignment {
    pub fn build(&self, limits: Limits, masked: bool) -> Result<Graph> {
        let d = self.projection.output_width();
        if self.projection.input_width() != d
            || self.matchability.input_width() != d
            || self.matchability.output_width() != 1
            || !(0. ..=1.).contains(&self.threshold)
        {
            return Err(MobiusError::InvalidArgument(
                "descriptor assignment requires a square projection, a matching single-output matchability projection, and a threshold in [0, 1]".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let pairs = graph.symbol("image_pairs")?;
        let tokens = graph.symbol("keypoints")?;
        let x = graph.input(
            "descriptors",
            DataType::Float32,
            vec![pairs, 2.into(), tokens, d.into()],
        )?;
        let mask = masked
            .then(|| graph.input("mask", DataType::Bool, vec![pairs, 2.into(), tokens]))
            .transpose()?;
        let op = &mut graph.ops();
        let projected = self.projection.forward(op, x.clone())?;
        let projected = op.onnx(
            "Div",
            &[
                (&projected).into(),
                Input::F32((d as f64).powf(0.25) as f32),
            ],
            &[],
        )?;
        let a = side(op, &projected, 0)?;
        let b = side(op, &projected, 1)?;
        let b = op.transpose(&b, &[0, 2, 1])?;
        let mut similarity = op.matmul(&a, &b)?;
        let valid_pairs = if let Some(mask) = mask {
            let a = side(op, &mask, 0)?;
            let b = side(op, &mask, 1)?;
            let a = unsqueeze(op, &a, 2)?;
            let b = unsqueeze(op, &b, 1)?;
            let both = op.onnx("And", &[(&a).into(), (&b).into()], &[])?;
            similarity = op.onnx(
                "Where",
                &[(&both).into(), (&similarity).into(), Input::F32(f32::MIN)],
                &[],
            )?;
            Some(both)
        } else {
            None
        };
        let logits = self.matchability.forward(op, x)?;
        let a = side(op, &logits, 0)?;
        let b = side(op, &logits, 1)?;
        let b = op.transpose(&b, &[0, 2, 1])?;
        let a = log_sigmoid(op, &a)?;
        let b = log_sigmoid(op, &b)?;
        let certainties = op.add(&a, &b)?;
        let a = op.onnx(
            "LogSoftmax",
            &[(&similarity).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let transpose = op.transpose(&similarity, &[0, 2, 1])?;
        let b = op.onnx(
            "LogSoftmax",
            &[(&transpose).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let b = op.transpose(&b, &[0, 2, 1])?;
        let scores = op.add(&a, &b)?;
        let mut scores = op.add(&scores, &certainties)?;
        if let Some(valid) = valid_pairs {
            // Finite fill avoids undefined softmax on empty rows; remove those scores afterward.
            scores = op.onnx(
                "Where",
                &[
                    (&valid).into(),
                    (&scores).into(),
                    Input::F32(f32::NEG_INFINITY),
                ],
                &[],
            )?;
        }
        let best = |op: &mut OpBuilder<'_>, axis| {
            op.onnx(
                "ArgMax",
                &[(&scores).into()],
                &[
                    ("axis", Attribute::Int(axis)),
                    ("keepdims", Attribute::Int(0)),
                ],
            )
        };
        let m0 = best(op, 2)?;
        let m1 = best(op, 1)?;
        let shape = op.shape(&m0)?;
        let length = op.onnx("Gather", &[(&shape).into(), Input::I64(1)], &[])?;
        let index = op.onnx(
            "Range",
            &[Input::I64(0), (&length).into(), Input::I64(1)],
            &[],
        )?;
        let m10 = gather(op, &m1, &m0)?;
        let m01 = gather(op, &m0, &m1)?;
        let mutual0 = op.onnx("Equal", &[(&index).into(), (&m10).into()], &[])?;
        let mutual1 = op.onnx("Equal", &[(&index).into(), (&m01).into()], &[])?;
        let max0 = op.onnx(
            "ReduceMax",
            &[(&scores).into(), Input::Ints(&[2])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let max0 = op.unary("Exp", &max0)?;
        let score0 = op.onnx(
            "Where",
            &[(&mutual0).into(), (&max0).into(), Input::F32(0.)],
            &[],
        )?;
        let score1 = gather(op, &score0, &m1)?;
        let score1 = op.onnx(
            "Where",
            &[(&mutual1).into(), (&score1).into(), Input::F32(0.)],
            &[],
        )?;
        let above = op.onnx(
            "Greater",
            &[(&score0).into(), Input::F32(self.threshold)],
            &[],
        )?;
        let valid1 = gather(op, &above, &m1)?;
        let valid1 = op.onnx("And", &[(&mutual1).into(), (&valid1).into()], &[])?;
        let m0 = op.onnx(
            "Where",
            &[(&above).into(), (&m0).into(), Input::I64(-1)],
            &[],
        )?;
        let m1 = op.onnx(
            "Where",
            &[(&valid1).into(), (&m1).into(), Input::I64(-1)],
            &[],
        )?;
        let matches = pack(op, &m0, &m1)?;
        let scores = pack(op, &score0, &score1)?;
        graph.output("matches", &matches)?;
        graph.output("matching_scores", &scores)?;
        graph.finish()
    }
}

fn side(op: &mut OpBuilder<'_>, x: &Value, side: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[x.into(), Input::I64(side)],
        &[("axis", Attribute::Int(1))],
    )
}

fn gather(op: &mut OpBuilder<'_>, x: &Value, index: &Value) -> Result<Value> {
    op.onnx(
        "GatherElements",
        &[x.into(), index.into()],
        &[("axis", Attribute::Int(1))],
    )
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axis: i64) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(&[axis])], &[])
}

fn pack(op: &mut OpBuilder<'_>, a: &Value, b: &Value) -> Result<Value> {
    let a = unsqueeze(op, a, 1)?;
    let b = unsqueeze(op, b, 1)?;
    op.onnx(
        "Concat",
        &[(&a).into(), (&b).into()],
        &[("axis", Attribute::Int(1))],
    )
}

fn log_sigmoid(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let negated = op.unary("Neg", x)?;
    let softplus = op.unary("Softplus", &negated)?;
    op.unary("Neg", &softplus)
}
